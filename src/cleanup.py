"""
Cleanup script — deletes all AWS resources created during this learning project.

Resources deleted:
- Bedrock Knowledge Base + Data Source
- OpenSearch Serverless collection + access/security policies
- S3 bucket + all contents
- IAM role BedrockKnowledgeBaseRole + inline policies

Resources NOT deleted (created manually, outside this project):
- IAM user bedrock-learning
- IAM policies attached to bedrock-learning user

Run this when you're done experimenting to avoid ongoing costs.
Estimated savings: ~$0.24/hr (OpenSearch Serverless collection)
"""

import boto3
import json
import time
import os
from dotenv import load_dotenv

load_dotenv()

AWS_PROFILE = os.getenv("AWS_PROFILE", "bedrock-learning")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
BUCKET_NAME = "bedrock-rag-learning-cv"
COLLECTION_NAME = "bedrock-cv-collection"
ROLE_NAME = "BedrockKnowledgeBaseRole"
KNOWLEDGE_BASE_ID = os.getenv("KNOWLEDGE_BASE_ID", "")


def get_session():
    return boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)


def delete_knowledge_base(session):
    bedrock_agent = session.client("bedrock-agent")

    if not KNOWLEDGE_BASE_ID:
        print("⚠️  KNOWLEDGE_BASE_ID not set in .env — skipping Knowledge Base deletion")
        return

    # Delete all data sources first
    # Set dataDeletionPolicy=RETAIN so Bedrock won't try to clean up
    # vectors in OpenSearch (which requires extra permissions)
    try:
        ds_resp = bedrock_agent.list_data_sources(knowledgeBaseId=KNOWLEDGE_BASE_ID)
        for ds in ds_resp.get("dataSourceSummaries", []):
            # Update to RETAIN first — prevents permission errors on deletion
            bedrock_agent.update_data_source(
                knowledgeBaseId=KNOWLEDGE_BASE_ID,
                dataSourceId=ds["dataSourceId"],
                name=ds["name"],
                dataDeletionPolicy="RETAIN"
            )
            bedrock_agent.delete_data_source(
                knowledgeBaseId=KNOWLEDGE_BASE_ID,
                dataSourceId=ds["dataSourceId"]
            )
            print(f"✅ Data source deleted: {ds['dataSourceId']}")
    except Exception as e:
        print(f"⚠️  Could not delete data sources: {e}")

    # Delete the knowledge base
    try:
        bedrock_agent.delete_knowledge_base(knowledgeBaseId=KNOWLEDGE_BASE_ID)
        print(f"✅ Knowledge Base deleted: {KNOWLEDGE_BASE_ID}")
    except bedrock_agent.exceptions.ResourceNotFoundException:
        print("ℹ️  Knowledge Base not found — already deleted")
    except Exception as e:
        print(f"⚠️  Could not delete Knowledge Base: {e}")


def delete_opensearch(session):
    aoss = session.client("opensearchserverless")

    # Delete collection
    try:
        resp = aoss.batch_get_collection(names=[COLLECTION_NAME])
        if resp["collectionDetails"]:
            collection_id = resp["collectionDetails"][0]["id"]
            aoss.delete_collection(id=collection_id)
            print(f"✅ OpenSearch collection deleted: {collection_id}")

            # Wait for deletion
            print("⏳ Waiting for collection deletion...")
            while True:
                resp = aoss.batch_get_collection(names=[COLLECTION_NAME])
                if not resp["collectionDetails"]:
                    break
                status = resp["collectionDetails"][0]["status"]
                if status == "DELETING":
                    print(f"   Status: {status}")
                    time.sleep(5)
                else:
                    break
            print("✅ Collection deleted")
        else:
            print("ℹ️  OpenSearch collection not found — already deleted")
    except Exception as e:
        print(f"⚠️  Could not delete collection: {e}")

    # Delete security and access policies
    for policy_type, policy_name in [
        ("encryption", f"{COLLECTION_NAME}-enc"),
        ("network",    f"{COLLECTION_NAME}-net"),
    ]:
        try:
            aoss.delete_security_policy(name=policy_name, type=policy_type)
            print(f"✅ Security policy deleted: {policy_name}")
        except Exception as e:
            print(f"ℹ️  Policy {policy_name}: {e}")

    try:
        aoss.delete_access_policy(name=f"{COLLECTION_NAME}-access", type="data")
        print(f"✅ Access policy deleted: {COLLECTION_NAME}-access")
    except Exception as e:
        print(f"ℹ️  Access policy: {e}")


def delete_s3(session):
    s3 = session.client("s3")

    # Must delete all objects before deleting bucket
    try:
        resp = s3.list_objects_v2(Bucket=BUCKET_NAME)
        objects = resp.get("Contents", [])
        if objects:
            s3.delete_objects(
                Bucket=BUCKET_NAME,
                Delete={"Objects": [{"Key": o["Key"]} for o in objects]}
            )
            print(f"✅ Deleted {len(objects)} object(s) from bucket")

        s3.delete_bucket(Bucket=BUCKET_NAME)
        print(f"✅ S3 bucket deleted: {BUCKET_NAME}")
    except s3.exceptions.NoSuchBucket:
        print("ℹ️  S3 bucket not found — already deleted")
    except Exception as e:
        print(f"⚠️  Could not delete S3 bucket: {e}")


def delete_iam_role(session):
    iam = session.client("iam")

    # Must delete inline policies before deleting role
    try:
        policies = iam.list_role_policies(RoleName=ROLE_NAME)
        for policy_name in policies["PolicyNames"]:
            iam.delete_role_policy(RoleName=ROLE_NAME, PolicyName=policy_name)
            print(f"✅ Inline policy deleted: {policy_name}")

        iam.delete_role(RoleName=ROLE_NAME)
        print(f"✅ IAM role deleted: {ROLE_NAME}")
    except iam.exceptions.NoSuchEntityException:
        print("ℹ️  IAM role not found — already deleted")
    except Exception as e:
        print(f"⚠️  Could not delete IAM role: {e}")


if __name__ == "__main__":
    print("=== Cleanup: Deleting all AWS resources ===\n")
    print("⚠️  This will delete all resources created during this learning project.")
    confirm = input("Type 'yes' to confirm: ")
    if confirm.strip().lower() != "yes":
        print("Cancelled.")
        exit(0)

    session = get_session()

    print("\n--- Deleting Bedrock Knowledge Base ---")
    delete_knowledge_base(session)

    print("\n--- Deleting OpenSearch Serverless ---")
    delete_opensearch(session)

    print("\n--- Deleting S3 Bucket ---")
    delete_s3(session)

    print("\n--- Deleting IAM Role ---")
    delete_iam_role(session)

    print("\n✅ Cleanup complete! All learning resources deleted.")
    print("ℹ️  IAM user 'bedrock-learning' and its policies were NOT deleted.")
