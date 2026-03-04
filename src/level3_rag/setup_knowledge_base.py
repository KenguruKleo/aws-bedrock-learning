"""
Level 3: RAG — Full setup in one script.

What this script does:
1. Creates S3 bucket and uploads the CV PDF
2. Creates IAM role for Bedrock to access S3
3. Creates OpenSearch Serverless collection (encryption, network, access policies)
4. Creates vector index inside the collection
5. Creates Bedrock Knowledge Base pointing to the collection
6. Creates data source pointing to S3
7. Runs ingestion (chunks PDF → embeddings → stores in OpenSearch)

Run this ONCE. Then use query_rag.py to ask questions.
Save the Knowledge Base ID printed at the end.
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
PDF_PATH = "assets/CV Kostiantyn Yemelianov 2025-10-24.pdf"
COLLECTION_NAME = "bedrock-cv-collection"
INDEX_NAME = "cv-index"


def get_session():
    return boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)


def get_account_id(session):
    return session.client("sts").get_caller_identity()["Account"]


# =============================================================================
# STEP 1: S3
# =============================================================================

def setup_s3(session):
    s3 = session.client("s3")
    try:
        s3.create_bucket(Bucket=BUCKET_NAME)
        print(f"✅ S3 bucket created: {BUCKET_NAME}")
    except s3.exceptions.BucketAlreadyOwnedByYou:
        print(f"ℹ️  S3 bucket already exists: {BUCKET_NAME}")

    file_name = os.path.basename(PDF_PATH)
    s3.upload_file(PDF_PATH, BUCKET_NAME, file_name)
    print(f"✅ Uploaded: {file_name} → s3://{BUCKET_NAME}/{file_name}")


# =============================================================================
# STEP 2: IAM role for Bedrock
# =============================================================================

def setup_iam_role(session, account_id):
    iam = session.client("iam")
    role_name = "BedrockKnowledgeBaseRole"

    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "bedrock.amazonaws.com"},
            "Action": "sts:AssumeRole",
            "Condition": {
                "StringEquals": {"aws:SourceAccount": account_id}
            }
        }]
    }

    permissions_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:ListBucket"],
                "Resource": [
                    f"arn:aws:s3:::{BUCKET_NAME}",
                    f"arn:aws:s3:::{BUCKET_NAME}/*"
                ]
            },
            {
                "Effect": "Allow",
                "Action": ["bedrock:InvokeModel"],
                "Resource": "*"
            },
            {
                # Bedrock role needs access to OpenSearch during ingestion and querying
                "Effect": "Allow",
                "Action": "aoss:APIAccessAll",
                "Resource": f"arn:aws:aoss:{AWS_REGION}:{account_id}:collection/*"
            }
        ]
    }

    try:
        role = iam.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description="Role for Bedrock Knowledge Base to access S3 and OpenSearch"
        )
        role_arn = role["Role"]["Arn"]
        print(f"✅ IAM role created: {role_arn}")
    except iam.exceptions.EntityAlreadyExistsException:
        role_arn = iam.get_role(RoleName=role_name)["Role"]["Arn"]
        print(f"ℹ️  IAM role already exists: {role_arn}")

    iam.put_role_policy(
        RoleName=role_name,
        PolicyName="BedrockS3AndOpenSearchAccess",
        PolicyDocument=json.dumps(permissions_policy)
    )
    print("✅ IAM policy attached")

    print("⏳ Waiting 10s for IAM to propagate...")
    time.sleep(10)

    return role_arn


# =============================================================================
# STEP 3: OpenSearch Serverless collection
# =============================================================================

def setup_opensearch_collection(session, account_id, role_arn):
    aoss = session.client("opensearchserverless")
    user_arn = f"arn:aws:iam::{account_id}:user/bedrock-learning"

    # 1. Encryption policy — required, using AWS managed key
    try:
        aoss.create_security_policy(
            name=f"{COLLECTION_NAME}-enc",
            type="encryption",
            policy=json.dumps({
                "Rules": [{"Resource": [f"collection/{COLLECTION_NAME}"], "ResourceType": "collection"}],
                "AWSOwnedKey": True
            })
        )
        print("✅ Encryption policy created")
    except aoss.exceptions.ConflictException:
        print("ℹ️  Encryption policy already exists")

    # 2. Network policy — public access for learning
    # In production: restrict to VPC
    try:
        aoss.create_security_policy(
            name=f"{COLLECTION_NAME}-net",
            type="network",
            policy=json.dumps([{
                "Rules": [
                    {"Resource": [f"collection/{COLLECTION_NAME}"], "ResourceType": "collection"},
                    {"Resource": [f"collection/{COLLECTION_NAME}"], "ResourceType": "dashboard"}
                ],
                "AllowFromPublic": True
            }])
        )
        print("✅ Network policy created")
    except aoss.exceptions.ConflictException:
        print("ℹ️  Network policy already exists")

    # 3. Data access policy — who can read/write
    # user_arn: you running scripts locally
    # role_arn: Bedrock running ingestion and queries
    try:
        aoss.create_access_policy(
            name=f"{COLLECTION_NAME}-access",
            type="data",
            policy=json.dumps([{
                "Rules": [
                    {
                        "Resource": [f"collection/{COLLECTION_NAME}"],
                        "Permission": [
                            "aoss:CreateCollectionItems",
                            "aoss:DeleteCollectionItems",
                            "aoss:UpdateCollectionItems",
                            "aoss:DescribeCollectionItems"
                        ],
                        "ResourceType": "collection"
                    },
                    {
                        "Resource": [f"index/{COLLECTION_NAME}/*"],
                        "Permission": [
                            "aoss:CreateIndex",
                            "aoss:DeleteIndex",
                            "aoss:UpdateIndex",
                            "aoss:DescribeIndex",
                            "aoss:ReadDocument",
                            "aoss:WriteDocument"
                        ],
                        "ResourceType": "index"
                    }
                ],
                "Principal": [user_arn, role_arn]
            }])
        )
        print("✅ Data access policy created")
    except aoss.exceptions.ConflictException:
        print("ℹ️  Data access policy already exists")

    # 4. Create collection
    try:
        response = aoss.create_collection(
            name=COLLECTION_NAME,
            type="VECTORSEARCH",
            description="Vector store for Bedrock RAG demo"
        )
        collection_id = response["createCollectionDetail"]["id"]
        print(f"✅ Collection created: {collection_id}")
    except aoss.exceptions.ConflictException:
        resp = aoss.batch_get_collection(names=[COLLECTION_NAME])
        collection_id = resp["collectionDetails"][0]["id"]
        print(f"ℹ️  Collection already exists: {collection_id}")

    # 5. Wait for Active
    print("⏳ Waiting for collection to become Active (1-2 min)...")
    while True:
        resp = aoss.batch_get_collection(names=[COLLECTION_NAME])
        status = resp["collectionDetails"][0]["status"]
        print(f"   Status: {status}")
        if status == "ACTIVE":
            break
        if status == "FAILED":
            raise Exception("Collection creation failed")
        time.sleep(10)

    collection_arn = resp["collectionDetails"][0]["arn"]
    endpoint = resp["collectionDetails"][0]["collectionEndpoint"]
    print(f"✅ Collection Active: {collection_arn}")

    return collection_arn, endpoint


# =============================================================================
# STEP 4: Vector index inside OpenSearch collection
# =============================================================================

def setup_vector_index(endpoint):
    """
    Define the schema for vector storage:
    - embedding: the vector (1024 dimensions for Titan Embed v2)
    - text: original chunk text
    - metadata: source file, page number, etc.

    HNSW (Hierarchical Navigable Small World) is the search algorithm —
    fast approximate nearest-neighbor search used by most vector DBs.
    """
    from opensearchpy import OpenSearch, RequestsHttpConnection
    from requests_aws4auth import AWS4Auth

    session = get_session()
    credentials = session.get_credentials().get_frozen_credentials()

    auth = AWS4Auth(
        credentials.access_key,
        credentials.secret_key,
        AWS_REGION,
        "aoss",
        session_token=credentials.token
    )

    host = endpoint.replace("https://", "")
    os_client = OpenSearch(
        hosts=[{"host": host, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection
    )

    index_body = {
        "settings": {"index.knn": True},
        "mappings": {
            "properties": {
                "embedding": {
                    "type": "knn_vector",
                    "dimension": 1024,
                    "method": {
                        "name": "hnsw",
                        "engine": "faiss",
                        "parameters": {}
                    }
                },
                "text":     {"type": "text"},
                "metadata": {"type": "text"}
            }
        }
    }

    if os_client.indices.exists(INDEX_NAME):
        print(f"ℹ️  Index '{INDEX_NAME}' already exists")
    else:
        os_client.indices.create(INDEX_NAME, body=index_body)
        print(f"✅ Vector index '{INDEX_NAME}' created")


# =============================================================================
# STEP 5 & 6: Bedrock Knowledge Base + Data Source
# =============================================================================

def setup_knowledge_base(session, role_arn, collection_arn):
    bedrock_agent = session.client("bedrock-agent")

    embedding_model_arn = (
        f"arn:aws:bedrock:{AWS_REGION}::foundation-model/amazon.titan-embed-text-v2:0"
    )

    response = bedrock_agent.create_knowledge_base(
        name="cv-knowledge-base",
        description="Knowledge base built from CV PDF for RAG demo",
        roleArn=role_arn,
        knowledgeBaseConfiguration={
            "type": "VECTOR",
            "vectorKnowledgeBaseConfiguration": {
                "embeddingModelArn": embedding_model_arn
            }
        },
        storageConfiguration={
            "type": "OPENSEARCH_SERVERLESS",
            "opensearchServerlessConfiguration": {
                "collectionArn": collection_arn,
                "vectorIndexName": INDEX_NAME,
                "fieldMapping": {
                    "vectorField": "embedding",
                    "textField": "text",
                    "metadataField": "metadata"
                }
            }
        }
    )

    kb_id = response["knowledgeBase"]["knowledgeBaseId"]
    print(f"✅ Knowledge Base created: {kb_id}")
    return kb_id


def setup_data_source(session, kb_id):
    bedrock_agent = session.client("bedrock-agent")

    response = bedrock_agent.create_data_source(
        knowledgeBaseId=kb_id,
        name="cv-pdf-source",
        dataSourceConfiguration={
            "type": "S3",
            "s3Configuration": {
                "bucketArn": f"arn:aws:s3:::{BUCKET_NAME}"
            }
        },
        vectorIngestionConfiguration={
            "chunkingConfiguration": {
                "chunkingStrategy": "FIXED_SIZE",
                "fixedSizeChunkingConfiguration": {
                    "maxTokens": 300,
                    "overlapPercentage": 20
                }
            }
        }
    )

    ds_id = response["dataSource"]["dataSourceId"]
    print(f"✅ Data source created: {ds_id}")
    return ds_id


# =============================================================================
# STEP 7: Ingestion
# =============================================================================

def run_ingestion(session, kb_id, ds_id):
    """
    Trigger ingestion pipeline:
    PDF → chunks → embeddings → stored in OpenSearch vector index
    """
    bedrock_agent = session.client("bedrock-agent")

    response = bedrock_agent.start_ingestion_job(
        knowledgeBaseId=kb_id,
        dataSourceId=ds_id
    )
    job_id = response["ingestionJob"]["ingestionJobId"]
    print(f"⏳ Ingestion started: {job_id}")

    while True:
        job = bedrock_agent.get_ingestion_job(
            knowledgeBaseId=kb_id,
            dataSourceId=ds_id,
            ingestionJobId=job_id
        )
        status = job["ingestionJob"]["status"]
        print(f"   Status: {status}")
        if status == "COMPLETE":
            print("✅ Ingestion complete — PDF indexed and ready to query!")
            break
        if status == "FAILED":
            print("❌ Ingestion failed")
            print(json.dumps(job["ingestionJob"].get("failureReasons", []), indent=2))
            break
        time.sleep(5)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=== Level 3: RAG Full Setup ===\n")

    session = get_session()
    account_id = get_account_id(session)
    print(f"Account: {account_id} | Region: {AWS_REGION}\n")

    print("--- Step 1: S3 ---")
    setup_s3(session)

    print("\n--- Step 2: IAM Role ---")
    role_arn = setup_iam_role(session, account_id)

    print("\n--- Step 3: OpenSearch Collection ---")
    collection_arn, endpoint = setup_opensearch_collection(session, account_id, role_arn)

    print("\n--- Step 4: Vector Index ---")
    print("⏳ Waiting 15s before creating index...")
    time.sleep(15)
    setup_vector_index(endpoint)

    print("\n--- Step 5: Knowledge Base ---")
    kb_id = setup_knowledge_base(session, role_arn, collection_arn)

    print("\n--- Step 6: Data Source ---")
    ds_id = setup_data_source(session, kb_id)

    print("\n--- Step 7: Ingestion ---")
    run_ingestion(session, kb_id, ds_id)

    print(f"\n{'='*55}")
    print(f"✅ RAG setup complete!")
    print(f"Knowledge Base ID: {kb_id}")
    print(f"Add to .env: KNOWLEDGE_BASE_ID={kb_id}")
    print(f"{'='*55}")
