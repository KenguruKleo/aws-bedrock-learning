"""
Level 1: Basic AWS Bedrock model invocation.

Demonstrates:
- How to connect to a Bedrock endpoint using boto3
- What credentials/IAM permissions are needed (RBAC)
- Basic API call structure using the Converse API
- Endpoint configuration options
"""

import boto3
from dotenv import load_dotenv
import os

load_dotenv()

AWS_PROFILE = os.getenv("AWS_PROFILE", "bedrock-learning")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# ---------------------------------------------------------------------------
# SECURITY & RBAC NOTES
# ---------------------------------------------------------------------------
# To connect to a Bedrock endpoint you need:
#   1. IAM user or role with appropriate policy attached
#   2. Access Key ID + Secret Access Key (for programmatic/local access)
#   3. Correct AWS region where the model is available
#
# Minimum IAM permissions for model invocation only:
#   - bedrock:InvokeModel
#   - bedrock:ListFoundationModels
#
# For this learning project we use the managed policy:
#   - AmazonBedrockFullAccess
#
# In production: always scope down to least privilege.
# ---------------------------------------------------------------------------


def get_bedrock_client():
    """
    Create a Bedrock Runtime client using a named AWS profile.
    Using a named profile (not hardcoded keys) is the recommended practice.
    """
    session = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
    return session.client("bedrock-runtime")


def show_available_models():
    """
    List available text models — demonstrates endpoint discovery.
    Uses 'bedrock' client (management), not 'bedrock-runtime' (inference).
    """
    session = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
    bedrock = session.client("bedrock")

    models = bedrock.list_foundation_models(byOutputModality="TEXT")
    print("\n=== Available Text Models in Bedrock (first 10) ===")
    for m in models["modelSummaries"][:10]:
        print(f"  {m['modelId']:60s} | {m['providerName']}")


def invoke_claude_haiku(prompt: str) -> str:
    """
    Invoke Claude 3 Haiku using the Converse API.

    Converse API is the unified interface — same call structure works
    across all providers (Anthropic, Amazon, Meta, etc.).

    Endpoint format: https://bedrock-runtime.<region>.amazonaws.com
    boto3 handles the endpoint URL automatically based on region.
    """
    client = get_bedrock_client()

    response = client.converse(
        modelId="anthropic.claude-3-haiku-20240307-v1:0",
        messages=[
            {"role": "user", "content": [{"text": prompt}]}
        ],
        inferenceConfig={
            "maxTokens": 256,   # Hard cap on output — directly controls cost
            "temperature": 0.7, # 0 = deterministic, 1 = creative
            "topP": 0.9,        # Nucleus sampling: consider top 90% probability mass
        }
    )

    usage = response["usage"]
    text = response["output"]["message"]["content"][0]["text"]

    print(f"\nToken usage — input: {usage['inputTokens']}, output: {usage['outputTokens']}")
    return text


if __name__ == "__main__":
    print("=== Level 1: AWS Bedrock — Deployment & Endpoint Basics ===")
    print(f"Profile: {AWS_PROFILE} | Region: {AWS_REGION}")

    # Step 1: Show available models (endpoint discovery)
    show_available_models()

    # Step 2: Invoke a model
    print("\n=== Invoking Claude 3 Haiku via Converse API ===")
    prompt = "In 2 sentences, explain what AWS Bedrock is and why it's useful."
    print(f"Prompt: {prompt}")

    response = invoke_claude_haiku(prompt)
    print(f"\nResponse:\n{response}")

    print("\n✅ Level 1 complete!")
