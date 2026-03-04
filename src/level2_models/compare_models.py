"""
Level 2: Compare multiple models side by side.

Demonstrates:
- Bedrock hosts many models under one endpoint (multi-model hosting)
- The Converse API works identically across all providers
- Differences in response style, latency, and cost per model
"""

import time
import boto3
from dotenv import load_dotenv
import os

load_dotenv()

AWS_PROFILE = os.getenv("AWS_PROFILE", "bedrock-learning")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# ---------------------------------------------------------------------------
# All models below are hosted by AWS Bedrock — same endpoint, same API call.
# This is the "hosting multiple models" concept: one account, many providers.
# ---------------------------------------------------------------------------
MODELS = {
    "Claude 3 Haiku":   "anthropic.claude-3-haiku-20240307-v1:0",
    "Amazon Nova Micro": "amazon.nova-micro-v1:0",
    "Llama 3 8B":        "meta.llama3-8b-instruct-v1:0",
}

# Approximate cost per 1,000 tokens (USD)
COST_PER_1K = {
    "Claude 3 Haiku":   {"input": 0.00025, "output": 0.00125},
    "Amazon Nova Micro": {"input": 0.000035, "output": 0.00014},
    "Llama 3 8B":        {"input": 0.00022, "output": 0.00022},
}


def get_client():
    session = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
    return session.client("bedrock-runtime")


def invoke_model(client, model_name: str, model_id: str, prompt: str) -> dict:
    """Invoke a model and return response with timing and cost estimate."""
    start = time.time()

    response = client.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 150, "temperature": 0.7}
    )

    elapsed = time.time() - start
    usage = response["usage"]
    text = response["output"]["message"]["content"][0]["text"]

    costs = COST_PER_1K[model_name]
    cost = (usage["inputTokens"] / 1000 * costs["input"] +
            usage["outputTokens"] / 1000 * costs["output"])

    return {
        "text": text,
        "input_tokens": usage["inputTokens"],
        "output_tokens": usage["outputTokens"],
        "latency_sec": round(elapsed, 2),
        "cost_usd": round(cost, 6),
    }


if __name__ == "__main__":
    print("=== Level 2: Multi-Model Comparison ===\n")

    prompt = "What are 3 key benefits of using managed AI services in the cloud? Be brief."
    print(f"Prompt: {prompt}\n")
    print("-" * 70)

    client = get_client()

    for model_name, model_id in MODELS.items():
        print(f"\n🤖 {model_name}")
        try:
            result = invoke_model(client, model_name, model_id, prompt)
            print(f"Response: {result['text'].strip()[:400]}")
            print(f"Tokens: {result['input_tokens']} in / {result['output_tokens']} out | "
                  f"Latency: {result['latency_sec']}s | Est. cost: ${result['cost_usd']}")
        except Exception as e:
            print(f"  ❌ Error: {e}")

    print("\n✅ Level 2 comparison complete!")
