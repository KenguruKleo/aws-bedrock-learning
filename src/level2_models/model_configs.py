"""
Level 2: Experiment with model configuration parameters.

Demonstrates:
- Effect of temperature on output creativity vs determinism
- Effect of maxTokens on response length and cost
- topP (nucleus sampling) behavior
"""

import boto3
from dotenv import load_dotenv
import os

load_dotenv()

AWS_PROFILE = os.getenv("AWS_PROFILE", "bedrock-learning")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"


def get_client():
    session = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
    return session.client("bedrock-runtime")


def invoke(client, prompt: str, temperature: float, max_tokens: int, top_p: float) -> str:
    response = client.converse(
        modelId=MODEL_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={
            "maxTokens": max_tokens,
            "temperature": temperature,
            "topP": top_p,
        }
    )
    return response["output"]["message"]["content"][0]["text"].strip()


if __name__ == "__main__":
    print("=== Level 2: Model Configuration Experiments ===\n")
    client = get_client()

    # ---------------------------------------------------------------------------
    # TEMPERATURE: controls randomness of token selection
    #   0.0 = always picks most likely token (deterministic, consistent)
    #   1.0 = very creative/random, different answer every time
    # Run this a few times to see variance at high temperature
    # ---------------------------------------------------------------------------
    print("--- Temperature (same prompt, 3 different values) ---")
    prompt = "Give me a creative name for a cloud computing startup."
    for temp in [0.0, 0.5, 1.0]:
        result = invoke(client, prompt, temperature=temp, max_tokens=30, top_p=1.0)
        print(f"  temp={temp}: {result}")

    # ---------------------------------------------------------------------------
    # MAX TOKENS: hard cap on output length
    # Directly controls cost — never leave unbounded in production
    # ---------------------------------------------------------------------------
    print("\n--- Max Tokens (truncation effect) ---")
    for max_tok in [15, 80]:
        result = invoke(client, "Explain cloud computing.", temperature=0.3, max_tokens=max_tok, top_p=1.0)
        print(f"  max_tokens={max_tok}: {result[:300]}")

    # ---------------------------------------------------------------------------
    # TOP P: nucleus sampling — model only considers tokens whose cumulative
    # probability adds up to topP. Lower = more conservative, higher = more varied.
    # ---------------------------------------------------------------------------
    print("\n--- Top P ---")
    for top_p in [0.1, 0.9]:
        result = invoke(client, "Describe the sky in one sentence.", temperature=0.7, max_tokens=50, top_p=top_p)
        print(f"  top_p={top_p}: {result}")

    print("\n✅ Config experiments complete!")
