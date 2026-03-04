"""
Level 3: RAG — Query the Knowledge Base.

How RAG works:
1. Your question is converted to a vector (embedding)
2. Bedrock searches for the most similar chunks in the vector store
3. Retrieved chunks are injected into the prompt as context
4. The model answers based on that context — not from its training data

Run setup_knowledge_base.py first, then set KNOWLEDGE_BASE_ID below.
"""

import boto3
import os
from dotenv import load_dotenv

load_dotenv()

AWS_PROFILE = os.getenv("AWS_PROFILE", "bedrock-learning")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Paste the Knowledge Base ID printed by setup_knowledge_base.py
KNOWLEDGE_BASE_ID = os.getenv("KNOWLEDGE_BASE_ID", "")

MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"


def get_session():
    return boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)


def query_rag(question: str, show_sources: bool = True) -> str:
    """
    Query the Knowledge Base using RetrieveAndGenerate API.

    This single API call does everything:
    - Embeds the question
    - Retrieves relevant chunks from the vector store
    - Sends chunks + question to the model
    - Returns the grounded answer
    """
    session = get_session()
    bedrock_agent_runtime = session.client("bedrock-agent-runtime")

    response = bedrock_agent_runtime.retrieve_and_generate(
        input={"text": question},
        retrieveAndGenerateConfiguration={
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": KNOWLEDGE_BASE_ID,
                "modelArn": f"arn:aws:bedrock:{AWS_REGION}::foundation-model/{MODEL_ID}",
                "retrievalConfiguration": {
                    "vectorSearchConfiguration": {
                        "numberOfResults": 3  # How many chunks to retrieve
                    }
                }
            }
        }
    )

    answer = response["output"]["text"]

    # Show which chunks were retrieved (citations)
    if show_sources and "citations" in response:
        print("\n--- Retrieved chunks (sources) ---")
        for i, citation in enumerate(response["citations"], 1):
            for ref in citation.get("retrievedReferences", []):
                chunk_text = ref["content"]["text"][:200]
                print(f"  [{i}] ...{chunk_text}...")

    return answer


def retrieve_only(question: str) -> list:
    """
    Retrieve relevant chunks WITHOUT generating an answer.
    Useful to inspect what the vector search actually finds.
    """
    session = get_session()
    bedrock_agent_runtime = session.client("bedrock-agent-runtime")

    response = bedrock_agent_runtime.retrieve(
        knowledgeBaseId=KNOWLEDGE_BASE_ID,
        retrievalQuery={"text": question},
        retrievalConfiguration={
            "vectorSearchConfiguration": {"numberOfResults": 3}
        }
    )

    return [
        {
            "text": r["content"]["text"],
            "score": r["score"]
        }
        for r in response["retrievalResults"]
    ]


if __name__ == "__main__":
    if not KNOWLEDGE_BASE_ID:
        print("❌ Set KNOWLEDGE_BASE_ID in .env or directly in this file")
        exit(1)

    print("=== Level 3: RAG — Querying CV Knowledge Base ===\n")

    questions = [
        "What programming languages does this person know?",
        "What is their most recent job and what did they do there?",
        "How many years of experience do they have?",
    ]

    for question in questions:
        print(f"\n❓ {question}")
        print("-" * 60)

        # Option A: Full RAG — retrieve + generate answer
        answer = query_rag(question, show_sources=True)
        print(f"\n💬 Answer: {answer}")

    # Option B: Retrieve only — inspect raw chunks
    print("\n\n=== Raw vector search (no generation) ===")
    chunks = retrieve_only("What technologies has this person worked with?")
    for i, chunk in enumerate(chunks, 1):
        print(f"\n[Chunk {i}] Score: {chunk['score']:.3f}")
        print(chunk["text"][:300])

    print("\n✅ Level 3 complete!")
