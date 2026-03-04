# AWS Bedrock Learning

Hands-on exploration of AWS Bedrock covering model deployment, security (RBAC),
multi-model usage, cost control, and RAG — built as a practical study project.

## Prerequisites

- Python 3.10+
- AWS account with IAM user `bedrock-learning` configured
- AWS CLI installed and configured with profile `bedrock-learning`

## IAM Permissions required for `bedrock-learning` user

| Policy | Why |
|--------|-----|
| `AmazonBedrockFullAccess` | Invoke models, manage Knowledge Bases |
| `AmazonS3FullAccess` | Create bucket, upload PDF |
| `IAMFullAccess` | Create Bedrock execution role |
| `AmazonOpenSearchServiceFullAccess` | OpenSearch Service access |
| `AmazonOpenSearchIngestionFullAccess` | OpenSearch Ingestion access |
| `OpenSearchServerlessAccess` (inline) | `aoss:*` actions for Serverless |

## Setup

```bash
# Navigate to project
cd aws-bedrock-learning

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env if needed
```

## AWS CLI Profile Setup

```bash
aws configure --profile bedrock-learning
# Enter your Access Key ID, Secret Access Key
# Region: us-east-1
# Output: json

# Verify setup
aws sts get-caller-identity --profile bedrock-learning
```

## Project Structure

```
aws-bedrock-learning/
├── src/
│   ├── level1_basics/
│   │   └── invoke_model.py          # Basic invocation, IAM/RBAC, endpoint config
│   ├── level2_models/
│   │   ├── compare_models.py        # Compare Claude, Nova, Llama side by side
│   │   └── model_configs.py         # temperature, max_tokens, top_p experiments
│   ├── level3_rag/
│   │   ├── setup_knowledge_base.py  # Full RAG setup: S3 + OpenSearch + Bedrock KB
│   │   └── query_rag.py             # Query documents via RAG
│   └── cleanup.py                   # Delete all AWS resources when done
├── assets/
│   └── *.pdf                        # Source documents for RAG
├── docs/
│   └── cost_notes.md                # Cost observations during testing
├── .env.example
├── requirements.txt
└── README.md
```

## Levels

| Level | Topic | Script |
|-------|-------|--------|
| ⭐ | Basic invocation, IAM, RBAC, endpoint config | `src/level1_basics/invoke_model.py` |
| ⭐⭐ | Multi-model comparison, parameters, cost control | `src/level2_models/` |
| ⭐⭐⭐ | RAG with S3 + OpenSearch + Bedrock Knowledge Base | `src/level3_rag/` |

## Running

```bash
# Activate venv first
source .venv/bin/activate

# Level 1 — first model call
python src/level1_basics/invoke_model.py

# Level 2 — compare models
python src/level2_models/compare_models.py

# Level 2 — experiment with configs
python src/level2_models/model_configs.py

# Level 3 — setup RAG infrastructure (run once)
python src/level3_rag/setup_knowledge_base.py
# Copy the printed Knowledge Base ID to .env as KNOWLEDGE_BASE_ID=...

# Level 3 — query the knowledge base
python src/level3_rag/query_rag.py
```

## Cleanup

When done experimenting, delete all AWS resources to stop incurring costs
(OpenSearch Serverless costs ~$0.24/hr while active):

```bash
python src/cleanup.py
```

The cleanup script deletes: Bedrock Knowledge Base, OpenSearch collection,
S3 bucket, and IAM role. It does NOT delete the `bedrock-learning` IAM user.

## Cost Estimates

| Resource | Cost |
|----------|------|
| Claude 3 Haiku | $0.00025 / $0.00125 per 1K tokens (in/out) |
| Amazon Nova Micro | $0.000035 / $0.00014 per 1K tokens (in/out) |
| Llama 3 8B | $0.00022 / $0.00022 per 1K tokens (in/out) |
| OpenSearch Serverless | ~$0.24/hr while collection exists |
| S3 | negligible for small files |

> Full test run across all levels (excluding OpenSearch): ~$0.05–0.10

## Security Notes

- Never commit `.env` or AWS credentials to git
- Use named profiles (`--profile`) instead of hardcoded keys
- IAM role `BedrockKnowledgeBaseRole` is scoped to S3 + OpenSearch only
- OpenSearch collection uses public network access — for learning only
