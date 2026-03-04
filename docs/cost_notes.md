# Cost Observations

## How to monitor costs

- AWS Console → **Billing & Cost Management** → **Cost Explorer**
- Set a budget alert: **Budgets** → Create budget → Fixed cost → $10 threshold → email alert

## Approximate cost per script run

| Script | Est. tokens used | Est. cost |
|--------|-----------------|-----------|
| `level1/invoke_model.py` | ~400 | $0.001 |
| `level2/compare_models.py` | ~1,500 | $0.003 |
| `level2/model_configs.py` | ~800 | $0.002 |
| `level3/query_rag.py` | ~2,000 | $0.005 |

Full run across all levels: **~$0.05–0.10**

## Cost control rules

1. Always set `maxTokens` — never leave it unbounded
2. Use Haiku / Titan / Llama for learning (10x cheaper than Claude Opus/Sonnet)
3. Check token usage in every response (`response["usage"]`)
4. Set a billing alarm before starting any automated/looping scripts
