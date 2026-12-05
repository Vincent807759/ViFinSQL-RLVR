# ViFinSQL-RLVR v2 Ablation Results (Locked 100-Query ViFinSQL-DuckDB)

| Model Variant | Strict EX | Semantic EX | Exec Rate | Format | Tier1 Joins | Tier2 Window | Tier3 ASOF | Tier4 Repair | Tier5 Abstain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen3-4B (v2 eval) | 13.0% | 14.0% | 56.0% | 100.0% | 4.0% | 0.0% | 0.0% | 53.3% | 40.0% |
| SFT v2 Qwen3-4B | 17.0% | 18.0% | 63.0% | 99.0% | 4.0% | 0.0% | 0.0% | 46.7% | 90.0% |
| SFT+GRPO v2 Qwen3-4B | 19.0% | 20.0% | 70.0% | 100.0% | 4.0% | 4.0% | 0.0% | 53.3% | 90.0% |
| SFT+GRPO v2 (Live 2-Turn) | 20.0% | 22.0% | 83.0% | 100.0% | 4.0% | 4.0% | 0.0% | 60.0% | 90.0% |
