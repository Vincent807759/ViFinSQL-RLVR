# ViFinSQL-RLVR Ablation Results (Locked 100-Query ViFinSQL-DuckDB)

| Model Variant | Multi-DB EX | Primary EX | Exec Rate | Format Rate | Tier1 Joins | Tier2 Window | Tier3 ASOF | Tier4 Repair | Tier5 Abstain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen3-4B | 11.0% | 12.0% | 59.0% | 100.0% | 0.0% | 0.0% | 0.0% | 40.0% | 50.0% |
| SFT Qwen3-4B | 17.0% | 18.0% | 82.0% | 100.0% | 8.0% | 0.0% | 0.0% | 53.3% | 70.0% |
| SFT+GRPO Qwen3-4B | 20.0% | 21.0% | 94.0% | 100.0% | 8.0% | 0.0% | 0.0% | 60.0% | 90.0% |
| SFT+GRPO (Live 2-Turn) | 20.0% | 21.0% | 99.0% | 100.0% | 8.0% | 0.0% | 0.0% | 60.0% | 90.0% |
| Ref Base Qwen2.5-Coder-7B | 18.0% | 19.0% | 70.0% | 93.0% | 4.0% | 0.0% | 0.0% | 60.0% | 80.0% |
