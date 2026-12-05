# ViFinSQL-RLVR Error Forensics: `v1` Champion vs `v2` Controlled Negative Ablation

Evaluated uniformly on the untouched `data/eval_locked_100.jsonl` benchmark under the upgraded `v2` verifier:
- **Strict EX:** Dual-DB (`primary` + `fuzz`) match allowing 2-decimal rounding tolerance (`±0.0055`) and smart row ordering (ordered only when `LIMIT` or Vietnamese ranking words are present).
- **Forward Semantic EX:** Allows `pred` to return a superset of `gold` columns + `1e9` billion-VND scaling.
- **Bidirectional Subset EX:** Forensic metric additionally allowing `pred` to omit extra unrequested columns present in `gold` (fixing `n_pcols < n_gcols` asymmetry).

## 1. Cross-Run Metric Comparison (All Variants Scored Uniformly)

| Model Variant | Strict EX | Forward Sem EX | Bidir Subset EX | Exec Rate | Format | Tier1 Joins | Tier2 Window | Tier3 ASOF (Used / Exec) | Tier4 Repair | Tier5 Abstain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen3-4B | 14.0% | 14.0% | 22.0% | 59.0% | 100.0% | 4.0% | 0.0% | 0.0% (5/25 -> 1/25) | 53.3% | 50.0% |
| Ref Qwen2.5-Coder-7B | 22.0% | 24.0% | 29.0% | 70.0% | 93.0% | 8.0% | 0.0% | 0.0% (11/25 -> 3/25) | 80.0% | 80.0% |
| SFT v1 Qwen3-4B | 22.0% | 22.0% | 27.0% | 82.0% | 100.0% | 12.0% | 4.0% | 0.0% (5/25 -> 5/25) | 73.3% | 70.0% |
| SFT+GRPO v1 [Champion] | 25.0% | 25.0% | 31.0% | 94.0% (99.0% 2-Turn) | 100.0% | 12.0% | 4.0% | 0.0% (1/25 -> 1/25) | 80.0% | 90.0% |
| SFT v2 (3-epoch detox) | 17.0% | 18.0% | 22.0% | 63.0% | 99.0% | 4.0% | 0.0% | 0.0% (12/25 -> 2/25) | 46.7% | 90.0% |
| SFT+GRPO v2 (1-Turn) | 19.0% | 20.0% | 23.0% | 70.0% | 100.0% | 4.0% | 4.0% | 0.0% (8/25 -> 1/25) | 53.3% | 90.0% |
| SFT+GRPO v2 (2-Turn) [Negative Ablation] | 20.0% | 22.0% | 27.0% | 83.0% | 100.0% | 4.0% | 4.0% | 0.0% (9/25 -> 2/25) | 60.0% | 90.0% |

## 2. Head-to-Head `v1` Champion vs `v2` 2-Turn (Forward Semantic EX)
- **Both Pass (`v1` & `v2`):** `19` queries (`Q003, Q079, Q080, Q081, Q083, Q084, Q086, Q087, Q088, Q089, Q091, Q092, Q093, Q094, Q095, Q096, Q097, Q099, Q100`)
- **`v1` Wins Only (`v1` Pass, `v2` Fail):** `6` queries (`Q009, Q019, Q040, Q076, Q077, Q090`)
- **`v2` Wins Only (`v2` Pass, `v1` Fail):** `3` queries (`Q016, Q029, Q066`)

## 3. Three Independent Root Causes Diagnosed

### A. Template Overfitting in 3-Epoch `SFT v2` (Causal Mechanism of `v2` Regression)
- Despite AST-detoxing `179` poisoned `v1` teacher rows and adding `450` mathematically certified rows (`1,407` SFT / `1,027` GRPO rows, `max_3gram_jaccard = 0.50`), running **`3` SFT epochs** on formulaic templates overfit `Qwen3-4B`: `SFT v2` dropped from `SFT v1`'s `82.0%` Exec Rate (`22.0%` EX, `73.3%` Tier 4 Repair) down to **`63.0%` Exec Rate (`17.0%` EX, `46.7%` Tier 4 Repair)**.
- **Crucial `ASOF JOIN` Insight:** Tier 3 `ASOF JOIN` attempts jumped **`9x`** from `v1` (`1/25`) to `v2` (`9/25`), **but `7/9` crashed at parse/bind time** (e.g., `Q051`/`Q072` omitted CTE syntax as `WITH px ASOF JOIN ...`; `Q055`/`Q062` omitted the `ASOF JOIN` inequality against the left table), leaving only **`2/25`** valid executions.
- Template overfitting also regressed previously mastered repair & join questions (`Q009`, `Q019`, `Q040`, `Q076`, `Q077`, `Q090`), even as `v2` uniquely gained **`Q029` (Max Drawdown — Tier 2 Window)** plus semantic matches **`Q016`** and **`Q066`**.

### B. Verifier One-Way Column Asymmetry (`n_pcols < n_gcols`)
- `results_match_semantic` rescues extra predicted columns (`pred >= gold`), **not** fewer columns (`pred < gold`). Because Gold queries in `eval_locked_100.jsonl` project wide schemas (up to `8` columns in Tier 3, averaging `5.04` columns), **`29` otherwise row-count-matching answers in `v1` (`27` in `v2`)** were rejected before column matching.
- Lifting that asymmetry (`Bidirectional Subset EX`) recovers **`+6` pts** on `v1 Champion` (`25.0% -> 31.0%`) and **`+5` pts** on `v2 2-Turn` (`22.0% -> 27.0%`).

### C. Structural Ceiling of `eval_locked_100.jsonl` (Underspecified Prompt Contracts)
- Even with bidirectional column matching, **both the trained 4B (`31.0%`) and zero-shot `Qwen2.5-Coder-7B` (`29.0%`) hit a sharp ~24%–31% ceiling** because multiple Tier 1–3 Gold SQLs enforce conventions absent from the Vietnamese question:
  - **Implicit extra projections:** `Q002` asks for top 10 VN30 disclosure counts -> Gold projects `[ticker, sector, vsdc_notices]`; `Q051` projects `8` columns including `fiscal_year`, `fiscal_quarter`, `pub_date`.
  - **Implicit `LIMIT` / unstated `ORDER BY`:** `Q026` asks for *"tất cả các chuỗi tăng trần >= 3 phiên"*, yet Gold truncates with `LIMIT 25`; `Q058`/`Q060` request 15 rows without specifying sort order while Gold sorts by `stock_div_ratio DESC` (and scales `stock_div_ratio * 100.0`).
- **Decision:** Ship **`SFT+GRPO v1` (`25.0%` Strict EX / `31.0%` Bidir Subset EX / `99.0%` 2-Turn Exec Rate)** as the local production Copilot, and retain `v2` cleanly as a documented controlled negative ablation.
