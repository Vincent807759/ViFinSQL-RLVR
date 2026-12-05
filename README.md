# ViFinSQL-RLVR — Local Vietnamese Financial & Disclosure Text-to-SQL Agent

**`ViFinSQL-RLVR`** trains a compact, locally deployable reasoning SQL specialist (**`Qwen/Qwen3-4B`**, exported to **`~2.5 GB` `Q4_K_M` GGUF**) to translate Vietnamese quantitative-investing and corporate-disclosure questions into **safe, point-in-time DuckDB analytical SQL** (`CTE`, `WINDOW`, `QUALIFY`, `ASOF JOIN`), trained end-to-end with **SFT + Group Relative Policy Optimization (GRPO / RLVR)** using a **dual-snapshot DuckDB execution oracle** and **live 2-turn error self-correction**.

---

## Architecture & Anti-Reward-Hacking Design

```text
  Vietnamese Question ──▶ Qwen3-4B (<reasoning> + <sql>)
                                 │
                                 ▼
                      sqlglot AST + Safety Guard
                      (single SELECT/WITH only;
                       blocks COPY/DROP/READ_CSV)
                                 │
               ┌─────────────────┴─────────────────┐
               ▼                                   ▼
   vn_quant_primary.duckdb             vn_quant_fuzz.duckdb
   (2022–2026 real HOSE/HNX/VSDC       (perturbed shadow snapshot:
    disclosures + market series)        defeats hardcoded tickers/dates)
               │                                   │
               └──────────▶ Multi-DB Match? ◀──────┘
                                 │
             ┌───────────────────┴───────────────────┐
             ▼ PASS (+2.00)                          ▼ EXEC ERROR
     Return DataFrame / JSON               Feed DuckDB Traceback back to Turn 2
                                           for Autonomous Self-Correction
```

### Key Safeguards
1. **Multi-Snapshot Execution Oracle (`primary` + `fuzz`):** Prevents GRPO from gaming hardcoded literals or date constants (`m_p and m_f` required for full `+1.65` exact / `+0.85` semantic accuracy reward vs `+0.35` bare exec; empty result matches penalized).
2. **Defense-in-Depth AST & Read-Only Sandbox (`2.0s` Watchdog):** `sqlglot` AST check + file-literal table-scan block (`SELECT * FROM 'secret.csv'`) + read-only DuckDB connection (`threads=1`, `memory_limit=512MB`, `enable_external_access=false`) + `threading.Timer` interrupt.
3. **Abstention Reward:** Penalizes column hallucination on out-of-schema questions and rewards explicit `-- UNANSWERABLE: <reason>`.
4. **Prompt Parity:** `enable_thinking=False` and identical `<reasoning>...</reasoning><sql>...</sql>` contract enforced across SFT, GRPO, vLLM eval, GGUF `Modelfile`, and local FastAPI serving.

---

## Database Schema (5 Tables & Data Provenance)
Built with an explicit separation between **real market-disclosure metadata** and a **synthetic quantitative sandbox** (preventing commercial price/fundamental redistribution issues):
- **Real Market Records (`issuers`, `disclosures`, VSDC `E1`/`E2`/`E4` event tags & tickers):** Derived from real HOSE/HNX disclosure listings (`170k+` raw rows) and VSDC corporate-action notices (`42,885` notices, `3,089` tagged `E1`/`E2`/`E4` notices) across `720` tickers (`24,276` disclosures and `3,260` corporate-action records loaded).
- **Synthetic Quantitative Sandbox (`daily_prices`, `financials_quarterly`, and synthetic cash-dividend/ratio values):** Generated deterministically (including OHLCV paths obeying HOSE `±7%` / HNX `±10%` tick/band bounds and `published_utc` reporting lags) to benchmark point-in-time `ASOF JOIN`, rolling windows, and DuckDB analytical SQL end-to-end without licensing risk.
- `issuers(ticker, exchange, sector, is_vn30, listed_shares)`
- `disclosures(disclosure_id, ticker, exchange, source, posted_utc, trade_date, title, has_e1, has_e2, has_e4)`
- `corporate_actions(action_id, ticker, exchange, event_code, announced_date, ex_date, record_date, cash_div_vnd, stock_div_ratio, offer_price_vnd, title)`
- `daily_prices(ticker, trade_date, open, high, low, close, volume, value_vnd, pct_change, is_ceiling, is_floor, foreign_net_val_vnd)`
- `financials_quarterly(ticker, fiscal_year, fiscal_quarter, period_end, published_utc, revenue_bn, net_income_bn, total_assets_bn, equity_bn, eps, roe, pe, pb)`

---

## Locked 100-Query Evaluation Benchmark (`ViFinSQL-DuckDB`)
- **Tier 1 (`25`):** Multi-table joins + real HOSE/HNX/VSDC disclosures
- **Tier 2 (`25`):** Analytical window functions (rolling 20-session liquidity, ceiling streaks, foreign streaks, `RANK`/`QUALIFY`, event windows, max drawdown, TTM)
- **Tier 3 (`25`):** Point-in-time `ASOF JOIN` (`published_utc <= trade_date`) & Vietnamese financial jargon
- **Tier 4 (`15`):** DuckDB error self-correction (given real Binder/Parser/Catalog error tracebacks)
- **Tier 5 (`10`):** Adversarial unanswerable / out-of-schema abstention checks

---

## Measured Ablation Results: `v1` Champion vs `v2` Controlled Negative Ablation

Evaluated uniformly on the locked `100`-query `data/eval_locked_100.jsonl` benchmark (trained on **NVIDIA RTX PRO 6000 Blackwell 95 GB VRAM**, exported to **`2.5 GB` `Q4_K_M` GGUF** deployed locally via Ollama):
- **Production Shipped Model (`v1` Champion):** `Qwen/Qwen3-4B` (`2`-epoch `bf16` LoRA SFT on `1,136` rows + `1,084`-step `G=16` GRPO/RLVR + Live 2-Turn DuckDB traceback repair).
- **Controlled Negative Ablation (`v2`):** AST-detoxed `179` poisoned teacher rows (`69.4%` non-ASOF joins, `26` `11 PRECEDING` TTM bugs, `55` spurious `LIMIT 10`, `20` broken streak diffs, `3` exchange fact errors) + `450` certified rows (`1,407` SFT / `1,027` GRPO, `max 3-gram Jaccard = 0.50`) trained for `3` SFT epochs + re-weighted GRPO.

| Model Variant | Strict EX | Forward Sem EX | Bidir Subset EX | Exec Rate | Format | Tier1 Joins | Tier2 Window | Tier3 ASOF (Used / Exec) | Tier4 Repair | Tier5 Abstain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Qwen3-4B | 14.0% | 14.0% | 22.0% | 59.0% | 100.0% | 4.0% | 0.0% | 0.0% (5/25 -> 1/25) | 53.3% | 50.0% |
| Ref Base Qwen2.5-Coder-7B | 22.0% | 24.0% | 29.0% | 70.0% | 93.0% | 8.0% | 0.0% | 0.0% (11/25 -> 3/25) | 80.0% | 80.0% |
| SFT `v1` Qwen3-4B | 22.0% | 22.0% | 27.0% | 82.0% | 100.0% | 12.0% | 4.0% | 0.0% (5/25 -> 5/25) | 73.3% | 70.0% |
| **SFT+GRPO `v1` [Champion]** | **25.0%** | **25.0%** | **31.0%** | **94.0% (99.0% 2-Turn)** | **100.0%** | **12.0%** | **4.0%** | 0.0% (1/25 -> 1/25) | **80.0%** | **90.0%** |
| SFT `v2` (3-epoch detox) | 17.0% | 18.0% | 22.0% | 63.0% | 99.0% | 4.0% | 0.0% | 0.0% (12/25 -> 2/25) | 46.7% | 90.0% |
| SFT+GRPO `v2` (1-Turn) | 19.0% | 20.0% | 23.0% | 70.0% | 100.0% | 4.0% | 4.0% | 0.0% (8/25 -> 1/25) | 53.3% | 90.0% |
| SFT+GRPO `v2` (2-Turn) [Neg. Abl.] | 20.0% | 22.0% | 27.0% | 83.0% | 100.0% | 4.0% | 4.0% | 0.0% (9/25 -> 2/25) | 60.0% | 90.0% |

### Key Post-Mortem Findings ([Full Forensics Report](artifacts/results/error_forensics_v1_vs_v2.md) | [Live Offline CPU Traces](DEMO.md))
1. **`v1` Champion beats the ~2x larger `Qwen2.5-Coder-7B` baseline** across Strict EX (`25.0%` vs `22.0%`), Bidir Subset EX (`31.0%` vs `29.0%`), and Executability (`94.0%` 1-turn / `99.0%` 2-turn vs `70.0%`), while lifting safe out-of-schema abstention from `50.0% -> 90.0%`.
2. **Why `v2` regressed despite cleaner data (Template SFT Overfitting):** Running `3` SFT epochs on `450` formulaic certified rows dropped SFT executability from `82.0% -> 63.0%` (`Tier 4`: `73.3% -> 46.7%`). Notably, `v2` raised Tier 3 `ASOF JOIN` attempts **`9x`** (`1/25 -> 9/25`) and solved `Q029` (Max Drawdown), but `7/9` crashed on parse/bind (`WITH px ASOF JOIN ...` / missing inequality).
3. **Why both `4B` and `7B` plateau around ~24%–31%:** Audit of `results_match_semantic` uncovered one-way column asymmetry (`n_pcols < n_gcols` rejected `29/75` row-count-matching `v1` answers against wide `5–8`-column Gold SQLs), alongside benchmark underspecification (unstated `LIMIT`, tie-breaker `ORDER BY`, and implicit metric columns in Gold).

---

## Local Offline Copilot, Web UI & `Q4_K_M` CPU Benchmark ([`DEMO.md`](DEMO.md))

- **1-Click Desktop / Portable Launcher:** `launch_vifinsql.bat` / `launch_vifinsql.py` (uses relative paths & `shutil.which("ollama")`; opens `http://127.0.0.1:8088/`).
- **Interactive Web UI (`src/vifinsql/static/index.html`):**
  - **Streaming SSE Inference:** Live CPU token stream (`think=False`, `num_ctx=4096`, `keep_alive=30m`) + 64-entry LRU query cache.
  - **Human-in-the-Loop SQL Copilot:** Editable SQL box with `~5ms` re-execution (`POST /execute`), one-click CSV export, Copy SQL, SVG bar charts, collapsible `Schema Explorer`, and `localStorage` history.
  - **100% Offline Personal Data Mode:** Drag-and-drop **`.csv` / `.tsv` / `.xlsx` / `.xls` / `.parquet`** upload (`POST /upload`) with automatic Vietnamese header transliteration (`Ngày giao dịch` -> `ngay_giao_dich`), collision-safe column deduplication, and dynamic DuckDB schema introspection (`schema.py`) — analyze bank statements or personal trade logs strictly offline.
- **Measured `n=20` Local CPU `Q4_K_M` Benchmark (`artifacts/results/local_cpu_bench_n20.json` on first 20 `disclosures_joins` queries):**
  - **`exec_success_rate`: `100.0%` (`20/20` executable, `1` Turn-2 auto-repair)**
  - **`strict_multi_db_ex` / `semantic_multi_db_ex`: `10.0%` (`2/20` vs `12.0%` `bf16` Blackwell across `25` Tier-1 queries — minimal quantization drift)**
  - **Latency & Throughput:** **`p50 = 17.75s`**, **`p95 = 34.92s`**, **`mean = 8.67 tok/s`** (`100%` CPU, `~3.9 GB` RAM, `$0` API cost).

### Cross-Platform Quickstart (Linux / macOS / Windows)

- **Pre-quantized Model Weights (`Q4_K_M` GGUF, `2.33 GB`):** https://huggingface.co/jvkea/ViFinSQL-RLVR-Qwen3-4B-GGUF

```bash
# 1. Install package + local Copilot dependencies
pip install -e ".[serve]"

# 2. Download qwen3-4b-vifinsql-q4_k_m.gguf + Modelfile from https://huggingface.co/jvkea/ViFinSQL-RLVR-Qwen3-4B-GGUF
ollama create vifinsql-qwen3-4b -f Modelfile

# 3. Start the offline FastAPI + DuckDB Workbench (http://127.0.0.1:8088/)
python -m vifinsql.serve_app serve --db data/vn_quant_primary.duckdb --model vifinsql-qwen3-4b
```

```powershell
# Windows 1-click Portable Launcher (opens http://127.0.0.1:8088/)
.\launch_vifinsql.bat

# Run local n=20 CPU benchmark (with Dual-DB accuracy + latency)
$env:PYTHONPATH = "src"
python -m vifinsql.serve_app bench --limit 20 --timeout 180 --out artifacts/results/local_cpu_bench_n20.json
```

Tested automatically via GitHub Actions (`.github/workflows/ci.yml`) and licensed under [MIT](LICENSE).
