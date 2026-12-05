---
license: mit
base_model: Qwen/Qwen3-4B
language:
- vi
- en
tags:
- text-to-sql
- duckdb
- rlvr
- grpo
- gguf
- finance
- vietnamese
library_name: gguf
---

# ViFinSQL-RLVR (`Qwen3-4B` — SFT + GRPO `v1` Champion, `Q4_K_M` GGUF)

`ViFinSQL-RLVR` is an offline Vietnamese Financial & Market-Disclosure Text-to-SQL specialist fine-tuned from **`Qwen/Qwen3-4B`** with **SFT + Group Relative Policy Optimization (GRPO / RLVR)** against a **dual-snapshot DuckDB execution oracle** (`vn_quant_primary.duckdb` + `vn_quant_fuzz.duckdb`).

- **Source Code, Benchmark, Training Notebook & Offline Copilot UI:** https://github.com/Vincent807759/ViFinSQL-RLVR

It translates Vietnamese quantitative analytics and corporate-disclosure questions into read-only DuckDB SQL (`CTE`, `WINDOW`, `QUALIFY`, `ASOF JOIN`) inside a strict `<reasoning>...</reasoning><sql>...</sql>` contract, with autonomous Turn-2 traceback repair and safe `-- UNANSWERABLE` abstention.

## Benchmark Summary (`eval_locked_100.jsonl`)

Evaluated uniformly on the locked `100`-query `ViFinSQL-DuckDB` suite:

| Model Variant | Strict EX | Forward Sem EX | Bidir Subset EX | Exec Rate | Tier5 Abstain |
|---|---:|---:|---:|---:|---:|
| Base `Qwen/Qwen3-4B` | 14.0% | 14.0% | 22.0% | 59.0% | 50.0% |
| Ref Base `Qwen/Qwen2.5-Coder-7B-Instruct` | 22.0% | 24.0% | 29.0% | 70.0% | 80.0% |
| SFT `v1` (`Qwen3-4B`) | 22.0% | 22.0% | 27.0% | 82.0% | 70.0% |
| **SFT+GRPO `v1` [Champion]** | **25.0%** | **25.0%** | **31.0%** | **94.0% (99.0% 2-Turn)** | **90.0%** |
| SFT+GRPO `v2` (2-Turn, Controlled Negative Ablation) | 20.0% | 22.0% | 27.0% | 83.0% | 90.0% |

### Local CPU `Q4_K_M` (`~2.5 GB` GGUF) Serving Metrics (`n=20` Tier-1 subset)

- **Executable Rate:** `100.0%` (`20/20`, `1` Turn-2 auto-repair)
- **Dual-DB Exact Match:** `10.0%` (`2/20` vs `12.0%` `bf16` Blackwell on Tier 1)
- **CPU Latency & Throughput:** `p50 = 17.75s`, `p95 = 34.92s`, `mean = 8.67 tok/s` (`~3.9 GB` RAM, `$0` API cost)

## Quickstart with Ollama

```bash
# 1. Put qwen3-4b-vifinsql-q4_k_m.gguf and Modelfile in the same folder
ollama create vifinsql-qwen3-4b -f Modelfile

# 2. Clone & launch ViFinSQL Copilot (https://github.com/Vincent807759/ViFinSQL-RLVR)
git clone https://github.com/Vincent807759/ViFinSQL-RLVR.git
cd ViFinSQL-RLVR
pip install -e ".[serve]"
python -m vifinsql.serve_app serve --db data/vn_quant_primary.duckdb --model vifinsql-qwen3-4b
```

## Modelfile (`num_ctx 4096`)

Generate an exact copy from code via `python -c "from vifinsql.prompts import build_ollama_modelfile; print(build_ollama_modelfile('qwen3-4b-vifinsql-q4_k_m.gguf'))"` or save directly:

```dockerfile
FROM ./qwen3-4b-vifinsql-q4_k_m.gguf
PARAMETER temperature 0.0
PARAMETER num_ctx 4096
PARAMETER stop "<|im_end|>"
PARAMETER stop "</sql>"
SYSTEM """You are ViFinSQL, a strict local analytical SQL specialist for Vietnamese equity market and corporate-disclosure databases.

Output contract (MANDATORY):
1. Always output EXACTLY two XML blocks and NOTHING else outside them:
<reasoning>
Concise step-by-step schema mapping, join/window logic, and point-in-time checks (under 200 words).
</reasoning>
<sql>
SINGLE_READ_ONLY_SQL_QUERY
</sql>
2. Inside <sql>...</sql>, output ONLY a single read-only SELECT or WITH ... SELECT query with NO markdown backticks (no ```sql).
3. Respect the requested dialect tag ([DIALECT: DUCKDB] or [DIALECT: SQLITE]). For DuckDB, prefer idiomatic DuckDB syntax (CTEs, window functions, QUALIFY, ASOF JOIN, DATE_TRUNC, ILIKE).
4. Never hallucinate tables or columns. If the question asks for data or metrics that do not exist in the provided schema and cannot be derived from it, output:
<sql>
-- UNANSWERABLE: <brief reason in Vietnamese>
</sql>
5. Never emit write/DDL/filesystem statements (DROP, DELETE, UPDATE, INSERT, COPY, ATTACH, PRAGMA, READ_CSV)."""
```
