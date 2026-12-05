"""Local FastAPI server, streaming SQL Copilot UI, CSV/Excel session DB, and CPU benchmark CLI."""

from __future__ import annotations

import argparse
import base64
from collections import Counter, OrderedDict, defaultdict
import datetime
from decimal import Decimal
import io
import json
import math
import pathlib
import re
import statistics
import tempfile
import time
from typing import Any, Callable, Iterator
import unicodedata

import duckdb
import pandas as pd
import requests

from vifinsql.prompts import SYSTEM_PROMPT, build_user_prompt, parse_completion
from vifinsql.schema import get_duckdb_tables_meta, get_schema_context
from vifinsql.verifier import check_sql_safety, execute_duckdb_readonly, score_duckdb_completion

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, StreamingResponse
    from pydantic import BaseModel as _BaseModel

    class QueryRequest(_BaseModel):
        question: str
        max_repair_turns: int = 1
        mode: str = "market"

    class ExecuteSQLRequest(_BaseModel):
        sql: str
        mode: str = "market"

    class UploadTableRequest(_BaseModel):
        filename: str
        content_base64: str
        table_name: str | None = None
except ImportError:  # pragma: no cover - optional server dependency
    FastAPI = Any  # type: ignore[assignment,misc]
    HTTPException = RuntimeError  # type: ignore[assignment,misc]
    HTMLResponse = Any  # type: ignore[assignment,misc]
    StreamingResponse = Any  # type: ignore[assignment,misc]
    QueryRequest = Any  # type: ignore[assignment,misc]
    ExecuteSQLRequest = Any  # type: ignore[assignment,misc]
    UploadTableRequest = Any  # type: ignore[assignment,misc]

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[2]
STATIC_HTML_PATH = pathlib.Path(__file__).resolve().parent / "static" / "index.html"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _serialize_cell(val: Any) -> Any:
    """Convert DuckDB/Python values (dates, Decimal, NaN/Inf) into strict JSON-safe primitives."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, Decimal):
        if not val.is_finite():
            return None
        f = float(val)
        return int(val) if val == val.to_integral_value() else f
    if isinstance(val, (datetime.datetime, datetime.date, datetime.time)):
        return val.isoformat()
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _serialize_rows(rows: list[tuple[Any, ...]]) -> list[list[Any]]:
    return [[_serialize_cell(c) for c in r] for r in rows]


def _ensure_sql_closing_tag(text: str) -> str:
    if "<sql>" in text and "</sql>" not in text:
        return text + "</sql>"
    return text


def call_openai_compatible(
    endpoint_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 768,
    timeout_s: float = 180.0,
) -> tuple[str, dict[str, Any]]:
    """Call OpenAI-compatible /v1/chat/completions endpoint."""
    url = endpoint_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stop": ["</sql>"],
    }
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=timeout_s)
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    text = _ensure_sql_closing_tag(data["choices"][0]["message"]["content"])
    usage = data.get("usage") or {}
    return text, {"latency_ms": round(elapsed_ms, 2), "completion_tokens": usage.get("completion_tokens")}


def call_ollama_chat(
    endpoint_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 768,
    num_ctx: int = 4096,
    keep_alive: str = "30m",
    timeout_s: float = 180.0,
) -> tuple[str, dict[str, Any]]:
    """Call native Ollama /api/chat with think=False, num_ctx=4096 & keep_alive; fallback to OpenAI API on 404."""
    url = endpoint_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": max_tokens,
            "stop": ["</sql>", "<|im_end|>"],
        },
    }
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=timeout_s)
    if resp.status_code == 404:
        return call_openai_compatible(
            endpoint_url,
            model_name,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    text = _ensure_sql_closing_tag((data.get("message") or {}).get("content", ""))
    return text, {
        "latency_ms": round(elapsed_ms, 2),
        "completion_tokens": data.get("eval_count"),
        "prompt_tokens": data.get("prompt_eval_count"),
    }


def stream_ollama_chat(
    endpoint_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 768,
    num_ctx: int = 4096,
    keep_alive: str = "30m",
    timeout_s: float = 180.0,
) -> Iterator[dict[str, Any]]:
    """Yield incremental token chunks and a final completed text event from Ollama /api/chat."""
    url = endpoint_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "think": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": max_tokens,
            "stop": ["</sql>", "<|im_end|>"],
        },
    }
    t0 = time.perf_counter()
    chunks: list[str] = []
    meta: dict[str, Any] = {}
    with requests.post(url, json=payload, stream=True, timeout=timeout_s) as resp:
        if resp.status_code == 404:
            txt, m = call_openai_compatible(
                endpoint_url, model_name, messages, temperature=temperature, max_tokens=max_tokens, timeout_s=timeout_s
            )
            yield {"type": "token", "delta": txt}
            yield {"type": "done", "text": txt, "meta": m}
            return
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            delta = (obj.get("message") or {}).get("content", "")
            if delta:
                chunks.append(delta)
                yield {"type": "token", "delta": delta}
            if obj.get("done"):
                meta = {
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "completion_tokens": obj.get("eval_count"),
                    "prompt_tokens": obj.get("prompt_eval_count"),
                }
                break
    full_text = _ensure_sql_closing_tag("".join(chunks))
    yield {"type": "done", "text": full_text, "meta": meta}


def query_with_self_correction(
    question: str,
    db_path: pathlib.Path | str,
    generate_fn: Callable[[list[dict[str, str]]], tuple[str, dict[str, Any]]],
    *,
    dialect: str = "DUCKDB",
    max_repair_turns: int = 1,
    exec_timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Run NL -> SQL -> read-only DuckDB check, with automatic 2nd-turn error repair."""
    schema_txt = get_schema_context(pathlib.Path(db_path), include_samples=False)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, dialect=dialect, schema_text=schema_txt)},
    ]

    turns: list[dict[str, Any]] = []
    comp1, meta1 = generate_fn(messages)
    parsed1 = parse_completion(comp1)
    if parsed1["is_unanswerable"]:
        return {
            "ok": True,
            "abstained": True,
            "sql": parsed1["sql"],
            "reasoning": parsed1["reasoning"],
            "cols": [],
            "rows": [],
            "repaired": False,
            "turns": [{"turn": 1, "meta": meta1, "sql": parsed1["sql"], "error": None}],
            "final_completion": comp1,
        }

    safe1, reason1 = check_sql_safety(parsed1["sql"], dialect=dialect)
    exec1 = (
        execute_duckdb_readonly(db_path, parsed1["sql"], timeout_s=exec_timeout_s)
        if safe1
        else {"ok": False, "rows": [], "cols": [], "error": f"SafetyError: {reason1}"}
    )
    turns.append({"turn": 1, "meta": meta1, "sql": parsed1["sql"], "error": exec1.get("error")})
    if exec1["ok"]:
        return {
            "ok": True,
            "abstained": False,
            "sql": parsed1["sql"],
            "reasoning": parsed1["reasoning"],
            "cols": exec1["cols"],
            "rows": exec1["rows"],
            "repaired": False,
            "turns": turns,
            "final_completion": comp1,
        }

    if max_repair_turns < 1:
        return {
            "ok": False,
            "abstained": False,
            "sql": parsed1["sql"],
            "reasoning": parsed1["reasoning"],
            "cols": [],
            "rows": [],
            "error": exec1["error"],
            "repaired": False,
            "turns": turns,
            "final_completion": comp1,
        }

    repair_user = build_user_prompt(
        question,
        dialect=dialect,
        schema_text=schema_txt,
        broken_sql=parsed1["sql"],
        error_traceback=str(exec1["error"]),
    )
    comp2, meta2 = generate_fn(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": repair_user}]
    )
    parsed2 = parse_completion(comp2)
    if parsed2["is_unanswerable"]:
        turns.append({"turn": 2, "meta": meta2, "sql": parsed2["sql"], "error": None})
        return {
            "ok": True,
            "abstained": True,
            "sql": parsed2["sql"],
            "reasoning": parsed2["reasoning"],
            "cols": [],
            "rows": [],
            "repaired": True,
            "turns": turns,
            "final_completion": comp2,
        }

    safe2, reason2 = check_sql_safety(parsed2["sql"], dialect=dialect)
    exec2 = (
        execute_duckdb_readonly(db_path, parsed2["sql"], timeout_s=exec_timeout_s)
        if safe2
        else {"ok": False, "rows": [], "cols": [], "error": f"SafetyError: {reason2}"}
    )
    turns.append({"turn": 2, "meta": meta2, "sql": parsed2["sql"], "error": exec2.get("error")})
    return {
        "ok": bool(exec2["ok"]),
        "abstained": False,
        "sql": parsed2["sql"],
        "reasoning": parsed2["reasoning"],
        "cols": exec2.get("cols", []),
        "rows": exec2.get("rows", []),
        "error": exec2.get("error"),
        "repaired": bool(exec2["ok"]),
        "turns": turns,
        "final_completion": comp2,
    }


def benchmark_local_endpoint(
    eval_jsonl: pathlib.Path,
    db_path: pathlib.Path,
    endpoint_url: str,
    model_name: str,
    *,
    limit: int = 20,
    timeout_s: float = 180.0,
    fuzz_db: pathlib.Path | str | None = None,
) -> dict[str, Any]:
    """Measure local CPU serving latency, tok/s, repair success, and Q4_K_M Dual-DB accuracy."""
    p_db = pathlib.Path(db_path)
    if fuzz_db is not None:
        f_db = pathlib.Path(fuzz_db)
    elif (p_db.parent / "vn_quant_fuzz.duckdb").is_file():
        f_db = p_db.parent / "vn_quant_fuzz.duckdb"
    else:
        f_db = p_db

    items = [json.loads(ln) for ln in eval_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][:limit]
    latencies: list[float] = []
    tps_list: list[float] = []
    n_ok = 0
    n_repaired = 0
    n_strict_ex = 0
    n_sem_ex = 0
    tier_counts: dict[str, Counter[str]] = defaultdict(Counter)

    def _gen(msgs: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
        return call_ollama_chat(endpoint_url, model_name, msgs, timeout_s=timeout_s)

    for it in items:
        t0 = time.perf_counter()
        res = query_with_self_correction(it["question"], p_db, _gen)
        ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(ms)
        if res["ok"]:
            n_ok += 1
        if res["repaired"]:
            n_repaired += 1
        for turn in res["turns"]:
            meta = turn["meta"]
            toks = meta.get("completion_tokens")
            if toks and meta.get("latency_ms", 0) > 0:
                tps_list.append(float(toks) / (float(meta["latency_ms"]) / 1000.0))

        comp = res.get("final_completion") or f"<reasoning>{res.get('reasoning', '')}</reasoning>\n<sql>\n{res.get('sql', '')}\n</sql>"
        sc = score_duckdb_completion(
            comp,
            it.get("gold_sql"),
            p_db,
            f_db,
            question=it["question"],
            is_unanswerable=bool(it.get("is_unanswerable", False)),
            expect_empty=bool(it.get("expect_empty", False)),
        )
        n_strict_ex += int(sc["exact_match"])
        n_sem_ex += int(sc.get("semantic_match", sc["exact_match"]))
        tc = tier_counts[str(it.get("tier", "unknown"))]
        tc["n"] += 1
        tc["exec_ok"] += int(res["ok"])
        tc["strict_ex"] += int(sc["exact_match"])
        tc["sem_ex"] += int(sc.get("semantic_match", sc["exact_match"]))

    lat_sorted = sorted(latencies)
    p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted))) if lat_sorted else 0
    n = max(1, len(items))
    return {
        "n_queries": len(items),
        "endpoint": endpoint_url,
        "model": model_name,
        "exec_success_rate": round(n_ok / n, 4),
        "strict_multi_db_ex": round(n_strict_ex / n, 4),
        "semantic_multi_db_ex": round(n_sem_ex / n, 4),
        "repaired_count": n_repaired,
        "p50_ms": round(statistics.median(lat_sorted), 2) if lat_sorted else 0.0,
        "p95_ms": round(lat_sorted[p95_idx], 2) if lat_sorted else 0.0,
        "mean_tok_per_s": round(statistics.mean(tps_list), 2) if tps_list else None,
        "tiers": {
            t: {
                "n": tc["n"],
                "exec_rate": round(tc["exec_ok"] / max(1, tc["n"]), 4),
                "strict_ex": round(tc["strict_ex"] / max(1, tc["n"]), 4),
                "semantic_ex": round(tc["sem_ex"] / max(1, tc["n"]), 4),
            }
            for t, tc in sorted(tier_counts.items())
        },
    }


def _slugify_vietnamese(text: str) -> str:
    """Transliterate Vietnamese text (including đ/Đ) into an ASCII snake_case identifier."""
    s = str(text or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-zA-Z0-9_]+", "_", s).strip("_").lower()


def _sanitize_table_name(raw_name: str) -> str:
    stem = pathlib.Path(raw_name).stem
    clean = _slugify_vietnamese(stem)
    if not clean:
        return "custom_table"
    if clean[0].isdigit():
        return f"tbl_{clean}"[:48]
    return clean[:48]


def _sanitize_column_names(raw_cols: Any) -> list[str]:
    """Normalize Vietnamese/unicode headers to collision-free ASCII SQL identifiers."""
    seen: set[str] = set()
    out: list[str] = []
    for i, c in enumerate(raw_cols):
        base = _slugify_vietnamese(str(c)) or f"col_{i}"
        if base[0].isdigit():
            base = f"col_{base}"
        cand = base
        suffix = 2
        while cand in seen:
            cand = f"{base}_{suffix}"
            suffix += 1
        seen.add(cand)
        out.append(cand)
    return out


def _load_dataframe_bytes(filename: str, raw: bytes) -> pd.DataFrame:
    ext = pathlib.Path(filename).suffix.lower()
    buf = io.BytesIO(raw)
    if ext in (".csv", ".tsv"):
        sep = "\t" if ext == ".tsv" else ","
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                buf.seek(0)
                return pd.read_csv(buf, sep=sep, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise ValueError("Unable to decode CSV/TSV file with UTF-8 or Latin encodings.")
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(buf)
    if ext == ".parquet":
        return pd.read_parquet(buf)
    raise ValueError(f"Unsupported file extension '{ext}'. Supported: .csv, .tsv, .xlsx, .xls, .parquet")


def create_fastapi_app(
    db_path: pathlib.Path,
    endpoint_url: str,
    model_name: str,
    *,
    timeout_s: float = 180.0,
    custom_db_path: pathlib.Path | None = None,
) -> Any:
    app = FastAPI(title="ViFinSQL-RLVR Local Quant & Offline Data Copilot", version="0.2.0")
    market_db = pathlib.Path(db_path)
    session_db = custom_db_path or (pathlib.Path(tempfile.gettempdir()) / "vifinsql_custom_session.duckdb")
    query_cache: OrderedDict[tuple[str, str, int, str], dict[str, Any]] = OrderedDict()

    def _target_db(mode: str) -> pathlib.Path:
        if mode == "custom":
            if not session_db.is_file() or not get_duckdb_tables_meta(session_db):
                raise HTTPException(
                    status_code=400,
                    detail="Chưa có bảng CSV/Excel nào được nạp ở chế độ cá nhân. Hãy upload file trước.",
                )
            return session_db
        return market_db

    def _cache_sig(mode: str) -> str:
        if mode == "custom" and session_db.is_file():
            return str(session_db.stat().st_mtime_ns)
        return "market"

    def _cache_put(key: tuple[str, str, int, str], val: dict[str, Any]) -> None:
        query_cache[key] = val
        query_cache.move_to_end(key)
        while len(query_cache) > 64:
            query_cache.popitem(last=False)

    def _gen(msgs: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
        return call_ollama_chat(endpoint_url, model_name, msgs, timeout_s=timeout_s)

    def _format_api_result(res: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": bool(res.get("ok")),
            "abstained": bool(res.get("abstained", False)),
            "sql": res.get("sql", ""),
            "reasoning": res.get("reasoning", ""),
            "cols": res.get("cols", []),
            "rows": _serialize_rows(res.get("rows", [])),
            "error": res.get("error"),
            "repaired": bool(res.get("repaired", False)),
            "turns": res.get("turns", []),
            "cached": bool(res.get("cached", False)),
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if STATIC_HTML_PATH.is_file():
            return HTMLResponse(content=STATIC_HTML_PATH.read_text(encoding="utf-8"))
        return HTMLResponse(content="<h1>ViFinSQL-RLVR</h1><p>Missing static/index.html</p>")

    @app.get("/health")
    def health() -> dict[str, Any]:
        db_ok = False
        db_error = None
        try:
            if market_db.is_file():
                con = duckdb.connect(str(market_db), read_only=True)
                try:
                    con.execute("SELECT 1").fetchone()
                    db_ok = True
                finally:
                    con.close()
        except Exception as exc:
            db_error = str(exc)

        ollama_ok = False
        models_loaded: list[str] = []
        ollama_error = None
        try:
            r = requests.get(endpoint_url.rstrip("/") + "/api/tags", timeout=2.0)
            if r.ok:
                ollama_ok = True
                models_loaded = [m.get("name", "") for m in r.json().get("models", [])]
            else:
                ollama_error = f"HTTP {r.status_code}"
        except Exception as exc:
            ollama_error = str(exc)

        custom_tables = [t["name"] for t in get_duckdb_tables_meta(session_db)]
        return {
            "ok": bool(db_ok and ollama_ok),
            "db_ok": db_ok,
            "db_error": db_error,
            "ollama_ok": ollama_ok,
            "ollama_error": ollama_error,
            "models_loaded": models_loaded,
            "db": str(market_db),
            "endpoint": endpoint_url,
            "model": model_name,
            "custom_tables": custom_tables,
        }

    @app.get("/schema")
    def schema(mode: str = "market") -> dict[str, Any]:
        if mode == "custom":
            return {"mode": "custom", "tables": get_duckdb_tables_meta(session_db)}
        return {"mode": "market", "tables": get_duckdb_tables_meta(market_db)}

    @app.post("/execute")
    def execute_sql(req: ExecuteSQLRequest) -> dict[str, Any]:
        target_db = _target_db(req.mode)
        safe, reason = check_sql_safety(req.sql, dialect="duckdb")
        if not safe:
            return {"ok": False, "sql": req.sql, "cols": [], "rows": [], "error": f"SafetyError: {reason}"}
        ex = execute_duckdb_readonly(target_db, req.sql, timeout_s=4.0)
        return {
            "ok": bool(ex["ok"]),
            "sql": req.sql,
            "cols": ex.get("cols", []),
            "rows": _serialize_rows(ex.get("rows", [])),
            "truncated": bool(ex.get("truncated", False)),
            "error": ex.get("error"),
        }

    @app.post("/upload")
    def upload_table(req: UploadTableRequest) -> dict[str, Any]:
        try:
            raw = base64.b64decode(req.content_base64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc
        if not raw or len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail=f"File size must be between 1B and {MAX_UPLOAD_BYTES // (1024*1024)}MB.")
        try:
            df = _load_dataframe_bytes(req.filename, raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed parsing table file: {exc}") from exc
        if df.empty or len(df.columns) == 0:
            raise HTTPException(status_code=400, detail="Uploaded table contains 0 rows or 0 columns.")

        # Normalize column names cleanly (ASCII Vietnamese + dedup) for 4B SQL generation
        clean_cols = _sanitize_column_names(df.columns)
        df = df.copy()
        df.columns = clean_cols
        tbl = _sanitize_table_name(req.table_name or req.filename)

        session_db.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(session_db))
        try:
            con.register("_upload_df", df)
            con.execute(f'CREATE OR REPLACE TABLE "{tbl}" AS SELECT * FROM _upload_df')
        finally:
            con.close()

        query_cache.clear()
        return {
            "ok": True,
            "table_name": tbl,
            "row_count": len(df),
            "columns": clean_cols,
            "tables": get_duckdb_tables_meta(session_db),
        }

    @app.post("/upload/reset")
    def reset_uploads() -> dict[str, Any]:
        if session_db.exists():
            session_db.unlink()
        query_cache.clear()
        return {"ok": True, "tables": []}

    @app.post("/query")
    def query(req: QueryRequest) -> dict[str, Any]:
        target_db = _target_db(req.mode)
        key = (req.mode, req.question.strip(), int(req.max_repair_turns), _cache_sig(req.mode))
        if key in query_cache:
            query_cache.move_to_end(key)
            cached = dict(query_cache[key])
            cached["cached"] = True
            return cached
        try:
            res = query_with_self_correction(
                req.question, target_db, _gen, max_repair_turns=req.max_repair_turns
            )
        except requests.RequestException as exc:
            raise HTTPException(status_code=503, detail=f"Ollama endpoint unreachable ({endpoint_url}): {exc}") from exc
        out = _format_api_result(res)
        _cache_put(key, out)
        return out

    @app.post("/query/stream")
    def query_stream(req: QueryRequest) -> StreamingResponse:
        target_db = _target_db(req.mode)
        key = (req.mode, req.question.strip(), int(req.max_repair_turns), _cache_sig(req.mode))

        def _sse(event: str, payload: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        def _event_iter() -> Iterator[str]:
            if key in query_cache:
                query_cache.move_to_end(key)
                cached = dict(query_cache[key])
                cached["cached"] = True
                yield _sse("status", {"stage": "cache_hit", "message": "Lấy kết quả từ cache (0.0s)..."})
                yield _sse("result", cached)
                return

            schema_txt = get_schema_context(target_db, include_samples=False)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(req.question, dialect="DUCKDB", schema_text=schema_txt)},
            ]
            turns: list[dict[str, Any]] = []
            try:
                yield _sse("status", {"stage": "turn1", "message": "Turn 1: Đang suy luận SQL trên CPU..."})
                comp1, meta1 = "", {}
                for ev in stream_ollama_chat(endpoint_url, model_name, messages, timeout_s=timeout_s):
                    if ev["type"] == "token":
                        yield _sse("token", {"delta": ev["delta"]})
                    elif ev["type"] == "done":
                        comp1, meta1 = ev["text"], ev["meta"]

                parsed1 = parse_completion(comp1)
                if parsed1["is_unanswerable"]:
                    out = _format_api_result({
                        "ok": True, "abstained": True, "sql": parsed1["sql"], "reasoning": parsed1["reasoning"],
                        "cols": [], "rows": [], "repaired": False,
                        "turns": [{"turn": 1, "meta": meta1, "sql": parsed1["sql"], "error": None}],
                    })
                    _cache_put(key, out)
                    yield _sse("result", out)
                    return

                yield _sse("status", {"stage": "duckdb", "message": "Đang chạy DuckDB read-only sandbox..."})
                safe1, reason1 = check_sql_safety(parsed1["sql"], dialect="duckdb")
                exec1 = (
                    execute_duckdb_readonly(target_db, parsed1["sql"], timeout_s=2.0)
                    if safe1
                    else {"ok": False, "rows": [], "cols": [], "error": f"SafetyError: {reason1}"}
                )
                turns.append({"turn": 1, "meta": meta1, "sql": parsed1["sql"], "error": exec1.get("error")})
                if exec1["ok"] or req.max_repair_turns < 1:
                    out = _format_api_result({
                        "ok": bool(exec1["ok"]), "abstained": False, "sql": parsed1["sql"], "reasoning": parsed1["reasoning"],
                        "cols": exec1.get("cols", []), "rows": exec1.get("rows", []), "error": exec1.get("error"),
                        "repaired": False, "turns": turns,
                    })
                    _cache_put(key, out)
                    yield _sse("result", out)
                    return

                yield _sse("status", {"stage": "turn2", "message": "Turn 2: Tự sửa lỗi DuckDB từ traceback..."})
                yield _sse("reset", {"prev_error": exec1["error"]})
                repair_user = build_user_prompt(
                    req.question, dialect="DUCKDB", schema_text=schema_txt,
                    broken_sql=parsed1["sql"], error_traceback=str(exec1["error"]),
                )
                comp2, meta2 = "", {}
                for ev in stream_ollama_chat(
                    endpoint_url, model_name,
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": repair_user}],
                    timeout_s=timeout_s,
                ):
                    if ev["type"] == "token":
                        yield _sse("token", {"delta": ev["delta"]})
                    elif ev["type"] == "done":
                        comp2, meta2 = ev["text"], ev["meta"]

                parsed2 = parse_completion(comp2)
                if parsed2["is_unanswerable"]:
                    turns.append({"turn": 2, "meta": meta2, "sql": parsed2["sql"], "error": None})
                    out = _format_api_result({
                        "ok": True, "abstained": True, "sql": parsed2["sql"], "reasoning": parsed2["reasoning"],
                        "cols": [], "rows": [], "repaired": True, "turns": turns,
                    })
                    _cache_put(key, out)
                    yield _sse("result", out)
                    return

                safe2, reason2 = check_sql_safety(parsed2["sql"], dialect="duckdb")
                exec2 = (
                    execute_duckdb_readonly(target_db, parsed2["sql"], timeout_s=2.0)
                    if safe2
                    else {"ok": False, "rows": [], "cols": [], "error": f"SafetyError: {reason2}"}
                )
                turns.append({"turn": 2, "meta": meta2, "sql": parsed2["sql"], "error": exec2.get("error")})
                out = _format_api_result({
                    "ok": bool(exec2["ok"]), "abstained": False, "sql": parsed2["sql"], "reasoning": parsed2["reasoning"],
                    "cols": exec2.get("cols", []), "rows": exec2.get("rows", []), "error": exec2.get("error"),
                    "repaired": bool(exec2["ok"]), "turns": turns,
                })
                _cache_put(key, out)
                yield _sse("result", out)
            except requests.RequestException as exc:
                yield _sse("error", {"detail": f"Ollama endpoint unreachable ({endpoint_url}): {exc}"})
            except Exception as exc:
                yield _sse("error", {"detail": str(exc)})

        return StreamingResponse(_event_iter(), media_type="text/event-stream")

    return app


def main() -> int:
    ap = argparse.ArgumentParser(description="ViFinSQL-RLVR local serving & benchmark CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Run FastAPI server backed by Ollama or llama-server")
    p_srv.add_argument("--db", default=str(PACKAGE_ROOT / "data" / "vn_quant_primary.duckdb"))
    p_srv.add_argument("--endpoint", default="http://127.0.0.1:11434")
    p_srv.add_argument("--model", default="vifinsql-qwen3-4b")
    p_srv.add_argument("--port", type=int, default=8088)
    p_srv.add_argument("--timeout", type=float, default=180.0)

    p_bench = sub.add_parser("bench", help="Benchmark local Ollama/llama-server endpoint latency & accuracy")
    p_bench.add_argument("--eval-jsonl", default=str(PACKAGE_ROOT / "data" / "eval_locked_100.jsonl"))
    p_bench.add_argument("--db", default=str(PACKAGE_ROOT / "data" / "vn_quant_primary.duckdb"))
    p_bench.add_argument("--fuzz-db", default=None)
    p_bench.add_argument("--endpoint", default="http://127.0.0.1:11434")
    p_bench.add_argument("--model", default="vifinsql-qwen3-4b")
    p_bench.add_argument("--limit", type=int, default=20)
    p_bench.add_argument("--timeout", type=float, default=180.0)
    p_bench.add_argument("--out", default=str(PACKAGE_ROOT / "artifacts" / "results" / "local_bench.json"))

    args = ap.parse_args()
    if args.cmd == "serve":
        import uvicorn

        app = create_fastapi_app(pathlib.Path(args.db), args.endpoint, args.model, timeout_s=args.timeout)
        uvicorn.run(app, host="127.0.0.1", port=args.port)
        return 0
    if args.cmd == "bench":
        rep = benchmark_local_endpoint(
            pathlib.Path(args.eval_jsonl),
            pathlib.Path(args.db),
            args.endpoint,
            args.model,
            limit=args.limit,
            timeout_s=args.timeout,
            fuzz_db=args.fuzz_db,
        )
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
