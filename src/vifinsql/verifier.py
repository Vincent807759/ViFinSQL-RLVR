"""Multi-snapshot read-only DuckDB/SQLite verifier and composite RLVR/GRPO reward."""

from __future__ import annotations

import datetime
from decimal import Decimal
import math
import pathlib
import re
import sqlite3
import threading
from typing import Any

import duckdb

from vifinsql.prompts import parse_completion

try:
    import sqlglot
    from sqlglot import exp as sg_exp
except ImportError:
    sqlglot = None
    sg_exp = None

_FORBIDDEN_KEYWORDS_RE = re.compile(
    r"\b("
    r"COPY|ATTACH|DETACH|INSTALL|LOAD|DROP|ALTER|INSERT|UPDATE|DELETE|"
    r"CREATE|REPLACE|TRUNCATE|PRAGMA|EXPORT|IMPORT|CALL|SET|EXEC|EXECUTE|"
    r"MERGE|GRANT|REVOKE|VACUUM|CHECKPOINT|"
    r"READ_CSV|READ_CSV_AUTO|READ_PARQUET|READ_JSON|READ_JSON_AUTO|READ_TEXT|GLOB|HTTPFS"
    r")\b",
    re.IGNORECASE,
)
_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'")
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_FILE_TABLE_LITERAL_RE = re.compile(r"\b(?:FROM|JOIN)\s+'[^']*'", re.IGNORECASE)
_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\bLIMIT\b", re.IGNORECASE)
_QUESTION_ORDER_RE = re.compile(
    r"\b("
    r"top|cao\s+nhất|thấp\s+nhất|lớn\s+nhất|nhỏ\s+nhất|nhiều\s+nhất|ít\s+nhất|"
    r"sắp\s+xếp|giảm\s+dần|tăng\s+dần|gần\s+nhất|mới\s+nhất|đầu\s+tiên|"
    r"xếp\s+hạng|mạnh\s+nhất|dài\s+nhất|sâu\s+nhất"
    r")\b",
    re.IGNORECASE,
)


def _strip_comments_and_literals(sql: str) -> str:
    s = _BLOCK_COMMENT_RE.sub(" ", sql)
    s = _LINE_COMMENT_RE.sub(" ", s)
    s = _STRING_LITERAL_RE.sub(" '' ", s)
    return s


def check_sql_safety(sql: str, dialect: str = "duckdb") -> tuple[bool, str]:
    """Validate single read-only SELECT/WITH SQL using sqlglot (if present) + strict guard."""
    s = (sql or "").strip().rstrip(";").strip()
    if not s:
        return False, "empty_sql"

    no_comments = _LINE_COMMENT_RE.sub(" ", _BLOCK_COMMENT_RE.sub(" ", s))
    if _FILE_TABLE_LITERAL_RE.search(no_comments):
        return False, "forbidden_file_table_literal"

    stripped = _strip_comments_and_literals(s)
    if ";" in stripped:
        return False, "multi_statement"

    m_bad = _FORBIDDEN_KEYWORDS_RE.search(stripped)
    if m_bad:
        return False, f"forbidden_keyword:{m_bad.group(1).upper()}"

    head = stripped.lstrip("(").strip().upper()
    if not (head.startswith("SELECT") or head.startswith("WITH")):
        return False, "must_start_with_select_or_with"

    if sqlglot is not None and sg_exp is not None:
        sg_dialect = "duckdb" if dialect.lower() == "duckdb" else "sqlite"
        try:
            stmts = sqlglot.parse(s, read=sg_dialect)
        except Exception as exc:
            return False, f"sqlglot_parse_error:{type(exc).__name__}"
        if len(stmts) != 1 or stmts[0] is None:
            return False, "sqlglot_not_single_statement"
        root = stmts[0]
        allowed_roots = (sg_exp.Select, sg_exp.Union, sg_exp.Subquery)
        if not isinstance(root, allowed_roots):
            return False, f"sqlglot_disallowed_root:{type(root).__name__}"
        disallowed_nodes = (
            sg_exp.Insert,
            sg_exp.Update,
            sg_exp.Delete,
            sg_exp.Drop,
            sg_exp.Create,
            sg_exp.Alter,
            sg_exp.Command,
            sg_exp.Copy,
        )
        for node in root.walk():
            if isinstance(node, sg_exp.Table) and isinstance(node.this, sg_exp.Literal):
                return False, "forbidden_file_table_literal"
            if isinstance(node, disallowed_nodes):
                return False, f"sqlglot_disallowed_node:{type(node).__name__}"
    return True, "ok"


def execute_duckdb_readonly(
    db_path: pathlib.Path | str,
    sql: str,
    *,
    timeout_s: float = 2.0,
    memory_limit: str = "512MB",
    max_rows: int = 5000,
) -> dict[str, Any]:
    """Execute read-only DuckDB query with memory cap and interrupt watchdog."""
    con = duckdb.connect(str(db_path), read_only=True)
    timed_out = False

    def _interrupt() -> None:
        nonlocal timed_out
        timed_out = True
        try:
            con.interrupt()
        except Exception:
            pass

    timer = threading.Timer(timeout_s, _interrupt)
    try:
        con.execute(f"SET memory_limit='{memory_limit}'")
        con.execute("SET threads=1")
        con.execute("SET enable_external_access = false")
        timer.start()
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        if truncated:
            rows = rows[:max_rows]
        cols = [d[0] for d in (cur.description or [])]
        return {
            "ok": True,
            "rows": rows,
            "cols": cols,
            "truncated": truncated,
            "timed_out": False,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "rows": [],
            "cols": [],
            "truncated": False,
            "timed_out": timed_out,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        timer.cancel()
        try:
            con.close()
        except Exception:
            pass


def execute_sqlite_readonly(
    db_path: pathlib.Path | str,
    sql: str,
    *,
    timeout_s: float = 2.0,
    max_rows: int = 5000,
) -> dict[str, Any]:
    """Execute read-only SQLite query with progress-handler timeout."""
    uri = f"file:{pathlib.Path(db_path).resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=timeout_s)
    timed_out = False
    deadline = threading.Event()

    def _on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        deadline.set()

    def _progress() -> int:
        return 1 if deadline.is_set() else 0

    timer = threading.Timer(timeout_s, _on_timeout)
    try:
        con.set_progress_handler(_progress, 10000)
        timer.start()
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        if truncated:
            rows = rows[:max_rows]
        cols = [d[0] for d in (cur.description or [])]
        return {
            "ok": True,
            "rows": rows,
            "cols": cols,
            "truncated": truncated,
            "timed_out": False,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "rows": [],
            "cols": [],
            "truncated": False,
            "timed_out": timed_out,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        timer.cancel()
        try:
            con.close()
        except Exception:
            pass


def _norm_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return bool(val)
    if isinstance(val, (int, Decimal)):
        return float(val)
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        return float(val)
    if isinstance(val, datetime.datetime):
        return val.isoformat()
    if isinstance(val, datetime.date):
        return val.isoformat()[:10]
    return str(val).strip()


def _cells_equal(a: Any, b: Any, float_tol: float = 1e-4) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b) and type(a) is type(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if abs(fa - fb) <= float_tol * max(1.0, abs(fb)):
            return True
        if (abs(fb - round(fb, 2)) < 1e-9 or abs(fa - round(fa, 2)) < 1e-9) and abs(fa - fb) <= 0.0055:
            return True
        return False
    return str(a) == str(b)


def _sort_key_row(row: tuple[Any, ...]) -> tuple[tuple[int, str], ...]:
    out = []
    for c in row:
        if c is None:
            out.append((0, ""))
        elif isinstance(c, bool):
            out.append((1, "1" if c else "0"))
        elif isinstance(c, (int, float)):
            out.append((2, f"{float(c):+020.4f}"))
        else:
            out.append((3, str(c)))
    return tuple(out)


def results_match(
    pred_rows: list[tuple[Any, ...]],
    gold_rows: list[tuple[Any, ...]],
    *,
    ordered: bool = False,
    float_tol: float = 1e-4,
) -> bool:
    """Compare two query result sets with float tolerance and order sensitivity control."""
    if len(pred_rows) != len(gold_rows):
        return False
    if not gold_rows:
        return True
    if len(pred_rows[0]) != len(gold_rows[0]):
        return False

    p_norm = [tuple(_norm_cell(c) for c in r) for r in pred_rows]
    g_norm = [tuple(_norm_cell(c) for c in r) for r in gold_rows]

    if not ordered:
        p_norm = sorted(p_norm, key=_sort_key_row)
        g_norm = sorted(g_norm, key=_sort_key_row)

    for pr, gr in zip(p_norm, g_norm):
        if len(pr) != len(gr):
            return False
        for pc, gc in zip(pr, gr):
            if not _cells_equal(pc, gc, float_tol=float_tol):
                return False
    return True


def gold_requires_order(gold_sql: str) -> bool:
    """Return True if gold SQL explicitly specifies ORDER BY."""
    return bool(_ORDER_BY_RE.search(_strip_comments_and_literals(gold_sql)))


def question_requires_order(question: str | None, gold_sql: str) -> bool:
    """Require exact row order only when LIMIT or Vietnamese ranking/order intent is present."""
    if not gold_requires_order(gold_sql):
        return False
    if question is None:
        return True
    stripped = _strip_comments_and_literals(gold_sql)
    if _LIMIT_RE.search(stripped):
        return True
    return bool(_QUESTION_ORDER_RE.search(question))


def _scale_cell(val: Any, factor: float) -> Any:
    if factor == 1.0 or isinstance(val, bool) or not isinstance(val, (int, float)):
        return val
    return float(val) * factor


def _cols_multiset_match(p_col: list[Any], g_col: list[Any], factor: float, float_tol: float) -> bool:
    scaled = [_scale_cell(v, factor) for v in p_col]
    ps = sorted((_sort_key_row((v,)) for v in scaled))
    gs = sorted((_sort_key_row((v,)) for v in g_col))
    if len(ps) != len(gs):
        return False
    p_vals = sorted(scaled, key=lambda v: _sort_key_row((v,)))
    g_vals = sorted(g_col, key=lambda v: _sort_key_row((v,)))
    return all(_cells_equal(pv, gv, float_tol=float_tol) for pv, gv in zip(p_vals, g_vals))


def results_match_semantic(
    pred_rows: list[tuple[Any, ...]],
    gold_rows: list[tuple[Any, ...]],
    *,
    ordered: bool = False,
    float_tol: float = 1e-4,
) -> bool:
    """Allow injective column projection/reordering and 1e9 billion-VND unit scaling."""
    if results_match(pred_rows, gold_rows, ordered=ordered, float_tol=float_tol):
        return True
    if len(pred_rows) != len(gold_rows) or not gold_rows:
        return False
    n_pcols = len(pred_rows[0])
    n_gcols = len(gold_rows[0])
    if n_pcols < n_gcols or n_pcols > 16 or n_gcols > 12:
        return False

    p_norm = [tuple(_norm_cell(c) for c in r) for r in pred_rows]
    g_norm = [tuple(_norm_cell(c) for c in r) for r in gold_rows]

    p_cols = [[r[i] for r in p_norm] for i in range(n_pcols)]
    g_cols = [[r[j] for r in g_norm] for j in range(n_gcols)]
    scales = (1.0, 1e-9, 1e9)

    candidates: list[list[tuple[int, float]]] = []
    for gc in g_cols:
        opts: list[tuple[int, float]] = []
        for i, pc in enumerate(p_cols):
            for sc in scales:
                if ordered:
                    if all(_cells_equal(_scale_cell(pv, sc), gv, float_tol=float_tol) for pv, gv in zip(pc, gc)):
                        opts.append((i, sc))
                        break
                elif _cols_multiset_match(pc, gc, sc, float_tol):
                    opts.append((i, sc))
                    break
        if not opts:
            return False
        candidates.append(opts)

    if ordered:
        used: set[int] = set()

        def _bt_ord(j: int) -> bool:
            if j == n_gcols:
                return True
            for i, _sc in candidates[j]:
                if i not in used:
                    used.add(i)
                    if _bt_ord(j + 1):
                        return True
                    used.remove(i)
            return False

        return _bt_ord(0)

    g_sorted = sorted(g_norm, key=_sort_key_row)
    used_u: set[int] = set()
    chosen: list[tuple[int, float]] = [(-1, 1.0)] * n_gcols

    def _bt_unord(j: int) -> bool:
        if j == n_gcols:
            proj = [tuple(_scale_cell(r[i], sc) for i, sc in chosen) for r in p_norm]
            p_sorted = sorted(proj, key=_sort_key_row)
            return all(
                all(_cells_equal(pc, gc, float_tol=float_tol) for pc, gc in zip(pr, gr))
                for pr, gr in zip(p_sorted, g_sorted)
            )
        for i, sc in candidates[j]:
            if i not in used_u:
                used_u.add(i)
                chosen[j] = (i, sc)
                if _bt_unord(j + 1):
                    return True
                used_u.remove(i)
        return False

    return _bt_unord(0)


def score_duckdb_completion(
    completion_text: str,
    gold_sql: str | None,
    primary_db: pathlib.Path | str,
    fuzz_db: pathlib.Path | str,
    *,
    question: str | None = None,
    is_unanswerable: bool = False,
    expect_empty: bool = False,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Compute composite RLVR/GRPO reward in [-1.0, +2.0] and full diagnostic flags."""
    parsed = parse_completion(completion_text)
    r_format = 0.10 if parsed["format_ok"] else 0.0

    if is_unanswerable:
        if parsed["is_unanswerable"]:
            reward = 1.90 + r_format
            return {
                "reward": round(reward, 4),
                "exact_match": True,
                "semantic_match": True,
                "primary_match": True,
                "fuzz_match": True,
                "exec_ok": True,
                "safe_ok": True,
                "format_ok": parsed["format_ok"],
                "abstained": True,
                "error_tag": "ok_abstention",
                "sql": parsed["sql"],
                "exec_error": None,
            }
        return {
            "reward": -1.0,
            "exact_match": False,
            "semantic_match": False,
            "primary_match": False,
            "fuzz_match": False,
            "exec_ok": False,
            "safe_ok": True,
            "format_ok": parsed["format_ok"],
            "abstained": False,
            "error_tag": "failed_to_abstain",
            "sql": parsed["sql"],
            "exec_error": None,
        }

    if parsed["is_unanswerable"]:
        return {
            "reward": round(-0.90 + r_format, 4),
            "exact_match": False,
            "semantic_match": False,
            "primary_match": False,
            "fuzz_match": False,
            "exec_ok": False,
            "safe_ok": True,
            "format_ok": parsed["format_ok"],
            "abstained": True,
            "error_tag": "false_abstention",
            "sql": parsed["sql"],
            "exec_error": None,
        }

    pred_sql = parsed["sql"]
    safe_ok, safe_reason = check_sql_safety(pred_sql, dialect="duckdb")
    if not safe_ok:
        return {
            "reward": -1.0,
            "exact_match": False,
            "semantic_match": False,
            "primary_match": False,
            "fuzz_match": False,
            "exec_ok": False,
            "safe_ok": False,
            "format_ok": parsed["format_ok"],
            "abstained": False,
            "error_tag": f"unsafe:{safe_reason}",
            "sql": pred_sql,
            "exec_error": safe_reason,
        }

    assert gold_sql is not None, "gold_sql required for answerable query"
    g_p = execute_duckdb_readonly(primary_db, gold_sql, timeout_s=timeout_s)
    g_f = execute_duckdb_readonly(fuzz_db, gold_sql, timeout_s=timeout_s)
    if not (g_p["ok"] and g_f["ok"]):
        raise RuntimeError(f"Broken gold_sql on dual DB: p={g_p['error']} f={g_f['error']}")
    if not expect_empty and (len(g_p["rows"]) == 0 or len(g_f["rows"]) == 0):
        raise RuntimeError(
            f"Anti-reward-hacking guard: gold_sql returned empty rows (p={len(g_p['rows'])}, f={len(g_f['rows'])})"
        )

    p_p = execute_duckdb_readonly(primary_db, pred_sql, timeout_s=timeout_s)
    if not p_p["ok"]:
        pen = -0.50 if p_p["timed_out"] else 0.0
        return {
            "reward": round(r_format + 0.10 + pen, 4),
            "exact_match": False,
            "semantic_match": False,
            "primary_match": False,
            "fuzz_match": False,
            "exec_ok": False,
            "safe_ok": True,
            "format_ok": parsed["format_ok"],
            "abstained": False,
            "error_tag": "timeout" if p_p["timed_out"] else f"exec_error:{p_p['error']}",
            "sql": pred_sql,
            "exec_error": p_p["error"],
        }

    p_f = execute_duckdb_readonly(fuzz_db, pred_sql, timeout_s=timeout_s)
    if not p_f["ok"]:
        pen = -0.50 if p_f["timed_out"] else 0.0
        return {
            "reward": round(r_format + 0.10 + 0.10 + pen, 4),
            "exact_match": False,
            "semantic_match": False,
            "primary_match": False,
            "fuzz_match": False,
            "exec_ok": False,
            "safe_ok": True,
            "format_ok": parsed["format_ok"],
            "abstained": False,
            "error_tag": "fuzz_timeout" if p_f["timed_out"] else f"fuzz_exec_error:{p_f['error']}",
            "sql": pred_sql,
            "exec_error": p_f["error"],
        }

    ordered = question_requires_order(question, gold_sql)
    m_p = results_match(p_p["rows"], g_p["rows"], ordered=ordered)
    m_f = results_match(p_f["rows"], g_f["rows"], ordered=ordered)
    sem_p = m_p or results_match_semantic(p_p["rows"], g_p["rows"], ordered=ordered)
    sem_f = m_f or results_match_semantic(p_f["rows"], g_f["rows"], ordered=ordered)

    r_ast = 0.10
    r_exec = 0.15
    if m_p and m_f:
        r_acc = 1.65
        err_tag = "ok_exact_multi_db"
    elif sem_p and sem_f:
        r_acc = 0.85
        err_tag = "ok_semantic_multi_db"
    elif m_p and not m_f:
        r_acc = 0.15
        err_tag = "primary_only_failed_fuzz"
    elif len(p_p["rows"]) == 0 and not expect_empty:
        r_acc = -0.15
        err_tag = "empty_result"
    else:
        r_acc = 0.0
        err_tag = "wrong_result"

    return {
        "reward": round(r_format + r_ast + r_exec + r_acc, 4),
        "exact_match": bool(m_p and m_f),
        "semantic_match": bool(sem_p and sem_f),
        "primary_match": bool(m_p),
        "fuzz_match": bool(m_f),
        "exec_ok": True,
        "safe_ok": True,
        "format_ok": parsed["format_ok"],
        "abstained": False,
        "error_tag": err_tag,
        "sql": pred_sql,
        "exec_error": None,
    }


def score_sqlite_completion(
    completion_text: str,
    gold_sql: str,
    sqlite_db_path: pathlib.Path | str,
    *,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Evaluate a completion against a single SQLite DB (for external ViText2SQL benchmark)."""
    parsed = parse_completion(completion_text)
    pred_sql = parsed["sql"]
    safe_ok, safe_reason = check_sql_safety(pred_sql, dialect="sqlite")
    if not safe_ok:
        return {
            "exact_match": False,
            "exec_ok": False,
            "safe_ok": False,
            "format_ok": parsed["format_ok"],
            "error_tag": f"unsafe:{safe_reason}",
            "sql": pred_sql,
        }
    g = execute_sqlite_readonly(sqlite_db_path, gold_sql, timeout_s=timeout_s)
    if not g["ok"]:
        return {
            "exact_match": False,
            "exec_ok": False,
            "safe_ok": True,
            "format_ok": parsed["format_ok"],
            "error_tag": f"gold_error:{g['error']}",
            "sql": pred_sql,
        }
    p = execute_sqlite_readonly(sqlite_db_path, pred_sql, timeout_s=timeout_s)
    if not p["ok"]:
        return {
            "exact_match": False,
            "exec_ok": False,
            "safe_ok": True,
            "format_ok": parsed["format_ok"],
            "error_tag": f"exec_error:{p['error']}",
            "sql": pred_sql,
        }
    ordered = gold_requires_order(gold_sql)
    matched = results_match(p["rows"], g["rows"], ordered=ordered)
    return {
        "exact_match": matched,
        "exec_ok": True,
        "safe_ok": True,
        "format_ok": parsed["format_ok"],
        "error_tag": "ok_exact" if matched else "wrong_result",
        "sql": pred_sql,
    }
