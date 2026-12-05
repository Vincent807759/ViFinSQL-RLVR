"""Canonical prompts, output parser, Qwen3 template helper, and Ollama Modelfile."""

from __future__ import annotations

import re
from typing import Any

from vifinsql.schema import get_schema_context

SYSTEM_PROMPT = """\
You are ViFinSQL, a strict local analytical SQL specialist for Vietnamese equity market and corporate-disclosure databases.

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

_REASONING_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL)
_SQL_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL)
_UNANSWERABLE_RE = re.compile(r"^\s*--\s*UNANSWERABLE\b", re.IGNORECASE)


def build_user_prompt(
    question: str,
    *,
    dialect: str = "DUCKDB",
    schema_text: str | None = None,
    broken_sql: str | None = None,
    error_traceback: str | None = None,
) -> str:
    """Construct canonical user prompt for single-turn query or error-repair turn."""
    d_tag = dialect.strip().upper()
    ddl = schema_text if schema_text is not None else get_schema_context()
    lines = [
        f"[DIALECT: {d_tag}]",
        "",
        "Database Schema:",
        ddl,
        "",
        f"Question: {question.strip()}",
    ]
    if broken_sql is not None and error_traceback is not None:
        lines.extend(
            [
                "",
                "Previous SQL attempt failed with a database error. Diagnose the root cause and write the corrected SQL:",
                f"Broken SQL:\n{broken_sql.strip()}",
                f"Database Error:\n{error_traceback.strip()}",
            ]
        )
    return "\n".join(lines)


def build_messages(
    question: str,
    *,
    dialect: str = "DUCKDB",
    schema_text: str | None = None,
    broken_sql: str | None = None,
    error_traceback: str | None = None,
) -> list[dict[str, str]]:
    """Return standard chat messages list for SFT, GRPO, vLLM, and Ollama/FastAPI."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(
                question,
                dialect=dialect,
                schema_text=schema_text,
                broken_sql=broken_sql,
                error_traceback=error_traceback,
            ),
        },
    ]


def apply_chat_template_safe(tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool = True) -> str:
    """Apply chat template with Qwen3 enable_thinking=False when supported."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def parse_completion(text: str) -> dict[str, Any]:
    """Parse model completion into reasoning, sql, format_ok, and is_unanswerable."""
    raw = (text or "").strip()
    r_matches = _REASONING_RE.findall(raw)
    s_matches = _SQL_RE.findall(raw)

    strict_envelope = False
    if len(r_matches) == 1 and len(s_matches) == 1:
        cleaned = _SQL_RE.sub("", _REASONING_RE.sub("", raw, count=1), count=1).strip()
        strict_envelope = cleaned == ""

    reasoning = r_matches[0].strip() if r_matches else ""
    sql_raw = s_matches[-1].strip() if s_matches else ""
    has_fence = "```" in sql_raw
    if has_fence:
        sql_clean = re.sub(r"^```(?:sql|duckdb|sqlite)?\s*", "", sql_raw, flags=re.IGNORECASE)
        sql_clean = re.sub(r"\s*```$", "", sql_clean).strip()
    else:
        sql_clean = sql_raw

    sql_clean = sql_clean.rstrip().rstrip(";").strip()
    is_unanswerable = bool(_UNANSWERABLE_RE.match(sql_clean))
    word_count = len(reasoning.split())
    format_ok = (
        strict_envelope
        and (not has_fence)
        and bool(reasoning)
        and bool(sql_clean)
        and word_count <= 300
    )

    return {
        "reasoning": reasoning,
        "sql": sql_clean,
        "format_ok": format_ok,
        "has_fence": has_fence,
        "is_unanswerable": is_unanswerable,
        "reasoning_words": word_count,
    }


def build_ollama_modelfile(gguf_filename: str = "qwen3-4b-vifinsql-q4_k_m.gguf") -> str:
    """Generate an Ollama Modelfile mirroring the exact training SYSTEM_PROMPT."""
    escaped_sys = SYSTEM_PROMPT.replace('"""', '\\"\\"\\"')
    return (
        f"FROM ./{gguf_filename}\n"
        f"PARAMETER temperature 0.0\n"
        f"PARAMETER num_ctx 4096\n"
        f"PARAMETER stop \"<|im_end|>\"\n"
        f"PARAMETER stop \"</sql>\"\n"
        f"SYSTEM \"\"\"{escaped_sys}\"\"\"\n"
    )
