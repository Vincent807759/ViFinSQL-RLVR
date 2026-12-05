"""Evaluation harness, 5-tier metrics, error taxonomy CSV, and Go/No-Go Baseline Gate."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import pathlib
from typing import Any

from vifinsql.verifier import score_duckdb_completion, score_sqlite_completion


def evaluate_duckdb_predictions(
    eval_items: list[dict[str, Any]],
    completions_by_id: dict[str, str],
    primary_db: pathlib.Path | str,
    fuzz_db: pathlib.Path | str,
    *,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Score predictions against locked ViFinSQL-DuckDB benchmark and compute tier metrics."""
    tier_counts: dict[str, Counter[str]] = defaultdict(Counter)
    err_counts: Counter[str] = Counter()
    per_item: list[dict[str, Any]] = []

    totals = Counter()
    for item in eval_items:
        qid = str(item["id"])
        tier = str(item["tier"])
        is_unans = bool(item.get("is_unanswerable", False))
        expect_empty = bool(item.get("expect_empty", False))
        comp = completions_by_id.get(qid, "")
        res = score_duckdb_completion(
            comp,
            item.get("gold_sql"),
            primary_db,
            fuzz_db,
            question=item.get("question"),
            is_unanswerable=is_unans,
            expect_empty=expect_empty,
            timeout_s=timeout_s,
        )
        totals["n"] += 1
        totals["reward_sum"] += res["reward"]
        totals["exact_match"] += int(res["exact_match"])
        totals["semantic_match"] += int(res.get("semantic_match", res["exact_match"]))
        totals["primary_match"] += int(res["primary_match"])
        totals["exec_ok"] += int(res["exec_ok"])
        totals["safe_ok"] += int(res["safe_ok"])
        totals["format_ok"] += int(res["format_ok"])

        tc = tier_counts[tier]
        tc["n"] += 1
        tc["exact_match"] += int(res["exact_match"])
        tc["semantic_match"] += int(res.get("semantic_match", res["exact_match"]))
        tc["primary_match"] += int(res["primary_match"])
        tc["exec_ok"] += int(res["exec_ok"])
        tc["format_ok"] += int(res["format_ok"])
        err_counts[res["error_tag"]] += 1

        per_item.append(
            {
                "id": qid,
                "tier": tier,
                "question": item["question"],
                "reward": res["reward"],
                "exact_match": res["exact_match"],
                "semantic_match": res.get("semantic_match", res["exact_match"]),
                "primary_match": res["primary_match"],
                "fuzz_match": res["fuzz_match"],
                "exec_ok": res["exec_ok"],
                "safe_ok": res["safe_ok"],
                "format_ok": res["format_ok"],
                "error_tag": res["error_tag"],
                "pred_sql": res["sql"],
                "exec_error": res.get("exec_error"),
            }
        )

    n = max(1, totals["n"])
    tier_summary = {}
    for tier, tc in sorted(tier_counts.items()):
        tn = max(1, tc["n"])
        tier_summary[tier] = {
            "n": tc["n"],
            "multi_db_ex": round(tc["exact_match"] / tn, 4),
            "semantic_multi_db_ex": round(tc["semantic_match"] / tn, 4),
            "primary_ex": round(tc["primary_match"] / tn, 4),
            "exec_rate": round(tc["exec_ok"] / tn, 4),
            "format_rate": round(tc["format_ok"] / tn, 4),
        }

    overall_ex = round(totals["exact_match"] / n, 4)
    return {
        "n_total": totals["n"],
        "multi_db_ex": overall_ex,
        "semantic_multi_db_ex": round(totals["semantic_match"] / n, 4),
        "primary_ex": round(totals["primary_match"] / n, 4),
        "exec_rate": round(totals["exec_ok"] / n, 4),
        "safe_rate": round(totals["safe_ok"] / n, 4),
        "format_rate": round(totals["format_ok"] / n, 4),
        "mean_reward": round(totals["reward_sum"] / n, 4),
        "tiers": tier_summary,
        "error_taxonomy": dict(err_counts.most_common()),
        "items": per_item,
    }


def check_baseline_gate(eval_summary: dict[str, Any], *, abort_threshold: float = 0.75) -> dict[str, Any]:
    """Evaluate Day-1 Go/No-Go gate so zero-shot-saturated tasks abort before GPU training."""
    ex = float(eval_summary["multi_db_ex"])
    if ex >= abort_threshold:
        status = "NO_GO"
        msg = (
            f"NO-GO GATE TRIGGERED: Base model already hits {ex:.1%} Multi-DB EX (>= {abort_threshold:.0%}). "
            "Do NOT waste H100 hours fine-tuning an already-saturated benchmark."
        )
    elif ex >= 0.55:
        status = "WARN_GO"
        msg = (
            f"BORDERLINE GO ({ex:.1%} Multi-DB EX in 55%..75%). "
            "Check hardest analytical/ASOF tiers before investing full RL budget."
        )
    else:
        status = "GO"
        msg = f"GO GATE PASSED: Base Multi-DB EX = {ex:.1%} (< 55%), clear headroom for SFT + GRPO/RLVR."
    return {"status": status, "multi_db_ex": ex, "message": msg}


def write_error_taxonomy_csv(eval_summary: dict[str, Any], out_csv: pathlib.Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "tier", "exact_match", "primary_match", "exec_ok", "format_ok", "error_tag", "pred_sql", "exec_error"],
        )
        writer.writeheader()
        for row in eval_summary.get("items", []):
            writer.writerow(
                {
                    "id": row["id"],
                    "tier": row["tier"],
                    "exact_match": row["exact_match"],
                    "primary_match": row["primary_match"],
                    "exec_ok": row["exec_ok"],
                    "format_ok": row["format_ok"],
                    "error_tag": row["error_tag"],
                    "pred_sql": (row.get("pred_sql") or "")[:300],
                    "exec_error": (row.get("exec_error") or "")[:200],
                }
            )


def evaluate_sqlite_predictions(
    items: list[dict[str, Any]],
    completions_by_id: dict[str, str],
    db_root: pathlib.Path,
) -> dict[str, Any]:
    """Evaluate external SQLite benchmark items (e.g. ViText2SQL Hard/Extra-Hard)."""
    n_tot = 0
    n_ex = 0
    n_exec = 0
    errs: Counter[str] = Counter()
    for it in items:
        qid = str(it["id"])
        db_file = db_root / it["db_id"] / f"{it['db_id']}.sqlite"
        if not db_file.is_file():
            continue
        comp = completions_by_id.get(qid, "")
        res = score_sqlite_completion(comp, it["gold_sql"], db_file)
        n_tot += 1
        n_ex += int(res["exact_match"])
        n_exec += int(res["exec_ok"])
        errs[res["error_tag"]] += 1
    denom = max(1, n_tot)
    return {
        "n_total": n_tot,
        "exec_accuracy": round(n_ex / denom, 4),
        "exec_rate": round(n_exec / denom, 4),
        "error_taxonomy": dict(errs.most_common()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Score ViFinSQL completions JSONL against locked DuckDB eval set")
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--preds-jsonl", required=True)
    ap.add_argument("--primary-db", required=True)
    ap.add_argument("--fuzz-db", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--enforce-gate", action="store_true")
    args = ap.parse_args()

    eval_items = [
        json.loads(line)
        for line in pathlib.Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    comps = {}
    for line in pathlib.Path(args.preds_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        comps[str(obj["id"])] = str(obj["completion"])

    summary = evaluate_duckdb_predictions(eval_items, comps, args.primary_db, args.fuzz_db)
    gate = check_baseline_gate(summary)
    summary["gate"] = gate
    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_csv:
        write_error_taxonomy_csv(summary, pathlib.Path(args.out_csv))
    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2, ensure_ascii=False))
    if args.enforce_gate and gate["status"] == "NO_GO":
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
