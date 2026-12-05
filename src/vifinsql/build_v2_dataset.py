"""AST-detox v1 synthetic rows and build mathematically certified ViFinSQL v2 train sets."""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import json
import pathlib
import random
import re
from typing import Any

import duckdb
import sqlglot

from vifinsql.verifier import execute_duckdb_readonly, score_duckdb_completion

_LIMIT_RE = re.compile(r"\bLIMIT\b", re.IGNORECASE)
_QUESTION_LIMIT_RE = re.compile(
    r"(\btop\b|\b\d+\b|đầu\s+tiên|cao\s+nhất|thấp\s+nhất|lớn\s+nhất|nhỏ\s+nhất|"
    r"nhiều\s+nhất|ít\s+nhất|gần\s+nhất|mới\s+nhất|mạnh\s+nhất|dài\s+nhất|sâu\s+nhất)",
    re.IGNORECASE,
)


def _ngram3(text: str) -> set[str]:
    toks = re.findall(r"\w+", (text or "").lower())
    return {" ".join(toks[i : i + 3]) for i in range(max(0, len(toks) - 2))}


def _max_jaccard_vs_eval(q: str, eval_q_sets: list[tuple[str, set[str]]]) -> float:
    qn = q.strip().lower()
    q3 = _ngram3(qn)
    best = 0.0
    for tq, t3 in eval_q_sets:
        if qn == tq:
            return 1.0
        if q3 and t3:
            jacc = len(q3 & t3) / len(q3 | t3)
            if jacc > best:
                best = jacc
    return best


def _detox_v1_row(
    row: dict[str, Any],
    primary_db: pathlib.Path,
    fuzz_db: pathlib.Path,
    eval_q_sets: list[tuple[str, set[str]]],
) -> tuple[bool, str, float]:
    """Return (keep, reason, max_jaccard) for a v1 synthetic training row."""
    q = str(row.get("question", "")).strip()
    cat = str(row.get("category", "")).strip()
    is_unans = bool(row.get("is_unanswerable", False))
    sql = (row.get("gold_sql") or "").strip()

    if not q:
        return False, "empty_question", 0.0

    max_j = _max_jaccard_vs_eval(q, eval_q_sets)
    if max_j >= 0.55:
        return False, "eval_leakage_jaccard", max_j

    if is_unans:
        comp = row.get("assistant_completion") or ""
        sc = score_duckdb_completion(
            comp, None, primary_db, fuzz_db, question=q, is_unanswerable=True, timeout_s=2.0
        )
        if sc["reward"] < 1.99:
            return False, "failed_unans_verifier", max_j
        return True, "kept_unanswerable", max_j

    if not sql:
        return False, "empty_sql", max_j

    try:
        sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        return False, "sqlglot_parse_error", max_j

    sql_u = sql.upper()
    q_u = q.upper()
    if cat == "point_in_time_asof" and "ASOF JOIN" not in sql_u:
        return False, "poison_asof_missing_asof_join", max_j

    if "FINANCIALS_QUARTERLY" in sql_u and "11 PRECEDING" in sql_u:
        return False, "poison_ttm_11_preceding", max_j

    if re.search(r"SUM\s*\([^)]+\)\s*OVER\s*\([^)]*\)\s*-\s*SUM\s*\([^)]+\)\s*OVER", sql_u):
        return False, "poison_broken_streak_diff", max_j

    if ("/ EPS" in sql_u or "/ F.EPS" in sql_u) and "1000" not in sql_u:
        return False, "poison_pe_missing_1000x", max_j

    if ("FPT" in q_u or "VCB" in q_u) and "HNX" in (q_u + " " + sql_u):
        return False, "poison_fpt_vcb_hnx_fact_error", max_j

    if _LIMIT_RE.search(sql) and not _QUESTION_LIMIT_RE.search(q):
        return False, "poison_spurious_limit", max_j

    comp = row.get("assistant_completion") or f"<reasoning>Phân tích truy vấn.</reasoning>\n<sql>\n{sql}\n</sql>"
    try:
        sc = score_duckdb_completion(
            comp, sql, primary_db, fuzz_db, question=q, is_unanswerable=False, timeout_s=2.0
        )
    except Exception:
        return False, "verifier_exception", max_j

    if sc["reward"] < 1.99 or not sc["exact_match"]:
        return False, "failed_dual_db_verify", max_j

    return True, "kept_clean", max_j


def _make_row(
    idx: int,
    family: str,
    category: str,
    question: str,
    reasoning: str,
    gold_sql: str | None,
    *,
    is_unanswerable: bool = False,
    broken_sql: str | None = None,
    error_traceback: str | None = None,
) -> dict[str, Any]:
    if is_unanswerable:
        sql_body = gold_sql or "-- UNANSWERABLE: Thiếu cột/bảng dữ liệu ngoài schema 5 bảng hiện có."
        comp = f"<reasoning>{reasoning.strip()}</reasoning>\n<sql>\n{sql_body.strip()}\n</sql>"
        stored_gold = None
    else:
        assert gold_sql is not None
        gs = gold_sql.strip().rstrip(";").strip()
        comp = f"<reasoning>{reasoning.strip()}</reasoning>\n<sql>\n{gs}\n</sql>"
        stored_gold = gs
    return {
        "id": f"V2_{idx:05d}",
        "family": family,
        "category": category,
        "dialect": "DUCKDB",
        "question": question.strip(),
        "broken_sql": broken_sql,
        "error_traceback": error_traceback,
        "is_unanswerable": is_unanswerable,
        "gold_sql": stored_gold,
        "assistant_completion": comp,
        "source": "certified_v2",
    }


def _generate_certified_candidates(primary_db: pathlib.Path) -> list[dict[str, Any]]:
    """Build diverse, mathematically certified candidates across 9 DuckDB quant families."""
    con = duckdb.connect(str(primary_db), read_only=True)
    try:
        px_tickers = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT i.ticker FROM daily_prices d JOIN issuers i ON d.ticker = i.ticker ORDER BY i.ticker"
            ).fetchall()
        ]
        sectors = [
            r[0]
            for r in con.execute(
                "SELECT sector FROM issuers GROUP BY sector HAVING COUNT(*) >= 10 ORDER BY COUNT(*) DESC"
            ).fetchall()
        ]
    finally:
        con.close()

    rng = random.Random(20261205)
    cands: list[dict[str, Any]] = []
    seq = 1

    # 1. multi_table_agg (without spurious LIMIT + explicit tỷ đồng / ROUND conventions)
    for exch in ("HOSE", "HNX"):
        for yr in (2023, 2024, 2025, 2026):
            cands.append(_make_row(
                seq, "multi_table_agg", "multi_table_agg",
                f"Thống kê tổng số công bố thông tin và số mã chứng khoán có công bố trên sàn {exch} theo từng nguồn phát hành trong năm {yr}.",
                f"Join hoặc lọc bảng disclosures theo sàn {exch} và năm {yr}, nhóm theo source để đếm tổng bài công bố và số ticker duy nhất. Không thêm LIMIT vì đề không yêu cầu top.",
                f"SELECT source, COUNT(*) AS n_disclosures, COUNT(DISTINCT ticker) AS n_tickers FROM disclosures WHERE exchange = '{exch}' AND EXTRACT(YEAR FROM trade_date) = {yr} GROUP BY source ORDER BY n_disclosures DESC",
            )); seq += 1

            for ev_code, ev_vn in (("E1", "cổ tức tiền mặt"), ("E2", "cổ phiếu thưởng"), ("E4", "quyền mua")):
                cands.append(_make_row(
                    seq, "multi_table_agg", "multi_table_agg",
                    f"Đếm số sự kiện {ev_vn} ({ev_code}) và số doanh nghiệp thực hiện trên sàn {exch} trong năm {yr} phân theo từng nhóm ngành.",
                    f"Join corporate_actions với issuers theo ticker, lọc exchange = '{exch}', event_code = '{ev_code}' và năm {yr} theo announced_date, nhóm theo sector.",
                    f"SELECT i.sector, COUNT(*) AS n_events, COUNT(DISTINCT ca.ticker) AS n_issuers FROM corporate_actions ca JOIN issuers i ON ca.ticker = i.ticker WHERE ca.exchange = '{exch}' AND ca.event_code = '{ev_code}' AND EXTRACT(YEAR FROM ca.announced_date) = {yr} GROUP BY i.sector ORDER BY n_events DESC, i.sector ASC",
                )); seq += 1

    for sec in sectors[:8]:
        for yr in (2023, 2024, 2025):
            cands.append(_make_row(
                seq, "multi_table_agg", "multi_table_agg",
                f"Tính tổng giá trị giao dịch (tỷ đồng) và dòng tiền ròng khối ngoại (tỷ đồng) của nhóm ngành '{sec}' trong năm {yr} theo từng mã cổ phiếu.",
                f"Join daily_prices với issuers lọc sector = '{sec}' và năm {yr}; chia value_vnd và foreign_net_val_vnd cho 1e9 để đổi sang tỷ đồng và dùng ROUND(..., 2).",
                f"SELECT dp.ticker, ROUND(SUM(dp.value_vnd) / 1e9, 2) AS total_val_bn, ROUND(SUM(dp.foreign_net_val_vnd) / 1e9, 2) AS net_foreign_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.sector = '{sec}' AND EXTRACT(YEAR FROM dp.trade_date) = {yr} GROUP BY dp.ticker ORDER BY total_val_bn DESC",
            )); seq += 1

    for k in (3, 5, 8, 12):
        for yr in (2023, 2024, 2025):
            cands.append(_make_row(
                seq, "multi_table_agg", "multi_table_agg",
                f"Liệt kê top {k} cổ phiếu VN30 có tổng giá trị giao dịch (tỷ đồng) lớn nhất trong năm {yr}, kèm tổng khối lượng khớp lệnh.",
                f"Join daily_prices với issuers lọc is_vn30 = TRUE và năm {yr}, tính ROUND(SUM(value_vnd) / 1e9, 2) và SUM(volume), sắp xếp giảm dần và LIMIT {k}.",
                f"SELECT dp.ticker, ROUND(SUM(dp.value_vnd) / 1e9, 2) AS total_val_bn, SUM(dp.volume) AS total_vol FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.is_vn30 = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = {yr} GROUP BY dp.ticker ORDER BY total_val_bn DESC LIMIT {k}",
            )); seq += 1

        cands.append(_make_row(
            seq, "multi_table_agg", "multi_table_agg",
            f"Tìm top {k} cổ phiếu có trung bình cổ tức tiền mặt trên mỗi cổ phiếu cao nhất trên sàn HOSE giai đoạn 2023–2025.",
            f"Lọc corporate_actions với event_code = 'E1', exchange = 'HOSE' trong khoảng DATE '2023-01-01'..'2025-12-31', lấy ROUND(AVG(cash_div_vnd), 2) theo ticker và LIMIT {k}.",
            f"SELECT ticker, ROUND(AVG(cash_div_vnd), 2) AS avg_cash_div_vnd, COUNT(*) AS n_div FROM corporate_actions WHERE event_code = 'E1' AND exchange = 'HOSE' AND announced_date BETWEEN DATE '2023-01-01' AND DATE '2025-12-31' GROUP BY ticker ORDER BY avg_cash_div_vnd DESC, ticker ASC LIMIT {k}",
        )); seq += 1

    for tkr in rng.sample(px_tickers, min(18, len(px_tickers))):
        for yr in (2024, 2025):
            cands.append(_make_row(
                seq, "multi_table_agg", "multi_table_agg",
                f"Tổng hợp kết quả tài chính của mã {tkr} trong năm {yr}: tổng doanh thu (tỷ đồng), tổng LNST (tỷ đồng) và ROE trung bình (%).",
                f"Lọc financials_quarterly với ticker = '{tkr}' và fiscal_year = {yr}, tính ROUND(SUM(revenue_bn), 2), ROUND(SUM(net_income_bn), 2) và ROUND(AVG(roe), 2).",
                f"SELECT ticker, ROUND(SUM(revenue_bn), 2) AS rev_bn, ROUND(SUM(net_income_bn), 2) AS ni_bn, ROUND(AVG(roe), 2) AS avg_roe FROM financials_quarterly WHERE ticker = '{tkr}' AND fiscal_year = {yr} GROUP BY ticker",
            )); seq += 1

    # 2. qualify_per_group (DuckDB QUALIFY ROW_NUMBER / DENSE_RANK)
    for k in (1, 2, 3):
        for exch in ("HOSE", "HNX"):
            for yr in (2023, 2024, 2025):
                cands.append(_make_row(
                    seq, "qualify_per_group", "window_and_qualify",
                    f"Với mỗi ngành trên sàn {exch}, lấy {k} doanh nghiệp có vốn chủ sở hữu (tỷ đồng) lớn nhất tại quý 4 năm {yr} bằng QUALIFY.",
                    f"Join financials_quarterly với issuers lọc sàn {exch}, fiscal_year = {yr}, fiscal_quarter = 4, dùng QUALIFY ROW_NUMBER() OVER (PARTITION BY i.sector ORDER BY f.equity_bn DESC, f.ticker ASC) <= {k}.",
                    f"SELECT i.sector, f.ticker, ROUND(f.equity_bn, 2) AS equity_bn FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.exchange = '{exch}' AND f.fiscal_year = {yr} AND f.fiscal_quarter = 4 QUALIFY ROW_NUMBER() OVER (PARTITION BY i.sector ORDER BY f.equity_bn DESC, f.ticker ASC) <= {k} ORDER BY i.sector ASC, equity_bn DESC",
                )); seq += 1

                cands.append(_make_row(
                    seq, "qualify_per_group", "window_and_qualify",
                    f"Tìm {k} bài công bố thông tin gần nhất của mỗi mã VN30 trên sàn {exch} từ VSDC trong năm {yr}.",
                    f"Join disclosures với issuers lọc is_vn30 = TRUE, source = 'VSDC', exchange = '{exch}', năm {yr}; dùng QUALIFY ROW_NUMBER() OVER (PARTITION BY d.ticker ORDER BY d.posted_utc DESC) <= {k}.",
                    f"SELECT d.ticker, d.posted_utc, d.title FROM disclosures d JOIN issuers i ON d.ticker = i.ticker WHERE i.is_vn30 = TRUE AND d.exchange = '{exch}' AND d.source = 'VSDC' AND EXTRACT(YEAR FROM d.trade_date) = {yr} QUALIFY ROW_NUMBER() OVER (PARTITION BY d.ticker ORDER BY d.posted_utc DESC) <= {k} ORDER BY d.ticker ASC, d.posted_utc DESC",
                )); seq += 1

    for yr in (2023, 2024, 2025, 2026):
        cands.append(_make_row(
            seq, "qualify_per_group", "window_and_qualify",
            f"Xác định phiên giao dịch có thanh khoản (tỷ đồng) cao nhất của từng cổ phiếu thuộc rổ VN30 trong năm {yr}.",
            f"Join daily_prices với issuers lọc is_vn30 = TRUE và năm {yr}, dùng QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.value_vnd DESC, dp.trade_date DESC) = 1.",
            f"SELECT dp.ticker, dp.trade_date, ROUND(dp.value_vnd / 1e9, 2) AS value_bn, dp.close FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.is_vn30 = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = {yr} QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.value_vnd DESC, dp.trade_date DESC) = 1 ORDER BY value_bn DESC",
        )); seq += 1

        cands.append(_make_row(
            seq, "qualify_per_group", "window_and_qualify",
            f"Với từng mã trong rổ VN30, tìm 2 phiên bị khối ngoại bán ròng mạnh nhất (giá trị nhỏ nhất, tỷ đồng) trong năm {yr}.",
            f"Lọc daily_prices join issuers với is_vn30 = TRUE, foreign_net_val_vnd < 0 và năm {yr}; dùng QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.foreign_net_val_vnd ASC, dp.trade_date ASC) <= 2.",
            f"SELECT dp.ticker, dp.trade_date, ROUND(dp.foreign_net_val_vnd / 1e9, 2) AS net_foreign_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.is_vn30 = TRUE AND dp.foreign_net_val_vnd < 0 AND EXTRACT(YEAR FROM dp.trade_date) = {yr} QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.foreign_net_val_vnd ASC, dp.trade_date ASC) <= 2 ORDER BY dp.ticker ASC, net_foreign_bn ASC",
        )); seq += 1

    for sec in sectors[:6]:
        for yr in (2024, 2025):
            cands.append(_make_row(
                seq, "qualify_per_group", "window_and_qualify",
                f"Trong nhóm ngành '{sec}' năm {yr}, liệt kê phiên có mức tăng phần trăm cao nhất của từng mã.",
                f"Join daily_prices với issuers lọc sector = '{sec}' và năm {yr}, dùng QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.pct_change DESC, dp.trade_date DESC) = 1.",
                f"SELECT dp.ticker, dp.trade_date, ROUND(dp.pct_change, 2) AS pct_change, dp.close FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.sector = '{sec}' AND EXTRACT(YEAR FROM dp.trade_date) = {yr} QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.pct_change DESC, dp.trade_date DESC) = 1 ORDER BY pct_change DESC",
            )); seq += 1

    # 3. rolling_window (rolling N sessions + event-window LAG/LEAD, date filter AFTER window CTE)
    for win_n in (5, 10, 20):
        for yr in (2024, 2025):
            for k in (5, 10):
                cands.append(_make_row(
                    seq, "rolling_window", "window_and_qualify",
                    f"Tính thanh khoản trung bình trượt {win_n} phiên (tỷ đồng) cho mỗi mã VN30, sau đó tìm top {k} phiên đạt thanh khoản trượt {win_n} phiên cao nhất trong năm {yr}.",
                    f"Tính AVG(value_vnd) OVER (PARTITION BY dp.ticker ORDER BY dp.trade_date ROWS BETWEEN {win_n - 1} PRECEDING AND CURRENT ROW) trong CTE trước khi lọc năm {yr} để giữ đủ lịch sử trượt đầu năm, rồi chia 1e9, làm tròn 2 chữ số và LIMIT {k}.",
                    f"WITH roll AS (SELECT dp.ticker, dp.trade_date, ROUND((AVG(dp.value_vnd) OVER (PARTITION BY dp.ticker ORDER BY dp.trade_date ROWS BETWEEN {win_n - 1} PRECEDING AND CURRENT ROW)) / 1e9, 2) AS roll_val_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.is_vn30 = TRUE) SELECT ticker, trade_date, roll_val_bn FROM roll WHERE EXTRACT(YEAR FROM trade_date) = {yr} ORDER BY roll_val_bn DESC, ticker ASC LIMIT {k}",
                )); seq += 1

                cands.append(_make_row(
                    seq, "rolling_window", "window_and_qualify",
                    f"Tính tổng dòng tiền khối ngoại lũy kế trượt {win_n} phiên (tỷ đồng) và liệt kê top {k} phiên mua ròng trượt cao nhất năm {yr}.",
                    f"Dùng SUM(foreign_net_val_vnd) OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN {win_n - 1} PRECEDING AND CURRENT ROW) trong CTE, rồi lọc năm {yr} ở ngoài CTE và LIMIT {k}.",
                    f"WITH froll AS (SELECT ticker, trade_date, ROUND((SUM(foreign_net_val_vnd) OVER (PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN {win_n - 1} PRECEDING AND CURRENT ROW)) / 1e9, 2) AS fnet_roll_bn FROM daily_prices) SELECT ticker, trade_date, fnet_roll_bn FROM froll WHERE EXTRACT(YEAR FROM trade_date) = {yr} ORDER BY fnet_roll_bn DESC, ticker ASC LIMIT {k}",
                )); seq += 1

    for lag_d in (3, 5, 10):
        for yr in (2024, 2025):
            for ev in ("E1", "E2"):
                cands.append(_make_row(
                    seq, "rolling_window", "window_and_qualify",
                    f"Đo biến động giá đóng cửa (%) trong {lag_d} phiên sau ngày GDKHQ (ex_date) đối với các sự kiện {ev} năm {yr}, liệt kê top 8 mức tăng cao nhất.",
                    f"Tính LEAD(close, {lag_d}) OVER (PARTITION BY ticker ORDER BY trade_date) trên daily_prices, join với corporate_actions (event_code = '{ev}') tại dp.trade_date = ca.ex_date trong năm {yr}, tính ROUND(((lead_close - close) / close) * 100.0, 2) và LIMIT 8.",
                    f"WITH px AS (SELECT ticker, trade_date, close, LEAD(close, {lag_d}) OVER (PARTITION BY ticker ORDER BY trade_date) AS close_after FROM daily_prices) SELECT ca.ticker, ca.ex_date, ROUND(((px.close_after - px.close) / px.close) * 100.0, 2) AS post_ret_pct FROM corporate_actions ca JOIN px ON ca.ticker = px.ticker AND ca.ex_date = px.trade_date WHERE ca.event_code = '{ev}' AND EXTRACT(YEAR FROM ca.ex_date) = {yr} AND px.close_after IS NOT NULL ORDER BY post_ret_pct DESC, ca.ticker ASC LIMIT 8",
                )); seq += 1

    for yr in (2023, 2024, 2025):
        for sec in sectors[:6]:
            cands.append(_make_row(
                seq, "rolling_window", "window_and_qualify",
                f"Tính độ lệch chuẩn biến động giá ngày (pct_change) và lợi suất bình quân ngày theo từng mã thuộc ngành '{sec}' trong năm {yr}.",
                f"Join daily_prices với issuers lọc sector = '{sec}' và năm {yr}, dùng STDDEV(pct_change) và AVG(pct_change) cùng ROUND(..., 2) (lưu ý DuckDB dùng STDDEV chứ không phải STDEV).",
                f"SELECT dp.ticker, ROUND(STDDEV(dp.pct_change), 2) AS vol_pct, ROUND(AVG(dp.pct_change), 2) AS avg_ret_pct FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.sector = '{sec}' AND EXTRACT(YEAR FROM dp.trade_date) = {yr} GROUP BY dp.ticker ORDER BY vol_pct DESC",
            )); seq += 1

    # 4. gaps_and_islands (exact rn_all - rn_group!)
    streak_specs = [
        ("tăng trần liên tiếp", "is_ceiling = TRUE"),
        ("giảm sàn liên tiếp", "is_floor = TRUE"),
        ("khối ngoại mua ròng liên tiếp", "foreign_net_val_vnd > 0"),
        ("khối ngoại bán ròng liên tiếp", "foreign_net_val_vnd < 0"),
        ("tăng giá liên tiếp (pct_change > 0)", "pct_change > 0"),
    ]
    for desc_vn, cond in streak_specs:
        for yr in (2023, 2024, 2025):
            for k in (5, 8):
                cands.append(_make_row(
                    seq, "gaps_and_islands", "window_and_qualify",
                    f"Tìm top {k} chuỗi phiên {desc_vn} dài nhất trong năm {yr}, hiển thị mã cổ phiếu, ngày bắt đầu, ngày kết thúc và độ dài chuỗi.",
                    f"Áp dụng thuật toán gaps-and-islands chuẩn: đánh dấu flag = ({cond}), tính ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY trade_date) trừ ROW_NUMBER() OVER (PARTITION BY ticker, flag ORDER BY trade_date) AS grp, lọc flag = TRUE rồi GROUP BY ticker, grp lấy MIN(trade_date), MAX(trade_date) và COUNT(*).",
                    f"WITH tagged AS (SELECT ticker, trade_date, ({cond}) AS flag, ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY trade_date) - ROW_NUMBER() OVER (PARTITION BY ticker, ({cond}) ORDER BY trade_date) AS grp FROM daily_prices WHERE EXTRACT(YEAR FROM trade_date) = {yr}) SELECT ticker, MIN(trade_date) AS start_date, MAX(trade_date) AS end_date, COUNT(*) AS streak_len FROM tagged WHERE flag = TRUE GROUP BY ticker, grp ORDER BY streak_len DESC, ticker ASC, start_date ASC LIMIT {k}",
                )); seq += 1

            cands.append(_make_row(
                seq, "gaps_and_islands", "window_and_qualify",
                f"Tìm chuỗi phiên {desc_vn} dài nhất của mỗi cổ phiếu VN30 trong năm {yr} (chỉ lấy các chuỗi từ 2 phiên trở lên).",
                f"Dùng gaps-and-islands với CTE gắn nhãn nhóm grp = rn_all - rn_flag trong năm {yr} cho các mã is_vn30 = TRUE, nhóm theo ticker và grp với HAVING COUNT(*) >= 2, rồi QUALIFY ROW_NUMBER() lấy chuỗi dài nhất mỗi ticker.",
                f"WITH tagged AS (SELECT dp.ticker, dp.trade_date, ({cond}) AS flag, ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.trade_date) - ROW_NUMBER() OVER (PARTITION BY dp.ticker, ({cond}) ORDER BY dp.trade_date) AS grp FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.is_vn30 = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = {yr}) SELECT ticker, MIN(trade_date) AS start_date, MAX(trade_date) AS end_date, COUNT(*) AS streak_len FROM tagged WHERE flag = TRUE GROUP BY ticker, grp HAVING COUNT(*) >= 2 QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY COUNT(*) DESC, MIN(trade_date) ASC) = 1 ORDER BY streak_len DESC, ticker ASC",
            )); seq += 1

    # 5. max_drawdown (exact running peak OVER UNBOUNDED PRECEDING)
    for yr in (2023, 2024, 2025, 2026):
        for exch in ("HOSE", "HNX"):
            for k in (5, 10):
                cands.append(_make_row(
                    seq, "max_drawdown", "window_and_qualify",
                    f"Tính mức sụt giảm tối đa từ đỉnh (max drawdown %) của từng cổ phiếu trên sàn {exch} trong năm {yr}, liệt kê top {k} mã sụt giảm sâu nhất.",
                    f"Tính đỉnh lũy tiến running_peak = MAX(close) OVER (PARTITION BY dp.ticker ORDER BY dp.trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) trong năm {yr}, tính drawdown từng phiên (close - running_peak) / running_peak * 100.0, rồi lấy MIN và làm tròn 2 chữ số theo từng mã.",
                    f"WITH peaks AS (SELECT dp.ticker, dp.close, MAX(dp.close) OVER (PARTITION BY dp.ticker ORDER BY dp.trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_peak FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = '{exch}' AND EXTRACT(YEAR FROM dp.trade_date) = {yr}) SELECT ticker, ROUND(MIN(((close - running_peak) / running_peak) * 100.0), 2) AS max_drawdown_pct FROM peaks GROUP BY ticker ORDER BY max_drawdown_pct ASC, ticker ASC LIMIT {k}",
                )); seq += 1

        cands.append(_make_row(
            seq, "max_drawdown", "window_and_qualify",
            f"Tính mức sụt giảm tối đa từ đỉnh (max drawdown %) của toàn bộ các mã VN30 trong năm {yr}.",
            f"Dùng MAX(close) OVER (PARTITION BY dp.ticker ORDER BY dp.trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) cho nhóm is_vn30 = TRUE trong năm {yr}, sau đó GROUP BY dp.ticker lấy ROUND(MIN((close - peak) / peak * 100.0), 2).",
            f"WITH peaks AS (SELECT dp.ticker, dp.close, MAX(dp.close) OVER (PARTITION BY dp.ticker ORDER BY dp.trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_peak FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.is_vn30 = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = {yr}) SELECT ticker, ROUND(MIN(((close - running_peak) / running_peak) * 100.0), 2) AS max_drawdown_pct FROM peaks GROUP BY ticker ORDER BY max_drawdown_pct ASC, ticker ASC",
        )); seq += 1

    # 6. ttm_and_growth (exact ROWS BETWEEN 3 PRECEDING + LAG YoY/QoQ BEFORE filtering year)
    for yr in (2024, 2025):
        for k in (5, 10):
            cands.append(_make_row(
                seq, "ttm_and_growth", "window_and_qualify",
                f"Tính tổng lợi nhuận sau thuế 4 quý gần nhất (TTM, tỷ đồng) tại từng quý của các mã VN30, sau đó tìm top {k} mã có LNST TTM cao nhất tại quý 4 năm {yr}.",
                f"Tính SUM(net_income_bn) OVER (PARTITION BY ticker ORDER BY fiscal_year, fiscal_quarter ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) trong CTE (cộng đúng 4 quý = 3 PRECEDING, kiểm tra q_cnt = 4) rồi mới lọc is_vn30 = TRUE, năm {yr}, quý 4.",
                f"WITH ttm AS (SELECT f.ticker, f.fiscal_year, f.fiscal_quarter, ROUND(SUM(f.net_income_bn) OVER (PARTITION BY f.ticker ORDER BY f.fiscal_year, f.fiscal_quarter ROWS BETWEEN 3 PRECEDING AND CURRENT ROW), 2) AS ttm_ni_bn, COUNT(*) OVER (PARTITION BY f.ticker ORDER BY f.fiscal_year, f.fiscal_quarter ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS q_cnt FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.is_vn30 = TRUE) SELECT ticker, ttm_ni_bn FROM ttm WHERE fiscal_year = {yr} AND fiscal_quarter = 4 AND q_cnt = 4 ORDER BY ttm_ni_bn DESC LIMIT {k}",
            )); seq += 1

            cands.append(_make_row(
                seq, "ttm_and_growth", "window_and_qualify",
                f"Tính tốc độ tăng trưởng doanh thu cùng kỳ năm trước (YoY %) tại quý 4 năm {yr} cho các mã trên sàn HOSE, liệt kê top {k} mã tăng trưởng mạnh nhất.",
                f"Tính LAG(revenue_bn, 4) OVER (PARTITION BY ticker ORDER BY fiscal_year, fiscal_quarter) trong CTE trước khi lọc năm {yr} và quý 4, sau đó join issuers lọc HOSE và tính ROUND(((rev - prev_rev) / NULLIF(prev_rev, 0)) * 100.0, 2).",
                f"WITH yoy AS (SELECT ticker, fiscal_year, fiscal_quarter, revenue_bn, LAG(revenue_bn, 4) OVER (PARTITION BY ticker ORDER BY fiscal_year, fiscal_quarter) AS prev_rev_bn FROM financials_quarterly) SELECT y.ticker, ROUND(((y.revenue_bn - y.prev_rev_bn) / NULLIF(y.prev_rev_bn, 0)) * 100.0, 2) AS yoy_rev_pct FROM yoy y JOIN issuers i ON y.ticker = i.ticker WHERE i.exchange = 'HOSE' AND y.fiscal_year = {yr} AND y.fiscal_quarter = 4 AND y.prev_rev_bn IS NOT NULL ORDER BY yoy_rev_pct DESC LIMIT {k}",
            )); seq += 1

            cands.append(_make_row(
                seq, "ttm_and_growth", "window_and_qualify",
                f"Tính tốc độ tăng trưởng LNST theo quý liền trước (QoQ %) trong năm {yr} cho nhóm ngân hàng, lọc những quý tăng trưởng dương và xếp top {k}.",
                f"Dùng LAG(net_income_bn, 1) OVER (PARTITION BY ticker ORDER BY fiscal_year, fiscal_quarter) trong CTE rồi mới lọc fiscal_year = {yr} và sector = 'Ngân hàng'.",
                f"WITH qoq AS (SELECT f.ticker, f.fiscal_year, f.fiscal_quarter, f.net_income_bn, LAG(f.net_income_bn, 1) OVER (PARTITION BY f.ticker ORDER BY f.fiscal_year, f.fiscal_quarter) AS prev_ni FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.sector = 'Ngân hàng') SELECT ticker, fiscal_quarter, ROUND(((net_income_bn - prev_ni) / NULLIF(ABS(prev_ni), 0)) * 100.0, 2) AS qoq_ni_pct FROM qoq WHERE fiscal_year = {yr} AND prev_ni IS NOT NULL AND net_income_bn > prev_ni ORDER BY qoq_ni_pct DESC LIMIT {k}",
            )); seq += 1

    # 7. pit_asof_join (true DuckDB ASOF JOIN + PIT P/E + PIT mktcap + reporting lag + UTC hour)
    pit_dates = ["2024-06-28", "2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-30", "2026-03-31"]
    for dt in pit_dates:
        for roe_th in (12.0, 15.0, 18.0):
            for k in (5, 10):
                cands.append(_make_row(
                    seq, "pit_asof_join", "point_in_time_asof",
                    f"Tại ngày giao dịch {dt}, dùng ASOF JOIN point-in-time tìm top {k} cổ phiếu có ROE công bố gần nhất lớn hơn {roe_th}% và thanh khoản ngày đó cao nhất (tỷ đồng).",
                    f"Lấy các phiên tại trade_date = DATE '{dt}', thực hiện ASOF JOIN sang financials_quarterly với điều kiện p.ticker = f.ticker AND p.trade_date >= CAST(f.published_utc AS DATE) để khớp đúng BCTC đã công bố mới nhất, lọc f.roe > {roe_th} và LIMIT {k}.",
                    f"WITH px AS (SELECT ticker, trade_date, close, value_vnd FROM daily_prices WHERE trade_date = DATE '{dt}') SELECT px.ticker, ROUND(f.roe, 2) AS roe, ROUND(px.value_vnd / 1e9, 2) AS val_bn FROM px ASOF JOIN financials_quarterly f ON px.ticker = f.ticker AND px.trade_date >= CAST(f.published_utc AS DATE) WHERE f.roe > {roe_th} ORDER BY val_bn DESC LIMIT {k}",
                )); seq += 1

                cands.append(_make_row(
                    seq, "pit_asof_join", "point_in_time_asof",
                    f"Tính P/E point-in-time tại ngày {dt} (dựa trên giá đóng cửa * 1000 chia EPS đã công bố tại thời điểm đó) cho các mã có ROE > {roe_th}%, chọn top {k} mã P/E thấp nhất.",
                    f"Dùng ASOF JOIN trên daily_prices (trade_date = DATE '{dt}') và financials_quarterly theo p.trade_date >= CAST(f.published_utc AS DATE), tính ROUND((px.close * 1000.0) / NULLIF(f.eps, 0), 2) AS pit_pe, lọc f.roe > {roe_th} AND f.eps > 0, sắp xếp tăng dần LIMIT {k}.",
                    f"WITH px AS (SELECT ticker, trade_date, close FROM daily_prices WHERE trade_date = DATE '{dt}') SELECT px.ticker, ROUND((px.close * 1000.0) / NULLIF(f.eps, 0), 2) AS pit_pe, ROUND(f.roe, 2) AS roe FROM px ASOF JOIN financials_quarterly f ON px.ticker = f.ticker AND px.trade_date >= CAST(f.published_utc AS DATE) WHERE f.roe > {roe_th} AND f.eps > 0 ORDER BY pit_pe ASC LIMIT {k}",
                )); seq += 1

        for exch in ("HOSE", "HNX"):
            cands.append(_make_row(
                seq, "pit_asof_join", "point_in_time_asof",
                f"Tại ngày {dt} trên sàn {exch}, tính vốn hóa thị trường (tỷ đồng) và ghép ASOF JOIN với P/B đã công bố tại thời điểm đó, liệt kê top 8 mã vốn hóa lớn nhất.",
                f"Join daily_prices (trade_date = DATE '{dt}') với issuers lọc exchange = '{exch}', sau đó ASOF JOIN financials_quarterly theo px.trade_date >= CAST(f.published_utc AS DATE), tính vốn hóa (listed_shares * close * 1000.0) / 1e9.",
                f"WITH px AS (SELECT dp.ticker, dp.trade_date, dp.close, i.listed_shares FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE dp.trade_date = DATE '{dt}' AND i.exchange = '{exch}') SELECT px.ticker, ROUND((px.listed_shares * px.close * 1000.0) / 1e9, 2) AS mkt_cap_bn, ROUND(f.pb, 2) AS pit_pb FROM px ASOF JOIN financials_quarterly f ON px.ticker = f.ticker AND px.trade_date >= CAST(f.published_utc AS DATE) ORDER BY mkt_cap_bn DESC LIMIT 8",
            )); seq += 1

    for yr in (2023, 2024, 2025):
        for ev in ("E1", "E4"):
            cands.append(_make_row(
                seq, "pit_asof_join", "point_in_time_asof",
                f"Ghép point-in-time mỗi thông báo sự kiện {ev} trong năm {yr} với BCTC gần nhất đã công bố trước hoặc đúng ngày thông báo (ASOF JOIN) để tính ROE trung bình.",
                f"Lọc corporate_actions theo event_code = '{ev}' và năm {yr}, ASOF JOIN financials_quarterly với ca.announced_date >= CAST(f.published_utc AS DATE), rồi nhóm theo ca.exchange lấy ROUND(AVG(f.roe), 2).",
                f"WITH ev AS (SELECT ticker, exchange, announced_date FROM corporate_actions WHERE event_code = '{ev}' AND EXTRACT(YEAR FROM announced_date) = {yr}) SELECT ev.exchange, COUNT(*) AS n_matched, ROUND(AVG(f.roe), 2) AS avg_pit_roe FROM ev ASOF JOIN financials_quarterly f ON ev.ticker = f.ticker AND ev.announced_date >= CAST(f.published_utc AS DATE) GROUP BY ev.exchange ORDER BY ev.exchange ASC",
            )); seq += 1

        cands.append(_make_row(
            seq, "pit_asof_join", "point_in_time_asof",
            f"Với các bài công bố VSDC trong năm {yr}, dùng ASOF JOIN theo timestamp posted_utc >= published_utc để gắn ROE đã công bố tại đúng thời điểm đăng tin, tính top 10 mã có ROE cao nhất.",
            f"Lọc disclosures với source = 'VSDC' và năm {yr}, thực hiện ASOF JOIN sang financials_quarterly trên điều kiện d.ticker = f.ticker AND d.posted_utc >= f.published_utc, nhóm theo d.ticker lấy MAX(f.roe) LIMIT 10.",
            f"WITH d AS (SELECT ticker, posted_utc FROM disclosures WHERE source = 'VSDC' AND EXTRACT(YEAR FROM trade_date) = {yr}) SELECT d.ticker, ROUND(MAX(f.roe), 2) AS max_pit_roe, COUNT(*) AS n_notices FROM d ASOF JOIN financials_quarterly f ON d.ticker = f.ticker AND d.posted_utc >= f.published_utc GROUP BY d.ticker ORDER BY max_pit_roe DESC LIMIT 10",
        )); seq += 1

        cands.append(_make_row(
            seq, "pit_asof_join", "point_in_time_asof",
            f"Tính độ trễ công bố báo cáo tài chính trung bình (số ngày từ period_end đến published_utc) trong năm {yr} theo từng nhóm ngành.",
            f"Join financials_quarterly với issuers lọc fiscal_year = {yr}, dùng DATEDIFF('day', period_end, CAST(published_utc AS DATE)) và ROUND(AVG(...), 2) nhóm theo sector.",
            f"SELECT i.sector, ROUND(AVG(DATEDIFF('day', f.period_end, CAST(f.published_utc AS DATE))), 2) AS avg_delay_days FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE f.fiscal_year = {yr} GROUP BY i.sector ORDER BY avg_delay_days DESC",
        )); seq += 1

        cands.append(_make_row(
            seq, "pit_asof_join", "point_in_time_asof",
            f"Đếm số bài công bố thông tin đăng ngoài giờ (từ 10:00 UTC trở đi, tương đương sau 17:00 giờ Việt Nam) trên từng sàn trong năm {yr}.",
            f"Lọc disclosures trong năm {yr} với EXTRACT(HOUR FROM posted_utc) >= 10 (posted_utc lưu theo UTC nên 17h VN = 10h UTC), GROUP BY exchange.",
            f"SELECT exchange, COUNT(*) AS after_hours_count FROM disclosures WHERE EXTRACT(YEAR FROM trade_date) = {yr} AND EXTRACT(HOUR FROM posted_utc) >= 10 GROUP BY exchange ORDER BY after_hours_count DESC",
        )); seq += 1

    # 8. error_repair (deliberately broken DuckDB queries executed live for real tracebacks)
    repair_specs = [
        (
            "Tìm LNST TTM 4 quý gần nhất tại Q4/2025 cho các mã VN30 (sửa lỗi window sai số quý hoặc sai cú pháp).",
            "WITH ttm AS (SELECT f.ticker, f.fiscal_year, f.fiscal_quarter, SUM(f.net_income_bn) OVER (PARTITION BY f.ticker ORDER BY f.fiscal_year, f.fiscal_quarter ROWS BETWEEN CURRENT ROW AND 3 PRECEDING) AS ttm_ni FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.is_vn30 = TRUE) SELECT ticker, ROUND(ttm_ni, 2) AS ttm_ni FROM ttm WHERE fiscal_year = 2025 AND fiscal_quarter = 4 ORDER BY ttm_ni DESC LIMIT 5",
            "WITH ttm AS (SELECT f.ticker, f.fiscal_year, f.fiscal_quarter, SUM(f.net_income_bn) OVER (PARTITION BY f.ticker ORDER BY f.fiscal_year, f.fiscal_quarter ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS ttm_ni FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.is_vn30 = TRUE) SELECT ticker, ROUND(ttm_ni, 2) AS ttm_ni FROM ttm WHERE fiscal_year = 2025 AND fiscal_quarter = 4 ORDER BY ttm_ni DESC LIMIT 5",
            "Sửa hướng frame window thành ROWS BETWEEN 3 PRECEDING AND CURRENT ROW (trước tới hiện tại).",
        ),
        (
            "Ghép ASOF JOIN giá đóng cửa ngày 2025-06-30 với ROE đã công bố gần nhất (top 8 thanh khoản).",
            "SELECT px.ticker, ROUND(f.roe, 2) AS roe FROM daily_prices px ASOF JOIN financials_quarterly f ON px.ticker = f.ticker AND px.trade_date = CAST(f.published_utc AS DATE) WHERE px.trade_date = DATE '2025-06-30' ORDER BY px.value_vnd DESC LIMIT 8",
            "WITH px AS (SELECT ticker, trade_date, value_vnd FROM daily_prices WHERE trade_date = DATE '2025-06-30') SELECT px.ticker, ROUND(f.roe, 2) AS roe FROM px ASOF JOIN financials_quarterly f ON px.ticker = f.ticker AND px.trade_date >= CAST(f.published_utc AS DATE) ORDER BY px.value_vnd DESC LIMIT 8",
            "ASOF JOIN trong DuckDB bắt buộc điều kiện bất đẳng thức (>=) chứ không dùng (=).",
        ),
        (
            "Tính độ lệch chuẩn pct_change năm 2025 của từng mã VN30 (top 10 biến động lớn nhất).",
            "SELECT dp.ticker, ROUND(STDEV(dp.pct_change), 2) AS vol_pct FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.is_vn30 = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = 2025 GROUP BY dp.ticker ORDER BY vol_pct DESC LIMIT 10",
            "SELECT dp.ticker, ROUND(STDDEV(dp.pct_change), 2) AS vol_pct FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.is_vn30 = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = 2025 GROUP BY dp.ticker ORDER BY vol_pct DESC LIMIT 10",
            "DuckDB dùng hàm STDDEV thay cho STDEV.",
        ),
        (
            "Lấy phiên giao dịch có thanh khoản lớn nhất của mỗi mã trên sàn HNX trong năm 2025.",
            "SELECT dp.ticker, dp.trade_date, ROUND(dp.value_vnd / 1e9, 2) AS val_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = 'HNX' AND EXTRACT(YEAR FROM dp.trade_date) = 2025 AND ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.value_vnd DESC) = 1 ORDER BY val_bn DESC",
            "SELECT dp.ticker, dp.trade_date, ROUND(dp.value_vnd / 1e9, 2) AS val_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = 'HNX' AND EXTRACT(YEAR FROM dp.trade_date) = 2025 QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.value_vnd DESC) = 1 ORDER BY val_bn DESC",
            "Hàm window không được đặt trong WHERE; chuyển sang mệnh đề QUALIFY của DuckDB.",
        ),
        (
            "Đếm số sự kiện cổ tức tiền mặt E1 theo ngành trong năm 2024.",
            "SELECT i.sector, COUNT(*) AS n_events FROM corporate_actions ca JOIN issuers i ON ca.ticker = i.ticker WHERE ca.event_code = 'E1' AND EXTRACT(YEAR FROM ca.announced_date) = 2024 ORDER BY n_events DESC",
            "SELECT i.sector, COUNT(*) AS n_events FROM corporate_actions ca JOIN issuers i ON ca.ticker = i.ticker WHERE ca.event_code = 'E1' AND EXTRACT(YEAR FROM ca.announced_date) = 2024 GROUP BY i.sector ORDER BY n_events DESC",
            "Thiếu GROUP BY i.sector khi select cột nhóm cùng hàm tổng hợp COUNT(*).",
        ),
        (
            "Lọc các bài công bố thông tin của FPT trong năm 2025 (lỗi sai định dạng DATE literal).",
            "SELECT disclosure_id, posted_utc, title FROM disclosures WHERE ticker = 'FPT' AND trade_date >= DATE '01/01/2025' AND trade_date <= DATE '31/12/2025' ORDER BY posted_utc DESC LIMIT 10",
            "SELECT disclosure_id, posted_utc, title FROM disclosures WHERE ticker = 'FPT' AND trade_date BETWEEN DATE '2025-01-01' AND DATE '2025-12-31' ORDER BY posted_utc DESC LIMIT 10",
            "Đổi DATE literal về chuẩn ISO YYYY-MM-DD.",
        ),
        (
            "Tính tổng giá trị giao dịch (tỷ đồng) năm 2024 của các ngành có từ 500 phiên giao dịch trở lên.",
            "SELECT i.sector, ROUND(SUM(dp.value_vnd) / 1e9, 2) AS val_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE EXTRACT(YEAR FROM dp.trade_date) = 2024 AND COUNT(*) >= 500 GROUP BY i.sector ORDER BY val_bn DESC",
            "SELECT i.sector, ROUND(SUM(dp.value_vnd) / 1e9, 2) AS val_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE EXTRACT(YEAR FROM dp.trade_date) = 2024 GROUP BY i.sector HAVING COUNT(*) >= 500 ORDER BY val_bn DESC",
            "Điều kiện COUNT(*) >= 500 phải đặt ở HAVING sau GROUP BY chứ không đặt trong WHERE.",
        ),
        (
            "Xem tên cột doanh thu và tài sản quý 1/2025 của top 5 mã ngành Ngân hàng.",
            "SELECT f.ticker, f.revenue, f.total_assets FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.sector = 'Ngân hàng' AND f.fiscal_year = 2025 AND f.fiscal_quarter = 1 ORDER BY f.total_assets DESC LIMIT 5",
            "SELECT f.ticker, f.revenue_bn, f.total_assets_bn FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.sector = 'Ngân hàng' AND f.fiscal_year = 2025 AND f.fiscal_quarter = 1 ORDER BY f.total_assets_bn DESC LIMIT 5",
            "Đổi tên cột sai về đúng schema financials_quarterly: revenue_bn và total_assets_bn.",
        ),
        (
            "Tìm các phiên tăng trần của cổ phiếu trên HOSE trong năm 2025 có tổng thanh khoản (tỷ đồng) lớn nhất (top 5).",
            "SELECT dp.ticker, COUNT(*) AS n_ceil, ROUND(SUM(dp.value_vnd) / 1e9, 2) AS val_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = 'HOSE' AND dp.is_ceiling = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = 2025 GROUP BY dp.ticker, COUNT(*) ORDER BY val_bn DESC LIMIT 5",
            "SELECT dp.ticker, COUNT(*) AS n_ceil, ROUND(SUM(dp.value_vnd) / 1e9, 2) AS val_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = 'HOSE' AND dp.is_ceiling = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = 2025 GROUP BY dp.ticker ORDER BY val_bn DESC LIMIT 5",
            "Loại bỏ COUNT(*) khỏi mệnh đề GROUP BY vì GROUP BY không được chứa hàm tổng hợp.",
        ),
        (
            "Liệt kê 5 công ty có tổng tài sản lớn nhất năm 2025 kèm tên công ty (sửa lỗi cột name không tồn tại trong issuers).",
            "SELECT i.ticker, i.name, ROUND(MAX(f.total_assets_bn), 2) AS max_assets FROM issuers i JOIN financials_quarterly f ON i.ticker = f.ticker WHERE f.fiscal_year = 2025 GROUP BY i.ticker, i.name ORDER BY max_assets DESC LIMIT 5",
            "SELECT i.ticker, i.sector, ROUND(MAX(f.total_assets_bn), 2) AS max_assets FROM issuers i JOIN financials_quarterly f ON i.ticker = f.ticker WHERE f.fiscal_year = 2025 GROUP BY i.ticker, i.sector ORDER BY max_assets DESC LIMIT 5",
            "Bảng issuers không có cột name, thay bằng ticker và sector.",
        ),
    ]
    for q_rep, bad_sql, good_sql, rs_rep in repair_specs:
        ex_bad = execute_duckdb_readonly(primary_db, bad_sql, timeout_s=2.0)
        if ex_bad["ok"] or not ex_bad["error"]:
            continue
        cands.append(_make_row(
            seq, "error_repair", "error_repair_synthetic",
            q_rep, rs_rep, good_sql,
            broken_sql=bad_sql, error_traceback=str(ex_bad["error"]),
        )); seq += 1

    # Generate 24 more error_repair variations across years/exchanges using live DuckDB error capture
    for yr in (2023, 2024, 2025):
        for exch in ("HOSE", "HNX"):
            bad1 = f"SELECT dp.ticker, ROUND(STDEV(dp.pct_change), 2) AS vol_pct FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = '{exch}' AND EXTRACT(YEAR FROM dp.trade_date) = {yr} GROUP BY dp.ticker ORDER BY vol_pct DESC LIMIT 6"
            good1 = bad1.replace("STDEV(", "STDDEV(")
            ex1 = execute_duckdb_readonly(primary_db, bad1, timeout_s=2.0)
            if not ex1["ok"] and ex1["error"]:
                cands.append(_make_row(
                    seq, "error_repair", "error_repair_synthetic",
                    f"Sửa lỗi hàm tính độ lệch chuẩn biến động giá năm {yr} trên sàn {exch} (top 6).",
                    "DuckDB dùng STDDEV() thay cho STDEV().",
                    good1, broken_sql=bad1, error_traceback=str(ex1["error"]),
                )); seq += 1

            bad2 = f"SELECT dp.ticker, dp.trade_date, ROUND(dp.value_vnd / 1e9, 2) AS val_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = '{exch}' AND EXTRACT(YEAR FROM dp.trade_date) = {yr} AND ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.value_vnd DESC) = 1 LIMIT 8"
            good2 = f"SELECT dp.ticker, dp.trade_date, ROUND(dp.value_vnd / 1e9, 2) AS val_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = '{exch}' AND EXTRACT(YEAR FROM dp.trade_date) = {yr} QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.value_vnd DESC) = 1 ORDER BY val_bn DESC LIMIT 8"
            ex2 = execute_duckdb_readonly(primary_db, bad2, timeout_s=2.0)
            if not ex2["ok"] and ex2["error"]:
                cands.append(_make_row(
                    seq, "error_repair", "error_repair_synthetic",
                    f"Sửa lỗi đặt ROW_NUMBER() trong WHERE khi lọc top thanh khoản trên {exch} năm {yr}.",
                    "Chuyển lọc hàm window ROW_NUMBER() sang mệnh đề QUALIFY của DuckDB.",
                    good2, broken_sql=bad2, error_traceback=str(ex2["error"]),
                )); seq += 1

    # 9. unanswerable abstention examples (diverse Vietnamese market metrics absent from 5 tables)
    unans_list = [
        ("Tính tỷ lệ nợ vay ký quỹ (margin debt / vốn chủ sở hữu) của các công ty chứng khoán năm 2025.", "Schema 5 bảng không có cột dư nợ margin (margin_debt)."),
        ("Liệt kê tỷ trọng sở hữu cổ phiếu của cổ đông nội bộ và ban điều hành tại FPT năm 2024.", "Schema không có bảng cơ cấu cổ đông nội bộ hay tỷ lệ sở hữu."),
        ("Cho biết điểm số chỉ số VN-Index đóng cửa vào ngày cuối cùng của năm 2025.", "Schema chỉ lưu giá từng mã cổ phiếu trong daily_prices, không có chuỗi chỉ số VN-Index."),
        ("Thống kê số lượng hợp đồng phái sinh VN30F1M khớp lệnh trong quý 4/2025.", "Schema không có dữ liệu hợp đồng tương lai / chứng khoán phái sinh."),
        ("Tính biên EBITDA (EBITDA margin %) của VNM và SAB trong năm 2024.", "Bảng financials_quarterly không có cột EBITDA, khấu hao hay chi phí lãi vay."),
        ("Liệt kê tên công ty kiểm toán đã soát xét BCTC bán niên 2025 của nhóm ngân hàng.", "Schema không lưu tên đơn vị kiểm toán hay ý kiến kiểm toán."),
        ("Tính chênh lệch giá đặt mua tốt nhất và đặt bán tốt nhất (bid-ask spread) tại phiên 2025-05-15.", "Bảng daily_prices chỉ có dữ liệu OHLCV cuối ngày, không có dữ liệu sổ lệnh (order book)."),
        ("Cho biết lãi suất điều hành của Ngân hàng Nhà nước và tỷ giá USD/VND bình quân năm 2025.", "Schema không chứa dữ liệu vĩ mô (lãi suất, tỷ giá, CPI)."),
        ("Thống kê giá trị mua ròng trái phiếu doanh nghiệp phát hành riêng lẻ trong năm 2024.", "Schema chỉ theo dõi cổ phiếu (issuers, daily_prices, corporate_actions), không có bảng trái phiếu."),
        ("Tính tỷ lệ cổ phần sở hữu nước ngoài tối đa còn lại (room ngoại còn hở %) của MWG hiện tại.", "Schema chỉ có dòng tiền khối ngoại daily_prices.foreign_net_val_vnd, không có room ngoại hay tỷ lệ sở hữu nước ngoài."),
        ("Liệt kê top 5 quỹ ETF ngoại nắm giữ nhiều cổ phiếu HPG nhất tại quý 3/2025.", "Schema không có dữ liệu danh mục nắm giữ của từng quỹ ETF."),
        ("Tính chi phí dự phòng rủi ro tín dụng và tỷ lệ nợ xấu NPL (%) của VCB và MBB năm 2024.", "Bảng financials_quarterly không có chỉ tiêu nợ xấu NPL hay dự phòng rủi ro ngân hàng."),
        ("So sánh khối lượng đặt lệnh ATC với tổng khối lượng khớp lệnh cả ngày của VIC năm 2025.", "Schema không phân tách khối lượng khớp theo phiên ATO/liên tục/ATC."),
        ("Cho biết giá dầu thô Brent và giá thép HRC ảnh hưởng thế nào đến biên lãi gộp HPG năm 2024.", "Schema không có giá hàng hóa thế giới (Brent, HRC) hay lợi nhuận gộp."),
        ("Liệt kê danh sách thành viên Hội đồng quản trị thay đổi tại các kỳ ĐHĐCĐ năm 2025.", "Bảng disclosures chỉ có tiêu đề tin, không có bảng nhân sự hay danh sách HĐQT."),
        ("Tính tỷ lệ chi trả cổ tức bằng tiền trên dòng tiền tự do (FCF payout ratio) năm 2024.", "Bảng financials_quarterly không có báo cáo lưu chuyển tiền tệ hay dòng tiền tự do FCF."),
        ("Cho biết số tài khoản chứng khoán mở mới của nhà đầu tư cá nhân trong nước theo từng tháng năm 2025.", "Schema không có dữ liệu số lượng tài khoản chứng khoán mở mới."),
        ("Tính hệ số Beta 250 phiên của cổ phiếu SSI so với rổ HNX-Index.", "Schema không có chuỗi chỉ số HNX-Index hay VN-Index để tính Beta thị trường."),
    ]
    for q_u, reason_u in unans_list:
        cands.append(_make_row(
            seq, "unanswerable", "unanswerable_abstention",
            q_u, reason_u, f"-- UNANSWERABLE: {reason_u}",
            is_unanswerable=True,
        )); seq += 1

    return cands


def build_v2_dataset(
    project_root: pathlib.Path,
    *,
    primary_db: pathlib.Path | None = None,
    fuzz_db: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Detox v1 teacher rows via AST + build certified v2 train_sft_v2.jsonl and train_grpo_v2.jsonl."""
    p_db = primary_db or (project_root / "data" / "vn_quant_primary.duckdb")
    f_db = fuzz_db or (project_root / "data" / "vn_quant_fuzz.duckdb")
    eval_path = project_root / "data" / "eval_locked_100.jsonl"
    v1_sft_path = project_root / "artifacts" / "data" / "train_sft.jsonl"

    eval_items = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_q_sets = [(it["question"].strip().lower(), _ngram3(it["question"])) for it in eval_items]

    detox_stats: Counter[str] = Counter()
    kept_v1: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    max_j_overall = 0.0

    if v1_sft_path.is_file():
        v1_rows = [json.loads(ln) for ln in v1_sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for r in v1_rows:
            qn = str(r.get("question", "")).strip().lower()
            if qn in seen_q:
                detox_stats["duplicate_v1"] += 1
                continue
            ok, reason, max_j = _detox_v1_row(r, p_db, f_db, eval_q_sets)
            detox_stats[reason] += 1
            if not ok:
                continue
            seen_q.add(qn)
            max_j_overall = max(max_j_overall, max_j)
            r_clean = dict(r)
            r_clean["family"] = f"v1_{r.get('category', 'clean')}"
            r_clean["source"] = "detoxed_v1"
            kept_v1.append(r_clean)

    # Certified v2 additions
    cands = _generate_certified_candidates(p_db)
    kept_v2: list[dict[str, Any]] = []
    v2_rejects: Counter[str] = Counter()
    for row in cands:
        qn = row["question"].strip().lower()
        if qn in seen_q:
            v2_rejects["duplicate"] += 1
            continue
        max_j = _max_jaccard_vs_eval(row["question"], eval_q_sets)
        if max_j >= 0.55:
            v2_rejects["leakage"] += 1
            continue
        try:
            sc = score_duckdb_completion(
                row["assistant_completion"],
                row["gold_sql"],
                p_db,
                f_db,
                question=row["question"],
                is_unanswerable=row["is_unanswerable"],
                timeout_s=2.0,
            )
        except Exception as exc:
            v2_rejects[f"verify_exc:{type(exc).__name__}"] += 1
            continue
        if sc["reward"] < 1.99 or not sc["exact_match"]:
            v2_rejects[f"verify_fail:{sc['error_tag']}"] += 1
            continue
        seen_q.add(qn)
        max_j_overall = max(max_j_overall, max_j)
        kept_v2.append(row)

    all_sft = kept_v1 + kept_v2
    rng = random.Random(20261205)
    rng.shuffle(all_sft)

    # GRPO v2 focuses on analytical / ASOF / repair / abstention + balanced multi-table slice
    hard_cats = {"window_and_qualify", "point_in_time_asof", "error_repair_synthetic", "unanswerable_abstention"}
    grpo_hard = [r for r in all_sft if r.get("category") in hard_cats]
    grpo_multi = [r for r in all_sft if r.get("category") == "multi_table_agg"]
    all_grpo = grpo_hard + grpo_multi[:180]
    rng.shuffle(all_grpo)

    out_sft = project_root / "data" / "train_sft_v2.jsonl"
    out_grpo = project_root / "data" / "train_grpo_v2.jsonl"
    out_audit = project_root / "data" / "v2_dataset_audit.json"

    out_sft.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_sft) + "\n", encoding="utf-8")
    out_grpo.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_grpo) + "\n", encoding="utf-8")

    audit = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "v1_detox_counts": dict(detox_stats.most_common()),
        "v1_kept_total": len(kept_v1),
        "v2_certified_added": len(kept_v2),
        "v2_candidate_rejects": dict(v2_rejects.most_common()),
        "train_sft_v2_total": len(all_sft),
        "train_grpo_v2_total": len(all_grpo),
        "sft_v2_by_category": dict(Counter(r["category"] for r in all_sft)),
        "grpo_v2_by_category": dict(Counter(r["category"] for r in all_grpo)),
        "v2_certified_by_family": dict(Counter(r["family"] for r in kept_v2)),
        "max_3gram_jaccard_vs_eval_locked_100": round(max_j_overall, 4),
    }
    out_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build AST-detoxed & certified ViFinSQL v2 datasets")
    ap.add_argument("--project-root", default=str(pathlib.Path(__file__).resolve().parents[2]))
    args = ap.parse_args()
    audit = build_v2_dataset(pathlib.Path(args.project_root))
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
