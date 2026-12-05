"""DuckDB warehouse DDL, Vietnamese financial glossary, and schema formatting."""

from __future__ import annotations

import pathlib
from typing import Any
import duckdb

_CANONICAL_TABLES: tuple[str, ...] = (
    "issuers",
    "disclosures",
    "corporate_actions",
    "daily_prices",
    "financials_quarterly",
)
_SYNTHETIC_TABLES: set[str] = {"daily_prices", "financials_quarterly"}

SCHEMA_DDL = """\
CREATE TABLE issuers (
    ticker VARCHAR PRIMARY KEY,          -- 3-char stock ticker, e.g. 'FPT', 'VCB', 'HPG'
    exchange VARCHAR NOT NULL,           -- 'HOSE' or 'HNX'
    sector VARCHAR NOT NULL,             -- Vietnamese sector, e.g. 'Ngân hàng', 'Bất động sản', 'Công nghệ', 'Thép', 'Chứng khoán', 'Bán lẻ', 'Năng lượng', 'Sản xuất'
    is_vn30 BOOLEAN NOT NULL,            -- TRUE if constituent of VN30 index
    listed_shares BIGINT NOT NULL        -- Total listed shares
);

CREATE TABLE disclosures (
    disclosure_id BIGINT PRIMARY KEY,
    ticker VARCHAR NOT NULL,             -- 3-char stock ticker
    exchange VARCHAR NOT NULL,           -- 'HOSE' or 'HNX'
    source VARCHAR NOT NULL,             -- 'HOSE', 'HNX', or 'VSDC'
    posted_utc TIMESTAMP NOT NULL,       -- Exact UTC publication timestamp (point-in-time)
    trade_date DATE NOT NULL,            -- Local publication date (YYYY-MM-DD)
    title VARCHAR NOT NULL,              -- Vietnamese disclosure headline
    has_e1 BOOLEAN NOT NULL,             -- Cash dividend tag
    has_e2 BOOLEAN NOT NULL,             -- Stock dividend / bonus shares tag
    has_e4 BOOLEAN NOT NULL              -- Rights issue / additional offering tag
);

CREATE TABLE corporate_actions (
    action_id BIGINT PRIMARY KEY,
    ticker VARCHAR NOT NULL,             -- 3-char stock ticker
    exchange VARCHAR NOT NULL,           -- 'HOSE' or 'HNX'
    event_code VARCHAR NOT NULL,         -- 'E1' (cash dividend), 'E2' (stock dividend/bonus), 'E4' (rights issue)
    announced_date DATE NOT NULL,        -- Date VSDC posted notice (point-in-time)
    ex_date DATE NOT NULL,               -- Ex-rights / ex-dividend trading date (ngày GDKHQ)
    record_date DATE NOT NULL,           -- Final registration date (ngày ĐKCC)
    cash_div_vnd DOUBLE,                 -- Cash dividend VND per share (E1 only, NULL otherwise)
    stock_div_ratio DOUBLE,              -- New shares per 1 existing share, e.g. 0.15 for 15% (E2/E4, NULL for E1)
    offer_price_vnd DOUBLE,              -- Subscription price VND per new share (E4 only, NULL otherwise)
    title VARCHAR NOT NULL
);

CREATE TABLE daily_prices (
    ticker VARCHAR NOT NULL,
    trade_date DATE NOT NULL,            -- Trading session date (YYYY-MM-DD)
    open DOUBLE NOT NULL,                -- Open price (thousand VND, e.g. 85.5 = 85,500 VND)
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,               -- Close price (thousand VND)
    volume BIGINT NOT NULL,              -- Matched share volume
    value_vnd DOUBLE NOT NULL,           -- Trading value / liquidity in VND (thanh khoản)
    pct_change DOUBLE NOT NULL,          -- Daily return in percent, e.g. 6.95 for +6.95%
    is_ceiling BOOLEAN NOT NULL,         -- TRUE if hit daily ceiling (tăng trần: HOSE ~+7%, HNX ~+10%)
    is_floor BOOLEAN NOT NULL,           -- TRUE if hit daily floor (giảm sàn: HOSE ~-7%, HNX ~-10%)
    foreign_net_val_vnd DOUBLE NOT NULL, -- Foreign net buy(+) / sell(-) value in VND (khối ngoại mua/bán ròng)
    PRIMARY KEY (ticker, trade_date)
);

CREATE TABLE financials_quarterly (
    ticker VARCHAR NOT NULL,
    fiscal_year INTEGER NOT NULL,
    fiscal_quarter INTEGER NOT NULL,     -- 1, 2, 3, or 4
    period_end DATE NOT NULL,            -- Quarter end date
    published_utc TIMESTAMP NOT NULL,    -- Exact report publication timestamp (use for point-in-time ASOF JOIN)
    revenue_bn DOUBLE NOT NULL,          -- Quarterly net revenue (billion VND)
    net_income_bn DOUBLE NOT NULL,       -- Quarterly net profit after tax (LNST, billion VND)
    total_assets_bn DOUBLE NOT NULL,     -- Total assets (billion VND)
    equity_bn DOUBLE NOT NULL,           -- Shareholders' equity (VCSH, billion VND)
    eps DOUBLE NOT NULL,                 -- Trailing 4Q EPS (VND)
    roe DOUBLE NOT NULL,                 -- Return on Equity in percent (e.g. 18.5 = 18.5%)
    pe DOUBLE NOT NULL,                  -- Price-to-Earnings ratio
    pb DOUBLE NOT NULL,                  -- Price-to-Book ratio
    PRIMARY KEY (ticker, fiscal_year, fiscal_quarter)
);"""

VN_DOMAIN_GLOSSARY = """\
Domain conventions (Vietnam equity market):
- "tăng trần" / "kịch trần" => daily_prices.is_ceiling = TRUE
- "giảm sàn" => daily_prices.is_floor = TRUE
- "khối ngoại mua ròng" => daily_prices.foreign_net_val_vnd > 0; "khối ngoại bán ròng" => foreign_net_val_vnd < 0
- "thanh khoản" / "giá trị giao dịch" => daily_prices.value_vnd (unit: VND; 1 tỷ = 1e9)
- "cổ tức tiền mặt" => corporate_actions.event_code = 'E1' (amount in cash_div_vnd)
- "cổ tức cổ phiếu" / "cổ phiếu thưởng" => corporate_actions.event_code = 'E2' (ratio in stock_div_ratio)
- "quyền mua" / "phát hành thêm cho cổ đông hiện hữu" => corporate_actions.event_code = 'E4'
- "ngày GDKHQ" => ex_date; "ngày ĐKCC" => record_date; "ngày công bố" (point-in-time) => announced_date / posted_utc / published_utc
- Point-in-time fundamentals at trade_date d: join financials_quarterly where CAST(published_utc AS DATE) <= d (e.g. DuckDB ASOF JOIN on f.ticker = p.ticker AND CAST(f.published_utc AS DATE) <= p.trade_date, or latest published_utc <= d).
- Price unit in daily_prices is thousand VND (e.g. close * 1000.0 = VND); dividend yield (%) = (cash_div_vnd / (close * 1000.0)) * 100.0; market cap (VND) = listed_shares * close * 1000.0.
- Financials revenue_bn, net_income_bn, total_assets_bn, equity_bn are in billion VND (tỷ đồng); roe is in percent (e.g. 15.0 means 15%).
- Point-in-time joins MUST use DuckDB ASOF JOIN (e.g. FROM px ASOF JOIN financials_quarterly f ON px.ticker = f.ticker AND px.trade_date >= CAST(f.published_utc AS DATE)) — NEVER plain JOIN with <= (which causes Cartesian fan-out across past quarters).
- Trailing 4 quarters (TTM) on financials_quarterly uses ROWS BETWEEN 3 PRECEDING AND CURRENT ROW (4 quarterly rows, never 11).
- Do NOT add arbitrary LIMIT 10 unless the question explicitly asks for a top-k limit. When the question asks for amounts in "tỷ đồng", divide VND columns by 1e9 and use ROUND(..., 2)."""


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def get_duckdb_tables_meta(db_path: pathlib.Path | str) -> list[dict[str, Any]]:
    """Inspect live tables, row counts, and column types in a DuckDB database."""
    p = pathlib.Path(db_path)
    if not p.is_file():
        return []
    con = duckdb.connect(str(p), read_only=True)
    try:
        tbls = [
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main' ORDER BY table_name"
            ).fetchall()
        ]
        out: list[dict[str, Any]] = []
        for tbl in tbls:
            qt = _quote_ident(tbl)
            desc = con.execute(f"DESCRIBE {qt}").fetchall()
            cnt = int(con.execute(f"SELECT COUNT(*) FROM {qt}").fetchone()[0])
            out.append(
                {
                    "name": tbl,
                    "row_count": cnt,
                    "is_synthetic": tbl in _SYNTHETIC_TABLES,
                    "columns": [{"name": str(c[0]), "type": str(c[1])} for c in desc],
                }
            )
        return out
    finally:
        con.close()


def introspect_duckdb_schema(
    db_path: pathlib.Path | str,
    *,
    include_samples: bool = True,
    max_sample_rows: int = 2,
) -> str:
    """Build dynamic CREATE TABLE DDL + compact sample rows for arbitrary DuckDB files."""
    p = pathlib.Path(db_path)
    if not p.is_file():
        return "-- Empty database (no tables loaded yet)."
    meta = get_duckdb_tables_meta(p)
    if not meta:
        return "-- Empty database (no tables loaded yet)."

    lines: list[str] = []
    con = duckdb.connect(str(p), read_only=True)
    try:
        for tbl_info in meta:
            tbl = tbl_info["name"]
            qt = _quote_ident(tbl)
            col_defs = [f"    {_quote_ident(c['name'])} {c['type']}" for c in tbl_info["columns"]]
            lines.append(f"CREATE TABLE {qt} (")
            lines.append(",\n".join(col_defs))
            lines.append(");")
            if include_samples and max_sample_rows > 0:
                rows = con.execute(f"SELECT * FROM {qt} LIMIT {int(max_sample_rows)}").fetchall()
                if rows:
                    lines.append(f"-- Sample rows from {tbl} ({tbl_info['row_count']} total):")
                    for r in rows:
                        lines.append(f"--   {tuple(str(x)[:48] for x in r)}")
            lines.append("")
    finally:
        con.close()
    return "\n".join(lines).strip()


def get_schema_context(db_path: pathlib.Path | None = None, include_samples: bool = False) -> str:
    """Return canonical DDL+glossary for ViFinSQL DBs, or dynamic DDL for arbitrary DuckDB files."""
    if db_path is not None and pathlib.Path(db_path).is_file():
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            tbls = {
                r[0]
                for r in con.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
                ).fetchall()
            }
        finally:
            con.close()
        if not set(_CANONICAL_TABLES).issubset(tbls):
            return introspect_duckdb_schema(db_path, include_samples=True)

    parts = [SCHEMA_DDL, "", VN_DOMAIN_GLOSSARY]
    if include_samples and db_path is not None and pathlib.Path(db_path).is_file():
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            sample_lines = ["", "Sample rows (2 per table):"]
            for tbl in _CANONICAL_TABLES:
                rows = con.execute(f"SELECT * FROM {tbl} LIMIT 2").fetchall()
                cols = [d[0] for d in con.description]
                sample_lines.append(f"-- {tbl}({', '.join(cols)})")
                for r in rows:
                    sample_lines.append(f"--   {tuple(str(x)[:40] for x in r)}")
            parts.extend(sample_lines)
        finally:
            con.close()
    return "\n".join(parts)
