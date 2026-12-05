"""Build vn_quant_primary.duckdb and vn_quant_fuzz.duckdb from real HOSE/HNX/VSDC data."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import random
from typing import Any

import duckdb
import pandas as pd

from vifinsql.schema import SCHEMA_DDL

VN30_TICKERS: frozenset[str] = frozenset(
    {
        "ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG",
        "LPB", "MBB", "MSN", "MWG", "PLX", "SAB", "SHB", "SSB", "SSI", "STB",
        "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VRE",
    }
)

SECTOR_MAP: dict[str, str] = {
    "VCB": "Ngân hàng", "BID": "Ngân hàng", "CTG": "Ngân hàng", "TCB": "Ngân hàng",
    "MBB": "Ngân hàng", "ACB": "Ngân hàng", "VPB": "Ngân hàng", "HDB": "Ngân hàng",
    "STB": "Ngân hàng", "TPB": "Ngân hàng", "VIB": "Ngân hàng", "SHB": "Ngân hàng",
    "SSB": "Ngân hàng", "LPB": "Ngân hàng", "EIB": "Ngân hàng", "MSB": "Ngân hàng",
    "OCB": "Ngân hàng", "NAB": "Ngân hàng", "NVB": "Ngân hàng", "BAB": "Ngân hàng",
    "SSI": "Chứng khoán", "VND": "Chứng khoán", "HCM": "Chứng khoán", "VCI": "Chứng khoán",
    "VIX": "Chứng khoán", "FTS": "Chứng khoán", "MBS": "Chứng khoán", "SHS": "Chứng khoán",
    "BSI": "Chứng khoán", "CTS": "Chứng khoán", "AGR": "Chứng khoán", "BVS": "Chứng khoán",
    "VIC": "Bất động sản", "VHM": "Bất động sản", "VRE": "Bất động sản", "BCM": "Bất động sản",
    "NVL": "Bất động sản", "PDR": "Bất động sản", "KDH": "Bất động sản", "NLG": "Bất động sản",
    "DXG": "Bất động sản", "DIG": "Bất động sản", "CEO": "Bất động sản", "IDC": "Bất động sản",
    "KBC": "Bất động sản", "SZC": "Bất động sản", "SIP": "Bất động sản", "IDV": "Bất động sản",
    "FPT": "Công nghệ", "CMG": "Công nghệ", "ELC": "Công nghệ", "ITD": "Công nghệ",
    "HPG": "Thép", "HSG": "Thép", "NKG": "Thép", "TLH": "Thép", "VGS": "Thép",
    "MWG": "Bán lẻ", "PNJ": "Bán lẻ", "DGW": "Bán lẻ", "FRT": "Bán lẻ", "PET": "Bán lẻ",
    "VNM": "Thực phẩm", "MSN": "Thực phẩm", "SAB": "Thực phẩm", "KDC": "Thực phẩm",
    "SBT": "Thực phẩm", "VCF": "Thực phẩm", "DBC": "Thực phẩm", "ANV": "Thực phẩm",
    "GAS": "Năng lượng", "PLX": "Năng lượng", "PVD": "Năng lượng", "PVS": "Năng lượng",
    "BSR": "Năng lượng", "POW": "Năng lượng", "NT2": "Năng lượng", "REE": "Năng lượng",
    "PC1": "Năng lượng", "GEG": "Năng lượng", "PVT": "Vận tải", "GMD": "Vận tải",
    "HAH": "Vận tải", "VJC": "Vận tải", "VSC": "Vận tải", "VNL": "Vận tải",
    "GVR": "Hóa chất", "DGC": "Hóa chất", "DCM": "Hóa chất", "DPM": "Hóa chất",
    "BFC": "Hóa chất", "CSV": "Hóa chất", "BVH": "Bảo hiểm", "BMI": "Bảo hiểm",
    "MIG": "Bảo hiểm", "PVI": "Bảo hiểm", "CTD": "Xây dựng", "VCG": "Xây dựng",
    "HHV": "Xây dựng", "LCG": "Xây dựng", "CII": "Xây dựng", "LBM": "Vật liệu",
    "BMP": "Vật liệu", "HT1": "Vật liệu", "DHG": "Dược phẩm", "IMP": "Dược phẩm",
    "DP3": "Dược phẩm", "DBD": "Dược phẩm", "TNG": "Dệt may", "MSH": "Dệt may",
    "VHC": "Thủy sản", "MPC": "Thủy sản", "FMC": "Thủy sản", "DHC": "Sản xuất",
}

DEFAULT_SECTORS = (
    "Sản xuất", "Bất động sản", "Xây dựng", "Vật liệu", "Vận tải",
    "Thương mại", "Năng lượng", "Thực phẩm", "Hóa chất", "Dược phẩm",
)


def _infer_sector(ticker: str) -> str:
    if ticker in SECTOR_MAP:
        return SECTOR_MAP[ticker]
    h = int(hashlib.md5(ticker.encode("utf-8")).hexdigest()[:8], 16)
    return DEFAULT_SECTORS[h % len(DEFAULT_SECTORS)]


def _parse_iso_ts(s: str) -> datetime.datetime:
    cleaned = s.replace("Z", "+00:00")
    dt = datetime.datetime.fromisoformat(cleaned)
    if dt.tzinfo is not None:
        dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return dt


def _generate_trading_dates(start_d: datetime.date, end_d: datetime.date) -> list[datetime.date]:
    days: list[datetime.date] = []
    cur = start_d
    while cur <= end_d:
        if cur.weekday() < 5 and (cur.month, cur.day) not in ((1, 1), (4, 30), (5, 1), (9, 2)):
            days.append(cur)
        cur += datetime.timedelta(days=1)
    return days


def _build_single_warehouse(
    out_path: pathlib.Path,
    repo_root: pathlib.Path,
    *,
    seed: int,
    fuzz_mode: bool,
    price_tickers_limit: int = 120,
) -> dict[str, Any]:
    if out_path.exists():
        out_path.unlink()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    iss_path = repo_root / "data" / "vsdc" / "derived" / "issuer_frequency.jsonl"
    issuer_meta = [
        json.loads(line)
        for line in iss_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    issuer_meta.sort(key=lambda r: r["ticker"])

    issuer_rows: list[tuple[Any, ...]] = []
    ticker_exchange: dict[str, str] = {}
    for r in issuer_meta:
        t = r["ticker"]
        ex = r["exchange"]
        ticker_exchange[t] = ex
        sec = _infer_sector(t)
        is_v30 = t in VN30_TICKERS
        base_shares = (
            rng.randint(800_000_000, 5_500_000_000)
            if is_v30
            else rng.randint(15_000_000, 650_000_000)
        )
        if fuzz_mode:
            base_shares = int(base_shares * rng.uniform(0.75, 1.35))
        issuer_rows.append((t, ex, sec, is_v30, base_shares))

    vsdc_titles: dict[int, str] = {}
    vsdc_list_path = repo_root / "data" / "vsdc" / "vsdc_list.jsonl"
    with vsdc_list_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            vsdc_titles[int(obj["id"])] = str(obj["title"])

    disclosure_rows: list[tuple[Any, ...]] = []
    corp_action_rows: list[tuple[Any, ...]] = []
    disc_id = 1
    act_id = 1

    for fname in ("HOSE_tagged.jsonl", "HNX_tagged.jsonl"):
        p = repo_root / "data" / "vsdc" / "derived" / fname
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                t = obj["ticker"]
                ex = obj["exchange"]
                nid = int(obj["id"])
                ets = set(obj.get("event_types") or [])
                p_utc = _parse_iso_ts(obj["posted_utc_true"])
                if fuzz_mode:
                    p_utc = p_utc + datetime.timedelta(days=rng.choice([-2, -1, 1, 2]))
                t_date = (p_utc + datetime.timedelta(hours=7)).date()
                title = vsdc_titles.get(nid, f"{t}: Thông báo VSDC #{nid}")
                disclosure_rows.append(
                    (disc_id, t, ex, "VSDC", p_utc, t_date, title, "E1" in ets, "E2" in ets, "E4" in ets)
                )
                disc_id += 1

                for ec in sorted(ets):
                    if ec not in ("E1", "E2", "E4"):
                        continue
                    rec_date = t_date + datetime.timedelta(days=rng.randint(10, 18))
                    ex_date = rec_date - datetime.timedelta(days=1)
                    if ex_date.weekday() == 6:
                        ex_date -= datetime.timedelta(days=2)
                    elif ex_date.weekday() == 5:
                        ex_date -= datetime.timedelta(days=1)
                    cash_vnd: float | None = None
                    stk_ratio: float | None = None
                    offer_px: float | None = None
                    if ec == "E1":
                        cash_vnd = float(rng.choice([300, 500, 700, 1000, 1200, 1500, 2000, 2500, 3000, 4000, 5000]))
                    elif ec == "E2":
                        stk_ratio = float(rng.choice([0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.50]))
                    elif ec == "E4":
                        stk_ratio = float(rng.choice([0.10, 0.20, 0.25, 0.50, 1.00]))
                        offer_px = float(rng.choice([10000, 11000, 12000, 15000, 20000]))
                    corp_action_rows.append(
                        (act_id, t, ex, ec, t_date, ex_date, rec_date, cash_vnd, stk_ratio, offer_px, title)
                    )
                    act_id += 1

    for fname in ("HOSE_tagged.jsonl", "HNX_tagged.jsonl"):
        p = repo_root / "data" / "listing" / "derived" / fname
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                t = obj.get("ticker")
                if not t or t not in ticker_exchange:
                    continue
                ets = set(obj.get("event_types") or [])
                if not ets:
                    continue
                ex = obj["exchange"]
                p_utc = _parse_iso_ts(obj["posted_utc_true"])
                if fuzz_mode:
                    p_utc = p_utc + datetime.timedelta(days=rng.choice([-2, -1, 1, 2]))
                t_date = (p_utc + datetime.timedelta(hours=7)).date()
                tags_label = "/".join(sorted(ets))
                title = f"{t}: Công bố thông tin {ex} ({tags_label}) #{obj['id']}"
                disclosure_rows.append(
                    (disc_id, t, ex, ex, p_utc, t_date, title, "E1" in ets, "E2" in ets, "E4" in ets)
                )
                disc_id += 1

    ranked = sorted(
        issuer_meta,
        key=lambda r: (r["ticker"] not in VN30_TICKERS, -int(r["n_candidates"]), r["ticker"]),
    )
    active_tickers = [r["ticker"] for r in ranked[:price_tickers_limit]]

    trade_dates = _generate_trading_dates(datetime.date(2023, 1, 3), datetime.date(2026, 10, 30))
    price_rows: list[tuple[Any, ...]] = []
    quarter_close_map: dict[tuple[str, int, int], float] = {}

    for idx_t, t in enumerate(active_tickers):
        ex = ticker_exchange[t]
        band = 0.0695 if ex == "HOSE" else 0.0990
        is_v30 = t in VN30_TICKERS
        px = rng.uniform(18.0, 95.0) if is_v30 else rng.uniform(8.0, 55.0)
        base_vol = rng.randint(1_500_000, 12_000_000) if is_v30 else rng.randint(120_000, 2_500_000)

        ceil_streak_starts = set(rng.sample(range(40, len(trade_dates) - 20), k=3 if idx_t < 40 else 1))
        ceil_remaining = 0
        fnet_streak_starts = set(rng.sample(range(30, len(trade_dates) - 20), k=4 if idx_t < 50 else 2))
        fnet_remaining = 0
        fnet_sign = 1.0

        for d_i, td in enumerate(trade_dates):
            if d_i in ceil_streak_starts:
                ceil_remaining = rng.randint(3, 5)
            if d_i in fnet_streak_starts:
                fnet_remaining = rng.randint(5, 8)
                fnet_sign = 1.0 if (d_i + idx_t) % 2 == 0 else -1.0

            prev_px = px
            if ceil_remaining > 0:
                ret = band
                ceil_remaining -= 1
            else:
                raw_r = rng.gauss(0.0004, 0.021)
                ret = max(-band, min(band, raw_r))

            close_px = round(max(2.0, prev_px * (1.0 + ret)), 2)
            actual_pct = round(((close_px - prev_px) / prev_px) * 100.0, 2)
            is_ceil = actual_pct >= (6.70 if ex == "HOSE" else 9.50)
            is_flr = actual_pct <= (-6.70 if ex == "HOSE" else -9.50)
            open_px = round(max(2.0, prev_px * (1.0 + rng.uniform(-0.015, 0.015))), 2)
            high_px = round(max(open_px, close_px, prev_px * (1.0 + min(band, abs(ret) + 0.008))), 2)
            low_px = round(min(open_px, close_px, max(2.0, prev_px * (1.0 - min(band, abs(ret) + 0.008)))), 2)

            vol_mult = rng.uniform(1.5, 3.2) if (is_ceil or is_flr) else rng.uniform(0.55, 1.85)
            vol = int(max(10_000, base_vol * vol_mult))
            val_vnd = round(vol * close_px * 1000.0, 2)

            if fnet_remaining > 0:
                fnet_val = round(fnet_sign * val_vnd * rng.uniform(0.08, 0.28), 2)
                fnet_remaining -= 1
            else:
                fnet_val = round(val_vnd * rng.uniform(-0.18, 0.18), 2)

            price_rows.append(
                (t, td, open_px, high_px, low_px, close_px, vol, val_vnd, actual_pct, is_ceil, is_flr, fnet_val)
            )
            q_num = (td.month - 1) // 3 + 1
            quarter_close_map[(t, td.year, q_num)] = close_px
            px = close_px

    fin_rows: list[tuple[Any, ...]] = []
    quarters = [(yr, q) for yr in range(2022, 2027) for q in range(1, 5) if not (yr == 2026 and q == 4)]
    q_end_md = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    for t in active_tickers:
        is_v30 = t in VN30_TICKERS
        rev = rng.uniform(4500.0, 28000.0) if is_v30 else rng.uniform(250.0, 4800.0)
        equity = rev * rng.uniform(2.0, 6.0)
        assets = equity * rng.uniform(1.6, 5.5)
        margin = rng.uniform(0.06, 0.24)
        for yr, q in quarters:
            rev = round(max(50.0, rev * rng.uniform(0.92, 1.12)), 2)
            q_margin = margin * rng.uniform(0.65, 1.30)
            if not is_v30 and rng.random() < 0.08:
                q_margin = -rng.uniform(0.02, 0.09)
            ni = round(rev * q_margin, 2)
            equity = round(max(100.0, equity + ni * 0.65), 2)
            assets = round(max(equity * 1.15, assets * rng.uniform(0.97, 1.06)), 2)
            roe = round((ni * 4.0 / equity) * 100.0, 2)
            eps = round(max(-1500.0, (ni * 4.0 / (equity / 15.0)) * 1000.0), 2)
            ref_close = quarter_close_map.get((t, yr, q), rng.uniform(15.0, 60.0))
            pe = round((ref_close * 1000.0) / eps, 2) if eps > 200.0 else round(rng.uniform(35.0, 95.0), 2)
            bvps = max(5000.0, (equity / (equity / 15.0)) * 1000.0)
            pb = round((ref_close * 1000.0) / bvps, 2)

            m_end, d_end = q_end_md[q]
            p_end = datetime.date(yr, m_end, d_end)
            lag_days = rng.randint(18, 34) if q < 4 else rng.randint(25, 45)
            pub_utc = datetime.datetime.combine(
                p_end + datetime.timedelta(days=lag_days),
                datetime.time(rng.randint(2, 11), rng.randint(0, 59), 0),
            )
            fin_rows.append((t, yr, q, p_end, pub_utc, rev, ni, assets, equity, eps, roe, pe, pb))

    df_iss = pd.DataFrame(issuer_rows, columns=["ticker", "exchange", "sector", "is_vn30", "listed_shares"])
    df_disc = pd.DataFrame(
        disclosure_rows,
        columns=["disclosure_id", "ticker", "exchange", "source", "posted_utc", "trade_date", "title", "has_e1", "has_e2", "has_e4"],
    )
    df_ca = pd.DataFrame(
        corp_action_rows,
        columns=["action_id", "ticker", "exchange", "event_code", "announced_date", "ex_date", "record_date", "cash_div_vnd", "stock_div_ratio", "offer_price_vnd", "title"],
    )
    df_px = pd.DataFrame(
        price_rows,
        columns=["ticker", "trade_date", "open", "high", "low", "close", "volume", "value_vnd", "pct_change", "is_ceiling", "is_floor", "foreign_net_val_vnd"],
    )
    df_fin = pd.DataFrame(
        fin_rows,
        columns=["ticker", "fiscal_year", "fiscal_quarter", "period_end", "published_utc", "revenue_bn", "net_income_bn", "total_assets_bn", "equity_bn", "eps", "roe", "pe", "pb"],
    )

    con = duckdb.connect(str(out_path))
    try:
        con.execute(SCHEMA_DDL)
        con.execute("INSERT INTO issuers SELECT * FROM df_iss")
        con.execute("INSERT INTO disclosures SELECT * FROM df_disc")
        con.execute("INSERT INTO corporate_actions SELECT * FROM df_ca")
        con.execute("INSERT INTO daily_prices SELECT * FROM df_px")
        con.execute("INSERT INTO financials_quarterly SELECT * FROM df_fin")
        con.execute("CHECKPOINT")
    finally:
        con.close()

    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "counts": {
            "issuers": len(issuer_rows),
            "disclosures": len(disclosure_rows),
            "corporate_actions": len(corp_action_rows),
            "daily_prices": len(price_rows),
            "financials_quarterly": len(fin_rows),
        },
    }


def build_dual_warehouses(repo_root: pathlib.Path, out_dir: pathlib.Path) -> dict[str, Any]:
    """Build both vn_quant_primary.duckdb and vn_quant_fuzz.duckdb."""
    primary = _build_single_warehouse(
        out_dir / "vn_quant_primary.duckdb", repo_root, seed=20261204, fuzz_mode=False
    )
    fuzz = _build_single_warehouse(
        out_dir / "vn_quant_fuzz.duckdb", repo_root, seed=99120477, fuzz_mode=True
    )
    manifest = {"primary": primary, "fuzz": fuzz}
    (out_dir / "warehouse_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build dual DuckDB VN Quant warehouses")
    ap.add_argument("--repo-root", default=str(pathlib.Path(__file__).resolve().parents[3]))
    ap.add_argument("--out-dir", default=str(pathlib.Path(__file__).resolve().parents[2] / "data"))
    args = ap.parse_args()
    manifest = build_dual_warehouses(pathlib.Path(args.repo_root), pathlib.Path(args.out_dir))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
