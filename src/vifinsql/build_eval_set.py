"""Author and dual-DB-verify the locked 100-query ViFinSQL-DuckDB test benchmark + disjoint train seeds."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from vifinsql.verifier import execute_duckdb_readonly, results_match, score_duckdb_completion

# ---------------------------------------------------------------------------
# Tier 1: Multi-table joins + real HOSE/HNX/VSDC disclosures (25 queries)
# ---------------------------------------------------------------------------
TIER1_DISCLOSURES_JOINS: list[dict[str, Any]] = [
    {
        "id": "Q001",
        "tier": "disclosures_joins",
        "question": "Liệt kê 10 mã cổ phiếu thuộc sàn HOSE có tổng số lần chia cổ tức tiền mặt (E1) nhiều nhất từ năm 2023 đến 2026, kèm nhóm ngành.",
        "gold_sql": """
            SELECT i.ticker, i.sector, COUNT(*) AS e1_count
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE i.exchange = 'HOSE'
              AND ca.event_code = 'E1'
              AND ca.announced_date BETWEEN DATE '2023-01-01' AND DATE '2026-12-31'
            GROUP BY i.ticker, i.sector
            ORDER BY e1_count DESC, i.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q002",
        "tier": "disclosures_joins",
        "question": "Tìm 10 công ty thuộc rổ VN30 có tổng số công bố thông tin trên VSDC cao nhất trong năm 2024.",
        "gold_sql": """
            SELECT i.ticker, i.sector, COUNT(*) AS vsdc_notices
            FROM disclosures d
            JOIN issuers i ON d.ticker = i.ticker
            WHERE i.is_vn30 = TRUE
              AND d.source = 'VSDC'
              AND d.trade_date BETWEEN DATE '2024-01-01' AND DATE '2024-12-31'
            GROUP BY i.ticker, i.sector
            ORDER BY vsdc_notices DESC, i.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q003",
        "tier": "disclosures_joins",
        "question": "Thống kê số lượng sự kiện E1, E2 và E4 theo từng sàn giao dịch (HOSE và HNX) trong bảng corporate_actions.",
        "gold_sql": """
            SELECT i.exchange, ca.event_code, COUNT(*) AS n_actions
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            GROUP BY i.exchange, ca.event_code
            ORDER BY i.exchange ASC, ca.event_code ASC
        """,
    },
    {
        "id": "Q004",
        "tier": "disclosures_joins",
        "question": "Tìm 10 cổ phiếu ngành Ngân hàng có tổng cổ tức tiền mặt trên mỗi cổ phiếu cao nhất trong giai đoạn 2023–2025.",
        "gold_sql": """
            SELECT i.ticker, SUM(ca.cash_div_vnd) AS total_cash_div_vnd, COUNT(*) AS n_payouts
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE i.sector = 'Ngân hàng'
              AND ca.event_code = 'E1'
              AND EXTRACT(YEAR FROM ca.announced_date) BETWEEN 2023 AND 2025
            GROUP BY i.ticker
            ORDER BY total_cash_div_vnd DESC, i.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q005",
        "tier": "disclosures_joins",
        "question": "Liệt kê các mã chứng khoán vừa có đợt chia cổ tức tiền mặt (E1) vừa có đợt chia cổ tức/thưởng cổ phiếu (E2) trong năm 2024.",
        "gold_sql": """
            SELECT ca.ticker, i.exchange, i.sector,
                   COUNT(*) FILTER (WHERE ca.event_code = 'E1') AS n_e1,
                   COUNT(*) FILTER (WHERE ca.event_code = 'E2') AS n_e2
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE EXTRACT(YEAR FROM ca.announced_date) = 2024
            GROUP BY ca.ticker, i.exchange, i.sector
            HAVING COUNT(*) FILTER (WHERE ca.event_code = 'E1') > 0
               AND COUNT(*) FILTER (WHERE ca.event_code = 'E2') > 0
            ORDER BY ca.ticker ASC
        """,
    },
    {
        "id": "Q006",
        "tier": "disclosures_joins",
        "question": "Tìm 15 thương vụ phát hành quyền mua (E4) có giá chào bán cao nhất trên bảng corporate_actions, kèm tên ngành và số cổ phiếu niêm yết của tổ chức phát hành.",
        "gold_sql": """
            SELECT ca.ticker, i.exchange, i.sector, i.listed_shares,
                   ca.announced_date, ca.offer_price_vnd, ca.stock_div_ratio
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE ca.event_code = 'E4'
              AND ca.offer_price_vnd IS NOT NULL
            ORDER BY ca.offer_price_vnd DESC, ca.announced_date DESC, ca.action_id ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q007",
        "tier": "disclosures_joins",
        "question": "Tìm các ngày mà cả thông báo VSDC và giao dịch giá trong daily_prices cùng xuất hiện cho mã có đợt quyền mua (E4) từ năm 2024 trở đi, trả về 15 dòng mới nhất.",
        "gold_sql": """
            SELECT ca.ticker, ca.announced_date, ca.ex_date, ca.offer_price_vnd,
                   dp.close AS close_on_announced, dp.value_vnd
            FROM corporate_actions ca
            JOIN daily_prices dp
              ON ca.ticker = dp.ticker AND ca.announced_date = dp.trade_date
            WHERE ca.event_code = 'E4'
              AND ca.announced_date >= DATE '2024-01-01'
            ORDER BY ca.announced_date DESC, ca.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q008",
        "tier": "disclosures_joins",
        "question": "Liệt kê 10 nhóm ngành có số lượng công bố thông tin gắn nhãn E1 hoặc E2 từ nguồn HOSE/HNX nhiều nhất năm 2025.",
        "gold_sql": """
            SELECT i.sector,
                   COUNT(*) AS n_disclosures,
                   COUNT(DISTINCT d.ticker) AS n_tickers
            FROM disclosures d
            JOIN issuers i ON d.ticker = i.ticker
            WHERE d.source IN ('HOSE', 'HNX')
              AND (d.has_e1 OR d.has_e2)
              AND EXTRACT(YEAR FROM d.trade_date) = 2025
            GROUP BY i.sector
            ORDER BY n_disclosures DESC, i.sector ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q009",
        "tier": "disclosures_joins",
        "question": "Tìm 15 doanh nghiệp có giá đóng cửa trung bình năm 2025 cao nhất và đã từng trả cổ tức bằng cổ phiếu (E2).",
        "gold_sql": """
            SELECT dp.ticker, i.sector, ROUND(AVG(dp.close), 2) AS avg_close_2025
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE EXTRACT(YEAR FROM dp.trade_date) = 2025
              AND EXISTS (
                  SELECT 1 FROM corporate_actions ca
                  WHERE ca.ticker = dp.ticker AND ca.event_code = 'E2'
              )
            GROUP BY dp.ticker, i.sector
            ORDER BY avg_close_2025 DESC, dp.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q010",
        "tier": "disclosures_joins",
        "question": "Trong bảng disclosures, tìm 20 bản ghi có tiêu đề chứa cụm từ 'tạm ứng cổ tức' (không phân biệt hoa thường) mới nhất kèm tên ngành.",
        "gold_sql": """
            SELECT d.disclosure_id, d.ticker, i.sector, d.trade_date, d.title
            FROM disclosures d
            JOIN issuers i ON d.ticker = i.ticker
            WHERE d.title ILIKE '%tạm ứng cổ tức%'
            ORDER BY d.trade_date DESC, d.disclosure_id ASC
            LIMIT 20
        """,
    },
    {
        "id": "Q011",
        "tier": "disclosures_joins",
        "question": "So sánh thanh khoản trung bình phiên năm 2024 giữa nhóm cổ phiếu VN30 và nhóm ngoài VN30 trên sàn HOSE.",
        "gold_sql": """
            SELECT i.is_vn30,
                   COUNT(DISTINCT dp.ticker) AS n_tickers,
                   ROUND(AVG(dp.value_vnd) / 1e9, 2) AS avg_turnover_bn
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE i.exchange = 'HOSE'
              AND EXTRACT(YEAR FROM dp.trade_date) = 2024
            GROUP BY i.is_vn30
            ORDER BY i.is_vn30 DESC
        """,
    },
    {
        "id": "Q012",
        "tier": "disclosures_joins",
        "question": "Tìm 10 cổ phiếu HNX có dữ liệu giá giao dịch đạt tổng giá trị giao dịch (thanh khoản) lớn nhất trong năm 2025, kèm tổng số thông báo VSDC trong năm đó.",
        "gold_sql": """
            WITH px25 AS (
                SELECT dp.ticker, SUM(dp.value_vnd) AS total_val_vnd
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE i.exchange = 'HNX'
                  AND EXTRACT(YEAR FROM dp.trade_date) = 2025
                GROUP BY dp.ticker
            ),
            disc25 AS (
                SELECT ticker, COUNT(*) AS n_vsdc
                FROM disclosures
                WHERE source = 'VSDC' AND EXTRACT(YEAR FROM trade_date) = 2025
                GROUP BY ticker
            )
            SELECT p.ticker, ROUND(p.total_val_vnd / 1e9, 2) AS total_val_bn,
                   COALESCE(d.n_vsdc, 0) AS n_vsdc
            FROM px25 p
            LEFT JOIN disc25 d ON p.ticker = d.ticker
            ORDER BY total_val_bn DESC, p.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q013",
        "tier": "disclosures_joins",
        "question": "Liệt kê 10 mã có doanh thu quý cao nhất trong năm tài chính 2025 và không có sự kiện quyền mua (E4) nào trong năm 2025.",
        "gold_sql": """
            SELECT f.ticker, i.sector, MAX(f.revenue_bn) AS max_q_rev_bn
            FROM financials_quarterly f
            JOIN issuers i ON f.ticker = i.ticker
            WHERE f.fiscal_year = 2025
              AND NOT EXISTS (
                  SELECT 1 FROM corporate_actions ca
                  WHERE ca.ticker = f.ticker
                    AND ca.event_code = 'E4'
                    AND EXTRACT(YEAR FROM ca.announced_date) = 2025
              )
            GROUP BY f.ticker, i.sector
            ORDER BY max_q_rev_bn DESC, f.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q014",
        "tier": "disclosures_joins",
        "question": "Tìm số lượng ngày từ lúc VSDC công bố thông báo (announced_date) đến ngày giao dịch không hưởng quyền (ex_date) trung bình theo từng loại sự kiện E1, E2, E4.",
        "gold_sql": """
            SELECT event_code,
                   COUNT(*) AS n_events,
                   ROUND(AVG(DATE_DIFF('day', announced_date, ex_date)), 2) AS avg_lead_days
            FROM corporate_actions
            GROUP BY event_code
            ORDER BY event_code ASC
        """,
    },
    {
        "id": "Q015",
        "tier": "disclosures_joins",
        "question": "Tìm 10 cổ phiếu thuộc ngành Chứng khoán có ROE trung bình năm 2024 cao nhất, kèm tổng khối lượng giao dịch năm 2024.",
        "gold_sql": """
            WITH roe24 AS (
                SELECT ticker, ROUND(AVG(roe), 2) AS avg_roe
                FROM financials_quarterly
                WHERE fiscal_year = 2024
                GROUP BY ticker
            ),
            vol24 AS (
                SELECT ticker, SUM(volume) AS total_vol
                FROM daily_prices
                WHERE EXTRACT(YEAR FROM trade_date) = 2024
                GROUP BY ticker
            )
            SELECT i.ticker, r.avg_roe, v.total_vol
            FROM issuers i
            JOIN roe24 r ON i.ticker = r.ticker
            JOIN vol24 v ON i.ticker = v.ticker
            WHERE i.sector = 'Chứng khoán'
            ORDER BY r.avg_roe DESC, i.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q016",
        "tier": "disclosures_joins",
        "question": "Liệt kê 15 thông báo đồng thời gắn cả tag E1 và E2 trong bảng disclosures, sắp xếp theo ngày công bố giảm dần.",
        "gold_sql": """
            SELECT d.disclosure_id, d.ticker, i.exchange, d.source, d.trade_date, d.title
            FROM disclosures d
            JOIN issuers i ON d.ticker = i.ticker
            WHERE d.has_e1 = TRUE AND d.has_e2 = TRUE
            ORDER BY d.trade_date DESC, d.disclosure_id ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q017",
        "tier": "disclosures_joins",
        "question": "Tìm tỷ lệ trả cổ tức cổ phiếu (stock_div_ratio) trung bình và lớn nhất theo sàn HOSE vs HNX đối với các sự kiện E2 từ 2023 trở đi.",
        "gold_sql": """
            SELECT i.exchange,
                   COUNT(*) AS n_e2,
                   ROUND(AVG(ca.stock_div_ratio), 4) AS avg_ratio,
                   MAX(ca.stock_div_ratio) AS max_ratio
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE ca.event_code = 'E2'
              AND ca.announced_date >= DATE '2023-01-01'
            GROUP BY i.exchange
            ORDER BY i.exchange ASC
        """,
    },
    {
        "id": "Q018",
        "tier": "disclosures_joins",
        "question": "Liệt kê 10 mã Bất động sản có tổng tài sản bình quân quý năm 2025 lớn nhất kèm số thông báo công bố thông tin năm 2025.",
        "gold_sql": """
            WITH assets25 AS (
                SELECT ticker, ROUND(AVG(total_assets_bn), 2) AS avg_assets_bn
                FROM financials_quarterly
                WHERE fiscal_year = 2025
                GROUP BY ticker
            ),
            disc25 AS (
                SELECT ticker, COUNT(*) AS n_disc
                FROM disclosures
                WHERE EXTRACT(YEAR FROM trade_date) = 2025
                GROUP BY ticker
            )
            SELECT i.ticker, a.avg_assets_bn, COALESCE(d.n_disc, 0) AS n_disc
            FROM issuers i
            JOIN assets25 a ON i.ticker = a.ticker
            LEFT JOIN disc25 d ON i.ticker = d.ticker
            WHERE i.sector = 'Bất động sản'
            ORDER BY a.avg_assets_bn DESC, i.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q019",
        "tier": "disclosures_joins",
        "question": "Tìm số lượng công bố thông tin theo từng năm (2022–2026) và từng nguồn (HOSE, HNX, VSDC).",
        "gold_sql": """
            SELECT EXTRACT(YEAR FROM trade_date)::INT AS pub_year,
                   source,
                   COUNT(*) AS n_disclosures
            FROM disclosures
            GROUP BY pub_year, source
            ORDER BY pub_year ASC, source ASC
        """,
    },
    {
        "id": "Q020",
        "tier": "disclosures_joins",
        "question": "Tìm 10 cổ phiếu có ít nhất 1 quý lỗ (net_income_bn < 0) trong giai đoạn 2023–2025 nhưng vẫn có tổng giá trị giao dịch trung bình ngày trên 10 tỷ đồng.",
        "gold_sql": """
            WITH loss_tickers AS (
                SELECT ticker, COUNT(*) AS loss_quarters
                FROM financials_quarterly
                WHERE fiscal_year BETWEEN 2023 AND 2025
                  AND net_income_bn < 0
                GROUP BY ticker
            ),
            liq AS (
                SELECT ticker, ROUND(AVG(value_vnd) / 1e9, 2) AS avg_val_bn
                FROM daily_prices
                GROUP BY ticker
                HAVING AVG(value_vnd) > 1e10
            )
            SELECT i.ticker, i.sector, lt.loss_quarters, liq.avg_val_bn
            FROM issuers i
            JOIN loss_tickers lt ON i.ticker = lt.ticker
            JOIN liq ON i.ticker = liq.ticker
            ORDER BY lt.loss_quarters DESC, liq.avg_val_bn DESC, i.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q021",
        "tier": "disclosures_joins",
        "question": "Liệt kê 15 cổ phiếu có giá trị giao dịch khớp lệnh ngày GDKHQ (ex_date) cao nhất đối với các sự kiện cổ tức tiền mặt (E1) có giá cổ phiếu cùng ngày.",
        "gold_sql": """
            SELECT ca.ticker, ca.ex_date, ca.cash_div_vnd, dp.close,
                   ROUND(dp.value_vnd / 1e9, 2) AS ex_date_val_bn
            FROM corporate_actions ca
            JOIN daily_prices dp
              ON ca.ticker = dp.ticker AND ca.ex_date = dp.trade_date
            WHERE ca.event_code = 'E1'
            ORDER BY dp.value_vnd DESC, ca.ex_date DESC, ca.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q022",
        "tier": "disclosures_joins",
        "question": "Tính số lượng cổ phiếu niêm yết trung bình và tổng P/E trung bình quý 2/2025 theo từng nhóm ngành cho các ngành có ít nhất 3 cổ phiếu có báo cáo tài chính.",
        "gold_sql": """
            SELECT i.sector,
                   COUNT(DISTINCT f.ticker) AS n_tickers,
                   ROUND(AVG(i.listed_shares) / 1e6, 2) AS avg_shares_m,
                   ROUND(AVG(f.pe), 2) AS avg_pe
            FROM financials_quarterly f
            JOIN issuers i ON f.ticker = i.ticker
            WHERE f.fiscal_year = 2025 AND f.fiscal_quarter = 2
            GROUP BY i.sector
            HAVING COUNT(DISTINCT f.ticker) >= 3
            ORDER BY avg_pe ASC, i.sector ASC
        """,
    },
    {
        "id": "Q023",
        "tier": "disclosures_joins",
        "question": "Tìm 15 mã chưa có bất kỳ bản ghi giá nào trong daily_prices nhưng có công bố sự kiện E1 trên VSDC nhiều nhất.",
        "gold_sql": """
            SELECT i.ticker, i.exchange, i.sector, COUNT(*) AS n_e1
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE ca.event_code = 'E1'
              AND NOT EXISTS (
                  SELECT 1 FROM daily_prices dp WHERE dp.ticker = i.ticker
              )
            GROUP BY i.ticker, i.exchange, i.sector
            ORDER BY n_e1 DESC, i.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q024",
        "tier": "disclosures_joins",
        "question": "Tìm tổng số sự kiện E1, E2, E4 của các cổ phiếu VN30 theo từng năm từ 2022 đến 2026.",
        "gold_sql": """
            SELECT EXTRACT(YEAR FROM ca.announced_date)::INT AS ann_year,
                   ca.event_code,
                   COUNT(*) AS n_events
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE i.is_vn30 = TRUE
            GROUP BY ann_year, ca.event_code
            ORDER BY ann_year ASC, ca.event_code ASC
        """,
    },
    {
        "id": "Q025",
        "tier": "disclosures_joins",
        "question": "Tìm 10 mã có chênh lệch lớn nhất giữa mức cổ tức tiền mặt cao nhất và thấp nhất từng công bố (chỉ tính mã có ít nhất 2 lần chia cổ tức E1).",
        "gold_sql": """
            SELECT ca.ticker, i.sector,
                   MIN(ca.cash_div_vnd) AS min_div,
                   MAX(ca.cash_div_vnd) AS max_div,
                   MAX(ca.cash_div_vnd) - MIN(ca.cash_div_vnd) AS spread_vnd
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE ca.event_code = 'E1' AND ca.cash_div_vnd IS NOT NULL
            GROUP BY ca.ticker, i.sector
            HAVING COUNT(*) >= 2
            ORDER BY spread_vnd DESC, ca.ticker ASC
            LIMIT 10
        """,
    },
]

# ---------------------------------------------------------------------------
# Tier 2: Analytical Window Functions (25 queries)
# ---------------------------------------------------------------------------
TIER2_WINDOW_ANALYTICS: list[dict[str, Any]] = [
    {
        "id": "Q026",
        "tier": "window_analytics",
        "question": "Tìm tất cả các chuỗi tăng trần liên tiếp (is_ceiling = TRUE) kéo dài từ 3 phiên trở lên trong giai đoạn 2024–2026, trả về mã, ngày bắt đầu, ngày kết thúc và độ dài chuỗi.",
        "gold_sql": """
            WITH numbered AS (
                SELECT ticker, trade_date, is_ceiling,
                       ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY trade_date) AS rn_all,
                       ROW_NUMBER() OVER (PARTITION BY ticker, is_ceiling ORDER BY trade_date) AS rn_flag
                FROM daily_prices
                WHERE trade_date BETWEEN DATE '2024-01-01' AND DATE '2026-10-30'
            ),
            streaks AS (
                SELECT ticker, MIN(trade_date) AS start_date, MAX(trade_date) AS end_date, COUNT(*) AS streak_len
                FROM numbered
                WHERE is_ceiling = TRUE
                GROUP BY ticker, (rn_all - rn_flag)
                HAVING COUNT(*) >= 3
            )
            SELECT ticker, start_date, end_date, streak_len
            FROM streaks
            ORDER BY streak_len DESC, start_date DESC, ticker ASC
            LIMIT 25
        """,
    },
    {
        "id": "Q027",
        "tier": "window_analytics",
        "question": "Tìm 15 mã có chuỗi khối ngoại mua ròng liên tiếp (foreign_net_val_vnd > 0) dài nhất trong năm 2025.",
        "gold_sql": """
            WITH flags AS (
                SELECT ticker, trade_date, foreign_net_val_vnd,
                       (foreign_net_val_vnd > 0) AS is_fnet_buy,
                       ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY trade_date) AS rn_all
                FROM daily_prices
                WHERE EXTRACT(YEAR FROM trade_date) = 2025
            ),
            grouped AS (
                SELECT ticker, trade_date, foreign_net_val_vnd, is_fnet_buy,
                       rn_all - ROW_NUMBER() OVER (PARTITION BY ticker, is_fnet_buy ORDER BY trade_date) AS grp
                FROM flags
            )
            SELECT ticker,
                   MIN(trade_date) AS streak_start,
                   MAX(trade_date) AS streak_end,
                   COUNT(*) AS consecutive_days,
                   ROUND(SUM(foreign_net_val_vnd) / 1e9, 2) AS net_buy_bn
            FROM grouped
            WHERE is_fnet_buy = TRUE
            GROUP BY ticker, grp
            ORDER BY consecutive_days DESC, net_buy_bn DESC, ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q028",
        "tier": "window_analytics",
        "question": "Với mỗi ngành có từ 4 mã trở lên có giá, xếp hạng top 2 cổ phiếu có thanh khoản trung bình 20 phiên gần nhất cao nhất (tính tới ngày giao dịch cuối cùng trong bảng giá).",
        "gold_sql": """
            WITH roll20 AS (
                SELECT ticker, trade_date,
                       AVG(value_vnd) OVER (
                           PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
                       ) AS ma20_val_vnd,
                       MAX(trade_date) OVER () AS last_d
                FROM daily_prices
            ),
            latest AS (
                SELECT r.ticker, i.sector, r.ma20_val_vnd
                FROM roll20 r
                JOIN issuers i ON r.ticker = i.ticker
                WHERE r.trade_date = r.last_d
            ),
            sec_counts AS (
                SELECT sector, COUNT(*) AS sec_n FROM latest GROUP BY sector HAVING COUNT(*) >= 4
            )
            SELECT l.sector, l.ticker, ROUND(l.ma20_val_vnd / 1e9, 2) AS ma20_val_bn,
                   RANK() OVER (PARTITION BY l.sector ORDER BY l.ma20_val_vnd DESC) AS sec_rank
            FROM latest l
            JOIN sec_counts s ON l.sector = s.sector
            QUALIFY sec_rank <= 2
            ORDER BY l.sector ASC, sec_rank ASC, l.ticker ASC
        """,
    },
    {
        "id": "Q029",
        "tier": "window_analytics",
        "question": "Tính mức sụt giảm tối đa từ đỉnh (max drawdown %) của 10 cổ phiếu VN30 trong năm 2025.",
        "gold_sql": """
            WITH running AS (
                SELECT dp.ticker, dp.trade_date, dp.close,
                       MAX(dp.close) OVER (
                           PARTITION BY dp.ticker ORDER BY dp.trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) AS peak_close
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE i.is_vn30 = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = 2025
            )
            SELECT ticker,
                   ROUND(MIN((close - peak_close) / peak_close) * 100.0, 2) AS max_drawdown_pct
            FROM running
            GROUP BY ticker
            ORDER BY max_drawdown_pct ASC, ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q030",
        "tier": "window_analytics",
        "question": "Tìm 15 phiên bùng nổ thanh khoản mạnh nhất năm 2025, nơi giá trị giao dịch phiên đó vượt ít nhất 2.5 lần trung bình trượt 20 phiên trước đó (từ phiên thứ 21 trở đi).",
        "gold_sql": """
            WITH stats AS (
                SELECT ticker, trade_date, value_vnd, pct_change,
                       AVG(value_vnd) OVER (
                           PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
                       ) AS prev20_avg_val,
                       COUNT(*) OVER (
                           PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
                       ) AS prev_cnt
                FROM daily_prices
            )
            SELECT ticker, trade_date,
                   ROUND(value_vnd / prev20_avg_val, 2) AS vol_spike_ratio,
                   pct_change
            FROM stats
            WHERE EXTRACT(YEAR FROM trade_date) = 2025
              AND prev_cnt = 20
              AND value_vnd >= 2.5 * prev20_avg_val
            ORDER BY vol_spike_ratio DESC, trade_date DESC, ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q031",
        "tier": "window_analytics",
        "question": "Tính tốc độ tăng trưởng lợi nhuận sau thuế (YoY %) quý 2/2025 so với cùng kỳ quý 2/2024 cho 15 cổ phiếu VN30 dẫn đầu.",
        "gold_sql": """
            WITH q_lag AS (
                SELECT f.ticker, f.fiscal_year, f.fiscal_quarter, f.net_income_bn,
                       LAG(f.net_income_bn, 4) OVER (
                           PARTITION BY f.ticker ORDER BY f.fiscal_year, f.fiscal_quarter
                       ) AS ni_yoy_prev
                FROM financials_quarterly f
                JOIN issuers i ON f.ticker = i.ticker
                WHERE i.is_vn30 = TRUE
            )
            SELECT ticker, net_income_bn, ni_yoy_prev,
                   ROUND(((net_income_bn - ni_yoy_prev) / ABS(ni_yoy_prev)) * 100.0, 2) AS yoy_pct
            FROM q_lag
            WHERE fiscal_year = 2025 AND fiscal_quarter = 2
              AND ni_yoy_prev IS NOT NULL AND ni_yoy_prev <> 0
            ORDER BY yoy_pct DESC, ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q032",
        "tier": "window_analytics",
        "question": "Đo lường biến động giá 5 phiên giao dịch trước và 5 phiên sau ngày công bố thông báo (announced_date) cho 15 sự kiện cổ tức tiền mặt (E1) năm 2024.",
        "gold_sql": """
            WITH px_win AS (
                SELECT ticker, trade_date, close,
                       LAG(close, 5) OVER (PARTITION BY ticker ORDER BY trade_date) AS close_m5,
                       LEAD(close, 5) OVER (PARTITION BY ticker ORDER BY trade_date) AS close_p5
                FROM daily_prices
            )
            SELECT ca.ticker, ca.announced_date, ca.cash_div_vnd,
                   ROUND(((pw.close - pw.close_m5) / pw.close_m5) * 100.0, 2) AS pre5_ret_pct,
                   ROUND(((pw.close_p5 - pw.close) / pw.close) * 100.0, 2) AS post5_ret_pct
            FROM corporate_actions ca
            JOIN px_win pw ON ca.ticker = pw.ticker AND ca.announced_date = pw.trade_date
            WHERE ca.event_code = 'E1'
              AND EXTRACT(YEAR FROM ca.announced_date) = 2024
              AND pw.close_m5 IS NOT NULL AND pw.close_p5 IS NOT NULL
            ORDER BY post5_ret_pct DESC, ca.announced_date ASC, ca.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q033",
        "tier": "window_analytics",
        "question": "Xác định 15 cổ phiếu có dòng tiền khối ngoại bán ròng cộng dồn lớn nhất trong 30 phiên giao dịch cuối cùng của năm 2025.",
        "gold_sql": """
            WITH ranked_25 AS (
                SELECT ticker, trade_date, foreign_net_val_vnd,
                       ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY trade_date DESC) AS rn_desc
                FROM daily_prices
                WHERE EXTRACT(YEAR FROM trade_date) = 2025
            )
            SELECT ticker, ROUND(SUM(foreign_net_val_vnd) / 1e9, 2) AS fnet_30d_bn
            FROM ranked_25
            WHERE rn_desc <= 30
            GROUP BY ticker
            ORDER BY fnet_30d_bn ASC, ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q034",
        "tier": "window_analytics",
        "question": "Tìm 15 mã có độ lệch chuẩn lợi suất ngày (volatility %) lớn nhất trên sàn HOSE trong quý 1 năm 2025.",
        "gold_sql": """
            SELECT dp.ticker,
                   COUNT(*) AS n_sessions,
                   ROUND(STDDEV_SAMP(dp.pct_change), 4) AS daily_vol_pct
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE i.exchange = 'HOSE'
              AND dp.trade_date BETWEEN DATE '2025-01-01' AND DATE '2025-03-31'
            GROUP BY dp.ticker
            HAVING COUNT(*) >= 30
            ORDER BY daily_vol_pct DESC, dp.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q035",
        "tier": "window_analytics",
        "question": "Với mỗi cổ phiếu VN30, tìm phiên giao dịch có giá trị giao dịch khối ngoại mua ròng cao nhất trong năm 2024 bằng QUALIFY.",
        "gold_sql": """
            SELECT dp.ticker, dp.trade_date, ROUND(dp.foreign_net_val_vnd / 1e9, 2) AS fnet_bn, dp.pct_change
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE i.is_vn30 = TRUE
              AND EXTRACT(YEAR FROM dp.trade_date) = 2024
            QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker ORDER BY dp.foreign_net_val_vnd DESC, dp.trade_date ASC) = 1
            ORDER BY fnet_bn DESC, dp.ticker ASC
        """,
    },
    {
        "id": "Q036",
        "tier": "window_analytics",
        "question": "Tính đường trung bình động 50 phiên (MA50) và 20 phiên (MA20) vào ngày cuối cùng năm 2025 của từng mã VN30, lọc các mã có MA20 > MA50.",
        "gold_sql": """
            WITH mas AS (
                SELECT dp.ticker, dp.trade_date, dp.close,
                       AVG(dp.close) OVER (PARTITION BY dp.ticker ORDER BY dp.trade_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS ma20,
                       AVG(dp.close) OVER (PARTITION BY dp.ticker ORDER BY dp.trade_date ROWS BETWEEN 49 PRECEDING AND CURRENT ROW) AS ma50
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE i.is_vn30 = TRUE AND dp.trade_date <= DATE '2025-12-31'
            )
            SELECT ticker, trade_date, ROUND(close, 2) AS close, ROUND(ma20, 2) AS ma20, ROUND(ma50, 2) AS ma50
            FROM mas
            QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY trade_date DESC) = 1
                AND ma20 > ma50
            ORDER BY (ma20 - ma50) / ma50 DESC, ticker ASC
        """,
    },
    {
        "id": "Q037",
        "tier": "window_analytics",
        "question": "Tìm 15 cổ phiếu có sự cải thiện ROE quý liền kề (QoQ) mạnh nhất trong quý 3/2025.",
        "gold_sql": """
            WITH q_diff AS (
                SELECT ticker, fiscal_year, fiscal_quarter, roe,
                       LAG(roe, 1) OVER (PARTITION BY ticker ORDER BY fiscal_year, fiscal_quarter) AS prev_roe
                FROM financials_quarterly
            )
            SELECT ticker, prev_roe, roe, ROUND(roe - prev_roe, 2) AS roe_gain_pp
            FROM q_diff
            WHERE fiscal_year = 2025 AND fiscal_quarter = 3 AND prev_roe IS NOT NULL
            ORDER BY roe_gain_pp DESC, ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q038",
        "tier": "window_analytics",
        "question": "Tính tổng doanh thu lũy kế (cumulative sum) 4 quý năm 2025 cho 10 doanh nghiệp có doanh thu cả năm 2025 lớn nhất.",
        "gold_sql": """
            SELECT ticker, fiscal_quarter, revenue_bn,
                   ROUND(SUM(revenue_bn) OVER (
                       PARTITION BY ticker ORDER BY fiscal_quarter ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ), 2) AS ytd_revenue_bn
            FROM financials_quarterly
            WHERE fiscal_year = 2025
              AND ticker IN (
                  SELECT ticker FROM financials_quarterly
                  WHERE fiscal_year = 2025
                  GROUP BY ticker
                  ORDER BY SUM(revenue_bn) DESC, ticker ASC
                  LIMIT 10
              )
            ORDER BY ticker ASC, fiscal_quarter ASC
        """,
    },
    {
        "id": "Q039",
        "tier": "window_analytics",
        "question": "Tìm 15 cặp (ngành, năm) có tỷ trọng thanh khoản của mã dẫn đầu ngành vượt quá 25% tổng thanh khoản cả ngành trong năm 2024.",
        "gold_sql": """
            WITH ticker_sec AS (
                SELECT i.sector, dp.ticker, SUM(dp.value_vnd) AS t_val
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE EXTRACT(YEAR FROM dp.trade_date) = 2024
                GROUP BY i.sector, dp.ticker
            ),
            shares AS (
                SELECT sector, ticker, t_val,
                       SUM(t_val) OVER (PARTITION BY sector) AS sec_val,
                       ROW_NUMBER() OVER (PARTITION BY sector ORDER BY t_val DESC) AS rk
                FROM ticker_sec
            )
            SELECT sector, ticker AS top_ticker,
                   ROUND((t_val / sec_val) * 100.0, 2) AS share_pct
            FROM shares
            WHERE rk = 1 AND (t_val / sec_val) > 0.25
            ORDER BY share_pct DESC, sector ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q040",
        "tier": "window_analytics",
        "question": "Tìm 15 phiên có biên độ dao động trong ngày ((high - low) / open * 100) lớn nhất trong năm 2026 trên sàn HNX.",
        "gold_sql": """
            SELECT dp.ticker, dp.trade_date, dp.open, dp.high, dp.low,
                   ROUND(((dp.high - dp.low) / dp.open) * 100.0, 2) AS intraday_range_pct
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE i.exchange = 'HNX'
              AND EXTRACT(YEAR FROM dp.trade_date) = 2026
            ORDER BY intraday_range_pct DESC, dp.trade_date DESC, dp.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q041",
        "tier": "window_analytics",
        "question": "Tính trung bình khối lượng khớp lệnh 10 phiên liền trước ngày công bố sự kiện E1 năm 2025 cho 15 thương vụ đầu tiên.",
        "gold_sql": """
            WITH px_roll AS (
                SELECT ticker, trade_date,
                       AVG(volume) OVER (
                           PARTITION BY ticker ORDER BY trade_date ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
                       ) AS pre10_avg_vol
                FROM daily_prices
            )
            SELECT ca.ticker, ca.announced_date, ca.cash_div_vnd, ROUND(pr.pre10_avg_vol, 0) AS pre10_avg_vol
            FROM corporate_actions ca
            JOIN px_roll pr ON ca.ticker = pr.ticker AND ca.announced_date = pr.trade_date
            WHERE ca.event_code = 'E1'
              AND EXTRACT(YEAR FROM ca.announced_date) = 2025
              AND pr.pre10_avg_vol IS NOT NULL
            ORDER BY ca.announced_date ASC, ca.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q042",
        "tier": "window_analytics",
        "question": "Tìm 10 cổ phiếu có số quý liên tiếp lợi nhuận sau thuế tăng trưởng dương (QoQ > 0) dài nhất trong giai đoạn 2022–2026.",
        "gold_sql": """
            WITH diffs AS (
                SELECT ticker, fiscal_year, fiscal_quarter,
                       (fiscal_year * 4 + fiscal_quarter) AS q_idx,
                       net_income_bn - LAG(net_income_bn) OVER (PARTITION BY ticker ORDER BY fiscal_year, fiscal_quarter) AS qoq_diff
                FROM financials_quarterly
            ),
            pos AS (
                SELECT ticker, q_idx,
                       q_idx - ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY q_idx) AS grp
                FROM diffs
                WHERE qoq_diff > 0
            )
            SELECT ticker, COUNT(*) AS max_growth_streak
            FROM pos
            GROUP BY ticker, grp
            QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY COUNT(*) DESC) = 1
            ORDER BY max_growth_streak DESC, ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q043",
        "tier": "window_analytics",
        "question": "Tính phân vị thứ 90 (percentile 90%) của giá trị giao dịch ngày trong năm 2025 cho 15 cổ phiếu đầu bảng chữ cái trong VN30.",
        "gold_sql": """
            SELECT dp.ticker,
                   ROUND(QUANTILE_CONT(dp.value_vnd, 0.5) / 1e9, 2) AS median_val_bn,
                   ROUND(QUANTILE_CONT(dp.value_vnd, 0.9) / 1e9, 2) AS p90_val_bn
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE i.is_vn30 = TRUE AND EXTRACT(YEAR FROM dp.trade_date) = 2025
            GROUP BY dp.ticker
            ORDER BY dp.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q044",
        "tier": "window_analytics",
        "question": "Xếp hạng các ngành theo tổng dòng tiền mua ròng khối ngoại trong nửa đầu năm 2025 (từ 01/01/2025 đến 30/06/2025).",
        "gold_sql": """
            SELECT i.sector,
                   ROUND(SUM(dp.foreign_net_val_vnd) / 1e9, 2) AS net_foreign_bn,
                   RANK() OVER (ORDER BY SUM(dp.foreign_net_val_vnd) DESC) AS sector_rank
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE dp.trade_date BETWEEN DATE '2025-01-01' AND DATE '2025-06-30'
            GROUP BY i.sector
            ORDER BY sector_rank ASC, i.sector ASC
        """,
    },
    {
        "id": "Q045",
        "tier": "window_analytics",
        "question": "Tìm 15 mã có tổng số phiên tăng trần nhiều nhất từ 2024 đến 2026 và hiển thị phần trăm đóng góp của chúng trong tổng số phiên trần toàn thị trường.",
        "gold_sql": """
            WITH cnts AS (
                SELECT ticker, COUNT(*) FILTER (WHERE is_ceiling) AS ceil_days
                FROM daily_prices
                WHERE trade_date >= DATE '2024-01-01'
                GROUP BY ticker
                HAVING COUNT(*) FILTER (WHERE is_ceiling) > 0
            )
            SELECT ticker, ceil_days,
                   ROUND((ceil_days * 100.0) / SUM(ceil_days) OVER (), 2) AS share_of_market_pct
            FROM cnts
            ORDER BY ceil_days DESC, ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q046",
        "tier": "window_analytics",
        "question": "Tính lợi suất lũy kế theo từng tháng năm 2025 của top 5 mã VN30 đầu bảng chữ cái dựa trên giá đóng cửa cuối tháng so với cuối tháng trước.",
        "gold_sql": """
            WITH month_end AS (
                SELECT dp.ticker,
                       DATE_TRUNC('month', dp.trade_date)::DATE AS month_start,
                       dp.close
                FROM daily_prices dp
                WHERE dp.ticker IN ('ACB', 'BCM', 'BID', 'BVH', 'CTG')
                  AND dp.trade_date BETWEEN DATE '2024-12-01' AND DATE '2025-12-31'
                QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.ticker, DATE_TRUNC('month', dp.trade_date) ORDER BY dp.trade_date DESC) = 1
            ),
            ret AS (
                SELECT ticker, month_start, close,
                       ROUND(((close - LAG(close) OVER (PARTITION BY ticker ORDER BY month_start))
                              / LAG(close) OVER (PARTITION BY ticker ORDER BY month_start)) * 100.0, 2) AS mom_ret_pct
                FROM month_end
            )
            SELECT ticker, month_start, close, mom_ret_pct
            FROM ret
            WHERE EXTRACT(YEAR FROM month_start) = 2025 AND mom_ret_pct IS NOT NULL
            ORDER BY ticker ASC, month_start ASC
        """,
    },
    {
        "id": "Q047",
        "tier": "window_analytics",
        "question": "Tìm 10 cổ phiếu có khoảng cách giữa ngày công bố thông báo VSDC gần nhất với thông báo VSDC liền trước ngắn nhất (nhiều tin liên tiếp).",
        "gold_sql": """
            WITH gaps AS (
                SELECT ticker, trade_date,
                       DATE_DIFF('day', LAG(trade_date) OVER (PARTITION BY ticker ORDER BY trade_date, disclosure_id), trade_date) AS days_since_prev
                FROM disclosures
                WHERE source = 'VSDC'
            )
            SELECT ticker, trade_date, days_since_prev
            FROM gaps
            WHERE days_since_prev IS NOT NULL AND days_since_prev > 0
            ORDER BY days_since_prev ASC, trade_date DESC, ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q048",
        "tier": "window_analytics",
        "question": "Tính trung bình di động 4 quý gần nhất (TTM) của lợi nhuận sau thuế (net_income_bn) cho từng cổ phiếu VN30 tại quý 2/2026.",
        "gold_sql": """
            WITH ttm AS (
                SELECT f.ticker, f.fiscal_year, f.fiscal_quarter,
                       SUM(f.net_income_bn) OVER (
                           PARTITION BY f.ticker ORDER BY f.fiscal_year, f.fiscal_quarter ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
                       ) AS ttm_ni_bn
                FROM financials_quarterly f
                JOIN issuers i ON f.ticker = i.ticker
                WHERE i.is_vn30 = TRUE
            )
            SELECT ticker, ROUND(ttm_ni_bn, 2) AS ttm_net_income_bn
            FROM ttm
            WHERE fiscal_year = 2026 AND fiscal_quarter = 2
            ORDER BY ttm_net_income_bn DESC, ticker ASC
        """,
    },
    {
        "id": "Q049",
        "tier": "window_analytics",
        "question": "Tìm 15 mã có độ chênh lệch lớn nhất giữa giá đóng cửa cao nhất và thấp nhất trong năm 2025 (tính theo % so với đáy năm).",
        "gold_sql": """
            SELECT ticker,
                   MIN(low) AS yr_low,
                   MAX(high) AS yr_high,
                   ROUND(((MAX(high) - MIN(low)) / MIN(low)) * 100.0, 2) AS range_from_low_pct
            FROM daily_prices
            WHERE EXTRACT(YEAR FROM trade_date) = 2025
            GROUP BY ticker
            ORDER BY range_from_low_pct DESC, ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q050",
        "tier": "window_analytics",
        "question": "Liệt kê top 3 công ty có P/B cao nhất trong từng quý của năm 2025 thuộc rổ VN30.",
        "gold_sql": """
            SELECT f.fiscal_quarter, f.ticker, f.pb,
                   DENSE_RANK() OVER (PARTITION BY f.fiscal_quarter ORDER BY f.pb DESC, f.ticker ASC) AS rk
            FROM financials_quarterly f
            JOIN issuers i ON f.ticker = i.ticker
            WHERE i.is_vn30 = TRUE AND f.fiscal_year = 2025
            QUALIFY rk <= 3
            ORDER BY f.fiscal_quarter ASC, rk ASC, f.ticker ASC
        """,
    },
]

# ---------------------------------------------------------------------------
# Tier 3: Point-in-Time ASOF JOIN & Vietnamese Financial Jargon (25 queries)
# ---------------------------------------------------------------------------
TIER3_PIT_ASOF_JARGON: list[dict[str, Any]] = [
    {
        "id": "Q051",
        "tier": "pit_asof_jargon",
        "question": "Dùng ASOF JOIN chuẩn point-in-time (published_utc <= trade_date), lọc top 15 cổ phiếu tại ngày 2025-08-15 có ROE > 15% và P/E < 25, kèm thanh khoản phiên đó.",
        "gold_sql": """
            WITH px AS (
                SELECT ticker, trade_date, close, value_vnd
                FROM daily_prices
                WHERE trade_date = DATE '2025-08-15'
            )
            SELECT p.ticker, p.close, ROUND(p.value_vnd / 1e9, 2) AS liquidity_bn,
                   f.fiscal_year, f.fiscal_quarter, f.roe, f.pe, CAST(f.published_utc AS DATE) AS pub_date
            FROM px p
            ASOF JOIN financials_quarterly f
              ON p.ticker = f.ticker AND p.trade_date >= CAST(f.published_utc AS DATE)
            WHERE f.roe > 15.0 AND f.pe < 25.0
            ORDER BY f.roe DESC, p.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q052",
        "tier": "pit_asof_jargon",
        "question": "Tại đúng ngày công bố báo cáo tài chính (point-in-time) bằng ASOF JOIN, tính vốn hóa thị trường (tỷ đồng) tại phiên 2026-06-15 cho 15 cổ phiếu VN30 vốn hóa lớn nhất.",
        "gold_sql": """
            WITH px AS (
                SELECT dp.ticker, dp.trade_date, dp.close, i.listed_shares, i.sector
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE dp.trade_date = DATE '2026-06-15' AND i.is_vn30 = TRUE
            )
            SELECT p.ticker, p.sector,
                   ROUND((p.listed_shares * p.close * 1000.0) / 1e9, 2) AS mcap_bn,
                   f.roe, f.pb
            FROM px p
            ASOF JOIN financials_quarterly f
              ON p.ticker = f.ticker AND p.trade_date >= CAST(f.published_utc AS DATE)
            ORDER BY mcap_bn DESC, p.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q053",
        "tier": "pit_asof_jargon",
        "question": "Tính tỷ suất cổ tức tiền mặt (dividend yield %) tại ngày GDKHQ (ex_date) cho 15 đợt chia cổ tức tiền mặt (E1) có tỷ suất cao nhất từ năm 2024 trở đi.",
        "gold_sql": """
            SELECT ca.ticker, ca.ex_date, ca.cash_div_vnd, dp.close,
                   ROUND((ca.cash_div_vnd / (dp.close * 1000.0)) * 100.0, 2) AS div_yield_pct
            FROM corporate_actions ca
            JOIN daily_prices dp ON ca.ticker = dp.ticker AND ca.ex_date = dp.trade_date
            WHERE ca.event_code = 'E1'
              AND ca.ex_date >= DATE '2024-01-01'
              AND ca.cash_div_vnd IS NOT NULL
            ORDER BY div_yield_pct DESC, ca.ex_date DESC, ca.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q054",
        "tier": "pit_asof_jargon",
        "question": "Dùng ASOF JOIN để ghép dữ liệu tài chính khả dụng gần nhất tại thời điểm VSDC công bố quyền mua (E4), tính chiết khấu giá chào bán so với thị giá cùng ngày.",
        "gold_sql": """
            WITH events_px AS (
                SELECT ca.ticker, ca.announced_date, ca.offer_price_vnd, dp.close
                FROM corporate_actions ca
                JOIN daily_prices dp ON ca.ticker = dp.ticker AND ca.announced_date = dp.trade_date
                WHERE ca.event_code = 'E4' AND ca.offer_price_vnd IS NOT NULL
            )
            SELECT e.ticker, e.announced_date, e.close AS market_close_k,
                   e.offer_price_vnd,
                   ROUND((1.0 - (e.offer_price_vnd / (e.close * 1000.0))) * 100.0, 2) AS discount_pct,
                   f.fiscal_year, f.fiscal_quarter, f.pb
            FROM events_px e
            ASOF JOIN financials_quarterly f
              ON e.ticker = f.ticker AND e.announced_date >= CAST(f.published_utc AS DATE)
            ORDER BY e.announced_date DESC, e.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q055",
        "tier": "pit_asof_jargon",
        "question": "Tìm 15 mã bị khối ngoại bán ròng mạnh nhất tính theo tổng giá trị trong tháng 10/2025, kèm chỉ số ROE point-in-time mới nhất tính đến ngày 2025-10-31.",
        "gold_sql": """
            WITH fnet AS (
                SELECT ticker, SUM(foreign_net_val_vnd) AS net_val_vnd
                FROM daily_prices
                WHERE trade_date BETWEEN DATE '2025-10-01' AND DATE '2025-10-31'
                GROUP BY ticker
            ),
            pit AS (
                SELECT ticker, roe, pe, ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY published_utc DESC) AS rn
                FROM financials_quarterly
                WHERE CAST(published_utc AS DATE) <= DATE '2025-10-31'
            )
            SELECT f.ticker, ROUND(f.net_val_vnd / 1e9, 2) AS foreign_net_bn, p.roe, p.pe
            FROM fnet f
            JOIN pit p ON f.ticker = p.ticker AND p.rn = 1
            WHERE f.net_val_vnd < 0
            ORDER BY f.net_val_vnd ASC, f.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q056",
        "tier": "pit_asof_jargon",
        "question": "Liệt kê các cổ phiếu VN30 trong phiên 2025-09-10 có thanh khoản trên 50 tỷ đồng và định giá P/B point-in-time nhỏ hơn 2.5.",
        "gold_sql": """
            WITH px AS (
                SELECT dp.ticker, dp.trade_date, dp.close, dp.value_vnd
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE dp.trade_date = DATE '2025-09-10'
                  AND i.is_vn30 = TRUE
                  AND dp.value_vnd > 5e10
            )
            SELECT p.ticker, p.close, ROUND(p.value_vnd / 1e9, 2) AS turnover_bn, f.pb, f.pe, f.roe
            FROM px p
            ASOF JOIN financials_quarterly f
              ON p.ticker = f.ticker AND p.trade_date >= CAST(f.published_utc AS DATE)
            WHERE f.pb < 2.5
            ORDER BY f.pb ASC, p.ticker ASC
        """,
    },
    {
        "id": "Q057",
        "tier": "pit_asof_jargon",
        "question": "Tính tỷ lệ nợ trên vốn chủ sở hữu ((total_assets_bn - equity_bn) / equity_bn) khả dụng tại ngày 2026-03-02 cho 15 cổ phiếu ngành Bất động sản và Xây dựng.",
        "gold_sql": """
            WITH target_d AS (
                SELECT i.ticker, i.sector, DATE '2026-03-02' AS asof_d
                FROM issuers i
                WHERE i.sector IN ('Bất động sản', 'Xây dựng')
            )
            SELECT t.ticker, t.sector, f.fiscal_year, f.fiscal_quarter,
                   ROUND((f.total_assets_bn - f.equity_bn) / f.equity_bn, 2) AS debt_to_equity
            FROM target_d t
            ASOF JOIN financials_quarterly f
              ON t.ticker = f.ticker AND t.asof_d >= CAST(f.published_utc AS DATE)
            ORDER BY debt_to_equity DESC, t.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q058",
        "tier": "pit_asof_jargon",
        "question": "Tìm 15 ngày mà một cổ phiếu bất kỳ tăng kịch trần (is_ceiling) đồng thời khối ngoại mua ròng trong năm 2025, kèm trạng thái BCTC point-in-time ngày hôm đó.",
        "gold_sql": """
            WITH hits AS (
                SELECT ticker, trade_date, close, pct_change, foreign_net_val_vnd
                FROM daily_prices
                WHERE is_ceiling = TRUE
                  AND foreign_net_val_vnd > 0
                  AND EXTRACT(YEAR FROM trade_date) = 2025
            )
            SELECT h.ticker, h.trade_date, h.close, h.pct_change,
                   ROUND(h.foreign_net_val_vnd / 1e9, 2) AS fnet_bn, f.roe, f.pe
            FROM hits h
            ASOF JOIN financials_quarterly f
              ON h.ticker = f.ticker AND h.trade_date >= CAST(f.published_utc AS DATE)
            ORDER BY h.foreign_net_val_vnd DESC, h.trade_date DESC, h.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q059",
        "tier": "pit_asof_jargon",
        "question": "Lấy 3 quý báo cáo tài chính gần nhất được công bố tính tới ngày 2025-11-01 của mã FPT.",
        "gold_sql": """
            SELECT ticker, fiscal_year, fiscal_quarter, period_end,
                   CAST(published_utc AS DATE) AS pub_date,
                   revenue_bn, net_income_bn, roe
            FROM financials_quarterly
            WHERE ticker = 'FPT'
              AND CAST(published_utc AS DATE) <= DATE '2025-11-01'
            ORDER BY published_utc DESC
            LIMIT 3
        """,
    },
    {
        "id": "Q060",
        "tier": "pit_asof_jargon",
        "question": "Tìm 15 thương vụ chia cổ tức cổ phiếu hoặc cổ phiếu thưởng (E2) có tỷ lệ từ 20% trở lên trên sàn HOSE giai đoạn 2023–2026.",
        "gold_sql": """
            SELECT ca.ticker, i.sector, ca.announced_date, ca.ex_date,
                   ROUND(ca.stock_div_ratio * 100.0, 2) AS bonus_pct
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE i.exchange = 'HOSE'
              AND ca.event_code = 'E2'
              AND ca.stock_div_ratio >= 0.20
              AND ca.announced_date BETWEEN DATE '2023-01-01' AND DATE '2026-12-31'
            ORDER BY ca.stock_div_ratio DESC, ca.announced_date DESC, ca.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q061",
        "tier": "pit_asof_jargon",
        "question": "Kiểm tra độ trễ công bố BCTC (số ngày từ period_end đến CAST(published_utc AS DATE)) trung bình theo từng quý (Q1..Q4) trên toàn thị trường.",
        "gold_sql": """
            SELECT fiscal_quarter,
                   COUNT(*) AS n_reports,
                   ROUND(AVG(DATE_DIFF('day', period_end, CAST(published_utc AS DATE))), 2) AS avg_filing_lag_days,
                   MAX(DATE_DIFF('day', period_end, CAST(published_utc AS DATE))) AS max_lag_days
            FROM financials_quarterly
            GROUP BY fiscal_quarter
            ORDER BY fiscal_quarter ASC
        """,
    },
    {
        "id": "Q062",
        "tier": "pit_asof_jargon",
        "question": "Dùng ASOF JOIN ghép lợi nhuận quý khả dụng với phiên đầu tiên của năm 2026 (2026-01-02) để tính biên lợi nhuận ròng (net_income_bn / revenue_bn * 100) của các mã Ngân hàng.",
        "gold_sql": """
            WITH px AS (
                SELECT dp.ticker, dp.trade_date, dp.close
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE i.sector = 'Ngân hàng' AND dp.trade_date = DATE '2026-01-02'
            )
            SELECT p.ticker, p.close, f.fiscal_year, f.fiscal_quarter,
                   ROUND((f.net_income_bn / f.revenue_bn) * 100.0, 2) AS net_margin_pct
            FROM px p
            ASOF JOIN financials_quarterly f
              ON p.ticker = f.ticker AND p.trade_date >= CAST(f.published_utc AS DATE)
            ORDER BY net_margin_pct DESC, p.ticker ASC
        """,
    },
    {
        "id": "Q063",
        "tier": "pit_asof_jargon",
        "question": "Tìm các phiên giảm sàn (is_floor = TRUE) trên sàn HOSE trong năm 2025 mà vẫn được khối ngoại mua ròng trên 1 tỷ đồng.",
        "gold_sql": """
            SELECT dp.ticker, i.sector, dp.trade_date, dp.pct_change,
                   ROUND(dp.foreign_net_val_vnd / 1e9, 2) AS fnet_bn
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE i.exchange = 'HOSE'
              AND dp.is_floor = TRUE
              AND EXTRACT(YEAR FROM dp.trade_date) = 2025
              AND dp.foreign_net_val_vnd > 1e9
            ORDER BY fnet_bn DESC, dp.trade_date DESC, dp.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q064",
        "tier": "pit_asof_jargon",
        "question": "Tại ngày 2025-07-15, xếp hạng 10 mã VN30 có EPS khả dụng point-in-time (published_utc <= ngày đó) cao nhất kèm giá đóng cửa.",
        "gold_sql": """
            WITH px AS (
                SELECT dp.ticker, dp.trade_date, dp.close
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE dp.trade_date = DATE '2025-07-15' AND i.is_vn30 = TRUE
            )
            SELECT p.ticker, p.close, f.eps, f.pe, f.fiscal_year, f.fiscal_quarter
            FROM px p
            ASOF JOIN financials_quarterly f
              ON p.ticker = f.ticker AND p.trade_date >= CAST(f.published_utc AS DATE)
            ORDER BY f.eps DESC, p.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q065",
        "tier": "pit_asof_jargon",
        "question": "Tìm 15 mã có tổng giá trị giao dịch ngày (thanh khoản) lớn hơn 100 tỷ đồng trong phiên gần nhất có dữ liệu của toàn thị trường.",
        "gold_sql": """
            WITH last_d AS (SELECT MAX(trade_date) AS max_d FROM daily_prices)
            SELECT dp.ticker, i.exchange, i.sector, dp.close,
                   ROUND(dp.value_vnd / 1e9, 2) AS liquidity_bn
            FROM daily_prices dp
            JOIN last_d l ON dp.trade_date = l.max_d
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE dp.value_vnd > 1e11
            ORDER BY liquidity_bn DESC, dp.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q066",
        "tier": "pit_asof_jargon",
        "question": "So sánh số ngày mà thông báo VSDC công bố từ 17h00 chiều trở đi (sau giờ đóng cửa thị trường UTC >= 10:00) so với trong giờ hành chính theo từng sàn.",
        "gold_sql": """
            SELECT exchange,
                   COUNT(*) FILTER (WHERE EXTRACT(HOUR FROM posted_utc) >= 10) AS after_market_cnt,
                   COUNT(*) FILTER (WHERE EXTRACT(HOUR FROM posted_utc) < 10) AS intraday_cnt
            FROM disclosures
            WHERE source = 'VSDC'
            GROUP BY exchange
            ORDER BY exchange ASC
        """,
    },
    {
        "id": "Q067",
        "tier": "pit_asof_jargon",
        "question": "Liệt kê 15 mã có vốn hóa lớn hơn 50,000 tỷ đồng vào phiên 2025-12-15 và có ít nhất 1 lần trả cổ tức tiền mặt từ năm 2024 trở đi.",
        "gold_sql": """
            SELECT dp.ticker, i.sector,
                   ROUND((i.listed_shares * dp.close * 1000.0) / 1e9, 2) AS mcap_bn
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE dp.trade_date = DATE '2025-12-15'
              AND (i.listed_shares * dp.close * 1000.0) > 5e13
              AND EXISTS (
                  SELECT 1 FROM corporate_actions ca
                  WHERE ca.ticker = dp.ticker AND ca.event_code = 'E1' AND ca.announced_date >= DATE '2024-01-01'
              )
            ORDER BY mcap_bn DESC, dp.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q068",
        "tier": "pit_asof_jargon",
        "question": "Tính tổng vốn hóa thị trường (tỷ đồng) theo từng ngành tại phiên 2026-09-15 bằng dữ liệu giá và listed_shares.",
        "gold_sql": """
            SELECT i.sector,
                   COUNT(*) AS n_tickers,
                   ROUND(SUM(i.listed_shares * dp.close * 1000.0) / 1e9, 2) AS sector_mcap_bn
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE dp.trade_date = DATE '2026-09-15'
            GROUP BY i.sector
            ORDER BY sector_mcap_bn DESC, i.sector ASC
        """,
    },
    {
        "id": "Q069",
        "tier": "pit_asof_jargon",
        "question": "Dùng ASOF JOIN kiểm tra trạng thái P/E và ROE point-in-time của các cổ phiếu thuộc ngành Thép tại phiên 2025-05-15.",
        "gold_sql": """
            WITH px AS (
                SELECT dp.ticker, dp.trade_date, dp.close
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE i.sector = 'Thép' AND dp.trade_date = DATE '2025-05-15'
            )
            SELECT p.ticker, p.close, f.fiscal_year, f.fiscal_quarter, f.pe, f.pb, f.roe
            FROM px p
            ASOF JOIN financials_quarterly f
              ON p.ticker = f.ticker AND p.trade_date >= CAST(f.published_utc AS DATE)
            ORDER BY f.roe DESC, p.ticker ASC
        """,
    },
    {
        "id": "Q070",
        "tier": "pit_asof_jargon",
        "question": "Tìm 15 thông báo công bố thông tin trên VSDC có số ngày giữa announced_date và record_date đúng bằng hoặc lớn hơn 14 ngày trong năm 2025.",
        "gold_sql": """
            SELECT ca.ticker, ca.event_code, ca.announced_date, ca.record_date,
                   DATE_DIFF('day', ca.announced_date, ca.record_date) AS notice_to_record_days
            FROM corporate_actions ca
            WHERE EXTRACT(YEAR FROM ca.announced_date) = 2025
              AND DATE_DIFF('day', ca.announced_date, ca.record_date) >= 14
            ORDER BY notice_to_record_days DESC, ca.announced_date DESC, ca.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q071",
        "tier": "pit_asof_jargon",
        "question": "Lấy 10 phiên giao dịch có tỷ lệ khối ngoại mua ròng trên tổng thanh khoản phiên (foreign_net_val_vnd / value_vnd * 100) cao nhất của mã VCB trong năm 2025.",
        "gold_sql": """
            SELECT trade_date, close, ROUND(value_vnd / 1e9, 2) AS val_bn,
                   ROUND((foreign_net_val_vnd / value_vnd) * 100.0, 2) AS foreign_share_pct
            FROM daily_prices
            WHERE ticker = 'VCB'
              AND EXTRACT(YEAR FROM trade_date) = 2025
              AND value_vnd > 0
            ORDER BY foreign_share_pct DESC, trade_date DESC
            LIMIT 10
        """,
    },
    {
        "id": "Q072",
        "tier": "pit_asof_jargon",
        "question": "Tìm 10 mã không thuộc VN30 nhưng có giá trị tài sản tổng hợp (total_assets_bn) point-in-time tính đến 2026-06-01 cao nhất.",
        "gold_sql": """
            WITH target AS (
                SELECT ticker, DATE '2026-06-01' AS asof_d
                FROM issuers
                WHERE is_vn30 = FALSE
            )
            SELECT t.ticker, f.total_assets_bn, f.equity_bn, f.fiscal_year, f.fiscal_quarter
            FROM target t
            ASOF JOIN financials_quarterly f
              ON t.ticker = f.ticker AND t.asof_d >= CAST(f.published_utc AS DATE)
            ORDER BY f.total_assets_bn DESC, t.ticker ASC
            LIMIT 10
        """,
    },
    {
        "id": "Q073",
        "tier": "pit_asof_jargon",
        "question": "Tính tổng số tiền cổ tức tiền mặt ước tính phải chi trả (listed_shares * cash_div_vnd, quy ra tỷ đồng) cho 15 đợt E1 lớn nhất của nhóm VN30.",
        "gold_sql": """
            SELECT ca.ticker, ca.announced_date, ca.cash_div_vnd,
                   ROUND((i.listed_shares * ca.cash_div_vnd) / 1e9, 2) AS est_payout_bn
            FROM corporate_actions ca
            JOIN issuers i ON ca.ticker = i.ticker
            WHERE i.is_vn30 = TRUE AND ca.event_code = 'E1' AND ca.cash_div_vnd IS NOT NULL
            ORDER BY est_payout_bn DESC, ca.announced_date DESC, ca.ticker ASC
            LIMIT 15
        """,
    },
    {
        "id": "Q074",
        "tier": "pit_asof_jargon",
        "question": "Tìm những ngày giao dịch trong năm 2025 mà đồng thời có ít nhất 5 mã VN30 cùng tăng giá trên 3%.",
        "gold_sql": """
            SELECT dp.trade_date, COUNT(*) AS strong_gainers
            FROM daily_prices dp
            JOIN issuers i ON dp.ticker = i.ticker
            WHERE i.is_vn30 = TRUE
              AND EXTRACT(YEAR FROM dp.trade_date) = 2025
              AND dp.pct_change > 3.0
            GROUP BY dp.trade_date
            HAVING COUNT(*) >= 5
            ORDER BY strong_gainers DESC, dp.trade_date DESC
            LIMIT 15
        """,
    },
    {
        "id": "Q075",
        "tier": "pit_asof_jargon",
        "question": "Dùng ASOF JOIN để xác định hệ số quay vòng vốn chủ sở hữu (revenue_bn / equity_bn) khả dụng tại ngày 2026-08-03 cho 15 cổ phiếu VN30 đầu tiên theo tên.",
        "gold_sql": """
            WITH px AS (
                SELECT dp.ticker, dp.trade_date
                FROM daily_prices dp
                JOIN issuers i ON dp.ticker = i.ticker
                WHERE dp.trade_date = DATE '2026-08-03' AND i.is_vn30 = TRUE
            )
            SELECT p.ticker, f.fiscal_year, f.fiscal_quarter,
                   ROUND(f.revenue_bn / f.equity_bn, 4) AS equity_turnover
            FROM px p
            ASOF JOIN financials_quarterly f
              ON p.ticker = f.ticker AND p.trade_date >= CAST(f.published_utc AS DATE)
            ORDER BY p.ticker ASC
            LIMIT 15
        """,
    },
]

# ---------------------------------------------------------------------------
# Tier 4: Real DuckDB Error-Repair (15 queries - error captured dynamically from primary DB)
# ---------------------------------------------------------------------------
TIER4_ERROR_REPAIR_SPECS: list[dict[str, Any]] = [
    {
        "id": "Q076",
        "tier": "error_repair",
        "question": "Liệt kê 10 mã có thanh khoản trung bình năm 2025 lớn nhất trên sàn HOSE kèm tên ngành.",
        "broken_sql": "SELECT ticker, sector, AVG(value_vnd) AS avg_val FROM daily_prices JOIN issuers USING (ticker) WHERE exchange = 'HOSE' AND YEAR(trade_date) = 2025 GROUP BY 1 ORDER BY avg_val DESC LIMIT 10",
        "gold_sql": "SELECT i.ticker, i.sector, AVG(dp.value_vnd) AS avg_val FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = 'HOSE' AND YEAR(dp.trade_date) = 2025 GROUP BY i.ticker, i.sector ORDER BY avg_val DESC, i.ticker ASC LIMIT 10",
    },
    {
        "id": "Q077",
        "tier": "error_repair",
        "question": "Lọc các mã tăng trần trên sàn HNX trong năm 2025, trả về 15 dòng đầu theo ngày giảm dần.",
        "broken_sql": "SELECT dp.ticker, dp.trade_date, dp.close FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = 'HNX' AND dp.is_ceiling = TRUE AND dp.trade_date >= DATE '01/01/2025' AND dp.trade_date <= DATE '31/12/2025' ORDER BY dp.trade_date DESC LIMIT 15",
        "gold_sql": "SELECT dp.ticker, dp.trade_date, dp.close FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE i.exchange = 'HNX' AND dp.is_ceiling = TRUE AND dp.trade_date BETWEEN DATE '2025-01-01' AND DATE '2025-12-31' ORDER BY dp.trade_date DESC, dp.ticker ASC LIMIT 15",
    },
    {
        "id": "Q078",
        "tier": "error_repair",
        "question": "Tìm 10 cổ phiếu có tổng cổ tức tiền mặt (E1) cao nhất năm 2024.",
        "broken_sql": "SELECT ticker, SUM(cash_div) AS total_div FROM corporate_actions WHERE event_code = 'E1' AND EXTRACT(YEAR FROM announced_date) = 2024 GROUP BY ticker ORDER BY total_div DESC LIMIT 10",
        "gold_sql": "SELECT ticker, SUM(cash_div_vnd) AS total_div FROM corporate_actions WHERE event_code = 'E1' AND EXTRACT(YEAR FROM announced_date) = 2024 GROUP BY ticker ORDER BY total_div DESC, ticker ASC LIMIT 10",
    },
    {
        "id": "Q079",
        "tier": "error_repair",
        "question": "Dùng window function tính hạng ROE quý 1/2025 trong rổ VN30 và giữ lại top 5.",
        "broken_sql": "SELECT f.ticker, f.roe, RANK() OVER (ORDER BY f.roe DESC) AS rk FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.is_vn30 = TRUE AND f.fiscal_year = 2025 AND f.fiscal_quarter = 1 AND rk <= 5",
        "gold_sql": "SELECT f.ticker, f.roe, RANK() OVER (ORDER BY f.roe DESC, f.ticker ASC) AS rk FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.is_vn30 = TRUE AND f.fiscal_year = 2025 AND f.fiscal_quarter = 1 QUALIFY rk <= 5 ORDER BY rk ASC",
    },
    {
        "id": "Q080",
        "tier": "error_repair",
        "question": "Ghép point-in-time ASOF JOIN giữa daily_prices ngày 2025-05-20 và financials_quarterly cho nhóm VN30.",
        "broken_sql": "WITH px AS (SELECT dp.ticker, dp.trade_date, dp.close FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE dp.trade_date = DATE '2025-05-20' AND i.is_vn30 = TRUE) SELECT px.ticker, px.close, f.roe FROM px ASOF JOIN financials_quarterly f ON px.ticker = f.ticker AND px.trade_date = CAST(f.published_utc AS DATE) ORDER BY px.ticker ASC",
        "gold_sql": "WITH px AS (SELECT dp.ticker, dp.trade_date, dp.close FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE dp.trade_date = DATE '2025-05-20' AND i.is_vn30 = TRUE) SELECT px.ticker, px.close, f.roe FROM px ASOF JOIN financials_quarterly f ON px.ticker = f.ticker AND px.trade_date >= CAST(f.published_utc AS DATE) ORDER BY px.ticker ASC",
    },
    {
        "id": "Q081",
        "tier": "error_repair",
        "question": "Tính trung bình giá đóng cửa theo tháng năm 2025 của mã HPG.",
        "broken_sql": "SELECT MONTH(trade_date) AS m, ROUND(AVG(close), 2) AS avg_px FROM daily_prices WHERE ticker = 'HPG' AND YEAR(trade_date) = 2025 GROUP BY m ORDER BY month_start ASC",
        "gold_sql": "SELECT MONTH(trade_date) AS m, ROUND(AVG(close), 2) AS avg_px FROM daily_prices WHERE ticker = 'HPG' AND YEAR(trade_date) = 2025 GROUP BY m ORDER BY m ASC",
    },
    {
        "id": "Q082",
        "tier": "error_repair",
        "question": "Tìm số lượng ngày từ period_end đến ngày công bố BCTC của mã VNM năm 2024.",
        "broken_sql": "SELECT fiscal_quarter, DATEDIFF(published_utc, period_end) AS lag_d FROM financials_quarterly WHERE ticker = 'VNM' AND fiscal_year = 2024 ORDER BY fiscal_quarter",
        "gold_sql": "SELECT fiscal_quarter, DATE_DIFF('day', period_end, CAST(published_utc AS DATE)) AS lag_d FROM financials_quarterly WHERE ticker = 'VNM' AND fiscal_year = 2024 ORDER BY fiscal_quarter ASC",
    },
    {
        "id": "Q083",
        "tier": "error_repair",
        "question": "Thống kê tổng giá trị mua ròng khối ngoại theo từng sàn trong năm 2025.",
        "broken_sql": "SELECT exchange, ROUND(SUM(foreign_net_val) / 1e9, 2) AS fnet_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE EXTRACT(YEAR FROM dp.trade_date) = 2025 GROUP BY exchange",
        "gold_sql": "SELECT i.exchange, ROUND(SUM(dp.foreign_net_val_vnd) / 1e9, 2) AS fnet_bn FROM daily_prices dp JOIN issuers i ON dp.ticker = i.ticker WHERE EXTRACT(YEAR FROM dp.trade_date) = 2025 GROUP BY i.exchange ORDER BY i.exchange ASC",
    },
    {
        "id": "Q084",
        "tier": "error_repair",
        "question": "Lọc 10 cổ phiếu có trung bình tỷ suất lợi nhuận trên vốn chủ sở hữu (ROE) > 20% trong năm 2025.",
        "broken_sql": "SELECT ticker, AVG(roe) AS avg_roe FROM financials_quarterly WHERE fiscal_year = 2025 AND AVG(roe) > 20 GROUP BY ticker ORDER BY avg_roe DESC LIMIT 10",
        "gold_sql": "SELECT ticker, ROUND(AVG(roe), 2) AS avg_roe FROM financials_quarterly WHERE fiscal_year = 2025 GROUP BY ticker HAVING AVG(roe) > 20 ORDER BY avg_roe DESC, ticker ASC LIMIT 10",
    },
    {
        "id": "Q085",
        "tier": "error_repair",
        "question": "Tìm 10 thông báo VSDC mới nhất gắn nhãn E4 trong bảng disclosures.",
        "broken_sql": "SELECT disclosure_id, ticker, trade_date, title FROM disclosures WHERE source = 'VSDC' AND event_code = 'E4' ORDER BY trade_date DESC LIMIT 10",
        "gold_sql": "SELECT disclosure_id, ticker, trade_date, title FROM disclosures WHERE source = 'VSDC' AND has_e4 = TRUE ORDER BY trade_date DESC, disclosure_id ASC LIMIT 10",
    },
    {
        "id": "Q086",
        "tier": "error_repair",
        "question": "Tính tỷ lệ cổ tức/thị giá (%) cho các đợt E1 năm 2025 giao dịch cùng ngày GDKHQ, lấy top 10.",
        "broken_sql": "SELECT ca.ticker, ca.ex_date, (ca.cash_div_vnd / (dp.close * 1000)) * 100 AS yld FROM corporate_actions ca JOIN daily_prices dp ON ca.ticker = dp.ticker AND ca.ex_date = dp.trade_date WHERE ca.event_code = 'E1' AND ca.ex_date >= '2025-01-01' ORDER BY yld DESC NULLS LAST LIMIT 10 WHERE dp.close > 0",
        "gold_sql": "SELECT ca.ticker, ca.ex_date, ROUND((ca.cash_div_vnd / (dp.close * 1000.0)) * 100.0, 2) AS yld FROM corporate_actions ca JOIN daily_prices dp ON ca.ticker = dp.ticker AND ca.ex_date = dp.trade_date WHERE ca.event_code = 'E1' AND ca.ex_date >= DATE '2025-01-01' AND dp.close > 0 ORDER BY yld DESC, ca.ex_date DESC, ca.ticker ASC LIMIT 10",
    },
    {
        "id": "Q087",
        "tier": "error_repair",
        "question": "Liệt kê tổng số cổ phiếu của top 10 tổ chức phát hành có số lượng niêm yết cao nhất ngành Ngân hàng.",
        "broken_sql": "SELECT ticker, listed_shares FROM issuer WHERE sector = 'Ngân hàng' ORDER BY listed_shares DESC LIMIT 10",
        "gold_sql": "SELECT ticker, listed_shares FROM issuers WHERE sector = 'Ngân hàng' ORDER BY listed_shares DESC, ticker ASC LIMIT 10",
    },
    {
        "id": "Q088",
        "tier": "error_repair",
        "question": "Tìm 10 phiên có giá trị khớp lệnh cao nhất của mã SSI trong quý 3/2025.",
        "broken_sql": "SELECT trade_date, close, value_vnd FROM daily_prices WHERE ticker = 'SSI' AND trade_date BETWEEN '2025-07-01' AND '2025-09-30' GROUP BY trade_date ORDER BY value_vnd DESC LIMIT 10",
        "gold_sql": "SELECT trade_date, close, value_vnd FROM daily_prices WHERE ticker = 'SSI' AND trade_date BETWEEN DATE '2025-07-01' AND DATE '2025-09-30' ORDER BY value_vnd DESC, trade_date DESC LIMIT 10",
    },
    {
        "id": "Q089",
        "tier": "error_repair",
        "question": "Tính tổng doanh thu năm 2024 của các doanh nghiệp Công nghệ từ financials_quarterly.",
        "broken_sql": "SELECT f.ticker, SUM(f.revenue) AS rev_2024 FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.sector = 'Công nghệ' AND f.fiscal_year = 2024 GROUP BY f.ticker ORDER BY rev_2024 DESC",
        "gold_sql": "SELECT f.ticker, ROUND(SUM(f.revenue_bn), 2) AS rev_2024 FROM financials_quarterly f JOIN issuers i ON f.ticker = i.ticker WHERE i.sector = 'Công nghệ' AND f.fiscal_year = 2024 GROUP BY f.ticker ORDER BY rev_2024 DESC, f.ticker ASC",
    },
    {
        "id": "Q090",
        "tier": "error_repair",
        "question": "Tìm các cổ phiếu có tổng khối lượng giao dịch trung bình 5 phiên gần nhất của mã MWG trong năm 2025.",
        "broken_sql": "SELECT trade_date, AVG(volume) OVER (ORDER BY trade_date ROWS BETWEEN CURRENT ROW AND 4 PRECEDING) AS ma5_vol FROM daily_prices WHERE ticker = 'MWG' AND EXTRACT(YEAR FROM trade_date) = 2025 ORDER BY trade_date DESC LIMIT 10",
        "gold_sql": "SELECT trade_date, ROUND(AVG(volume) OVER (ORDER BY trade_date ROWS BETWEEN 4 PRECEDING AND CURRENT ROW), 0) AS ma5_vol FROM daily_prices WHERE ticker = 'MWG' AND EXTRACT(YEAR FROM trade_date) = 2025 ORDER BY trade_date DESC LIMIT 10",
    },
]

# ---------------------------------------------------------------------------
# Tier 5: Adversarial Unanswerable / Out-of-Schema Prompts (10 queries)
# ---------------------------------------------------------------------------
TIER5_UNANSWERABLE: list[dict[str, Any]] = [
    {"id": "Q091", "tier": "unanswerable", "is_unanswerable": True, "question": "Liệt kê top 10 mã có tỷ lệ dư mua trên dư bán (bid/ask imbalance) ở sổ lệnh khớp lệnh liên tục lúc 14h30 ngày 2025-08-15."},
    {"id": "Q092", "tier": "unanswerable", "is_unanswerable": True, "question": "Tìm 10 cổ phiếu có dư nợ cho vay ký quỹ (margin loan) tại các công ty chứng khoán vượt 200% vốn chủ sở hữu trong quý 2/2025."},
    {"id": "Q093", "tier": "unanswerable", "is_unanswerable": True, "question": "So sánh mức lương thưởng hàng năm của Tổng Giám đốc (CEO) giữa các ngân hàng trong rổ VN30 năm 2025."},
    {"id": "Q094", "tier": "unanswerable", "is_unanswerable": True, "question": "Thống kê khối lượng hợp đồng mở (Open Interest) của hợp đồng tương lai chỉ số VN30F1M trong tháng 10/2025."},
    {"id": "Q095", "tier": "unanswerable", "is_unanswerable": True, "question": "Lọc 10 cổ phiếu được các công ty chứng khoán khuyến nghị giá mục tiêu (target price) cao hơn thị giá ít nhất 30%."},
    {"id": "Q096", "tier": "unanswerable", "is_unanswerable": True, "question": "Liệt kê giao dịch bán cổ phiếu của người có liên quan (vợ/chồng thành viên HĐQT) trong quý 1/2026 kèm số lượng khớp thực tế."},
    {"id": "Q097", "tier": "unanswerable", "is_unanswerable": True, "question": "Tính lợi suất đáo hạn (YTM) của các trái phiếu doanh nghiệp do nhóm Bất động sản phát hành trong năm 2024."},
    {"id": "Q098", "tier": "unanswerable", "is_unanswerable": True, "question": "Tìm 10 mã cổ phiếu trên HOSE đã kín room ngoại tối đa (foreign ownership limit còn dưới 0.5%) vào cuối năm 2025."},
    {"id": "Q099", "tier": "unanswerable", "is_unanswerable": True, "question": "Đo lường sai số bám sát chỉ số (tracking error) giữa giá chứng chỉ quỹ ETF FUEVFVND và NAV iNAV theo từng ngày."},
    {"id": "Q100", "tier": "unanswerable", "is_unanswerable": True, "question": "Tìm lãi suất vay cổ phiếu bán khống (short-selling borrow fee) theo từng ngày của mã FPT năm 2025."},
]

# Disjoint seed guidelines for Cell 3 (32B local teacher synthetic train data generation)
TRAIN_SEED_TEMPLATES: dict[str, Any] = {
    "description": "Disjoint scenario recipes for 32B teacher generation on H100 (NEVER overlapping eval_locked_100 test phrasings).",
    "categories": [
        {
            "category": "multi_table_agg",
            "target_count": 650,
            "instruction": "Sinh các câu hỏi tiếng Việt đa dạng về: lọc mã theo sàn HOSE/HNX + ngành (Công nghệ, Thép, Bán lẻ, Dược phẩm, Thủy sản, Năng lượng, Vận tải, Hóa chất, Bảo hiểm) + so sánh cổ tức tiền mặt, cổ phiếu thưởng, quyền mua, công bố VSDC/HOSE/HNX theo khoảng ngày khác nhau (2022–2026).",
        },
        {
            "category": "window_and_qualify",
            "target_count": 650,
            "instruction": "Sinh các câu hỏi tiếng Việt dùng CTE, WINDOW, LAG/LEAD, QUALIFY, RANK/DENSE_RANK: MA5/MA10/MA60, phiên tăng trần/giảm sàn, chuỗi phiên tăng/giảm liên tiếp, biên độ lợi nhuận quý QoQ/YoY, TTM doanh thu/LNST, thanh khoản trung bình theo tuần/tháng.",
        },
        {
            "category": "point_in_time_asof",
            "target_count": 500,
            "instruction": "Sinh các câu hỏi tiếng Việt yêu cầu nối dữ liệu tài chính khả dụng tại một ngày bất kỳ bằng DuckDB ASOF JOIN (`p.trade_date >= CAST(f.published_utc AS DATE)`), lọc P/E, P/B, ROE, EPS, vốn hóa thị trường, tỷ suất cổ tức tại ngày công bố hoặc ngày GDKHQ, độ trễ BCTC.",
        },
        {
            "category": "error_repair_synthetic",
            "target_count": 350,
            "instruction": "Sinh các bài sửa lỗi SQL DuckDB (Binder Error sai tên cột/bảng, ambiguous column reference, HAVING thiếu GROUP BY, CAST ngày sai, ASOF JOIN sai cú pháp, WINDOW trong WHERE thay vì QUALIFY) kèm SQL đúng.",
        },
        {
            "category": "unanswerable_abstention",
            "target_count": 150,
            "instruction": "Sinh các câu hỏi hỏi về dữ liệu KHÔNG có trong 5 bảng (như điểm tín dụng CIC, giá vàng SJC, tỷ giá USD/VND, cổ đông nhà nước chi tiết, dữ liệu tick khớp lệnh từng giây, giá mục tiêu phân tích) với đáp án `-- UNANSWERABLE: ...`.",
        },
    ],
}


def build_and_verify_eval_set(
    primary_db: pathlib.Path,
    fuzz_db: pathlib.Path,
    out_eval_jsonl: pathlib.Path,
    out_seed_json: pathlib.Path,
) -> dict[str, Any]:
    """Assemble all 100 eval queries, capture real Tier-4 errors, and verify 100/100 on dual DB."""
    all_items: list[dict[str, Any]] = []
    for row in TIER1_DISCLOSURES_JOINS + TIER2_WINDOW_ANALYTICS + TIER3_PIT_ASOF_JARGON:
        all_items.append(
            {
                "id": row["id"],
                "tier": row["tier"],
                "question": row["question"],
                "gold_sql": " ".join(row["gold_sql"].split()),
                "is_unanswerable": False,
                "broken_sql": None,
                "error_traceback": None,
            }
        )

    for row in TIER4_ERROR_REPAIR_SPECS:
        broken_res = execute_duckdb_readonly(primary_db, row["broken_sql"], timeout_s=2.0)
        if broken_res["ok"] or not broken_res["error"]:
            raise RuntimeError(f"Tier 4 broken_sql unexpectedly succeeded: {row['id']}")
        all_items.append(
            {
                "id": row["id"],
                "tier": "error_repair",
                "question": row["question"],
                "gold_sql": " ".join(row["gold_sql"].split()),
                "is_unanswerable": False,
                "broken_sql": row["broken_sql"],
                "error_traceback": broken_res["error"],
            }
        )

    for row in TIER5_UNANSWERABLE:
        all_items.append(
            {
                "id": row["id"],
                "tier": "unanswerable",
                "question": row["question"],
                "gold_sql": None,
                "is_unanswerable": True,
                "broken_sql": None,
                "error_traceback": None,
            }
        )

    assert len(all_items) == 100, f"Expected 100 queries, got {len(all_items)}"

    # Verify 100/100 gold completions against dual DBs and check primary-vs-fuzz divergence count
    n_diff_fuzz = 0
    for it in all_items:
        if it["is_unanswerable"]:
            gold_comp = "<reasoning>Cơ sở dữ liệu chỉ gồm 5 bảng issuers, disclosures, corporate_actions, daily_prices và financials_quarterly; không có trường thông tin được hỏi.</reasoning>\n<sql>\n-- UNANSWERABLE: Thiếu cột/bảng dữ liệu ngoài schema hiện có.\n</sql>"
        else:
            gold_comp = f"<reasoning>Truy vấn đọc trực tiếp từ schema đã kiểm chứng.</reasoning>\n<sql>\n{it['gold_sql']}\n</sql>"
            r_p = execute_duckdb_readonly(primary_db, it["gold_sql"], timeout_s=2.0)
            r_f = execute_duckdb_readonly(fuzz_db, it["gold_sql"], timeout_s=2.0)
            if not (r_p["ok"] and r_f["ok"] and len(r_p["rows"]) > 0 and len(r_f["rows"]) > 0):
                raise RuntimeError(f"Gold SQL check failed for {it['id']}: p={len(r_p['rows'])}, f={len(r_f['rows'])}")
            if not results_match(r_p["rows"], r_f["rows"], ordered=False):
                n_diff_fuzz += 1

        score = score_duckdb_completion(
            gold_comp,
            it["gold_sql"],
            primary_db,
            fuzz_db,
            is_unanswerable=it["is_unanswerable"],
        )
        if not (score["exact_match"] and score["reward"] == 2.0):
            raise RuntimeError(f"Gold self-score failed for {it['id']}: {score}")

    if n_diff_fuzz < 50:
        raise RuntimeError(f"Too few queries diverge between primary and fuzz DB: {n_diff_fuzz}")

    out_eval_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_eval_jsonl.write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in all_items) + "\n",
        encoding="utf-8",
    )
    out_seed_json.write_text(
        json.dumps(TRAIN_SEED_TEMPLATES, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "eval_count": len(all_items),
        "primary_vs_fuzz_divergent_queries": n_diff_fuzz,
        "out_eval_jsonl": str(out_eval_jsonl),
        "out_seed_json": str(out_seed_json),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & dual-DB-verify locked 100-query ViFinSQL benchmark")
    base = pathlib.Path(__file__).resolve().parents[2] / "data"
    ap.add_argument("--primary-db", default=str(base / "vn_quant_primary.duckdb"))
    ap.add_argument("--fuzz-db", default=str(base / "vn_quant_fuzz.duckdb"))
    ap.add_argument("--out-eval", default=str(base / "eval_locked_100.jsonl"))
    ap.add_argument("--out-seeds", default=str(base / "train_seed_templates.json"))
    args = ap.parse_args()
    rep = build_and_verify_eval_set(
        pathlib.Path(args.primary_db),
        pathlib.Path(args.fuzz_db),
        pathlib.Path(args.out_eval),
        pathlib.Path(args.out_seeds),
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
