# ViFinSQL-RLVR Live Offline CPU Demo Traces (`v1` Champion)

- **Runtime:** Ollama `v0.40.21` (`100% CPU`, `~3.9 GB` RAM on Windows 11, `$0` API cost)
- **Model:** `vifinsql-qwen3-4b` (`Qwen3-4B` SFT+GRPO `v1`, `Q4_K_M` GGUF `2.5 GB` via local Ollama)
- **Database:** `data/vn_quant_primary.duckdb` (`720` tickers, `24,276` disclosures, `3,260` corporate actions, `118,320` daily price rows, `2,280` quarterly financials)

## Trace 1 — Aggregation & Exchange Breakdown (`issuers`)
- **Question:** `Đếm số mã chứng khoán trên sàn HOSE theo từng nhóm ngành`
- **Status:** OK (Turn 1) | **Observed Wall Latency:** `56.6s` | **Turns:** `1`

**Reasoning:**
> Chúng ta cần đếm số mã chứng khoán trên sàn HOSE theo từng nhóm ngành từ bảng issuers.

**Generated DuckDB SQL:**
```sql
SELECT sector, COUNT(*) AS num_stocks FROM issuers WHERE exchange = 'HOSE' GROUP BY sector
```

**Returned Rows (`18` total, showing up to 8):**

| sector | num_stocks |
|---|---|
| Dược phẩm | 34 |
| Năng lượng | 41 |
| Thực phẩm | 30 |
| Vật liệu | 32 |
| Bất động sản | 51 |
| Thương mại | 37 |
| Xây dựng | 42 |
| Ngân hàng | 18 |

## Trace 2 — Multi-Table Join & Ranking (`daily_prices` + `issuers`)
- **Question:** `Liệt kê top 5 mã cổ phiếu VN30 có tổng giá trị giao dịch lớn nhất trong năm 2025`
- **Status:** OK (Turn 1) | **Observed Wall Latency:** `45.33s` | **Turns:** `1`

**Reasoning:**
> Lọc các mã cổ phiếu thuộc chỉ số VN30 từ bảng issuers, sau đó tính tổng giá trị giao dịch từ bảng daily_prices trong năm 2025, và sắp xếp theo tổng giá trị giao dịch giảm dần, cuối cùng lấy top 5 mã cổ phiếu.

**Generated DuckDB SQL:**
```sql
SELECT p.ticker, SUM(p.value_vnd) AS total_value FROM daily_prices p JOIN issuers i ON p.ticker = i.ticker WHERE i.is_vn30 = TRUE AND p.trade_date BETWEEN DATE '2025-01-01' AND DATE '2025-12-31' GROUP BY p.ticker ORDER BY total_value DESC LIMIT 5
```

**Returned Rows (`5` total, showing up to 8):**

| ticker | total_value |
|---|---|
| VNM | 1341977232414690.0 |
| VJC | 532670247717880.0 |
| LPB | 504557838193080.0 |
| SAB | 475786527258620.0 |
| TCB | 450265865758800.0 |

## Trace 3 — Out-of-Schema Safe Abstention (`-- UNANSWERABLE`)
- **Question:** `Tính tỷ lệ nợ vay ký quỹ (margin debt) của các công ty chứng khoán năm 2025`
- **Status:** Abstained (`-- UNANSWERABLE`) | **Observed Wall Latency:** `24.2s` | **Turns:** `1`

**Reasoning:**
> Thiếu cột/bảng dữ liệu ngoài schema hiện có.

**Generated DuckDB SQL:**
```sql
-- UNANSWERABLE: Thiếu cột/bảng dữ liệu ngoài schema hiện có.
```

**Execution:** Safely blocked / abstained without hallucinating schema columns.

