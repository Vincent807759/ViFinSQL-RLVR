"""Unit and integration tests for ViFinSQL-RLVR."""

from __future__ import annotations

import base64
import datetime
from decimal import Decimal
import io
import json
import pathlib
import sqlite3
import tempfile
import unittest
from unittest import mock

import duckdb
import pandas as pd

from vifinsql.eval_harness import check_baseline_gate, evaluate_duckdb_predictions
from vifinsql.pack_bundle import pack_colab_bundle
from vifinsql.prompts import SYSTEM_PROMPT, build_messages, build_ollama_modelfile, parse_completion
from vifinsql.schema import SCHEMA_DDL, get_duckdb_tables_meta, get_schema_context
from vifinsql.serve_app import create_fastapi_app, query_with_self_correction
from vifinsql.verifier import (
    _cells_equal,
    check_sql_safety,
    execute_duckdb_readonly,
    question_requires_order,
    results_match,
    results_match_semantic,
    score_duckdb_completion,
    score_sqlite_completion,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
PRIMARY_DB = PROJECT_ROOT / "data" / "vn_quant_primary.duckdb"
FUZZ_DB = PROJECT_ROOT / "data" / "vn_quant_fuzz.duckdb"
EVAL_JSONL = PROJECT_ROOT / "data" / "eval_locked_100.jsonl"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "vifinsql_h100_runner.ipynb"
BUNDLE_ZIP = PROJECT_ROOT / "dist" / "vifinsql_colab_bundle.zip"


class TestSchemaAndPrompts(unittest.TestCase):
    def test_schema_contains_all_five_tables(self) -> None:
        ctx = get_schema_context()
        for tbl in ("issuers", "disclosures", "corporate_actions", "daily_prices", "financials_quarterly"):
            self.assertIn(f"CREATE TABLE {tbl}", SCHEMA_DDL)
            self.assertIn(tbl, ctx)
        self.assertIn("ASOF JOIN", ctx)

    def test_parse_completion_strict_contract(self) -> None:
        good = "<reasoning>Map columns.</reasoning>\n<sql>\nSELECT ticker FROM issuers LIMIT 5;\n</sql>"
        p = parse_completion(good)
        self.assertTrue(p["format_ok"])
        self.assertFalse(p["is_unanswerable"])
        self.assertEqual(p["sql"], "SELECT ticker FROM issuers LIMIT 5")

        fenced = "<reasoning>Ok</reasoning>\n<sql>\n```sql\nSELECT 1\n```\n</sql>"
        pf = parse_completion(fenced)
        self.assertFalse(pf["format_ok"])
        self.assertTrue(pf["has_fence"])
        self.assertEqual(pf["sql"], "SELECT 1")

        unans = "<reasoning>Missing column</reasoning>\n<sql>\n-- UNANSWERABLE: Không có cột margin\n</sql>"
        pu = parse_completion(unans)
        self.assertTrue(pu["format_ok"])
        self.assertTrue(pu["is_unanswerable"])

    def test_modelfile_mirrors_system_prompt(self) -> None:
        mf = build_ollama_modelfile("qwen3-4b-vifinsql-q4_k_m.gguf")
        self.assertIn("FROM ./qwen3-4b-vifinsql-q4_k_m.gguf", mf)
        self.assertIn("PARAMETER num_ctx 4096", mf)
        self.assertIn("You are ViFinSQL", mf)
        msgs = build_messages("Lọc top 5 mã VN30", dialect="DUCKDB")
        self.assertEqual(msgs[0]["content"], SYSTEM_PROMPT)
        self.assertIn("[DIALECT: DUCKDB]", msgs[1]["content"])


class TestSafetyAndVerifier(unittest.TestCase):
    def test_safety_blocks_mutations_and_filesystem(self) -> None:
        bad_queries = [
            "DROP TABLE issuers",
            "SELECT * FROM issuers; DELETE FROM issuers",
            "COPY issuers TO '/tmp/out.csv'",
            "SELECT * FROM read_csv_auto('/etc/passwd')",
            "SELECT * FROM 'secret.csv'",
            "SELECT * FROM issuers i JOIN 'leak.parquet' p ON i.ticker = p.ticker",
            "PRAGMA database_list",
            "ATTACH '/tmp/x.db' AS x",
            "INSERT INTO issuers VALUES ('AAA','HOSE','Tech',true,100)",
        ]
        for q in bad_queries:
            ok, _ = check_sql_safety(q, dialect="duckdb")
            self.assertFalse(ok, f"Expected safety block on: {q}")

        good_ok, _ = check_sql_safety("WITH c AS (SELECT ticker FROM issuers) SELECT * FROM c LIMIT 5")
        self.assertTrue(good_ok)

        # Defense in depth: even if invoked directly, DuckDB must reject external file access
        with tempfile.TemporaryDirectory() as tmp:
            sec = pathlib.Path(tmp) / "secret.csv"
            sec.write_text("a,b\n1,2\n", encoding="utf-8")
            ext_res = execute_duckdb_readonly(PRIMARY_DB, f"SELECT * FROM '{sec.as_posix()}'")
            self.assertFalse(ext_res["ok"])

    def test_results_match_unordered_and_float_tol(self) -> None:
        self.assertTrue(results_match([(1, 10.0001), (2, "A")], [(2, "A"), (1, 10.0002)], ordered=False))
        self.assertFalse(results_match([(1, 10.0), (2, "A")], [(2, "A"), (1, 10.0)], ordered=True))
        self.assertFalse(results_match([(1, 10.0)], [(1, 10.5)], ordered=True))

    def test_v2_verifier_rounding_order_and_semantic_matching(self) -> None:
        self.assertTrue(_cells_equal(20.11206, 20.11))
        self.assertTrue(_cells_equal(25.405, 25.41))
        self.assertFalse(_cells_equal(20.20, 20.11))

        self.assertFalse(
            question_requires_order(
                "Đếm số mã chứng khoán theo từng ngành",
                "SELECT sector, COUNT(*) FROM issuers GROUP BY sector ORDER BY sector ASC",
            )
        )
        self.assertTrue(
            question_requires_order(
                "Top 5 mã giá trị cao nhất",
                "SELECT ticker, SUM(value_vnd) AS v FROM daily_prices GROUP BY ticker ORDER BY v DESC LIMIT 5",
            )
        )
        # Superset columns + 1e9 billion-VND scaling
        self.assertTrue(
            results_match_semantic(
                [("FPT", "Công nghệ", 25_000_000_000.0), ("VCB", "Ngân hàng", 10_000_000_000.0)],
                [("VCB", 10.0), ("FPT", 25.0)],
                ordered=False,
            )
        )

    def test_sqlite_scorer_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dbp = pathlib.Path(tmp) / "tiny.sqlite"
            con = sqlite3.connect(dbp)
            con.execute("CREATE TABLE t(a INT, b TEXT)")
            con.executemany("INSERT INTO t VALUES (?, ?)", [(1, "x"), (2, "y")])
            con.commit()
            con.close()

            ok_comp = "<reasoning>Simple query</reasoning>\n<sql>SELECT a FROM t WHERE b = 'y'</sql>"
            res = score_sqlite_completion(ok_comp, "SELECT a FROM t WHERE b = 'y'", dbp)
            self.assertTrue(res["exact_match"])

            bad_comp = "<reasoning>Bad</reasoning>\n<sql>DROP TABLE t</sql>"
            res_bad = score_sqlite_completion(bad_comp, "SELECT a FROM t", dbp)
            self.assertFalse(res_bad["exact_match"])
            self.assertFalse(res_bad["safe_ok"])


class TestWarehouseAndLockedEval(unittest.TestCase):
    def test_dual_warehouses_and_100_locked_eval_queries(self) -> None:
        self.assertTrue(PRIMARY_DB.is_file(), f"Missing {PRIMARY_DB}")
        self.assertTrue(FUZZ_DB.is_file(), f"Missing {FUZZ_DB}")
        self.assertTrue(EVAL_JSONL.is_file(), f"Missing {EVAL_JSONL}")

        items = [json.loads(ln) for ln in EVAL_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(items), 100)

        tier_counts = {}
        comps = {}
        for it in items:
            tier_counts[it["tier"]] = tier_counts.get(it["tier"], 0) + 1
            if it["is_unanswerable"]:
                comps[it["id"]] = (
                    "<reasoning>Out of schema.</reasoning>\n<sql>\n-- UNANSWERABLE: Thiếu bảng dữ liệu.\n</sql>"
                )
            else:
                comps[it["id"]] = f"<reasoning>Valid query.</reasoning>\n<sql>\n{it['gold_sql']}\n</sql>"
                if it["tier"] == "error_repair":
                    self.assertTrue(it["broken_sql"])
                    self.assertTrue(it["error_traceback"])
                    bad_r = execute_duckdb_readonly(PRIMARY_DB, it["broken_sql"])
                    self.assertFalse(bad_r["ok"])

        self.assertEqual(
            tier_counts,
            {
                "disclosures_joins": 25,
                "window_analytics": 25,
                "pit_asof_jargon": 25,
                "error_repair": 15,
                "unanswerable": 10,
            },
        )
        rep = evaluate_duckdb_predictions(items, comps, PRIMARY_DB, FUZZ_DB)
        self.assertEqual(rep["multi_db_ex"], 1.0)
        self.assertEqual(rep["mean_reward"], 2.0)

    def test_hardcoded_answer_fails_fuzz_and_gate_logic(self) -> None:
        # Query returns ('FPT', 100) hardcoded; real gold returns actual issuer count
        fake_comp = "<reasoning>Hardcode</reasoning>\n<sql>SELECT 'HOSE' AS exchange, 416 AS n</sql>"
        r_wrong = score_duckdb_completion(
            fake_comp,
            "SELECT exchange, SUM(listed_shares) FROM issuers GROUP BY exchange",
            PRIMARY_DB,
            FUZZ_DB,
        )
        self.assertFalse(r_wrong["exact_match"])
        self.assertLess(r_wrong["reward"], 1.0)

        self.assertEqual(check_baseline_gate({"multi_db_ex": 0.42})["status"], "GO")
        self.assertEqual(check_baseline_gate({"multi_db_ex": 0.78})["status"], "NO_GO")

    def test_notebook_and_bundle_integrity(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.is_file(), f"Missing {NOTEBOOK_PATH}")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_zip = pathlib.Path(tmp) / "test_bundle.zip"
            rep = pack_colab_bundle(PROJECT_ROOT, tmp_zip)
            self.assertTrue(tmp_zip.is_file())
            self.assertGreaterEqual(rep["file_count"], 11)


class TestDynamicSchemaAndServeApp(unittest.TestCase):
    def test_dynamic_schema_introspection_on_custom_duckdb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_db = pathlib.Path(tmp) / "personal.duckdb"
            con = duckdb.connect(str(custom_db))
            con.execute("CREATE TABLE bank_tx (tx_date DATE, category VARCHAR, amount_vnd DOUBLE)")
            con.execute("INSERT INTO bank_tx VALUES ('2025-11-01', 'Ăn uống', -150000), ('2025-11-02', 'Lương', 25000000)")
            con.close()

            meta = get_duckdb_tables_meta(custom_db)
            self.assertEqual(len(meta), 1)
            self.assertEqual(meta[0]["name"], "bank_tx")
            self.assertEqual(meta[0]["row_count"], 2)

            ddl = get_schema_context(custom_db)
            self.assertIn('CREATE TABLE "bank_tx"', ddl)
            self.assertIn("amount_vnd", ddl)
            self.assertNotIn("VN30", ddl)

    def test_query_turn2_abstention_and_decimal_nan_serialization(self) -> None:
        def _fake_gen(msgs):
            if len(msgs) == 2 and "Previous SQL attempt" not in msgs[1]["content"]:
                return "<reasoning>Try</reasoning>\n<sql>\nSELECT bad_col FROM issuers\n</sql>", {"latency_ms": 1.0}
            return "<reasoning>Missing col</reasoning>\n<sql>\n-- UNANSWERABLE: Không có cột này\n</sql>", {"latency_ms": 1.0}

        res = query_with_self_correction("Câu hỏi ngoài schema", PRIMARY_DB, _fake_gen, max_repair_turns=1)
        self.assertTrue(res["ok"])
        self.assertTrue(res["abstained"])
        self.assertTrue(res["repaired"])

        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmp:
            sess_db = pathlib.Path(tmp) / "session.duckdb"
            app = create_fastapi_app(PRIMARY_DB, "http://127.0.0.1:11434", "vifinsql-qwen3-4b", custom_db_path=sess_db)
            client = TestClient(app)

            # UI & /schema
            r_home = client.get("/")
            self.assertEqual(r_home.status_code, 200)
            self.assertIn("ViFinSQL-RLVR", r_home.text)

            r_schema = client.get("/schema?mode=market")
            self.assertEqual(r_schema.status_code, 200)
            tbl_map = {t["name"]: t for t in r_schema.json()["tables"]}
            self.assertTrue(tbl_map["daily_prices"]["is_synthetic"])
            self.assertFalse(tbl_map["disclosures"]["is_synthetic"])

            # /health with mocked Ollama /api/tags
            with mock.patch("vifinsql.serve_app.requests.get") as m_get:
                m_resp = mock.MagicMock(ok=True, status_code=200)
                m_resp.json.return_value = {"models": [{"name": "vifinsql-qwen3-4b:latest"}]}
                m_get.return_value = m_resp
                r_health = client.get("/health")
                self.assertTrue(r_health.json()["ok"])

            # /execute safe + blocked + Decimal/NaN/Date serialization
            r_exec = client.post("/execute", json={"sql": "SELECT DATE '2025-01-01' AS d, CAST(123 AS DECIMAL(10,0)) AS dec_v, CAST('NaN' AS DOUBLE) AS nan_v", "mode": "market"})
            self.assertEqual(r_exec.status_code, 200)
            self.assertEqual(r_exec.json()["rows"], [["2025-01-01", 123, None]])

            r_leak = client.post("/execute", json={"sql": "SELECT * FROM 'secret.csv'", "mode": "market"})
            self.assertFalse(r_leak.json()["ok"])
            self.assertIn("SafetyError", r_leak.json()["error"])

            # /upload CSV & Excel (.xlsx), query, execute, reset
            csv_b64 = base64.b64encode("ngay,hang_muc,so_tien\n2025-11-01,Ca phe,-45000\n2025-11-02,Luong,30000000\n".encode("utf-8")).decode("ascii")
            r_up_csv = client.post("/upload", json={"filename": "chi_tieu.csv", "content_base64": csv_b64})
            self.assertEqual(r_up_csv.status_code, 200)
            self.assertEqual(r_up_csv.json()["table_name"], "chi_tieu")

            xlsx_buf = io.BytesIO()
            pd.DataFrame([{"ticker": "FPT", "pnl": 1200000}, {"ticker": "HPG", "pnl": -300000}]).to_excel(xlsx_buf, index=False)
            xlsx_b64 = base64.b64encode(xlsx_buf.getvalue()).decode("ascii")
            r_up_xlsx = client.post("/upload", json={"filename": "trade_log.xlsx", "content_base64": xlsx_b64})
            self.assertEqual(r_up_xlsx.status_code, 200)
            self.assertEqual(r_up_xlsx.json()["table_name"], "trade_log")

            with mock.patch(
                "vifinsql.serve_app.call_ollama_chat",
                return_value=("<reasoning>Sum PnL</reasoning>\n<sql>\nSELECT SUM(pnl) AS net_pnl FROM trade_log\n</sql>", {"latency_ms": 2.0, "completion_tokens": 10}),
            ):
                r_q = client.post("/query", json={"question": "Tổng lãi lỗ giao dịch?", "mode": "custom"})
                self.assertEqual(r_q.status_code, 200)
                self.assertEqual(r_q.json()["rows"], [[900000]])
                # Cache hit on repeat
                r_q2 = client.post("/query", json={"question": "Tổng lãi lỗ giao dịch?", "mode": "custom"})
                self.assertTrue(r_q2.json()["cached"])

            r_rst = client.post("/upload/reset")
            self.assertEqual(r_rst.json()["tables"], [])

    def test_vietnamese_column_and_table_normalization_and_dedup(self) -> None:
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as tmp:
            sess_db = pathlib.Path(tmp) / "session_vn.duckdb"
            app = create_fastapi_app(PRIMARY_DB, "http://127.0.0.1:11434", "vifinsql-qwen3-4b", custom_db_path=sess_db)
            client = TestClient(app)

            csv_text = (
                "Ngày giao dịch,Số tiền,Nội dung,Mã,Mà,Mả\n"
                "2025-12-01,1500000,Chuyen khoan,FPT,A1,B1\n"
                "2025-12-02,-250000,Phi giao dich,HPG,A2,B2\n"
            )
            csv_b64 = base64.b64encode(csv_text.encode("utf-8")).decode("ascii")
            r_up = client.post("/upload", json={"filename": "Sao kê tháng 12.csv", "content_base64": csv_b64})
            self.assertEqual(r_up.status_code, 200)
            body = r_up.json()
            self.assertEqual(body["table_name"], "sao_ke_thang_12")
            self.assertEqual(
                body["columns"],
                ["ngay_giao_dich", "so_tien", "noi_dung", "ma", "ma_2", "ma_3"],
            )

            r_exec = client.post(
                "/execute",
                json={"sql": "SELECT SUM(so_tien) AS total FROM sao_ke_thang_12", "mode": "custom"},
            )
            self.assertEqual(r_exec.status_code, 200)
            self.assertTrue(r_exec.json()["ok"])
            self.assertEqual(r_exec.json()["rows"], [[1250000]])


if __name__ == "__main__":
    unittest.main()
