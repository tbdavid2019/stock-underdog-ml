"""
test/test_api_paper_and_backtest.py - Unit & Integration tests for Read-Only Paper Portfolio & Backtest Proof API.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
import os
import unittest
from unittest.mock import patch

import duckdb
from fastapi.testclient import TestClient

from api.main import app
from api.routes import paper as paper_routes
from backtest.paper import PaperLedger
from core.duckdb_lock import DuckDBBusyError
from core.netlimiter import default_limiter, paper_limiter
from data.duckdb_manager import DuckDBManager


def _canonical_sha256(obj: dict) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class TestPaperAndBacktestApi(unittest.TestCase):
    TEST_DB = "test/scratch/test_api_paper_and_backtest.duckdb"
    EMPTY_DB = "test/scratch/test_api_paper_empty.duckdb"
    API_KEY = "test_paper_backtest_secret_key_2026"

    @classmethod
    def setUpClass(cls):
        os.makedirs("test/scratch", exist_ok=True)
        for path in (
            cls.TEST_DB,
            f"{cls.TEST_DB}.wal",
            f"{cls.TEST_DB}.write.lock",
            cls.EMPTY_DB,
            f"{cls.EMPTY_DB}.wal",
            f"{cls.EMPTY_DB}.write.lock",
        ):
            if os.path.exists(path):
                os.remove(path)

        # Create empty DuckDB without any tables (tests CatalogException -> 404)
        with duckdb.connect(cls.EMPTY_DB, read_only=False) as con:
            con.execute("SELECT 1")

        # Initialize full schema DB
        cls.db = DuckDBManager(db_path=cls.TEST_DB, init_schema=True)
        cls.ledger = PaperLedger(db_path=cls.TEST_DB, read_only=False)

        # 1. Public account (pub_tw) with binding, risk state, position risk state, trades, equity curve
        cls.ledger.create_account("pub_tw", market="TW", currency="TWD", cash=1_000_000.0)
        order_1 = {
            "order_id": "ord_pub_1",
            "account_id": "pub_tw",
            "signal_id": "sig_1",
            "ticker": "2330.TW",
            "side": "buy",
            "quantity": 1000,
            "decision_session": "2026-11-02",
            "market": "TW",
            "currency": "TWD",
        }
        fill_1 = {
            "fill_id": "fill_pub_1",
            "filled_quantity": 1000,
            "cancelled_quantity": 0,
            "fill_price": 500.0,
            "commission": 712.5,
            "tax": 0.0,
        }
        risk_1 = {
            "ticker": "2330.TW",
            "side": "buy",
            "allowed_quantity": 1000,
            "policy_version": "v1",
            "capacity_basis": "adv_proxy",
        }
        cls.ledger.record_execution(order_1, fill_1, risk_decision=risk_1)

        order_2 = {
            "order_id": "ord_pub_2",
            "account_id": "pub_tw",
            "signal_id": "sig_2",
            "ticker": "2317.TW",
            "side": "buy",
            "quantity": 1000,
            "decision_session": "2026-11-03",
            "market": "TW",
            "currency": "TWD",
        }
        fill_2 = {
            "fill_id": "fill_pub_2",
            "filled_quantity": 1000,
            "cancelled_quantity": 0,
            "fill_price": 100.0,
            "commission": 142.5,
            "tax": 0.0,
        }
        risk_2 = {
            "ticker": "2317.TW",
            "side": "buy",
            "allowed_quantity": 1000,
            "policy_version": "v1",
            "capacity_basis": "adv_proxy",
        }
        cls.ledger.record_execution(order_2, fill_2, risk_decision=risk_2)

        # Mark to market so equity snapshot & last_price exist
        cls.ledger.mark_to_market(
            "pub_tw",
            "2026-11-03",
            {"2330.TW": 520.0, "2317.TW": 98.0},
            as_of="2026-11-03T06:00:00Z",
        )

        # 2. Private account (priv_us) with tampered binding hash
        cls.ledger.create_account("priv_us", market="US", currency="USD", cash=50_000.0)

        frozen_cfg = {"strategy_name": "dynamic_factor_v1", "top_k": 10, "max_weight": 0.15}
        frozen_json = json.dumps(frozen_cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
        valid_sha = _canonical_sha256(frozen_cfg)

        tampered_cfg = {"strategy_name": "us_factor_v1", "top_k": 5}
        tampered_json = json.dumps(tampered_cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)

        now_ts = datetime(2026, 11, 3, 7, 0, 0, tzinfo=timezone.utc)
        with cls.db._write_lock(), cls.db._get_connection(read_only=False) as con:
            # Bindings
            con.execute(
                "INSERT INTO paper_account_bindings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ["pub_tw", "TW", "TWD", "dynamic_factor_v1", valid_sha, "run_tw_001", frozen_json, now_ts],
            )
            con.execute(
                "INSERT INTO paper_account_bindings VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ["priv_us", "US", "USD", "us_factor_v1", "0" * 64, "run_us_001", tampered_json, now_ts],
            )
            # Account risk state
            con.execute(
                "INSERT INTO paper_account_risk_state VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ["pub_tw", 1_050_000.0, False, None, None, None, None, None, now_ts],
            )
            # Position risk state
            con.execute(
                "INSERT INTO paper_position_risk_state VALUES (?, ?, ?, ?, ?, ?, ?)",
                ["pub_tw", "2330.TW", date(2026, 11, 2), 525.0, 12.5, False, now_ts],
            )
            # Also store a snapshot with benchmark fields for benchmark_curve test
            snap_with_bench = {
                "account_id": "pub_tw",
                "session": "2026-11-04",
                "as_of": "2026-11-04T06:00:00+00:00",
                "market": "TW",
                "currency": "TWD",
                "simulated": True,
                "cash": 399_145.0,
                "equity": 1_017_145.0,
                "unrealized_pnl": 17_145.0,
                "realized_pnl": 0.0,
                "stale": False,
                "missing_prices": [],
                "new_exposure_allowed": True,
                "peak_equity": 1_050_000.0,
                "drawdown": 0.03129,
                "max_drawdown": 0.03129,
                "benchmark_equity": 1_008_000.0,
                "benchmark_return": 0.008,
            }
            con.execute(
                "INSERT INTO paper_equity_snapshots VALUES (?, ?, ?, ?)",
                ["pub_tw", date(2026, 11, 4), json.dumps(snap_with_bench, allow_nan=False), now_ts],
            )

            # Backtest runs (TW and US) + segments (with NaN in signal_coverage_ratio to test strict JSON scrubbing)
            summary_tw = {
                "capm_alpha_annualized": 0.085,
                "alpha_t_stat_hac": 2.45,
                "alpha_p_value_hac": 0.015,
                "sharpe_annualized": 1.62,
                "max_drawdown": 0.095,
            }
            eq_tw = [{"session": "2026-10-01", "equity": 1_000_000.0}, {"session": "2026-10-02", "equity": 1_012_000.0}]
            trades_tw = [{"order_id": "bt_1", "ticker": "2330.TW", "side": "buy", "quantity": 1000}]
            con.execute(
                """
                INSERT INTO backtest_runs (
                    run_id, parent_run_id, sweep_id, fold_id, trial_id,
                    market, currency, strategy_name, run_type, report_tier,
                    status, vintage_id, data_snapshot_sha256, code_version, cost_schedule_version,
                    no_pretraining_contamination, no_oos_parameter_selection, no_survivorship_bias, no_lookahead_verified,
                    trials_tested, capacity_basis, risk_free_basis, config_sha256,
                    config_json, summary_json, equity_curve_json, trades_json,
                    created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    "run_tw_001",
                    None,
                    "sweep_1",
                    "fold_0",
                    "trial_0",
                    "TW",
                    "TWD",
                    "dynamic_factor_v1",
                    "single",
                    "exploratory_survivorship_biased_replay",
                    "completed",
                    "backfill-2026-11-01",
                    "snap_sha_tw",
                    "git_abc",
                    "tw_v1",
                    True,
                    True,
                    False,
                    True,
                    12,
                    "adv_proxy_0.0005",
                    "constant_twd_0.015",
                    valid_sha,
                    frozen_json,
                    json.dumps(summary_tw, allow_nan=False),
                    json.dumps(eq_tw, allow_nan=False),
                    json.dumps(trades_tw, allow_nan=False),
                    datetime(2026, 11, 1, 10, 0, 0, tzinfo=timezone.utc),
                ],
            )
            con.execute(
                """
                INSERT INTO backtest_runs (
                    run_id, parent_run_id, sweep_id, fold_id, trial_id,
                    market, currency, strategy_name, run_type, report_tier,
                    status, vintage_id, data_snapshot_sha256, code_version, cost_schedule_version,
                    no_pretraining_contamination, no_oos_parameter_selection, no_survivorship_bias, no_lookahead_verified,
                    trials_tested, capacity_basis, risk_free_basis, config_sha256,
                    config_json, summary_json, equity_curve_json, trades_json,
                    created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    "run_us_001",
                    None,
                    "sweep_2",
                    None,
                    None,
                    "US",
                    "USD",
                    "timesfm_v3",
                    "walk_forward",
                    "exploratory_survivorship_biased_replay",
                    "completed",
                    "backfill-2026-11-02",
                    "snap_sha_us",
                    "git_def",
                    "us_v1",
                    False,
                    True,
                    False,
                    True,
                    4,
                    "strict_open_volume",
                    "fred_dff_pit",
                    "a" * 64,
                    tampered_json,
                    json.dumps({"sharpe_annualized": 1.15}, allow_nan=False),
                    json.dumps([{"session": "2026-10-01", "equity": 100000.0}], allow_nan=False),
                    json.dumps([], allow_nan=False),
                    datetime(2026, 11, 2, 10, 0, 0, tzinfo=timezone.utc),
                ],
            )
            con.execute(
                "INSERT INTO backtest_run_segments VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    "run_tw_001",
                    "post_cutoff",
                    date(2026, 1, 1),
                    date(2026, 10, 31),
                    False,
                    float("nan"),  # Intentional NaN to verify strict JSON scrubbing
                    json.dumps({"sharpe_annualized": 1.7}, allow_nan=False),
                    now_ts,
                ],
            )

        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        default_limiter._store.clear()
        paper_limiter._store.clear()
        for path in (
            cls.TEST_DB,
            f"{cls.TEST_DB}.wal",
            f"{cls.TEST_DB}.write.lock",
            cls.EMPTY_DB,
            f"{cls.EMPTY_DB}.wal",
            f"{cls.EMPTY_DB}.write.lock",
        ):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def setUp(self):
        default_limiter._store.clear()
        paper_limiter._store.clear()

    def _auth_headers(self) -> dict[str, str]:
        return {"X-API-Key": self.API_KEY}

    def test_no_write_routes_on_paper_router(self):
        write_methods = {"POST", "PUT", "DELETE", "PATCH"}
        for route in paper_routes.router.routes:
            methods = set(getattr(route, "methods", set()) or set())
            self.assertEqual(methods & write_methods, set(), f"Unexpected write method on {route.path}: {methods}")

    def test_precedence_429_beats_422_401_404(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "pub_tw",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            for _ in range(60):
                r = self.client.get("/api/v1/paper/accounts/pub_tw/summary")
                self.assertEqual(r.status_code, 200)

            # 61st request must return 429 even with malformed ID, bad pagination, and missing auth
            for bad_url in (
                "/api/v1/paper/accounts/bad!id/summary",
                "/api/v1/paper/accounts/bad!id/trades?limit=999&offset=-5",
                "/api/v1/paper/accounts/priv_us/equity-curve",
                "/api/v1/backtest/runs?limit=999",
                "/api/v1/backtest/runs/bad!run",
            ):
                resp = self.client.get(bad_url)
                self.assertEqual(resp.status_code, 429, f"Expected 429 precedence for {bad_url}, got {resp.status_code}")

    def test_precedence_422_beats_401_and_404(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            bad_requests = [
                "/api/v1/paper/accounts/bad!id/summary",
                f"/api/v1/paper/accounts/{'a' * 65}/summary",
                "/api/v1/paper/accounts/bad!id/trades",
                "/api/v1/paper/accounts/priv_us/trades?limit=0",
                "/api/v1/paper/accounts/priv_us/trades?limit=201",
                "/api/v1/paper/accounts/priv_us/trades?offset=-1",
                "/api/v1/paper/accounts/priv_us/trades?offset=100001",
                "/api/v1/paper/accounts/bad!id/equity-curve",
                "/api/v1/paper/accounts/priv_us/equity-curve?limit=0",
                "/api/v1/paper/accounts/priv_us/equity-curve?limit=501",
                "/api/v1/paper/accounts/priv_us/equity-curve?offset=-1",
                "/api/v1/paper/accounts/priv_us/equity-curve?offset=100001",
                "/api/v1/backtest/runs?limit=0",
                "/api/v1/backtest/runs?limit=101",
                "/api/v1/backtest/runs?offset=-1",
                "/api/v1/backtest/runs?offset=100001",
                "/api/v1/backtest/runs/bad!run",
                f"/api/v1/backtest/runs/{'r' * 65}",
            ]
            # Without API key -> still 422 (must beat 401)
            for url in bad_requests:
                resp = self.client.get(url)
                self.assertEqual(resp.status_code, 422, f"Expected 422 for {url}, got {resp.status_code}")

    def test_fail_closed_401_and_public_allowlist(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "pub_tw",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            # Public whitelist allows read-only without API key
            for ep in ("summary", "trades", "equity-curve"):
                resp = self.client.get(f"/api/v1/paper/accounts/pub_tw/{ep}")
                self.assertEqual(resp.status_code, 200)

            # Private existing AND nonexistent accounts both return 401 without key (no enumeration leak)
            for acc in ("priv_us", "does_not_exist_acc"):
                for ep in ("summary", "trades", "equity-curve"):
                    r_no_key = self.client.get(f"/api/v1/paper/accounts/{acc}/{ep}")
                    self.assertEqual(r_no_key.status_code, 401)
                    r_bad_key = self.client.get(
                        f"/api/v1/paper/accounts/{acc}/{ep}",
                        headers={"X-API-Key": "wrong_key"},
                    )
                    self.assertEqual(r_bad_key.status_code, 401)

            # All /backtest/runs* endpoints fail-closed without key (never leak run existence)
            for url in ("/api/v1/backtest/runs", "/api/v1/backtest/runs/run_tw_001", "/api/v1/backtest/runs/nonexistent_run"):
                self.assertEqual(self.client.get(url).status_code, 401)
                self.assertEqual(self.client.get(url, headers={"Authorization": "Bearer wrong"}).status_code, 401)

    def test_allow_anonymous_local_writes_never_bypasses_paper_read_access(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "development",
                "ALLOW_ANONYMOUS_LOCAL_WRITES": "true",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "pub_tw",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            for url in (
                "/api/v1/paper/accounts/priv_us/summary",
                "/api/v1/paper/accounts/priv_us/trades",
                "/api/v1/paper/accounts/priv_us/equity-curve",
                "/api/v1/backtest/runs",
                "/api/v1/backtest/runs/run_tw_001",
            ):
                resp = self.client.get(url)
                self.assertEqual(resp.status_code, 401, f"Expected 401 fail-closed even in dev anonymous mode for {url}")

            # Public allowlist still works
            self.assertEqual(self.client.get("/api/v1/paper/accounts/pub_tw/summary").status_code, 200)
            # Valid API key succeeds and carries Cache-Control: no-store
            authed = self.client.get("/api/v1/paper/accounts/priv_us/summary", headers=self._auth_headers())
            self.assertEqual(authed.status_code, 200)
            self.assertEqual(authed.headers.get("cache-control"), "no-store")

    def test_404_missing_resource_missing_db_and_uninitialized_tables(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "",
            },
        ):
            headers = self._auth_headers()

            # 1. Missing account / run on initialized DB -> 404
            with patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
                for url in (
                    "/api/v1/paper/accounts/missing_acc/summary",
                    "/api/v1/paper/accounts/missing_acc/trades",
                    "/api/v1/paper/accounts/missing_acc/equity-curve",
                    "/api/v1/backtest/runs/missing_run",
                ):
                    self.assertEqual(self.client.get(url, headers=headers).status_code, 404)

            # 2. Existing DB with uninitialized tables (CatalogException) -> 404
            with patch("core.config.config.db.DUCKDB_PATH", self.EMPTY_DB):
                for url in (
                    "/api/v1/paper/accounts/any_acc/summary",
                    "/api/v1/paper/accounts/any_acc/trades",
                    "/api/v1/paper/accounts/any_acc/equity-curve",
                    "/api/v1/backtest/runs",
                    "/api/v1/backtest/runs/any_run",
                ):
                    self.assertEqual(self.client.get(url, headers=headers).status_code, 404)

            # 3. Nonexistent DB file -> 404
            with patch("core.config.config.db.DUCKDB_PATH", "test/scratch/definitely_absent_999.duckdb"):
                for url in (
                    "/api/v1/paper/accounts/any_acc/summary",
                    "/api/v1/backtest/runs",
                    "/api/v1/backtest/runs/any_run",
                ):
                    self.assertEqual(self.client.get(url, headers=headers).status_code, 404)

    def test_503_on_duckdb_busy_and_io_lock_conflict(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "pub_tw",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            headers = self._auth_headers()

            # PaperLedger raising duckdb.IOException (lock conflict) -> 503
            with patch("api.routes.paper.PaperLedger", side_effect=duckdb.IOException("Could not set lock on file")):
                for url in (
                    "/api/v1/paper/accounts/pub_tw/summary",
                    "/api/v1/paper/accounts/pub_tw/trades",
                    "/api/v1/paper/accounts/pub_tw/equity-curve",
                ):
                    self.assertEqual(self.client.get(url).status_code, 503)

            # DuckDBManager._get_connection raising DuckDBBusyError -> 503
            with patch.object(DuckDBManager, "_get_connection", side_effect=DuckDBBusyError("busy")):
                for url in ("/api/v1/backtest/runs", "/api/v1/backtest/runs/run_tw_001"):
                    self.assertEqual(self.client.get(url, headers=headers).status_code, 503)

            # DuckDBManager._get_connection raising duckdb.IOException -> 503
            with patch.object(DuckDBManager, "_get_connection", side_effect=duckdb.IOException("Conflicting lock is held")):
                for url in ("/api/v1/backtest/runs", "/api/v1/backtest/runs/run_tw_001"):
                    self.assertEqual(self.client.get(url, headers=headers).status_code, 503)

            # DuckDBManager._get_connection & PaperLedger raising duckdb.ConnectionException -> 503
            with patch("api.routes.paper.PaperLedger", side_effect=duckdb.ConnectionException("Conflicting lock on connection")):
                for url in (
                    "/api/v1/paper/accounts/pub_tw/summary",
                    "/api/v1/paper/accounts/pub_tw/trades",
                    "/api/v1/paper/accounts/pub_tw/equity-curve",
                ):
                    self.assertEqual(self.client.get(url).status_code, 503)

            with patch.object(DuckDBManager, "_get_connection", side_effect=duckdb.ConnectionException("Connection conflict")):
                for url in (
                    "/api/v1/paper/accounts/pub_tw/summary",
                    "/api/v1/backtest/runs",
                    "/api/v1/backtest/runs/run_tw_001",
                ):
                    self.assertEqual(self.client.get(url, headers=headers).status_code, 503)

    def test_paper_summary_trades_and_equity_curve_payloads(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "pub_tw",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            headers = self._auth_headers()

            # Public account summary with verified binding & merged position risk state
            r_pub = self.client.get("/api/v1/paper/accounts/pub_tw/summary")
            self.assertEqual(r_pub.status_code, 200)
            pub_data = r_pub.json()
            self.assertTrue(pub_data["success"])
            self.assertTrue(pub_data["simulated"])
            self.assertEqual(pub_data["account_id"], "pub_tw")
            self.assertEqual(pub_data["market"], "TW")
            self.assertEqual(pub_data["currency"], "TWD")
            self.assertIsNotNone(pub_data["binding"])
            self.assertTrue(pub_data["binding"]["hash_verified"])
            self.assertEqual(pub_data["binding"]["source_run_id"], "run_tw_001")
            self.assertEqual(pub_data["risk_state"]["peak_equity"], 1_050_000.0)
            self.assertFalse(pub_data["risk_state"]["kill_switch_active"])
            pos_by_tk = {p["ticker"]: p for p in pub_data["positions"]}
            self.assertIn("2330.TW", pos_by_tk)
            self.assertEqual(pos_by_tk["2330.TW"]["entry_session"], "2026-11-02")
            self.assertIsInstance(pos_by_tk["2330.TW"]["holding_sessions"], int)
            self.assertGreaterEqual(pos_by_tk["2330.TW"]["holding_sessions"], 1)
            self.assertEqual(pos_by_tk["2330.TW"]["peak_adj_close"], 525.0)
            self.assertEqual(pos_by_tk["2330.TW"]["atr_value"], 12.5)
            self.assertFalse(pos_by_tk["2330.TW"]["pending_mandatory_exit"])
            self.assertNotIn("holding_sessions", pos_by_tk["2317.TW"])
            self.assertIn("max_drawdown", pub_data)
            self.assertGreaterEqual(pub_data["max_drawdown"], pub_data["drawdown"])

            # Fallback weekday count when MarketCalendar raises
            with patch("api.routes.paper.MarketCalendar.get_next_trading_day", side_effect=RuntimeError("cal offline")):
                r_fallback = self.client.get("/api/v1/paper/accounts/pub_tw/summary")
                self.assertEqual(r_fallback.status_code, 200)
                fb_pos = {p["ticker"]: p for p in r_fallback.json()["positions"]}
                self.assertIsInstance(fb_pos["2330.TW"]["holding_sessions"], int)
                self.assertGreaterEqual(fb_pos["2330.TW"]["holding_sessions"], 1)

            # Private account summary: tampered binding hash_verified=False, missing risk_state -> null, Cache-Control: no-store
            r_priv = self.client.get("/api/v1/paper/accounts/priv_us/summary", headers=headers)
            self.assertEqual(r_priv.status_code, 200)
            self.assertEqual(r_priv.headers.get("cache-control"), "no-store")
            priv_data = r_priv.json()
            self.assertIsNotNone(priv_data["binding"])
            self.assertFalse(priv_data["binding"]["hash_verified"])
            self.assertIsNone(priv_data["risk_state"])

            # Paginated trades + hoisted capacity_basis
            r_trades = self.client.get("/api/v1/paper/accounts/pub_tw/trades?limit=1&offset=1")
            self.assertEqual(r_trades.status_code, 200)
            tr_data = r_trades.json()
            self.assertEqual(tr_data["total"], 2)
            self.assertEqual(tr_data["limit"], 1)
            self.assertEqual(tr_data["offset"], 1)
            self.assertEqual(len(tr_data["trades"]), 1)
            self.assertEqual(tr_data["trades"][0]["order_id"], "ord_pub_1")
            self.assertEqual(tr_data["trades"][0]["capacity_basis"], "adv_proxy")
            self.assertEqual(tr_data["trades"][0]["filled_quantity"], 1000.0)

            # Equity curve + benchmark curve + pagination metadata
            r_eq = self.client.get("/api/v1/paper/accounts/pub_tw/equity-curve?limit=1&offset=1")
            self.assertEqual(r_eq.status_code, 200)
            eq_data = r_eq.json()
            self.assertEqual(eq_data["total"], 2)
            self.assertEqual(eq_data["limit"], 1)
            self.assertEqual(eq_data["offset"], 1)
            self.assertEqual(eq_data["count"], 1)
            self.assertEqual(len(eq_data["equity_curve"]), 1)
            self.assertNotIn("input_prices", eq_data["equity_curve"][0])
            self.assertNotIn("positions", eq_data["equity_curve"][0])
            self.assertEqual(len(eq_data["benchmark_curve"]), 1)
            self.assertEqual(eq_data["benchmark_curve"][0]["benchmark_equity"], 1_008_000.0)

    def test_backtest_runs_list_pagination_and_detail_strict_json(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            headers = self._auth_headers()

            # List all
            r_list = self.client.get("/api/v1/backtest/runs?limit=20&offset=0", headers=headers)
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(r_list.headers.get("cache-control"), "no-store")
            list_data = r_list.json()
            self.assertEqual(list_data["total"], 2)
            self.assertEqual(len(list_data["runs"]), 2)
            first_run = list_data["runs"][0]
            self.assertIn("anti_cheating_flags", first_run)
            self.assertEqual(set(first_run["anti_cheating_flags"].keys()), {
                "no_pretraining_contamination",
                "no_oos_parameter_selection",
                "no_survivorship_bias",
                "no_lookahead_verified",
            })
            # List must omit heavy payloads
            self.assertNotIn("equity_curve", first_run)
            self.assertNotIn("equity_curve_json", first_run)
            self.assertNotIn("trades", first_run)
            self.assertNotIn("trades_json", first_run)
            self.assertNotIn("config", first_run)

            # Filter by market
            r_tw = self.client.get("/api/v1/backtest/runs?market=TW", headers=headers)
            self.assertEqual(r_tw.status_code, 200)
            self.assertEqual(r_tw.json()["total"], 1)
            self.assertEqual(r_tw.json()["runs"][0]["run_id"], "run_tw_001")

            # Detail with segments & NaN scrubbing -> strict JSON passes allow_nan=False
            r_detail = self.client.get("/api/v1/backtest/runs/run_tw_001", headers=headers)
            self.assertEqual(r_detail.status_code, 200)
            self.assertEqual(r_detail.headers.get("cache-control"), "no-store")
            detail_data = r_detail.json()
            json.dumps(detail_data, allow_nan=False)  # Must not raise ValueError
            self.assertEqual(detail_data["run"]["run_id"], "run_tw_001")
            self.assertEqual(detail_data["summary"]["capm_alpha_annualized"], 0.085)
            self.assertEqual(len(detail_data["equity_curve"]), 2)
            self.assertEqual(len(detail_data["trades"]), 1)
            self.assertEqual(len(detail_data["segments"]), 1)
            self.assertIsNone(detail_data["segments"][0]["signal_coverage_ratio"])

    def test_read_only_flag_enforced_on_connections(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "pub_tw",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            headers = self._auth_headers()
            real_get_conn = DuckDBManager._get_connection
            observed_ro_flags: list[bool] = []

            def spy_get_conn(self_mgr, read_only=False, **kwargs):
                observed_ro_flags.append(bool(read_only))
                return real_get_conn(self_mgr, read_only=read_only, **kwargs)

            with patch.object(DuckDBManager, "_get_connection", new=spy_get_conn):
                self.assertEqual(self.client.get("/api/v1/paper/accounts/pub_tw/summary").status_code, 200)
                self.assertEqual(self.client.get("/api/v1/backtest/runs", headers=headers).status_code, 200)
                self.assertEqual(self.client.get("/api/v1/backtest/runs/run_tw_001", headers=headers).status_code, 200)

            self.assertTrue(len(observed_ro_flags) >= 3)
            self.assertTrue(all(flag is True for flag in observed_ro_flags))

    def test_unfilled_trade_stays_none_max_drawdown_from_snapshots_and_snapshot_stripping(self):
        self.ledger.create_account("priv_mdd", market="TW", currency="TWD", cash=1_000_000.0)
        now_ts = datetime(2026, 11, 5, 6, 0, 0, tzinfo=timezone.utc)
        with self.db._write_lock(), self.db._get_connection(read_only=False) as con:
            # Unfilled order (no row in paper_fills)
            con.execute(
                """
                INSERT INTO paper_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    "ord_unfilled_1",
                    "priv_mdd",
                    "sig_u1",
                    "2330.TW",
                    "buy",
                    date(2026, 11, 5),
                    500.0,
                    "cancelled",
                    json.dumps({"capacity_basis": "order_payload_basis"}),
                    json.dumps({"capacity_basis": "risk_basis"}),
                ],
            )
            # Snapshots: peak at 1,100,000 then trough at 990,000 (10% drawdown) then recovered to 1,000,000
            for sess, eq in (("2026-11-01", 1_100_000.0), ("2026-11-02", 990_000.0), ("2026-11-03", 1_000_000.0)):
                snap = {
                    "session": sess,
                    "equity": eq,
                    "input_prices": {"2330.TW": 500.0},
                    "positions": {"2330.TW": {"quantity": 1000}},
                }
                con.execute(
                    "INSERT INTO paper_equity_snapshots VALUES (?, ?, ?, ?)",
                    ["priv_mdd", date.fromisoformat(sess), json.dumps(snap), now_ts],
                )

        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            headers = self._auth_headers()
            r_sum = self.client.get("/api/v1/paper/accounts/priv_mdd/summary", headers=headers)
            self.assertEqual(r_sum.status_code, 200)
            sum_data = r_sum.json()
            self.assertIsNone(sum_data["risk_state"])
            self.assertAlmostEqual(sum_data["max_drawdown"], 0.10, places=6)

            r_tr = self.client.get("/api/v1/paper/accounts/priv_mdd/trades", headers=headers)
            self.assertEqual(r_tr.status_code, 200)
            self.assertEqual(r_tr.headers.get("cache-control"), "no-store")
            tr = r_tr.json()["trades"][0]
            self.assertEqual(tr["quantity"], 500.0)
            self.assertIsNone(tr["filled_quantity"])
            self.assertEqual(tr["capacity_basis"], "risk_basis")

            r_eq = self.client.get("/api/v1/paper/accounts/priv_mdd/equity-curve?limit=2&offset=0", headers=headers)
            self.assertEqual(r_eq.status_code, 200)
            self.assertEqual(r_eq.headers.get("cache-control"), "no-store")
            eq_data = r_eq.json()
            self.assertEqual(eq_data["total"], 3)
            self.assertEqual(eq_data["count"], 2)
            for item in eq_data["equity_curve"]:
                self.assertNotIn("input_prices", item)
                self.assertNotIn("positions", item)

    def test_paper_limiter_isolated_from_default_limiter(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "pub_tw",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            # Exhaust default_limiter for 127.0.0.1
            default_limiter._store["127.0.0.1"] = [9e12] * 100
            r = self.client.get("/api/v1/paper/accounts/pub_tw/summary")
            self.assertEqual(r.status_code, 200)

    def test_paper_limiter_ignores_spoofed_proxy_headers_without_trusted_proxy_env(self):
        with patch.dict(
            os.environ,
            {
                "DEPLOYMENT_MODE": "production",
                "WATCHLIST_API_KEY": self.API_KEY,
                "PUBLIC_PAPER_ACCOUNT_IDS": "pub_tw",
                "TRUSTED_PROXY_IPS": "",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.TEST_DB):
            paper_limiter._store["testclient"] = [9e12] * 100
            r = self.client.get(
                "/api/v1/paper/accounts/pub_tw/summary",
                headers={"X-Real-IP": "203.0.113.77", "CF-Connecting-IP": "198.51.100.88"},
            )
            self.assertEqual(r.status_code, 429)


if __name__ == "__main__":
    unittest.main()
