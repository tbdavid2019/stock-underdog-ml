"""Regression tests for API memory spikes, warrant sitemap pollution,
fundamentals hang/thread safety, lazy torch import, and DuckDB lock contention.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from core.duckdb_lock import duckdb_write_lock
from data.duckdb_manager import DuckDBManager
from data.forecast_store import ForecastStore
from data.fundamentals import FundamentalProvider


def _seed_forecast_store(db_path: Path) -> ForecastStore:
    store = ForecastStore(db_path)
    store.record_run({"run_id": "run_1", "model": "TimesFM", "model_revision": "v1"})
    rows = [
        ("fc_tw_1", "2330.TW", "TW", "2026-11-05", 1, "2026-11-04T23:00:00+00:00", 1000.0, 1020.0, 1015.0),
        ("fc_tw_2", "2330.TW", "TW", "2026-11-12", 1, "2026-11-11T23:00:00+00:00", 1015.0, 1040.0, 1030.0),
        ("fc_tw_h5", "2330.TW", "TW", "2026-11-12", 5, "2026-11-07T23:00:00+00:00", 1000.0, 1060.0, 1030.0),
        ("fc_us_1", "AAPL", "US", "2026-11-12", 1, "2026-11-12T10:00:00+00:00", 220.0, 225.0, 224.0),
        ("fc_jp_1", "7203.T", "JP", "2026-11-12", 1, "2026-11-11T23:00:00+00:00", 2500.0, 2550.0, None),
    ]
    for fid, ticker, market, tdate, horizon, issued, cur, pred, act in rows:
        store.record_forecast(
            {
                "forecast_id": fid,
                "run_id": "run_1",
                "ticker": ticker,
                "market": market,
                "model_name": "timesfm",
                "model_revision": "v1",
                "config_hash": "cfg_1",
                "feature_profile": "price_only",
                "target_type": "price",
                "evidence_type": "prospective",
                "target_date": tdate,
                "horizon": horizon,
                "issued_at": issued,
                "last_complete_bar": "2026-11-04",
                "current_price": cur,
                "predicted_price": pred,
                "prediction": pred,
                "created_at": issued,
            }
        )
        if act is not None:
            store.settle_forecast(
                fid,
                {
                    "actual": act,
                    "actual_price": act,
                    "target_date": tdate,
                    "source": "yfinance",
                    "source_revision": "v1",
                    "price_basis": "adjusted_close",
                    "verified_at": f"{tdate}T13:00:00+00:00",
                    "actual_available_at": f"{tdate}T13:00:00+00:00",
                },
            )
    return store


class TestForecastStorePushdown(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "pushdown.duckdb"
        self.store = _seed_forecast_store(self.db_path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_query_records_sql_pushdown_filters(self):
        tw_h1 = self.store.query_records(
            as_of="2026-11-20T00:00:00+00:00",
            ticker="2330.TW",
            horizon=1,
        )
        self.assertEqual([r["forecast"]["forecast_id"] for r in tw_h1], ["fc_tw_1", "fc_tw_2"])

        recent_settled_tw = self.store.query_records(
            as_of="2026-11-20T00:00:00+00:00",
            market="TW",
            min_target_date="2026-11-10",
            settled_only=True,
        )
        self.assertEqual(
            sorted(r["forecast"]["forecast_id"] for r in recent_settled_tw),
            ["fc_tw_2", "fc_tw_h5"],
        )

        # Unfiltered call still returns every record (backward compatibility)
        all_rows = self.store.query_records(as_of="2026-11-20T00:00:00+00:00")
        self.assertEqual(len(all_rows), 5)

    def test_api_performance_and_history_push_filters_to_forecast_store(self):
        from fastapi import FastAPI
        from api.routes.performance import get_forecast_store, router as perf_router
        from api.routes.predictions import get_duckdb, router as pred_router

        app = FastAPI()
        app.include_router(perf_router, prefix="/api/v1")
        app.include_router(pred_router, prefix="/api/v1")
        app.dependency_overrides[get_forecast_store] = lambda: self.store
        mgr = DuckDBManager(db_path=str(self.db_path), init_schema=True)
        with mgr._get_connection(read_only=False) as con:
            con.execute(
                """
                INSERT INTO market_universe (source_id, market, exchange, snapshot_date, local_symbol, normalized_symbol, name_local, name_en, isin, security_type, listing_status, market_category, financial_status, board_lot, source, source_updated_at, updated_at)
                VALUES ('TWSE', 'TW', 'TWSE', '2026-11-12', '2330', '2330.TW', '台積電', 'TSMC', 'TW1', 'EQUITY', 'ACTIVE', 'Semiconductors', 'NORMAL', 1000, 'twse', '2026-11-12', '2026-11-12')
                """
            )
        app.dependency_overrides[get_duckdb] = lambda: mgr

        calls = []
        orig_query = ForecastStore.query_records

        def spy_query(self_store, *args, **kwargs):
            calls.append(dict(kwargs))
            return orig_query(self_store, *args, **kwargs)

        client = TestClient(app)
        with patch.object(ForecastStore, "query_records", spy_query):
            r_hist = client.get("/api/v1/predictions/history/2330.TW?limit=10")
            self.assertEqual(r_hist.status_code, 200)
            r_perf = client.get(
                "/api/v1/performance/tickers/2330.TW",
                params={"as_of": "2026-11-20T00:00:00+00:00", "market": "TW", "window": 20, "horizon": 1},
            )
            self.assertEqual(r_perf.status_code, 200)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].get("ticker"), "2330.TW")
        self.assertEqual(calls[0].get("horizon"), 1)
        self.assertEqual(calls[1].get("ticker"), "2330.TW")
        self.assertEqual(calls[1].get("market"), "TW")
        self.assertTrue(calls[1].get("settled_only"))
        self.assertIsNotNone(calls[1].get("min_target_date"))


class TestLazyTorchImport(unittest.TestCase):
    def test_importing_core_config_and_version_does_not_load_torch(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import core.version; import core.config; import core.duckdb_lock; "
                "assert 'torch' not in sys.modules, 'torch eagerly loaded on core import!'",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestSitemapAndDossierOptimization(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "sitemap.duckdb")
        mgr = DuckDBManager(db_path=self.db_path)
        mgr.save_predictions_batch(
            [
                {
                    "index_name": "台灣50",
                    "model_name": "TimesFM",
                    "strategy_type": "TimesFM看漲",
                    "ticker": "2330.TW",
                    "current_price": 1000.0,
                    "predicted_price": 1050.0,
                    "potential": 5.0,
                    "period": "6mo",
                    "timestamp": "2026-12-09T08:00:00",
                    "macro_regime": "bull",
                    "tags": ["TimesFM看漲"],
                }
            ]
        )
        with mgr._get_connection(read_only=False) as con:
            con.execute(
                """
                INSERT INTO tw_daily_bars (date, ticker, raw_code, name, open, high, low, close, volume, trade_value, transaction_count, market, created_at)
                VALUES
                  ('2026-12-09', '2330.TW', '2330', '台積電', 1000, 1010, 995, 1005, 10000, 1000000, 100, 'TWSE', '2026-12-09'),
                  ('2026-12-09', '714696.TWO', '714696', '群益權證', 1.2, 1.3, 1.1, 1.25, 500, 1000, 10, 'TPEX', '2026-12-09'),
                  ('2026-12-09', '030001.TW', '030001', '元大權證', 0.8, 0.9, 0.7, 0.85, 500, 1000, 10, 'TWSE', '2026-12-09')
                """
            )
            con.execute(
                """
                INSERT INTO market_universe (source_id, market, exchange, snapshot_date, local_symbol, normalized_symbol, name_local, name_en, isin, security_type, listing_status, market_category, financial_status, board_lot, source, source_updated_at, updated_at)
                VALUES
                  ('TWSE', 'TW', 'TWSE', '2026-12-09', '2330', '2330.TW', '台積電', 'TSMC', 'TW1', 'EQUITY', 'ACTIVE', 'Semiconductors', 'NORMAL', 1000, 'twse', '2026-12-09', '2026-12-09'),
                  ('TWSE', 'TW', 'TWSE', '2026-12-09', '2317', '2317.TW', '鴻海', 'Hon Hai', 'TW2', 'EQUITY', 'ACTIVE', 'Semiconductors', 'NORMAL', 1000, 'twse', '2026-12-09', '2026-12-09'),
                  ('TPEX', 'TW', 'TPEX', '2026-12-09', '714696', '714696.TWO', '群益權證', 'Warrant', 'TW3', 'DERIVATIVE WARRANTS', 'ACTIVE', 'Warrants', 'NORMAL', 1000, 'tpex', '2026-12-09', '2026-12-09')
                """
            )

    def tearDown(self):
        self.tmp.cleanup()

    def test_sitemap_excludes_warrants_and_dossier_renders(self):
        import api.main as api_main
        from core.config import config

        api_main._SITEMAP_CACHE = None
        api_main._SITEMAP_CACHE_TS = 0.0
        with patch.object(config.db, "DUCKDB_PATH", self.db_path):
            client = TestClient(api_main.app)
            sm = client.get("/sitemap.xml")
            self.assertEqual(sm.status_code, 200)
            self.assertIn("/s/2330.TW", sm.text)
            self.assertNotIn("/s/714696.TWO", sm.text)
            self.assertNotIn("/s/030001.TW", sm.text)

            dossier = client.get("/s/2330.TW")
            self.assertEqual(dossier.status_code, 200)
            self.assertIn("2330.TW", dossier.text)
            self.assertIn("2317.TW", dossier.text)
            self.assertNotIn("714696.TWO", dossier.text)


class TestFundamentalsThreadSafetyAndTimeout(unittest.TestCase):
    def setUp(self):
        FundamentalProvider._MEM_CACHE.clear()
        from data.fetcher import StockFetcher
        StockFetcher._stock_fetch_circuit_open_until = 0.0

    def test_batch_keeps_duckdb_on_main_thread_and_respects_deadline(self):
        worker_db_calls = []

        class FakeDB:
            def get_company_fundamentals(self, ticker, max_age_hours=24):
                if threading.current_thread() is not threading.main_thread():
                    worker_db_calls.append(("read", ticker))
                return None

            def save_company_fundamentals(self, ticker, data):
                if threading.current_thread() is not threading.main_thread():
                    worker_db_calls.append(("write", ticker))
                return True

            def save_company_fundamentals_batch(self, records):
                if threading.current_thread() is not threading.main_thread():
                    worker_db_calls.append(("batch_write", len(records)))
                return len(records)

        fake_db = FakeDB()

        def slow_or_fast_ticker(ticker):
            mock_inst = MagicMock()
            if ticker == "HANG.T":
                def slow_info():
                    time.sleep(2.5)
                    return {}
                type(mock_inst).info = property(lambda self: slow_info())
            else:
                mock_inst.info = {"trailingPE": 15.0, "forwardPE": 14.0, "priceToBook": 2.0, "enterpriseToEbitda": 8.0}
            return mock_inst

        with patch("data.fundamentals.DuckDBManager", return_value=fake_db), \
             patch("data.cache.CacheManager.get_fundamentals", return_value=None), \
             patch("data.cache.CacheManager.set_fundamentals"), \
             patch("yfinance.Ticker", side_effect=slow_or_fast_ticker):
            t0 = time.monotonic()
            res = FundamentalProvider.get_fundamentals_batch(
                ["7203.T", "HANG.T"],
                max_workers=2,
                use_cache=True,
                batch_timeout=0.4,
            )
            elapsed = time.monotonic() - t0

        self.assertEqual(worker_db_calls, [])
        self.assertLess(elapsed, 1.5)
        self.assertEqual(res["7203.T"]["pe"], 15.0)
        self.assertIsNone(res["HANG.T"]["pe"])


class TestDuckDBInitSchemaSkipsWriteLockWhenReady(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "existing.duckdb")
        DuckDBManager(db_path=self.db_path)
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.clear()

    def tearDown(self):
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.clear()
        self.tmp.cleanup()

    def test_existing_schema_does_not_acquire_write_lock_on_init(self):
        with patch.object(DuckDBManager, "_write_lock", side_effect=AssertionError("should not acquire write lock")) as _:
            mgr = DuckDBManager(db_path=self.db_path)
            self.assertIn(self.db_path, mgr._SCHEMA_INITIALIZED_PATHS)

    def test_default_write_lock_timeout_allows_concurrent_batches(self):
        sig = inspect.signature(duckdb_write_lock)
        self.assertGreaterEqual(sig.parameters["timeout"].default, 60.0)


class TestCovariateLockAndSpeed(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "cov_test.duckdb")

    def tearDown(self):
        self.tmp.cleanup()

    def test_covariate_store_retries_conflicting_lock_and_skips_write_lock_when_ready(self):
        import duckdb
        from data.covariate_store import CovariateStore

        CovariateStore(self.db_path)

        # Existing schema should skip write lock on subsequent initialization
        with patch.object(CovariateStore, "_write_lock", side_effect=AssertionError("should not acquire write lock")):
            store2 = CovariateStore(self.db_path)

        real_connect = duckdb.connect
        calls = 0

        def flaky_connect(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls < 3:
                raise duckdb.IOException("Conflicting lock is held in PID 0")
            return real_connect(*args, **kwargs)

        with patch("data.covariate_store.duckdb.connect", side_effect=flaky_connect):
            con = store2._connect(read_only=True, max_retries=4, retry_delay=0.01)
            con.close()
        self.assertEqual(calls, 3)

    def test_upsert_observations_batch_idempotent_and_caches_shared_series(self):
        from datetime import date, datetime, timezone
        from data.covariate_store import CovariateStore
        from data.covariates import CovariateBuilder, Observation

        store = CovariateStore(self.db_path)
        d1 = date(2026, 11, 10)
        pub = datetime(2026, 11, 10, 21, 0, tzinfo=timezone.utc)
        rows = [
            Observation("SPY", d1, 590.0, "fixture", "usd", pub, pub, "r1"),
            Observation("SPY", date(2026, 11, 11), 592.0, "fixture", "usd", pub, pub, "r1"),
        ]
        self.assertEqual(store.upsert_observations(rows), 2)
        self.assertEqual(store.upsert_observations(rows), 0)

        provider_calls = []

        def fake_provider(sid, start, end):
            provider_calls.append(sid)
            return []

        orig_get_obs = CovariateStore.get_observations
        get_obs_calls = []

        def spy_get_obs(self_store, sid, *args, **kwargs):
            get_obs_calls.append(sid)
            return orig_get_obs(self_store, sid, *args, **kwargs)

        builder = CovariateBuilder(store=store, provider=fake_provider)
        as_of = datetime(2026, 11, 12, 12, 0, tzinfo=timezone.utc)
        with patch.object(CovariateStore, "get_observations", spy_get_obs), \
             patch.object(CovariateStore, "save_snapshots_batch", wraps=store.save_snapshots_batch) as spy_batch:
            res = builder.build_market_features(
                ["AAPL", "MSFT", "NVDA", "META"],
                as_of,
                lookback=5,
                profile="US",
                series_ids=["SPY", "VIX", "UST_2Y", "OHLCV"],
                persist_snapshot=True,
            )

        self.assertEqual(set(res.keys()), {"AAPL", "MSFT", "NVDA", "META"})
        # Shared empty series VIX / UST_2Y must only trigger live provider once across all 4 tickers
        self.assertEqual(provider_calls.count("VIX"), 1)
        self.assertEqual(provider_calls.count("UST_2Y"), 1)
        # Missing OHLCV for a ticker must only trigger OHLCV live fetch once per ticker (not 6x per OHLCV col)
        self.assertEqual(provider_calls.count("OHLCV:AAPL"), 1)
        # Snapshots for all 4 tickers are persisted in a single batch transaction
        self.assertEqual(spy_batch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
