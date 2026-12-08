"""
Tests for Wave 1 Track A (Tasks 1.1 & 1.2):
- Dual-track PIT schema idempotency in DuckDBManager
- Append-only protection on backtest_daily_bars
- Dual-mode PIT queries (replay_vintage_id vs live_pit, naive timestamp rejection)
- Dual-track backfill (raw vs adj_close, volume_shares, splits/dividends, missing benchmark disclosure)
"""
from __future__ import annotations

import datetime
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pandas as pd

from data.duckdb_manager import DuckDBManager
from scripts.backfill_backtest_bars import (
    backfill_bars,
    format_coverage_summary,
    main as backfill_main,
)


UTC = datetime.timezone.utc


class TestBackfillBacktestBars(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "test_pit_backtest.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(self.db_path)
        self.db = DuckDBManager(db_path=self.db_path)

    def tearDown(self):
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(self.db_path)
        self._tmpdir.cleanup()

    def _sample_bar(self, **overrides):
        base = {
            "market": "US",
            "ticker": "SPY",
            "date": datetime.date(2024, 6, 3),
            "vintage_id": "v-2026-12-08",
            "raw_open": 528.0,
            "raw_high": 531.0,
            "raw_low": 525.0,
            "raw_close": 529.5,
            "adj_close": 518.2,
            "volume_shares": 45_000_000,
            "open_volume_shares": 1_200_000,
            "split_ratio": 1.0,
            "cash_dividend": 0.0,
            "currency": "USD",
            "source": "yfinance",
            "available_at": datetime.datetime(2024, 6, 3, 20, 0, tzinfo=UTC),
            "ingested_at": datetime.datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
            "delisted_date": None,
            "delist_return": None,
        }
        base.update(overrides)
        if "adj_factor" not in overrides:
            base["adj_factor"] = base["adj_close"] / base["raw_close"]
        return base

    def test_schema_idempotency_all_new_tables_exist(self):
        # Re-initializing schema on existing DB must be idempotent
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(self.db_path)
        db2 = DuckDBManager(db_path=self.db_path, init_schema=True)
        self.assertTrue(db2._init_schema())

        expected_tables = {
            "backtest_daily_bars",
            "sec_edgar_pit_facts",
            "sec_edgar_pit_events",
            "mops_pit_revenue",
            "mops_pit_events",
            "backtest_runs",
            "backtest_run_segments",
            "paper_account_bindings",
            "paper_position_risk_state",
            "paper_account_risk_state",
            "paper_rebalance_intents",
        }
        with db2._get_connection(read_only=True) as con:
            rows = con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main';"
            ).fetchall()
        found = {r[0] for r in rows}
        self.assertTrue(expected_tables.issubset(found), f"Missing tables: {expected_tables - found}")

    def test_append_only_idempotent_and_conflict_fail_closed(self):
        bar = self._sample_bar()
        inserted = self.db.append_backtest_daily_bars([bar])
        self.assertEqual(inserted, 1)

        # Identical payload rerun (including equivalent UTC instant in +08:00) is skipped idempotently
        rerun_bar = self._sample_bar(
            ingested_at=datetime.datetime(2026, 12, 8, 18, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=8)))
        )
        inserted_again = self.db.append_backtest_daily_bars([rerun_bar])
        self.assertEqual(inserted_again, 0)
        with self.db._get_connection(read_only=True) as con:
            row_count = con.execute("SELECT COUNT(*) FROM backtest_daily_bars").fetchone()[0]
        self.assertEqual(row_count, 1)

        # Differing ingested_at under same PK must fail closed with ValueError
        differing_ingest = self._sample_bar(
            ingested_at=datetime.datetime(2026, 12, 8, 11, 30, tzinfo=UTC)
        )
        with self.assertRaises(ValueError):
            self.db.append_backtest_daily_bars([differing_ingest])

        # Conflicting price under same (market, ticker, date, vintage_id) must fail closed
        conflicting_price = self._sample_bar(raw_close=530.0)
        with self.assertRaises(ValueError):
            self.db.append_backtest_daily_bars([conflicting_price])

        # Conflicting volume under same PK must fail closed
        conflicting_vol = self._sample_bar(volume_shares=99_999_999)
        with self.assertRaises(ValueError):
            self.db.append_backtest_daily_bars([conflicting_vol])

        # Mixed batch with one new row and one conflicting row must abort atomically
        new_next_day = self._sample_bar(
            date=datetime.date(2024, 6, 4),
            available_at=datetime.datetime(2024, 6, 4, 20, 0, tzinfo=UTC),
        )
        with self.assertRaises(ValueError):
            self.db.append_backtest_daily_bars([new_next_day, conflicting_price])

        # Verify original row was NOT replaced and aborted batch row was NOT inserted
        rows = self.db.query_backtest_daily_bars(
            market="US",
            tickers=["SPY"],
            start_date="2024-06-01",
            end_date="2024-06-10",
            decision_at=datetime.datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
            mode="replay_vintage_id",
            vintage_id="v-2026-12-08",
        )
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["raw_close"], 529.5)

        # Same date under a NEW vintage_id is allowed
        v2_bar = self._sample_bar(vintage_id="v-2026-12-09", raw_close=530.0)
        self.assertEqual(self.db.append_backtest_daily_bars([v2_bar]), 1)
        with self.db._get_connection(read_only=True) as con:
            row_count_after = con.execute("SELECT COUNT(*) FROM backtest_daily_bars").fetchone()[0]
        self.assertEqual(row_count_after, 2)

    def test_dual_mode_pit_query_and_naive_datetime_rejected(self):
        # Row ingested "today" (2026-12-08) for a historical date (2024-06-03)
        historical_bar = self._sample_bar(
            vintage_id="v-backfill-1",
            available_at=datetime.datetime(2024, 6, 3, 20, 0, tzinfo=UTC),
            ingested_at=datetime.datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
        )
        self.db.append_backtest_daily_bars([historical_bar])

        # Naive decision_at must be rejected
        with self.assertRaises(ValueError):
            self.db.query_backtest_daily_bars(
                market="US",
                tickers=["SPY"],
                start_date="2024-06-01",
                end_date="2024-06-10",
                decision_at=datetime.datetime(2024, 6, 4, 12, 0),
                mode="replay_vintage_id",
                vintage_id="v-backfill-1",
            )
        with self.assertRaises(ValueError):
            self.db.query_backtest_daily_bars(
                market="US",
                tickers=["SPY"],
                start_date="2024-06-01",
                end_date="2024-06-10",
                decision_at="2024-06-04T12:00:00",
                mode="live_pit",
            )

        # Decision on 2024-06-04 (after available_at, BEFORE ingested_at):
        # Visible in replay_vintage_id, HIDDEN in live_pit!
        hist_decision = datetime.datetime(2024, 6, 4, 12, 0, tzinfo=UTC)
        replay_rows = self.db.query_backtest_daily_bars(
            market="US",
            tickers=["SPY"],
            start_date="2024-06-01",
            end_date="2024-06-10",
            decision_at=hist_decision,
            mode="replay_vintage_id",
            vintage_id="v-backfill-1",
        )
        self.assertEqual(len(replay_rows), 1)
        self.assertEqual(replay_rows[0]["vintage_id"], "v-backfill-1")

        live_rows_before_ingest = self.db.query_backtest_daily_bars(
            market="US",
            tickers=["SPY"],
            start_date="2024-06-01",
            end_date="2024-06-10",
            decision_at=hist_decision,
            mode="live_pit",
        )
        self.assertEqual(live_rows_before_ingest, [])

        # Before bar's available_at (2024-06-03 18:00Z < 20:00Z): hidden even in replay_vintage_id
        pre_close_rows = self.db.query_backtest_daily_bars(
            market="US",
            tickers=["SPY"],
            start_date="2024-06-01",
            end_date="2024-06-10",
            decision_at=datetime.datetime(2024, 6, 3, 18, 0, tzinfo=UTC),
            mode="replay_vintage_id",
            vintage_id="v-backfill-1",
        )
        self.assertEqual(pre_close_rows, [])

        # In live_pit after ingested_at, selects latest visible vintage per (market, ticker, date)
        newer_vintage_bar = self._sample_bar(
            vintage_id="v-backfill-2",
            raw_close=529.75,
            available_at=datetime.datetime(2024, 6, 3, 20, 0, tzinfo=UTC),
            ingested_at=datetime.datetime(2026, 12, 8, 11, 0, tzinfo=UTC),
        )
        self.db.append_backtest_daily_bars([newer_vintage_bar])

        live_at_1030 = self.db.query_backtest_daily_bars(
            market="US",
            tickers=["SPY"],
            start_date="2024-06-01",
            end_date="2024-06-10",
            decision_at=datetime.datetime(2026, 12, 8, 10, 30, tzinfo=UTC),
            mode="live_pit",
        )
        self.assertEqual(len(live_at_1030), 1)
        self.assertEqual(live_at_1030[0]["vintage_id"], "v-backfill-1")

        live_at_1130 = self.db.query_backtest_daily_bars(
            market="US",
            tickers=["SPY"],
            start_date="2024-06-01",
            end_date="2024-06-10",
            decision_at=datetime.datetime(2026, 12, 8, 11, 30, tzinfo=UTC),
            mode="live_pit",
        )
        self.assertEqual(len(live_at_1130), 1)
        self.assertEqual(live_at_1130[0]["vintage_id"], "v-backfill-2")
        self.assertAlmostEqual(live_at_1130[0]["raw_close"], 529.75)

    def test_backfill_dual_track_prices_volume_shares_and_missing_benchmark_disclosure(self):
        dates = pd.to_datetime(["2024-06-03", "2024-06-04"])

        def stub_provider(ticker: str, start_date, end_date, auto_adjust: bool = False) -> pd.DataFrame:
            if ticker == "0050.TW":
                # Simulate missing benchmark download
                return pd.DataFrame()
            if ticker == "2330.TW":
                if not auto_adjust:
                    df = pd.DataFrame(
                        {
                            "Open": [840.0, 422.0],
                            "High": [850.0, 428.0],
                            "Low": [838.0, 418.0],
                            "Close": [846.0, 425.0],
                            "Volume": [30_000_000, 42_000_000],
                            "Dividends": [0.0, 3.5],
                            "Stock Splits": [0.0, 2.0],
                        },
                        index=dates,
                    )
                    return df
                return pd.DataFrame(
                    {
                        "Open": [416.5, 422.0],
                        "High": [421.5, 428.0],
                        "Low": [415.5, 418.0],
                        "Close": [419.5, 425.0],
                        "Volume": [60_000_000, 42_000_000],
                    },
                    index=dates,
                )
            if ticker == "^TWII":
                return pd.DataFrame(
                    {
                        "Open": [21500.0, 21600.0],
                        "High": [21650.0, 21700.0],
                        "Low": [21400.0, 21520.0],
                        "Close": [21536.0, 21610.0],
                        "Volume": [100_000, 110_000],
                    },
                    index=dates,
                )
            return pd.DataFrame()

        ingested_at = datetime.datetime(2026, 12, 8, 10, 0, tzinfo=UTC)
        summary = backfill_bars(
            db_manager=self.db,
            market="TW",
            tickers=["2330.TW", "0050.TW", "^TWII"],
            years=5,
            vintage_id="tw-v1",
            provider=stub_provider,
            ingested_at=ingested_at,
            end_date=datetime.date(2026, 12, 8),
        )

        self.assertEqual(summary["vintage_id"], "tw-v1")
        self.assertEqual(summary["rows_prepared"], 4)
        self.assertEqual(summary["rows_inserted"], 4)
        self.assertEqual(summary["succeeded_tickers"], ["2330.TW", "^TWII"])
        self.assertEqual(summary["missing_tickers"], ["0050.TW"])
        self.assertEqual(summary["missing_benchmarks"], ["0050.TW"])
        self.assertEqual(summary["benchmarks_present"], ["^TWII"])
        self.assertEqual(summary["min_date"], "2024-06-03")
        self.assertEqual(summary["max_date"], "2024-06-04")

        report_text = format_coverage_summary(summary)
        self.assertIn("MISSING BENCHMARKS: ['0050.TW']", report_text)
        self.assertIn("tw-v1", report_text)

        # Verify dual-track preservation: raw_close != adj_close before split/div, volume strictly in shares
        bars_2330 = self.db.query_backtest_daily_bars(
            market="TW",
            tickers=["2330.TW"],
            start_date="2024-06-01",
            end_date="2024-06-10",
            decision_at=datetime.datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
            mode="replay_vintage_id",
            vintage_id="tw-v1",
        )
        self.assertEqual(len(bars_2330), 2)
        day1, day2 = bars_2330[0], bars_2330[1]
        self.assertAlmostEqual(day1["raw_close"], 846.0)
        self.assertAlmostEqual(day1["adj_close"], 419.5)
        self.assertNotEqual(day1["raw_close"], day1["adj_close"])
        self.assertAlmostEqual(day1["adj_factor"], 419.5 / 846.0)
        self.assertEqual(day1["volume_shares"], 30_000_000)
        self.assertEqual(day1["currency"], "TWD")
        # TW 13:30 Asia/Taipei == 05:30 UTC
        self.assertEqual(day1["available_at"], datetime.datetime(2024, 6, 3, 5, 30, tzinfo=UTC))

        self.assertAlmostEqual(day2["split_ratio"], 2.0)
        self.assertAlmostEqual(day2["cash_dividend"], 3.5)

        # Re-running with same vintage_id and same ingested_at is idempotent
        rerun_summary = backfill_bars(
            db_manager=self.db,
            market="TW",
            tickers=["2330.TW", "0050.TW", "^TWII"],
            years=5,
            vintage_id="tw-v1",
            provider=stub_provider,
            ingested_at=ingested_at,
            end_date=datetime.date(2026, 12, 8),
        )
        self.assertEqual(rerun_summary["rows_inserted"], 0)
        self.assertEqual(rerun_summary["rows_skipped_idempotent"], 4)
        self.assertTrue(rerun_summary["survivorship_bias_disclosed"])
        self.assertEqual(rerun_summary["universe_snapshot_date"], "2026-12-08")
        self.assertIn("survivorship_bias_disclosed", report_text)
        self.assertIn("universe_snapshot_date", report_text)

    def test_lots_volume_unit_conversion_and_cli_main(self):
        dates = pd.to_datetime(["2024-06-03"])

        def lot_provider(ticker: str, start_date, end_date, auto_adjust: bool = False) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "Open": [100.0],
                    "High": [102.0],
                    "Low": [99.0],
                    "Close": [101.0 if not auto_adjust else 98.0],
                    "Volume": [500],  # 500 lots -> 500,000 shares
                },
                index=dates,
            )

        buf = io.StringIO()
        with patch("scripts.backfill_backtest_bars.yfinance_bar_provider", side_effect=lot_provider):
            with redirect_stdout(buf):
                rc = backfill_main([
                    "--market", "TW",
                    "--tickers", "2317.TW,0050.TW,^TWII",
                    "--years", "3",
                    "--vintage-id", "cli-test-v1",
                    "--volume-unit", "lots",
                    "--universe-snapshot-date", "2026-12-08",
                    "--db-path", self.db_path,
                ])
        self.assertEqual(rc, 0)
        output = buf.getvalue()
        self.assertIn("cli-test-v1", output)
        self.assertIn("3 inserted", output)
        self.assertIn("universe_snapshot_date     : 2026-12-08", output)

        rows = self.db.query_backtest_daily_bars(
            market="TW",
            tickers=["2317.TW"],
            start_date="2024-06-01",
            end_date="2024-06-05",
            decision_at=datetime.datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
            mode="replay_vintage_id",
            vintage_id="cli-test-v1",
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["volume_shares"], 500_000)

    def test_explicit_vintage_required_in_replay_and_single_vintage_live_pit(self):
        bar_a_v1 = self._sample_bar(
            ticker="SPY",
            vintage_id="v1",
            raw_close=500.0,
            raw_open=499.0,
            raw_high=501.0,
            raw_low=498.0,
            adj_close=500.0,
            adj_factor=1.0,
            ingested_at=datetime.datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
        )
        bar_b_v1 = self._sample_bar(
            ticker="AAPL",
            vintage_id="v1",
            raw_close=200.0,
            raw_open=199.0,
            raw_high=201.0,
            raw_low=198.0,
            adj_close=200.0,
            adj_factor=1.0,
            ingested_at=datetime.datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
        )
        # v2 only has AAPL (partial market vintage ingested later)
        bar_b_v2 = self._sample_bar(
            ticker="AAPL",
            vintage_id="v2",
            raw_close=205.0,
            raw_open=204.0,
            raw_high=206.0,
            raw_low=203.0,
            adj_close=205.0,
            adj_factor=1.0,
            ingested_at=datetime.datetime(2026, 12, 8, 11, 0, tzinfo=UTC),
        )
        self.db.append_backtest_daily_bars([bar_a_v1, bar_b_v1, bar_b_v2])

        # replay_vintage_id requires explicit vintage_id
        for bad_v in (None, "", "   "):
            with self.assertRaises(ValueError):
                self.db.query_backtest_daily_bars(
                    market="US",
                    tickers=["SPY"],
                    start_date="2024-06-01",
                    end_date="2024-06-10",
                    decision_at=datetime.datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
                    mode="replay_vintage_id",
                    vintage_id=bad_v,
                )

        # resolve_visible_vintage resolves v1 at 10:30 and v2 at 11:30
        self.assertEqual(
            self.db.resolve_visible_vintage("US", datetime.datetime(2026, 12, 8, 10, 30, tzinfo=UTC)),
            "v1",
        )
        self.assertEqual(
            self.db.resolve_visible_vintage("US", datetime.datetime(2026, 12, 8, 11, 30, tzinfo=UTC)),
            "v2",
        )

        # live_pit with vintage_id=None at 11:30 selects ONLY v2 (never mixes SPY from v1 with AAPL from v2!)
        live_rows = self.db.query_backtest_daily_bars(
            market="US",
            tickers=["SPY", "AAPL"],
            start_date="2024-06-01",
            end_date="2024-06-10",
            decision_at=datetime.datetime(2026, 12, 8, 11, 30, tzinfo=UTC),
            mode="live_pit",
        )
        self.assertEqual(len(live_rows), 1)
        self.assertEqual(live_rows[0]["ticker"], "AAPL")
        self.assertEqual(live_rows[0]["vintage_id"], "v2")

    def test_ohlc_adj_factor_validation_naive_row_rejection_and_disabled_fail_closed(self):
        # Invalid OHLC bounds
        with self.assertRaises(ValueError):
            self.db.append_backtest_daily_bars([self._sample_bar(raw_high=520.0, raw_low=525.0)])
        with self.assertRaises(ValueError):
            self.db.append_backtest_daily_bars([self._sample_bar(raw_open=535.0, raw_high=531.0)])
        with self.assertRaises(ValueError):
            self.db.append_backtest_daily_bars([self._sample_bar(raw_close=520.0, raw_low=525.0)])

        # Inconsistent adj_factor (> 1e-4 relative tolerance)
        with self.assertRaises(ValueError):
            self.db.append_backtest_daily_bars([self._sample_bar(adj_factor=0.5)])

        # Omitted adj_factor is computed automatically
        bar_no_factor = self._sample_bar(adj_factor=None)
        self.assertEqual(self.db.append_backtest_daily_bars([bar_no_factor]), 1)

        # Disabled DuckDBManager fails closed
        self.db.enabled = False
        with self.assertRaises(RuntimeError):
            self.db.append_backtest_daily_bars([self._sample_bar()])
        with self.assertRaises(RuntimeError):
            self.db.query_backtest_daily_bars(
                market="US",
                tickers=["SPY"],
                start_date="2024-06-01",
                end_date="2024-06-10",
                decision_at=datetime.datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
                mode="replay_vintage_id",
                vintage_id="v-2026-12-08",
            )
        with self.assertRaises(RuntimeError):
            self.db.resolve_visible_vintage("US", datetime.datetime(2026, 12, 8, 12, 0, tzinfo=UTC))
        self.db.enabled = True

        # Naive DB timestamp on read must fail closed with ValueError
        fake_row = (
            "US", "SPY", datetime.date(2024, 6, 3), "v-naive",
            528.0, 531.0, 525.0, 529.5, 518.2, 518.2 / 529.5,
            45_000_000, None, 1.0, 0.0, "USD", "yfinance",
            datetime.datetime(2024, 6, 3, 20, 0),  # naive available_at!
            datetime.datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
            None, None,
        )

        class FakeCon:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, *args, **kwargs):
                class Res:
                    def fetchall(self_inner):
                        return [fake_row]

                return Res()

        with patch.object(self.db, "_get_connection", return_value=FakeCon()):
            with self.assertRaises(ValueError):
                self.db.query_backtest_daily_bars(
                    market="US",
                    tickers=["SPY"],
                    start_date="2024-06-01",
                    end_date="2024-06-10",
                    decision_at=datetime.datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
                    mode="replay_vintage_id",
                    vintage_id="v-naive",
                )

    def test_backfill_rejected_count_and_invalid_volume_unit(self):
        dates_raw = pd.to_datetime(["2024-06-03", "2024-06-04", "2024-06-05"])
        dates_adj = pd.to_datetime(["2024-06-03", "2024-06-04"])  # 2024-06-05 unmatched

        def bad_row_provider(ticker: str, start_date, end_date, auto_adjust: bool = False) -> pd.DataFrame:
            if not auto_adjust:
                return pd.DataFrame(
                    {
                        "Open": [100.0, 105.0, 102.0],
                        "High": [102.0, 101.0, 103.0],  # day 2: High < Open (invalid OHLC!)
                        "Low": [99.0, 100.0, 101.0],
                        "Close": [101.0, 101.0, 102.5],
                        "Volume": [1000, 1000, 1000],
                    },
                    index=dates_raw,
                )
            return pd.DataFrame({"Close": [100.0, 101.0]}, index=dates_adj)

        with self.assertRaises(ValueError):
            backfill_bars(
                db_manager=self.db,
                market="US",
                tickers=["SPY"],
                vintage_id="bad-unit",
                provider=bad_row_provider,
                volume_unit="tons",
            )

        summary = backfill_bars(
            db_manager=self.db,
            market="US",
            tickers=["SPY"],
            vintage_id="rej-v1",
            provider=bad_row_provider,
            ingested_at=datetime.datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
            end_date=datetime.date(2026, 12, 8),
        )
        self.assertEqual(summary["rows_inserted"], 1)
        # 1 unmatched date (2024-06-05) + 1 invalid OHLC (2024-06-04) = 2 rejected
        self.assertEqual(summary["rejected_count"], 2)


if __name__ == "__main__":
    unittest.main()
