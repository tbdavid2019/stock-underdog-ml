"""Comprehensive unit & integration tests for Wave 3 Track H (Tasks 5.1, 5.2, 5.3):
- Dual-track dividend & split single-counting (no double-count, ATR no false stop)
- Delisting settlement (`last_raw_close * (1 + delist_return)`)
- Consecutive limit-down / suspended stale NAV & pending mandatory exit retry
- TW odd-lot closeout exemption after reverse stock split (< 1000 shares sells cleanly)
- Overnight open gap cash downscaling & `insufficient_cash_at_open`
- Purged + Embargoed Walk-Forward fold isolation & no discontinuous equity concatenation
- Parameter stability grid with Bonferroni & BH-FDR corrections
- Multi-capital capacity sweep with dual-ratio constraints, `avg_cash_weight`, `filled_avg_slippage_bps`
- Foundation model cutoff segment splitting & contaminated segment barred from clean OOS winner
- Missing benchmark null disclosure, PIT risk-free rate conversion (`percent / 100 / 252`),
  bit-identical deterministic replay, and CLI smoke test.
"""
from __future__ import annotations

from datetime import date, datetime, time as dtime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from backtest.metrics import rf_annual_percent_to_daily_decimal
from backtest.portfolio_backtest import (
    run_arena_comparison,
    run_capacity_sweep,
    run_parameter_stability_grid,
    run_portfolio_backtest,
    run_walk_forward_backtest,
)
from backtest.signal_engine import StrategySpec, canonical_json, market_decision_timestamp
from core.market_calendar import MarketCalendar
from data.covariate_store import CovariateStore
from data.covariates import Observation
from data.duckdb_manager import DuckDBManager
from data.forecast_store import ForecastStore

UTC = timezone.utc
TZ_TW = ZoneInfo("Asia/Taipei")
TZ_US = ZoneInfo("America/New_York")


def _trading_days(start: date, count: int, market: str) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if MarketCalendar.is_trading_day(cur, market_or_ticker=market):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _make_bar(
    *,
    market: str,
    ticker: str,
    bar_date: date,
    vintage_id: str,
    raw_open: float,
    raw_high: float,
    raw_low: float,
    raw_close: float,
    adj_close: float,
    volume_shares: int = 5_000_000,
    open_volume_shares: int | None = 500_000,
    split_ratio: float = 1.0,
    cash_dividend: float = 0.0,
    delisted_date: date | None = None,
    delist_return: float | None = None,
) -> dict:
    if market == "TW":
        avail = datetime.combine(bar_date, dtime(13, 30), TZ_TW).astimezone(UTC)
        ccy = "TWD"
    else:
        avail = datetime.combine(bar_date, dtime(16, 0), TZ_US).astimezone(UTC)
        ccy = "USD"
    return {
        "market": market,
        "ticker": ticker,
        "date": bar_date,
        "vintage_id": vintage_id,
        "raw_open": float(raw_open),
        "raw_high": float(raw_high),
        "raw_low": float(raw_low),
        "raw_close": float(raw_close),
        "adj_close": float(adj_close),
        "adj_factor": float(adj_close / raw_close),
        "volume_shares": int(volume_shares),
        "open_volume_shares": int(open_volume_shares) if open_volume_shares is not None else None,
        "split_ratio": float(split_ratio),
        "cash_dividend": float(cash_dividend),
        "currency": ccy,
        "source": "synthetic_test",
        "available_at": avail,
        "ingested_at": datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
        "delisted_date": delisted_date,
        "delist_return": delist_return,
    }


class TestPortfolioBacktest(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "test_portfolio_bt.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(self.db_path)
        self.db = DuckDBManager(db_path=self.db_path, init_schema=True)

    def tearDown(self):
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(self.db_path)
        self._tmpdir.cleanup()

    def test_dual_track_dividend_and_split_single_counting_no_false_atr_stop(self):
        # 60 US trading days: 25 warmup + 35 test sessions
        days = _trading_days(date(2025, 1, 2), 60, "US")
        start_d, end_d = days[25], days[-1]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-div-split"

        div_idx = 30
        split_idx = 38
        rows = []

        # AAA rises steadily before start_d so it ranks #1; pays $5 div on div_idx and splits 2:1 on split_idx
        for i, d in enumerate(days):
            # Exact no-arbitrage dual-track price alignment on div_idx and split_idx:
            if i < div_idx:
                raw_px = (100.0 + (i - 25) * 0.1) * 2.0 if i > 25 else (80.0 + i * 0.8) * 2.0
                if i == div_idx - 1:
                    raw_px = 200.0
                    adj_c = 95.0
                else:
                    adj_c = raw_px * 0.475
                c_div, s_rat = 0.0, 1.0
            elif i == div_idx:
                raw_px = 190.0  # dropped by cash_dividend=10.0!
                adj_c = 95.0    # flat total return!
                c_div, s_rat = 10.0, 1.0
            elif i < split_idx:
                raw_px = 190.0
                adj_c = 95.0
                c_div, s_rat = 0.0, 1.0
            elif i == split_idx:
                raw_px = 95.0   # 2:1 split!
                adj_c = 95.0    # flat total return!
                c_div, s_rat = 0.0, 2.0
            else:
                raw_px = 95.0
                adj_c = 95.0
                c_div, s_rat = 0.0, 1.0

            rows.append(
                _make_bar(
                    market="US",
                    ticker="AAA",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=raw_px,
                    raw_high=raw_px * 1.01,
                    raw_low=raw_px * 0.99,
                    raw_close=raw_px,
                    adj_close=adj_c,
                    cash_dividend=c_div,
                    split_ratio=s_rat,
                )
            )

            # Other 4 tickers have flat/slightly negative momentum so AAA stays #1
            for tk_idx, tk in enumerate(tickers[1:], start=1):
                px = 100.0 - i * 0.05 * tk_idx
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )

            # SPY benchmark
            spy_px = 400.0 * (1.0 + 0.0003 * i)
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=spy_px,
                    raw_high=spy_px * 1.005,
                    raw_low=spy_px * 0.995,
                    raw_close=spy_px,
                    adj_close=spy_px,
                )
            )

        self.db.append_backtest_daily_bars(rows)

        spec = StrategySpec(
            strategy_name="us_div_split_test",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=1,
            max_single_weight=0.50,
            max_total_weight=0.50,
            max_sector_weight=0.50,
            max_group_weight=1.0,
            momentum_weight=1.0,
            pullback_weight=0.0,
            low_vol_weight=0.0,
            inst_weight=0.0,
            max_holding_days=60,
            rebalance_every_n_days=20,
            atr_window=5,
            atr_stop_multiplier=2.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )

        res = run_portfolio_backtest(
            spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            initial_cash=100_000.0,
            db_path=self.db_path,
            db_manager=self.db,
        )
        curve = res["equity_curve"]
        # Find dividend day and split day in equity curve
        div_iso = days[div_idx].isoformat()
        split_iso = days[split_idx].isoformat()
        div_pt = next(p for p in curve if p["date"] == div_iso)
        split_pt = next(p for p in curve if p["date"] == split_iso)

        # Neither dividend nor split should cause a spurious return jump/drop or false ATR stop!
        self.assertLess(abs(div_pt["daily_return"]), 0.005)
        self.assertLess(abs(split_pt["daily_return"]), 0.005)
        atr_exits = [t for t in res["trades"] if t.get("reason") == "atr_trailing_stop"]
        self.assertEqual(atr_exits, [])
        # Cash increased on dividend day due to cash_dividend credited once
        prev_pt = curve[curve.index(div_pt) - 1]
        self.assertGreater(div_pt["cash"], prev_pt["cash"])
        json.dumps(res["summary"], allow_nan=False)

    def test_delisting_settlement_at_delisted_date(self):
        days = _trading_days(date(2025, 1, 2), 40, "US")
        start_d, end_d = days[22], days[-1]
        delist_day = days[28]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-delist"

        rows = []
        for i, d in enumerate(days):
            if d < delist_day:
                aaa_px = 80.0 + i * 1.0
                rows.append(
                    _make_bar(
                        market="US",
                        ticker="AAA",
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=aaa_px,
                        raw_high=aaa_px * 1.01,
                        raw_low=aaa_px * 0.99,
                        raw_close=aaa_px,
                        adj_close=aaa_px,
                        delisted_date=delist_day if i == 25 else None,
                        delist_return=-0.80 if i == 25 else None,
                    )
                )
            for tk_idx, tk in enumerate(tickers[1:], start=1):
                px = 100.0 - i * 0.1 * tk_idx
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=400.0 + i * 0.1,
                    raw_high=401.0 + i * 0.1,
                    raw_low=399.0 + i * 0.1,
                    raw_close=400.0 + i * 0.1,
                    adj_close=400.0 + i * 0.1,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        spec = StrategySpec(
            strategy_name="us_delist_test",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=1,
            max_single_weight=0.50,
            max_total_weight=0.50,
            max_sector_weight=0.50,
            max_group_weight=1.0,
            momentum_weight=1.0,
            pullback_weight=0.0,
            low_vol_weight=0.0,
            inst_weight=0.0,
            max_holding_days=30,
            rebalance_every_n_days=20,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )

        res = run_portfolio_backtest(
            spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            initial_cash=100_000.0,
            db_path=self.db_path,
            db_manager=self.db,
        )
        settled = res["summary"]["disclosures"]["delistings_settled"]
        self.assertEqual(len(settled), 1)
        self.assertEqual(settled[0]["ticker"], "AAA")
        self.assertEqual(settled[0]["delisted_date"], delist_day.isoformat())
        expected_px = settled[0]["last_raw_close"] * (1.0 - 0.80)
        self.assertAlmostEqual(settled[0]["settlement_price"], expected_px, places=8)
        self.assertFalse(res["anti_cheating_flags"]["no_survivorship_bias"])
        self.assertEqual(res["report_tier"], "exploratory_survivorship_biased_replay")

    def test_consecutive_limit_down_and_suspended_stale_nav_pending_exit_retry(self):
        days = _trading_days(date(2025, 1, 2), 40, "US")
        start_d, end_d = days[22], days[-1]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-halted"

        # Entry at days[22], max_holding_days=2 -> mandatory exit planned for days[24]
        # Make AAA limit_locked on days[24], missing/suspended on days[25], and normal open on days[26]!
        limit_day = days[24]
        missing_day = days[25]
        recovery_day = days[26]

        rows = []
        for i, d in enumerate(days):
            if d != missing_day:
                px = 80.0 + i * 1.0 if i <= 23 else 102.0
                rows.append(
                    _make_bar(
                        market="US",
                        ticker="AAA",
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            for tk_idx, tk in enumerate(tickers[1:], start=1):
                px = 100.0 - i * 0.1 * tk_idx
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=400.0 + i * 0.1,
                    raw_high=401.0 + i * 0.1,
                    raw_low=399.0 + i * 0.1,
                    raw_close=400.0 + i * 0.1,
                    adj_close=400.0 + i * 0.1,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        orig_query = self.db.query_backtest_daily_bars

        def _query_with_limit_lock(*args, **kwargs):
            bars = orig_query(*args, **kwargs)
            for b in bars:
                if b["ticker"] == "AAA" and b["date"] == limit_day:
                    b["limit_locked"] = True
            return bars

        spec = StrategySpec(
            strategy_name="us_pending_exit_retry",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=1,
            max_single_weight=0.50,
            max_total_weight=0.50,
            max_sector_weight=0.50,
            max_group_weight=1.0,
            momentum_weight=1.0,
            pullback_weight=0.0,
            low_vol_weight=0.0,
            inst_weight=0.0,
            max_holding_days=2,
            rebalance_every_n_days=20,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )

        with patch.object(self.db, "query_backtest_daily_bars", side_effect=_query_with_limit_lock):
            res = run_portfolio_backtest(
                spec,
                tickers=tickers,
                start_date=start_d,
                end_date=end_d,
                initial_cash=100_000.0,
                db_path=self.db_path,
                db_manager=self.db,
            )

        aaa_sells = [t for t in res["trades"] if t["ticker"] == "AAA" and t["side"] == "sell"]
        # Day 24 rejected (limit_locked), Day 25 rejected (open_unavailable), Day 26 filled!
        self.assertGreaterEqual(len(aaa_sells), 3)
        self.assertEqual(aaa_sells[0]["session"], limit_day.isoformat())
        self.assertEqual(aaa_sells[0]["status"], "rejected")
        self.assertEqual(aaa_sells[0]["reason"], "limit_locked")

        self.assertEqual(aaa_sells[1]["session"], missing_day.isoformat())
        self.assertEqual(aaa_sells[1]["status"], "rejected")
        self.assertEqual(aaa_sells[1]["reason"], "open_unavailable")

        self.assertEqual(aaa_sells[2]["session"], recovery_day.isoformat())
        self.assertEqual(aaa_sells[2]["status"], "filled")

        # Stale NAV disclosed on missing_day
        miss_pt = next(p for p in res["equity_curve"] if p["date"] == missing_day.isoformat())
        self.assertTrue(miss_pt["stale"])
        self.assertIn("AAA", miss_pt["missing_prices"])

    def test_tw_odd_lot_closeout_exemption_after_reverse_split(self):
        days = _trading_days(date(2025, 2, 3), 38, "TW")
        start_d, end_d = days[22], days[-1]
        rev_split_day = days[24]
        tickers = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW"]
        vintage = "v-tw-oddlot"

        rows = []
        for i, d in enumerate(days):
            # 2330.TW ranks #1; bought 1000 shares at days[22], reverse split 0.5 at days[24] -> 500 odd shares
            if i < 24:
                raw_px, adj_px, s_rat = 100.0 + i * 0.5, (100.0 + i * 0.5) * 2.0, 1.0
            elif i == 24:
                raw_px, adj_px, s_rat = 224.0, 224.0, 0.5
            else:
                raw_px, adj_px, s_rat = 224.0, 224.0, 1.0

            rows.append(
                _make_bar(
                    market="TW",
                    ticker="2330.TW",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=raw_px,
                    raw_high=raw_px * 1.01,
                    raw_low=raw_px * 0.99,
                    raw_close=raw_px,
                    adj_close=adj_px,
                    split_ratio=s_rat,
                )
            )
            for tk_idx, tk in enumerate(tickers[1:], start=1):
                px = 100.0 - i * 0.1 * tk_idx
                rows.append(
                    _make_bar(
                        market="TW",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            rows.append(
                _make_bar(
                    market="TW",
                    ticker="0050.TW",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=150.0 + i * 0.1,
                    raw_high=151.0 + i * 0.1,
                    raw_low=149.0 + i * 0.1,
                    raw_close=150.0 + i * 0.1,
                    adj_close=150.0 + i * 0.1,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        spec = StrategySpec(
            strategy_name="tw_oddlot_test",
            market="TW",
            currency="TWD",
            benchmark_ticker="0050.TW",
            cost_schedule_version="tw-stock-v1",
            top_k=1,
            max_single_weight=0.50,
            max_total_weight=0.50,
            max_sector_weight=0.50,
            max_group_weight=1.0,
            momentum_weight=1.0,
            pullback_weight=0.0,
            low_vol_weight=0.0,
            inst_weight=0.0,
            max_holding_days=4,  # triggers exit AFTER reverse split on days[24]
            rebalance_every_n_days=20,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )

        res = run_portfolio_backtest(
            spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            initial_cash=300_000.0,  # buys 1000 shares @ ~111 = 111,000
            db_path=self.db_path,
            db_manager=self.db,
        )
        buys = [t for t in res["trades"] if t["ticker"] == "2330.TW" and t["side"] == "buy"]
        sells = [t for t in res["trades"] if t["ticker"] == "2330.TW" and t["side"] == "sell"]
        self.assertEqual(buys[0]["filled_quantity"], 1000)
        self.assertTrue(len(sells) >= 1)
        self.assertEqual(sells[0]["filled_quantity"], 500)
        self.assertTrue(sells[0]["odd_lot_exempt"])
        self.assertEqual(sells[0]["status"], "filled")
        self.assertGreater(days.index(date.fromisoformat(sells[0]["session"])), days.index(rev_split_day))

    def test_overnight_open_gap_cash_downscale_and_insufficient_cash_at_open(self):
        days = _trading_days(date(2025, 1, 2), 30, "TW")
        start_d, end_d = days[22], days[26]
        tickers = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW"]

        for scenario_name, gap_open, expected_status, expected_qty in (
            ("moderate_gap_downscale", 150.0, "partially_filled", 1000),
            ("extreme_gap_reject", 400.0, "rejected", 0),
        ):
            vintage = f"v-gap-{scenario_name}"
            rows = []
            for i, d in enumerate(days):
                # On start_d (days[22]), 2330.TW opens with an overnight gap!
                # Pre-decision raw_close[21] = 100.0 -> 2000 shares planned (~200k <= 220k cash)
                if d == start_d:
                    open_px = gap_open
                    close_px = gap_open
                else:
                    open_px = 80.0 + i * (20.0 / 21.0) if i <= 21 else 100.0
                    close_px = open_px
                rows.append(
                    _make_bar(
                        market="TW",
                        ticker="2330.TW",
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=open_px,
                        raw_high=open_px * 1.01,
                        raw_low=open_px * 0.99,
                        raw_close=close_px,
                        adj_close=close_px,
                    )
                )
                for tk_idx, tk in enumerate(tickers[1:], start=1):
                    px = 100.0 - i * 0.2 * tk_idx
                    rows.append(
                        _make_bar(
                            market="TW",
                            ticker=tk,
                            bar_date=d,
                            vintage_id=vintage,
                            raw_open=px,
                            raw_high=px * 1.01,
                            raw_low=px * 0.99,
                            raw_close=px,
                            adj_close=px,
                        )
                    )
                rows.append(
                    _make_bar(
                        market="TW",
                        ticker="0050.TW",
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=150.0,
                        raw_high=151.0,
                        raw_low=149.0,
                        raw_close=150.0,
                        adj_close=150.0,
                    )
                )
            self.db.append_backtest_daily_bars(rows)

            spec = StrategySpec(
                strategy_name=f"tw_{scenario_name}",
                market="TW",
                currency="TWD",
                benchmark_ticker="0050.TW",
                cost_schedule_version="tw-stock-v1",
                top_k=1,
                max_single_weight=1.0,
                max_total_weight=1.0,
                max_sector_weight=1.0,
                max_group_weight=1.0,
                momentum_weight=1.0,
                pullback_weight=0.0,
                low_vol_weight=0.0,
                inst_weight=0.0,
                max_holding_days=10,
                rebalance_every_n_days=10,
                cash_buffer_bps=0.0,
                atr_stop_multiplier=0.0,
                use_macro_regime_gate=False,
                use_black_swan_filter=False,
                capacity_mode="adv_proxy",
                adv_participation_rate=0.05,
                max_adv_participation=0.05,
                vintage_id=vintage,
            )
            res = run_portfolio_backtest(
                spec,
                tickers=tickers,
                start_date=start_d,
                end_date=end_d,
                initial_cash=220_000.0,
                db_path=self.db_path,
                db_manager=self.db,
                persist=False,
            )
            buy_t = next(t for t in res["trades"] if t["ticker"] == "2330.TW" and t["side"] == "buy")
            self.assertEqual(buy_t["status"], expected_status)
            self.assertEqual(buy_t["reason"], "insufficient_cash_at_open")
            self.assertEqual(buy_t["filled_quantity"], expected_qty)
            self.assertGreaterEqual(res["equity_curve"][0]["cash"], 0.0)

    def test_purged_embargoed_walk_forward_and_stability_grid(self):
        days = _trading_days(date(2024, 1, 2), 180, "US")
        start_d, end_d = days[25], days[-1]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-wf"

        rows = []
        for i, d in enumerate(days):
            for tk_idx, tk in enumerate(tickers):
                drift = 0.0012 if tk_idx == 0 else (0.0005 - 0.0003 * tk_idx)
                wave = 0.008 * ((i + tk_idx) % 5 - 2) / 2.0
                px = 100.0 * ((1.0 + drift) ** i) * (1.0 + wave * 0.1)
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            spy_px = 400.0 * ((1.0 + 0.0004) ** i)
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=spy_px,
                    raw_high=spy_px * 1.01,
                    raw_low=spy_px * 0.99,
                    raw_close=spy_px,
                    adj_close=spy_px,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        base_spec = StrategySpec(
            strategy_name="us_wf_base",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=1.0,
            max_sector_weight=1.0,
            max_holding_days=5,
            rebalance_every_n_days=5,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        param_grid = [
            {"top_k": 1, "momentum_lookback_days": 10},
            {"top_k": 2, "momentum_lookback_days": 15},
        ]

        # Enforce test >= 30 and purge >= max(horizon, max_holding_days)
        with self.assertRaises(ValueError):
            run_walk_forward_backtest(
                base_spec,
                param_grid,
                tickers=tickers,
                start_date=start_d,
                end_date=end_d,
                calibration_sessions=60,
                test_sessions=20,
                purge_sessions=5,
                db_path=self.db_path,
                db_manager=self.db,
            )
        with self.assertRaises(ValueError):
            run_walk_forward_backtest(
                base_spec,
                param_grid,
                tickers=tickers,
                start_date=start_d,
                end_date=end_d,
                calibration_sessions=60,
                test_sessions=30,
                purge_sessions=2,
                db_path=self.db_path,
                db_manager=self.db,
            )

        wf = run_walk_forward_backtest(
            base_spec,
            param_grid,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            calibration_sessions=60,
            test_sessions=30,
            purge_sessions=5,
            embargo_sessions=5,
            initial_cash=500_000.0,
            db_path=self.db_path,
            db_manager=self.db,
        )
        self.assertGreaterEqual(len(wf["folds"]), 2)
        self.assertTrue(wf["summary"]["concatenated_equity_curve_prohibited"])
        self.assertEqual(wf["equity_curve"], [])
        self.assertEqual(wf["trials_tested"], 2)

        for idx, fold in enumerate(wf["folds"]):
            self.assertEqual(len(fold["purged"]), 5)
            self.assertEqual(len(fold["test"]), 30)
            self.assertTrue(fold["oos_anti_cheating_flags"]["no_oos_parameter_selection"])
            self.assertEqual(fold["oos_summary"]["initial_cash"], 500_000.0)
            if idx > 0:
                prev_embargo = set(wf["folds"][idx - 1]["embargo"])
                self.assertTrue(prev_embargo.isdisjoint(set(fold["train"])))

        self.assertIn("hac_alpha_family", wf["multiple_testing"])
        self.assertIn("rademacher_family", wf["multiple_testing"])

        # Parameter stability grid
        grid_res = run_parameter_stability_grid(
            base_spec,
            param_grid,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            initial_cash=500_000.0,
            db_path=self.db_path,
            db_manager=self.db,
        )
        self.assertEqual(grid_res["trials_tested"], 2)
        self.assertTrue(grid_res["sweep_id"])
        self.assertIn("median", grid_res["distributions"]["total_return"])
        self.assertIn("iqr", grid_res["distributions"]["total_return"])
        self.assertEqual(len(grid_res["multiple_testing"]["hac_alpha_family"]["bonferroni_p_values"]), 2)
        self.assertEqual(len(grid_res["multiple_testing"]["rademacher_family"]["bh_fdr_p_values"]), 2)
        json.dumps(grid_res["summary"], allow_nan=False)

    def test_multi_capital_capacity_sweep_and_zero_fill_slippage_none(self):
        days = _trading_days(date(2025, 1, 2), 60, "US")
        start_d, end_d = days[25], days[-1]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-cap"

        rows = []
        for i, d in enumerate(days):
            for tk_idx, tk in enumerate(tickers):
                px = 100.0 * ((1.0 + 0.001 * (5 - tk_idx)) ** i)
                # Finite liquidity: 200,000 shares/day * 0.0005 adv_rate = 100 shares cap -> ~10,000 USD max order
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                        volume_shares=200_000,
                        open_volume_shares=None,
                    )
                )
            spy_px = 400.0 + i * 0.2
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=spy_px,
                    raw_high=spy_px * 1.01,
                    raw_low=spy_px * 0.99,
                    raw_close=spy_px,
                    adj_close=spy_px,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        spec = StrategySpec(
            strategy_name="us_cap_sweep",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=1.0,
            max_sector_weight=1.0,
            max_holding_days=10,
            rebalance_every_n_days=5,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.0005,
            max_adv_participation=0.01,
            vintage_id=vintage,
        )

        sweep = run_capacity_sweep(
            spec,
            capitals=(20_000.0, 1_000_000.0, 50_000_000.0),
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
        )
        self.assertEqual(sweep["run_type"], "capacity_sweep")
        curve = sweep["capacity_sweep"]
        self.assertEqual(len(curve), 3)
        for pt in curve:
            for k in (
                "initial_cash",
                "net_return",
                "capm_alpha_annualized",
                "sharpe_annualized",
                "max_drawdown",
                "avg_cash_weight",
                "order_constrained_ratio",
                "notional_constrained_ratio",
                "filled_avg_slippage_bps",
            ):
                self.assertIn(k, pt)
        # 50M hits ADV limits severely -> higher constrained ratios and cash idle weight than 20k
        self.assertGreater(curve[2]["notional_constrained_ratio"], curve[0]["notional_constrained_ratio"])
        self.assertGreater(curve[2]["avg_cash_weight"], curve[0]["avg_cash_weight"])
        self.assertIsNotNone(curve[0]["filled_avg_slippage_bps"])

        # Strict open volume with None open_volume_shares -> zero fills -> filled_avg_slippage_bps is None
        strict_spec = StrategySpec(
            strategy_name="us_strict_no_fills",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=1.0,
            max_sector_weight=1.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="strict_open_volume",
            vintage_id=vintage,
        )
        no_fill_res = run_portfolio_backtest(
            strict_spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            persist=False,
        )
        self.assertIsNone(no_fill_res["summary"]["filled_avg_slippage_bps"])
        json.dumps(no_fill_res["summary"], allow_nan=False)

    def test_foundation_model_cutoff_segments_and_arena_clean_winner_guard(self):
        days = _trading_days(date(2025, 1, 2), 85, "US")
        start_d, end_d = days[25], days[-1]
        cutoff_d = days[55]  # splits window cleanly into pre_cutoff (days[25..55]) and post_cutoff (days[56..84])
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-arena"

        rows = []
        for i, d in enumerate(days):
            # AAA surges before cutoff, falls after cutoff; BBB flat/up gently after cutoff
            aaa_px = 100.0 * (1.015 ** i) if i <= 56 else 100.0 * (1.015 ** 56) * (0.992 ** (i - 56))
            rows.append(
                _make_bar(
                    market="US",
                    ticker="AAA",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=aaa_px,
                    raw_high=aaa_px * 1.01,
                    raw_low=aaa_px * 0.99,
                    raw_close=aaa_px,
                    adj_close=aaa_px,
                )
            )
            bbb_px = 100.0 * (1.002 ** i)
            rows.append(
                _make_bar(
                    market="US",
                    ticker="BBB",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=bbb_px,
                    raw_high=bbb_px * 1.01,
                    raw_low=bbb_px * 0.99,
                    raw_close=bbb_px,
                    adj_close=bbb_px,
                )
            )
            for tk_idx, tk in enumerate(tickers[2:], start=2):
                px = 100.0 * (0.999 ** i)
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            spy_px = 400.0 * (1.0005 ** i)
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=spy_px,
                    raw_high=spy_px * 1.01,
                    raw_low=spy_px * 0.99,
                    raw_close=spy_px,
                    adj_close=spy_px,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        # Populate immutable forecast_records for moirai (horizon=1)
        f_store_rw = ForecastStore(self.db_path, read_only=False)
        f_store_rw.record_run({"run_id": "run_moirai_test", "model_name": "moirai", "model_revision": "2.0"})
        batch = []
        for i in range(24, len(days) - 1):
            d = days[i]
            nxt = days[i + 1]
            issued = datetime.combine(d, dtime(16, 30), TZ_US).astimezone(UTC)
            for tk in tickers:
                # Before cutoff: predict AAA huge gain; after cutoff: predict BBB gain
                if d <= cutoff_d:
                    pred_mult = 1.02 if tk == "AAA" else 0.99
                else:
                    pred_mult = 1.015 if tk == "BBB" else 0.99
                batch.append(
                    {
                        "forecast_id": f"fc_{d.isoformat()}_{tk}",
                        "run_id": "run_moirai_test",
                        "ticker": tk,
                        "market": "US",
                        "model_name": "moirai",
                        "model_revision": "2.0",
                        "horizon": 1,
                        "last_complete_bar": d.isoformat(),
                        "target_date": nxt.isoformat(),
                        "issued_at": issued.isoformat(),
                        "created_at": issued.isoformat(),
                        "current_price": 100.0,
                        "predicted_price": 100.0 * pred_mult,
                        "price_basis": "adjusted_close",
                        "target_type": "price",
                    }
                )
        f_store_rw.record_forecasts_batch(batch)
        f_store = ForecastStore(self.db_path, read_only=True)

        # 1. Single foundation model spanning cutoff -> 2 segments persisted in DuckDB
        fm_spanning = StrategySpec(
            strategy_name="moirai_spanning",
            market="US",
            currency="USD",
            signal_source="foundation_model",
            model_name="moirai",
            model_revision="2.0",
            model_weight_cutoff_date=cutoff_d,
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=1,
            max_single_weight=0.50,
            max_total_weight=0.80,
            max_sector_weight=0.80,
            max_holding_days=5,
            rebalance_every_n_days=2,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        fm_res = run_portfolio_backtest(
            fm_spanning,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            forecast_store=f_store,
        )
        self.assertFalse(fm_res["anti_cheating_flags"]["no_pretraining_contamination"])
        seg_names = [s["segment_name"] for s in fm_res["segments"]]
        self.assertEqual(seg_names, ["pre_cutoff_contaminated", "post_cutoff_clean"])
        self.assertTrue(fm_res["segments"][0]["pretraining_contaminated"])
        self.assertFalse(fm_res["segments"][1]["pretraining_contaminated"])

        with self.db._get_connection(read_only=True) as con:
            db_segs = con.execute(
                "SELECT segment_name, pretraining_contaminated FROM backtest_run_segments WHERE run_id = ? ORDER BY start_date",
                [fm_res["run_id"]],
            ).fetchall()
        self.assertEqual(db_segs, [("pre_cutoff_contaminated", True), ("post_cutoff_clean", False)])

        # 2. Arena comparison: fully contaminated model vs spanning model vs clean factor strategy
        fm_fully_contaminated = StrategySpec(
            strategy_name="moirai_fully_contaminated",
            market="US",
            currency="USD",
            signal_source="foundation_model",
            model_name="moirai",
            model_revision="2.0",
            model_weight_cutoff_date=end_d,  # whole window is <= cutoff!
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=1,
            max_single_weight=0.50,
            max_total_weight=0.80,
            max_sector_weight=0.80,
            max_holding_days=5,
            rebalance_every_n_days=2,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        clean_factor = StrategySpec(
            strategy_name="clean_factor_v1",
            market="US",
            currency="USD",
            signal_source="factor_composite",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=0.80,
            max_sector_weight=0.80,
            max_holding_days=5,
            rebalance_every_n_days=5,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        arena = run_arena_comparison(
            [fm_fully_contaminated, fm_spanning, clean_factor],
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            forecast_store=f_store,
        )
        # Contaminated entries must NEVER be eligible or ranked as clean OOS winner!
        for row in arena["arena_comparison"]:
            if row["pretraining_contaminated"]:
                self.assertFalse(row["clean_oos_winner_eligible"])
            self.assertIn("signal_coverage_ratio", row)
            self.assertEqual(len(row["anti_cheating_flags"]), 4)

        for ranked in arena["clean_oos_ranking"]:
            self.assertFalse(ranked["pretraining_contaminated"])
            self.assertNotEqual(ranked["strategy_name"], "moirai_fully_contaminated")
        self.assertIsNotNone(arena["clean_oos_winner"])
        self.assertFalse(arena["clean_oos_winner"]["pretraining_contaminated"])

    def test_missing_benchmark_and_covariate_risk_free_rate_conversion(self):
        days = _trading_days(date(2025, 1, 2), 60, "US")
        start_d, end_d = days[25], days[-1]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-rf-nobench"

        rows = []
        for i, d in enumerate(days):
            for tk_idx, tk in enumerate(tickers):
                px = 100.0 * (1.0 + 0.0008 * (5 - tk_idx)) ** i
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
        # Intentionally insert NO SPY benchmark bars!
        self.db.append_backtest_daily_bars(rows)

        cov_store = CovariateStore(self.db_path)
        cov_store.upsert_observations(
            [
                Observation(
                    series_id="EFFR",
                    observation_date=days[0],
                    value=4.0,  # 4.0% annual -> 0.04 / 252 daily
                    source="FRED",
                    unit="percent_per_annum",
                    published_at=datetime.combine(days[0], dtime(8, 0), TZ_US).astimezone(UTC),
                    available_at=datetime.combine(days[0], dtime(8, 0), TZ_US).astimezone(UTC),
                    revision="rev1",
                    ingested_at=datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
                )
            ]
        )

        spec = StrategySpec(
            strategy_name="us_rf_effr_test",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            risk_free_source="EFFR",
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=0.80,
            max_sector_weight=0.80,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        res = run_portfolio_backtest(
            spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            covariate_store=cov_store,
        )
        s = res["summary"]
        self.assertTrue(s["benchmark_unavailable"])
        self.assertIsNone(s["capm_alpha_annualized"])
        self.assertIsNone(s["beta"])
        self.assertEqual(s["disclosures"]["risk_free_basis"], "fred_dff_pit")
        self.assertAlmostEqual(rf_annual_percent_to_daily_decimal(4.0), 0.04 / 252.0, places=15)
        json.dumps(s, allow_nan=False)

    def test_deterministic_replay_and_cli_smoke(self):
        days = _trading_days(date(2025, 1, 2), 60, "US")
        start_d, end_d = days[25], days[-1]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-det"

        rows = []
        for i, d in enumerate(days):
            for tk_idx, tk in enumerate(tickers):
                px = 100.0 * ((1.0 + 0.001 * (5 - tk_idx)) ** i)
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            spy_px = 400.0 * ((1.0 + 0.0004) ** i)
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=spy_px,
                    raw_high=spy_px * 1.01,
                    raw_low=spy_px * 0.99,
                    raw_close=spy_px,
                    adj_close=spy_px,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        spec = StrategySpec(
            strategy_name="us_det_test",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=0.80,
            max_sector_weight=0.80,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        r1 = run_portfolio_backtest(
            spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            run_id="det_run_1",
            code_version="fixed_v1",
            persist=False,
        )
        r2 = run_portfolio_backtest(
            spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            run_id="det_run_1",
            code_version="fixed_v1",
            persist=False,
        )
        self.assertEqual(r1["config_sha256"], r2["config_sha256"])
        self.assertEqual(r1["data_snapshot_sha256"], r2["data_snapshot_sha256"])
        self.assertEqual(canonical_json(r1["summary"]), canonical_json(r2["summary"]))
        self.assertEqual(canonical_json(r1["equity_curve"]), canonical_json(r2["equity_curve"]))
        self.assertEqual(canonical_json(r1["trades"]), canonical_json(r2["trades"]))

        # CLI smoke run (single + capacity_sweep)
        repo_root = Path(__file__).resolve().parent.parent
        script_path = repo_root / "scripts" / "run_portfolio_backtest.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--mode",
                "single",
                "--market",
                "US",
                "--start",
                start_d.isoformat(),
                "--end",
                end_d.isoformat(),
                "--cash",
                "500000",
                "--benchmark",
                "SPY",
                "--capacity-mode",
                "adv_proxy",
                "--adv-participation-rate",
                "0.05",
                "--top-k",
                "2",
                "--db-path",
                self.db_path,
                "--vintage-id",
                vintage,
                "--tickers",
                ",".join(tickers),
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout, parse_constant=self._reject_nan)
        self.assertEqual(parsed["mode"], "single")
        self.assertEqual(parsed["status"], "completed")
        self.assertEqual(parsed["report_tier"], "exploratory_survivorship_biased_replay")

        with self.db._get_connection(read_only=True) as con:
            run_count = con.execute("SELECT COUNT(*) FROM backtest_runs WHERE run_id = ?", [parsed["run_id"]]).fetchone()[0]
        self.assertEqual(run_count, 1)

    def test_pit_fail_closed_drops_missing_available_at_and_sets_no_lookahead_verified_false(self):
        days = _trading_days(date(2025, 1, 2), 35, "US")
        start_d, end_d = days[22], days[-1]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-pit-fc"

        rows = []
        for i, d in enumerate(days):
            for tk_idx, tk in enumerate(tickers):
                px = 100.0 + i * (0.5 - 0.1 * tk_idx)
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=400.0 + i * 0.1,
                    raw_high=401.0 + i * 0.1,
                    raw_low=399.0 + i * 0.1,
                    raw_close=400.0 + i * 0.1,
                    adj_close=400.0 + i * 0.1,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        # 1. Missing vintage_id in replay_vintage_id mode fails closed
        no_v_spec = StrategySpec(
            strategy_name="us_no_v",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            pit_mode="replay_vintage_id",
            vintage_id=None,
        )
        with self.assertRaises(ValueError):
            run_portfolio_backtest(
                no_v_spec,
                tickers=tickers,
                start_date=start_d,
                end_date=end_d,
                db_path=self.db_path,
                db_manager=self.db,
                persist=False,
            )

        # 2. Inject a row with available_at=None via query mock -> dropped & no_lookahead_verified=False
        spec = StrategySpec(
            strategy_name="us_pit_drop",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=0.80,
            max_sector_weight=0.80,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        orig_query = self.db.query_backtest_daily_bars

        def _query_with_missing_avail(*args, **kwargs):
            bars = orig_query(*args, **kwargs)
            for b in bars:
                if b["ticker"] == "AAA" and b["date"] == days[20]:
                    b["available_at"] = None
            return bars

        with patch.object(self.db, "query_backtest_daily_bars", side_effect=_query_with_missing_avail):
            res_drop = run_portfolio_backtest(
                spec,
                tickers=tickers,
                start_date=start_d,
                end_date=end_d,
                db_path=self.db_path,
                db_manager=self.db,
                persist=False,
            )
        self.assertFalse(res_drop["no_lookahead_verified"])
        self.assertFalse(res_drop["anti_cheating_flags"]["no_lookahead_verified"])
        pit_ver = res_drop["summary"]["disclosures"]["pit_verification"]
        self.assertGreater(pit_ver["bar_pit_rejected_count"], 0)
        self.assertGreater(pit_ver["total_pit_rejected_count"], 0)

        # 3. Clean run has no_lookahead_verified=True
        res_clean = run_portfolio_backtest(
            spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            persist=False,
        )
        self.assertTrue(res_clean["no_lookahead_verified"])
        self.assertTrue(res_clean["anti_cheating_flags"]["no_lookahead_verified"])

    def test_queued_corporate_action_when_suspended_and_split_plus_dividend_same_day(self):
        days = _trading_days(date(2025, 1, 2), 40, "US")
        start_d, end_d = days[22], days[-1]
        susp_day = days[26]
        recovery_day = days[27]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-queued-ca"

        rows = []
        for i, d in enumerate(days):
            if i < 26:
                raw_px = 100.0 + i * 0.5 if i <= 21 else 200.0
                adj_px = raw_px * 0.45 if i <= 21 else 90.0
                s_rat, c_div = 1.0, 0.0
            elif i == 26:
                # Same-day 2:1 split AND $10.0 post-split cash dividend while suspended!
                # 200 / 2 - 10 = 90.0
                raw_px = 90.0
                adj_px = 90.0
                s_rat, c_div = 2.0, 10.0
            else:
                raw_px = 90.0
                adj_px = 90.0
                s_rat, c_div = 1.0, 0.0
            rows.append(
                _make_bar(
                    market="US",
                    ticker="AAA",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=raw_px,
                    raw_high=raw_px * 1.01,
                    raw_low=raw_px * 0.99,
                    raw_close=raw_px,
                    adj_close=adj_px,
                    split_ratio=s_rat,
                    cash_dividend=c_div,
                )
            )
            for tk_idx, tk in enumerate(tickers[1:], start=1):
                px = 100.0 - i * 0.1 * tk_idx
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=400.0,
                    raw_high=401.0,
                    raw_low=399.0,
                    raw_close=400.0,
                    adj_close=400.0,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        orig_query = self.db.query_backtest_daily_bars

        def _query_with_suspended_ca(*args, **kwargs):
            bars = orig_query(*args, **kwargs)
            for b in bars:
                if b["ticker"] == "AAA" and b["date"] == susp_day:
                    b["suspended"] = True
            return bars

        spec = StrategySpec(
            strategy_name="us_queued_ca",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=1,
            max_single_weight=0.50,
            max_total_weight=0.50,
            max_sector_weight=0.50,
            max_group_weight=1.0,
            momentum_weight=1.0,
            pullback_weight=0.0,
            low_vol_weight=0.0,
            inst_weight=0.0,
            max_holding_days=30,
            rebalance_every_n_days=30,
            atr_window=5,
            atr_stop_multiplier=2.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        with patch.object(self.db, "query_backtest_daily_bars", side_effect=_query_with_suspended_ca):
            res = run_portfolio_backtest(
                spec,
                tickers=tickers,
                start_date=start_d,
                end_date=end_d,
                initial_cash=100_000.0,
                db_path=self.db_path,
                db_manager=self.db,
                persist=False,
            )

        curve = res["equity_curve"]
        pt_before = next(p for p in curve if p["date"] == days[25].isoformat())
        pt_susp = next(p for p in curve if p["date"] == susp_day.isoformat())
        pt_rec = next(p for p in curve if p["date"] == recovery_day.isoformat())
        # On suspended day, corporate action is queued -> cash unchanged
        self.assertTrue(pt_susp["stale"])
        self.assertAlmostEqual(pt_susp["cash"], pt_before["cash"], places=6)
        # On recovery day, queued 2:1 split applied BEFORE $10 dividend -> cash increased by (2 * held_qty) * 10!
        aaa_buy = next(t for t in res["trades"] if t["ticker"] == "AAA" and t["side"] == "buy")
        expected_div_cash = (aaa_buy["filled_quantity"] * 2.0) * 10.0
        self.assertAlmostEqual(pt_rec["cash"] - pt_susp["cash"], expected_div_cash, places=2)
        # And no false ATR stop triggered
        self.assertEqual([t for t in res["trades"] if t.get("reason") == "atr_trailing_stop"], [])

    def test_delisting_proceeds_settled_after_open_not_spendable_same_day(self):
        days = _trading_days(date(2025, 1, 2), 40, "US")
        start_d, end_d = days[22], days[-1]
        delist_day = days[28]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-delist-cash"

        rows = []
        for i, d in enumerate(days):
            if d < delist_day:
                aaa_px = 100.0 + i * 0.5
                rows.append(
                    _make_bar(
                        market="US",
                        ticker="AAA",
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=aaa_px,
                        raw_high=aaa_px * 1.01,
                        raw_low=aaa_px * 0.99,
                        raw_close=aaa_px,
                        adj_close=aaa_px,
                        delisted_date=delist_day if i == 25 else None,
                        delist_return=-0.10 if i == 25 else None,
                    )
                )
            # BBB surges right before delist_day so it becomes #1 on delist_day open!
            bbb_px = 50.0 if i < 27 else 150.0
            rows.append(
                _make_bar(
                    market="US",
                    ticker="BBB",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=bbb_px,
                    raw_high=bbb_px * 1.01,
                    raw_low=bbb_px * 0.99,
                    raw_close=bbb_px,
                    adj_close=bbb_px,
                )
            )
            for tk_idx, tk in enumerate(tickers[2:], start=2):
                px = 100.0 - i * 0.2 * tk_idx
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=400.0,
                    raw_high=401.0,
                    raw_low=399.0,
                    raw_close=400.0,
                    adj_close=400.0,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        # Rebalance every 6 days -> rebalances on days[22] (buys AAA using ~98% cash) and days[28] (delist_day!)
        spec = StrategySpec(
            strategy_name="us_delist_after_open",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=1,
            max_single_weight=0.98,
            max_total_weight=0.98,
            max_sector_weight=0.98,
            max_group_weight=1.0,
            momentum_weight=1.0,
            pullback_weight=0.0,
            low_vol_weight=0.0,
            inst_weight=0.0,
            cash_buffer_bps=0.0,
            rebalance_every_n_days=6,
            max_holding_days=30,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        res = run_portfolio_backtest(
            spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            initial_cash=100_000.0,
            db_path=self.db_path,
            db_manager=self.db,
            persist=False,
        )
        delist_iso = delist_day.isoformat()
        pt_before = next(p for p in res["equity_curve"] if p["date"] == days[27].isoformat())
        pt_delist = next(p for p in res["equity_curve"] if p["date"] == delist_iso)
        bbb_buys_on_delist = [
            t for t in res["trades"]
            if t["ticker"] == "BBB" and t["side"] == "buy" and t["session"] == delist_iso
        ]
        # Any BBB buy at delist_day open could only use pre-delisting cash (pt_before["cash"]), NOT delisting proceeds!
        spent_on_delist_open = sum(abs(t["net_cash_change"]) for t in bbb_buys_on_delist)
        self.assertLessEqual(spent_on_delist_open, pt_before["cash"] + 1e-6)
        settled_proceeds = res["summary"]["disclosures"]["delistings_settled"][0]["proceeds"]
        self.assertGreater(settled_proceeds, 50_000.0)
        self.assertAlmostEqual(pt_delist["cash"], pt_before["cash"] - spent_on_delist_open + settled_proceeds, places=2)

    def test_benchmark_intersection_alignment_missing_day_and_stale_nav_disclosure(self):
        days = _trading_days(date(2025, 1, 2), 65, "US")
        start_d, end_d = days[25], days[-1]  # 40 sessions
        missing_bench_day = days[40]
        stale_stock_day = days[45]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-bench-inter"

        rows = []
        for i, d in enumerate(days):
            for tk_idx, tk in enumerate(tickers):
                if tk == "AAA" and d == stale_stock_day:
                    continue  # missing bar on stale_stock_day -> stale NAV
                px = 100.0 * ((1.0 + 0.001 * (5 - tk_idx)) ** i)
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            if d != missing_bench_day:
                spy_px = 400.0 * ((1.0 + 0.0005) ** i) * (1.0 + 0.004 * ((i % 3) - 1))
                rows.append(
                    _make_bar(
                        market="US",
                        ticker="SPY",
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=spy_px,
                        raw_high=spy_px * 1.01,
                        raw_low=spy_px * 0.99,
                        raw_close=spy_px,
                        adj_close=spy_px,
                    )
                )
        self.db.append_backtest_daily_bars(rows)

        spec = StrategySpec(
            strategy_name="us_bench_inter",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=1,
            max_single_weight=0.50,
            max_total_weight=0.50,
            max_sector_weight=0.50,
            max_group_weight=1.0,
            momentum_weight=1.0,
            pullback_weight=0.0,
            low_vol_weight=0.0,
            inst_weight=0.0,
            max_holding_days=30,
            rebalance_every_n_days=20,
            atr_stop_multiplier=0.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        res = run_portfolio_backtest(
            spec,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            persist=False,
        )
        s = res["summary"]
        # 40 total sessions, 1 missing benchmark day -> 39 valid bench prices, 38 valid 1-day pairs (>= 30!)
        self.assertFalse(s["benchmark_unavailable"])
        self.assertIsNotNone(s["capm_alpha_annualized"])
        self.assertIsNotNone(s["beta"])
        self.assertAlmostEqual(s["benchmark_coverage_ratio"], 39.0 / 40.0, places=6)
        self.assertEqual(s["benchmark_aligned_sessions_count"], 38)
        # Missing day and day immediately after gap have benchmark_nav=None (no return spanning gap)
        pt_gap = next(p for p in res["equity_curve"] if p["date"] == missing_bench_day.isoformat())
        pt_after = next(p for p in res["equity_curve"] if p["date"] == days[41].isoformat())
        self.assertIsNone(pt_gap["benchmark_nav"])
        self.assertIsNone(pt_after["benchmark_nav"])
        # Stale NAV on stale_stock_day disclosed with impact on metrics
        self.assertEqual(s["disclosures"]["stale_sessions_count"], 1)
        self.assertIn("stale_metrics_impact", s["disclosures"])
        self.assertEqual(s["disclosures"]["stale_metrics_impact"]["non_stale_sample_count"], 39)

    def test_walk_forward_embargo_masking_is_multiple_testing_and_rf_pit_fallback(self):
        days = _trading_days(date(2024, 1, 2), 190, "US")
        start_d, end_d = days[25], days[-1]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        vintage = "v-wf-pit"

        rows = []
        for i, d in enumerate(days):
            for tk_idx, tk in enumerate(tickers):
                px = 100.0 * ((1.0 + 0.001 * (4 - tk_idx)) ** i)
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            spy_px = 400.0 * ((1.0 + 0.0004) ** i)
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=spy_px,
                    raw_high=spy_px * 1.01,
                    raw_low=spy_px * 0.99,
                    raw_close=spy_px,
                    adj_close=spy_px,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        # Seed CovariateStore EFFR with:
        # - Missing before days[30] (triggers rf_fallback_count > 0!)
        # - rev1 = 3.0% on days[30], revised by rev2 = 5.0% published/ingested at days[45]
        cov_store = CovariateStore(self.db_path)
        cov_store.upsert_observations(
            [
                Observation(
                    series_id="EFFR",
                    observation_date=days[30],
                    value=3.0,
                    source="FRED",
                    unit="percent_per_annum",
                    published_at=datetime.combine(days[30], dtime(8, 0), TZ_US).astimezone(UTC),
                    available_at=datetime.combine(days[30], dtime(8, 0), TZ_US).astimezone(UTC),
                    revision="rev1",
                    ingested_at=datetime.combine(days[30], dtime(8, 5), TZ_US).astimezone(UTC),
                ),
                Observation(
                    series_id="EFFR",
                    observation_date=days[30],
                    value=5.0,
                    source="FRED",
                    unit="percent_per_annum",
                    published_at=datetime.combine(days[45], dtime(8, 0), TZ_US).astimezone(UTC),
                    available_at=datetime.combine(days[45], dtime(8, 0), TZ_US).astimezone(UTC),
                    revision="rev2",
                    ingested_at=datetime.combine(days[45], dtime(8, 5), TZ_US).astimezone(UTC),
                ),
            ]
        )

        # Check per-session RF PIT: days[25..29] fallback (5 sessions), days[30..44] = 3.0%, days[45..] = 5.0%!
        from backtest.portfolio_backtest import _load_risk_free_series

        rf_spec = StrategySpec(
            strategy_name="us_rf_pit",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            risk_free_source="EFFR",
            risk_free_constant_annual_pct=1.0,
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=1.0,
            max_sector_weight=1.0,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            vintage_id=vintage,
        )
        rf_vals, rf_basis, rf_meta = _load_risk_free_series(rf_spec, days[25:50], cov_store)
        self.assertEqual(rf_basis, "fred_dff_pit")
        self.assertEqual(rf_meta["rf_fallback_count"], 5)
        self.assertAlmostEqual(rf_vals[0], rf_annual_percent_to_daily_decimal(1.0), places=15)
        self.assertAlmostEqual(rf_vals[5], rf_annual_percent_to_daily_decimal(3.0), places=15)
        self.assertAlmostEqual(rf_vals[20], rf_annual_percent_to_daily_decimal(5.0), places=15)

        # Run walk-forward with >= 3 folds so fold 2 has internal masked embargo days
        wf = run_walk_forward_backtest(
            rf_spec,
            [{"top_k": 1}, {"top_k": 2}, {"top_k": 3}],
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            calibration_sessions=60,
            test_sessions=30,
            purge_sessions=10,
            embargo_sessions=5,
            db_path=self.db_path,
            db_manager=self.db,
            covariate_store=cov_store,
            persist=False,
        )
        self.assertGreaterEqual(len(wf["folds"]), 3)
        # Fold 2 has prior embargo dates masked inside its IS span (not gap-compressed!)
        self.assertTrue(len(wf["folds"][2]["train_masked_embargo"]) == 5)
        self.assertEqual(wf["multiple_testing"]["trials_tested"], 3)
        self.assertEqual(wf["multiple_testing"]["hac_alpha_family"]["trials_total"], 3)
        self.assertEqual(wf["multiple_testing"]["rademacher_family"]["trials_total"], 3)
        self.assertIn("oos_selected_folds_hac_alpha_family", wf["multiple_testing"])
        self.assertEqual(wf["folds"][0]["oos_summary"]["disclosures"]["rf_fallback_count"], 0)

        # Single backtest starting at days[25] (before days[30] EFFR) discloses rf_fallback_count == 5
        rf_bt = run_portfolio_backtest(
            rf_spec,
            tickers=tickers,
            start_date=days[25],
            end_date=days[55],
            db_path=self.db_path,
            db_manager=self.db,
            covariate_store=cov_store,
            persist=False,
        )
        self.assertEqual(rf_bt["summary"]["disclosures"]["rf_fallback_count"], 5)

        # Changing sector_map changes data_snapshot_sha256 via sector_map_sha256
        smap_a = {tk: "TECH" for tk in tickers}
        smap_b = {tk: ("FIN" if tk == tickers[0] else "TECH") for tk in tickers}
        bt_s1 = run_portfolio_backtest(
            rf_spec,
            tickers=tickers,
            start_date=days[25],
            end_date=days[55],
            db_path=self.db_path,
            db_manager=self.db,
            covariate_store=cov_store,
            sector_map=smap_a,
            persist=False,
        )
        bt_s2 = run_portfolio_backtest(
            rf_spec,
            tickers=tickers,
            start_date=days[25],
            end_date=days[55],
            db_path=self.db_path,
            db_manager=self.db,
            covariate_store=cov_store,
            sector_map=smap_b,
            persist=False,
        )
        self.assertNotEqual(rf_bt["data_snapshot_sha256"], bt_s1["data_snapshot_sha256"])
        self.assertNotEqual(bt_s1["data_snapshot_sha256"], bt_s2["data_snapshot_sha256"])

    def test_multi_date_flat_sector_map_forces_no_lookahead_verified_false(self):
        days = _trading_days(date(2025, 1, 2), 35, "US")
        start_d, end_d = days[22], days[-1]
        tickers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
        vintage = "v-sector-multi"

        rows = []
        for i, d in enumerate(days):
            for tk_idx, tk in enumerate(tickers):
                px = 100.0 + i * (0.5 - 0.08 * tk_idx)
                rows.append(
                    _make_bar(
                        market="US",
                        ticker=tk,
                        bar_date=d,
                        vintage_id=vintage,
                        raw_open=px,
                        raw_high=px * 1.01,
                        raw_low=px * 0.99,
                        raw_close=px,
                        adj_close=px,
                    )
                )
            rows.append(
                _make_bar(
                    market="US",
                    ticker="SPY",
                    bar_date=d,
                    vintage_id=vintage,
                    raw_open=400.0 + i * 0.1,
                    raw_high=401.0 + i * 0.1,
                    raw_low=399.0 + i * 0.1,
                    raw_close=400.0 + i * 0.1,
                    adj_close=400.0 + i * 0.1,
                )
            )
        self.db.append_backtest_daily_bars(rows)

        sector_map = {
            "AAA": "TECH",
            "BBB": "TECH",
            "CCC": "TECH",
            "DDD": "FIN",
            "EEE": "FIN",
            "FFF": "FIN",
        }

        spec_sector = StrategySpec(
            strategy_name="us_sector_neut_multi",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=0.80,
            max_sector_weight=0.80,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            neutralization_mode="sector",
            vintage_id=vintage,
        )
        res_sector = run_portfolio_backtest(
            spec_sector,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            sector_map=sector_map,
            sector_classification_vintage="pit_versioned",
            persist=False,
        )
        self.assertFalse(res_sector["no_lookahead_verified"])
        self.assertFalse(res_sector["anti_cheating_flags"]["no_lookahead_verified"])

        # Same flat sector_map without sector neutralization remains lookahead-verified
        spec_none = StrategySpec(
            strategy_name="us_no_neut_multi",
            market="US",
            currency="USD",
            benchmark_ticker="SPY",
            cost_schedule_version="us-equity-v1",
            top_k=2,
            max_single_weight=0.50,
            max_total_weight=0.80,
            max_sector_weight=0.80,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            capacity_mode="adv_proxy",
            adv_participation_rate=0.05,
            max_adv_participation=0.05,
            neutralization_mode="none",
            vintage_id=vintage,
        )
        res_none = run_portfolio_backtest(
            spec_none,
            tickers=tickers,
            start_date=start_d,
            end_date=end_d,
            db_path=self.db_path,
            db_manager=self.db,
            sector_map=sector_map,
            sector_classification_vintage="pit_versioned",
            persist=False,
        )
        self.assertTrue(res_none["no_lookahead_verified"])
        self.assertTrue(res_none["anti_cheating_flags"]["no_lookahead_verified"])

    @staticmethod
    def _reject_nan(token: str):
        raise ValueError(f"Invalid non-finite JSON token: {token}")


if __name__ == "__main__":
    unittest.main()
