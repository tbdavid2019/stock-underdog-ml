"""Tests for Wave 2 Track E (OpenSpec Tasks 4.1 & 4.2):
- Strict PIT `ForecastStore.query_records(as_of=..., strict_tz=True)` & `_as_utc(..., reject_naive=True)`
- Canonical JSON & `StrategySpec.config_sha256` determinism and sensitivity
- Cross-timezone DST & pre-close rejection (`available_at > decision_at`)
- Foundation model adapter (alias normalization, mu_daily calibration, cutoff contamination)
- Dynamic factor engine (Z-score winsorization, min_valid_tickers=5, zero variance,
  missing_policy exclude vs reweight_available, TW split-normalized ADV inst flow,
  SEC/MOPS fundamentals & black swans, macro regime gate, zero look-ahead tampering)
"""
from __future__ import annotations

from datetime import date, datetime, time as dtime, timedelta, timezone
import os
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pytest

from backtest.factor_lab import estimate_rolling_market_beta
from backtest.paper_rebalancer import bind_strategy_account, run_paper_rebalance
from backtest.portfolio_backtest import run_portfolio_backtest
from backtest.rebalance_core import plan_rebalance_session
from backtest.regime_allocator import AlphaSleeveSpec, RegimeAllocatorSpec, SleeveSignalResult
from core.market_calendar import MarketCalendar
from backtest.signal_engine import (
    StrategySpec,
    _filter_bars_pit,
    _filter_benchmark_bars_pit,
    _load_bars_from_con,
    _load_tw_institutional_pit,
    canonical_json,
    compute_canonical_sha256,
    generate_factor_signals,
    generate_foundation_signals,
    generate_multi_sleeve_signals,
    generate_signals,
    is_pretraining_contaminated,
    market_decision_timestamp,
    market_session_close,
    normalize_model_name,
)
from data.covariates import Observation
from data.covariate_store import CovariateStore
from data.duckdb_manager import DuckDBManager
from data.forecast_store import ForecastStore, _as_utc
from data.mops_pit import build_mops_event_pit_row, build_mops_revenue_pit_row, upsert_mops_events, upsert_mops_revenue
from data.sec_edgar_pit import ingest_companyfacts_fixture, ingest_submissions_8k_fixture

UTC = timezone.utc
TZ_TAIPEI = ZoneInfo("Asia/Taipei")
TZ_NY = ZoneInfo("America/New_York")


def _tw_avail(d: date) -> datetime:
    return datetime.combine(d, dtime(14, 0), TZ_TAIPEI).astimezone(UTC)


def _us_avail(d: date) -> datetime:
    return datetime.combine(d, dtime(16, 30), TZ_NY).astimezone(UTC)


def _build_us_bar(
    ticker: str,
    d: date,
    adj_close: float,
    *,
    vintage_id: str = "v1",
    raw_close: float | None = None,
    volume_shares: int = 1_000_000,
    split_ratio: float = 1.0,
    available_at: datetime | None = None,
    ingested_at: datetime | None = None,
) -> dict:
    rc = raw_close if raw_close is not None else adj_close
    avail = available_at or _us_avail(d)
    ingest = ingested_at or avail
    return {
        "market": "US",
        "ticker": ticker,
        "date": d,
        "vintage_id": vintage_id,
        "raw_open": rc,
        "raw_high": rc * 1.01,
        "raw_low": rc * 0.99,
        "raw_close": rc,
        "adj_close": adj_close,
        "adj_factor": adj_close / rc,
        "volume_shares": volume_shares,
        "open_volume_shares": 100_000,
        "split_ratio": split_ratio,
        "cash_dividend": 0.0,
        "currency": "USD",
        "source": "fixture",
        "available_at": avail,
        "ingested_at": ingest,
    }


def _build_tw_bar(
    ticker: str,
    d: date,
    adj_close: float,
    *,
    vintage_id: str = "v1",
    raw_close: float | None = None,
    volume_shares: int = 2_000_000,
    split_ratio: float = 1.0,
    available_at: datetime | None = None,
    ingested_at: datetime | None = None,
) -> dict:
    rc = raw_close if raw_close is not None else adj_close
    avail = available_at or _tw_avail(d)
    ingest = ingested_at or avail
    return {
        "market": "TW",
        "ticker": ticker,
        "date": d,
        "vintage_id": vintage_id,
        "raw_open": rc,
        "raw_high": rc * 1.01,
        "raw_low": rc * 0.99,
        "raw_close": rc,
        "adj_close": adj_close,
        "adj_factor": adj_close / rc,
        "volume_shares": volume_shares,
        "open_volume_shares": 100_000,
        "split_ratio": split_ratio,
        "cash_dividend": 0.0,
        "currency": "TWD",
        "source": "fixture",
        "available_at": avail,
        "ingested_at": ingest,
    }


# ---------------------------------------------------------------------------
# 1. Canonical JSON & StrategySpec Determinism / Sensitivity
# ---------------------------------------------------------------------------


def test_canonical_json_and_config_sha256_determinism_and_sensitivity():
    obj_a = {
        "b": {3, 1, 2},
        "a": 0.123456789012345,
        "neg_zero": -0.0,
        "d": date(2026, 3, 10),
        "ts": datetime(2026, 3, 10, 17, 0, tzinfo=TZ_NY),
    }
    obj_b = {
        "ts": datetime(2026, 3, 10, 21, 0, tzinfo=UTC),
        "d": date(2026, 3, 10),
        "neg_zero": 0.0,
        "a": 0.12345678904,
        "b": {2, 3, 1},
    }
    assert canonical_json(obj_a) == canonical_json(obj_b)
    assert compute_canonical_sha256(obj_a) == compute_canonical_sha256(obj_b)

    # Rejects NaN, Inf, and naive datetime
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
    with pytest.raises(ValueError):
        canonical_json({"x": float("inf")})
    with pytest.raises(ValueError):
        canonical_json({"ts": datetime(2026, 3, 10, 17, 0)})

    spec1 = StrategySpec(
        strategy_name="alpha_v1",
        market="US",
        currency="USD",
        signal_source="foundation_model",
        model_name="MOIRAI-2",
        model_weight_cutoff_date="2025-06-30",
    )
    spec2 = StrategySpec(
        strategy_name="alpha_v1",
        market="US",
        currency="USD",
        signal_source="foundation_model",
        model_name="MOIRAI-2",
        model_weight_cutoff_date=date(2025, 6, 30),
    )
    assert spec1.config_sha256 == spec2.config_sha256
    assert spec1.benchmark_ticker == "SPY"

    # Sensitivity across key economic parameters
    variants = [
        StrategySpec(strategy_name="alpha_v1", market="US", currency="USD", signal_source="foundation_model", model_name="MOIRAI-2", model_weight_cutoff_date="2025-06-30", cov_lookback_days=40),
        StrategySpec(strategy_name="alpha_v1", market="US", currency="USD", signal_source="foundation_model", model_name="MOIRAI-2", model_weight_cutoff_date="2025-06-30", daily_vol_scale=0.003),
        StrategySpec(strategy_name="alpha_v1", market="US", currency="USD", signal_source="foundation_model", model_name="MOIRAI-2", model_weight_cutoff_date="2025-06-30", risk_aversion=2.0),
        StrategySpec(strategy_name="alpha_v1", market="US", currency="USD", signal_source="foundation_model", model_name="MOIRAI-2", model_weight_cutoff_date="2025-06-30", kill_switch_drawdown=0.15),
        StrategySpec(strategy_name="alpha_v1", market="US", currency="USD", signal_source="foundation_model", model_name="MOIRAI-2", model_weight_cutoff_date="2025-07-01"),
        StrategySpec(strategy_name="alpha_v1", market="US", currency="USD", signal_source="foundation_model", model_name="MOIRAI-2", model_weight_cutoff_date="2025-06-30", vix_defensive_threshold=30.0),
        StrategySpec(strategy_name="alpha_v1", market="US", currency="USD", signal_source="foundation_model", model_name="MOIRAI-2", model_weight_cutoff_date="2025-06-30", cost_schedule_version="us-stock-v2"),
    ]
    hashes = {v.config_sha256 for v in variants}
    assert len(hashes) == len(variants)
    assert spec1.config_sha256 not in hashes

    # ExitPolicy kill_switch_drawdown overrides RiskPolicy.max_drawdown
    rp = spec1.to_risk_policy()
    assert rp.max_drawdown == pytest.approx(spec1.kill_switch_drawdown)


# ---------------------------------------------------------------------------
# 2. Retroactive Forecast & Naive Timestamp Rejection
# ---------------------------------------------------------------------------


def test_forecast_store_retroactive_and_naive_rejection():
    with pytest.raises(ValueError):
        _as_utc("2026-01-05T10:00:00", reject_naive=True)
    with pytest.raises(ValueError):
        _as_utc(datetime(2026, 1, 5, 10, 0), reject_naive=True)
    assert _as_utc("2026-01-05T10:00:00Z", reject_naive=True) == datetime(2026, 1, 5, 10, 0, tzinfo=UTC)

    with tempfile.TemporaryDirectory() as tmp:
        store = ForecastStore(Path(tmp) / "fc.duckdb")
        store.record_run({"run_id": "run1", "model": "MOIRAI-2", "model_revision": "r1"})

        # Valid forecast without actual (created_at <= decision_at)
        store.record_forecast({
            "forecast_id": "fc_valid",
            "run_id": "run1",
            "ticker": "AAPL",
            "market": "US",
            "model_name": "MOIRAI-2",
            "model_revision": "r1",
            "issued_at": "2026-01-05T22:00:00Z",
            "created_at": "2026-01-05T22:00:05Z",
            "last_complete_bar": "2026-01-05",
            "target_date": "2026-01-06",
            "horizon": 1,
            "current_price": 100.0,
            "predicted_price": 101.0,
        })
        # Retroactively backfilled forecast WITHOUT actual (issued_at <= as_of, created_at > as_of)
        store.record_forecast({
            "forecast_id": "fc_retro",
            "run_id": "run1",
            "ticker": "MSFT",
            "market": "US",
            "model_name": "MOIRAI-2",
            "model_revision": "r1",
            "issued_at": "2026-01-05T22:00:00Z",
            "created_at": "2026-06-01T00:00:00Z",
            "last_complete_bar": "2026-01-05",
            "target_date": "2026-01-06",
            "horizon": 1,
            "current_price": 200.0,
            "predicted_price": 204.0,
        })
        # Future issued_at WITHOUT actual
        store.record_forecast({
            "forecast_id": "fc_future_issued",
            "run_id": "run1",
            "ticker": "NVDA",
            "market": "US",
            "model_name": "MOIRAI-2",
            "model_revision": "r1",
            "issued_at": "2026-01-06T00:00:00Z",
            "created_at": "2026-01-05T22:00:00Z",
            "last_complete_bar": "2026-01-05",
            "target_date": "2026-01-06",
            "horizon": 1,
            "current_price": 150.0,
            "predicted_price": 153.0,
        })
        # Naive issued_at inserted directly
        with duckdb.connect(store.db_path) as con:
            con.execute(
                """INSERT INTO forecast_records
                   (forecast_id, run_id, ticker, market, model_revision, target_date, horizon,
                    issued_at, last_complete_bar, payload_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    "fc_naive",
                    "run1",
                    "GOOG",
                    "US",
                    "r1",
                    "2026-01-06",
                    1,
                    "2026-01-05T21:00:00",
                    "2026-01-05",
                    '{"forecast_id":"fc_naive","run_id":"run1","ticker":"GOOG","market":"US","model_name":"moirai","model_revision":"r1","issued_at":"2026-01-05T21:00:00","last_complete_bar":"2026-01-05","target_date":"2026-01-06","horizon":1,"current_price":100,"predicted_price":102}',
                    datetime(2026, 1, 5, 21, 0, tzinfo=UTC),
                ],
            )
            # Row with NULL created_at
            con.execute(
                """INSERT INTO forecast_records
                   (forecast_id, run_id, ticker, market, model_revision, target_date, horizon,
                    issued_at, last_complete_bar, payload_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)""",
                [
                    "fc_null_created",
                    "run1",
                    "AMZN",
                    "US",
                    "r1",
                    "2026-01-06",
                    1,
                    "2026-01-05T21:00:00Z",
                    "2026-01-05",
                    '{"forecast_id":"fc_null_created","run_id":"run1","ticker":"AMZN","market":"US","model_name":"moirai","model_revision":"r1","issued_at":"2026-01-05T21:00:00Z","last_complete_bar":"2026-01-05","target_date":"2026-01-06","horizon":1,"current_price":100,"predicted_price":102}',
                ],
            )

        # Naive as_of rejected when strict_tz=True
        with pytest.raises(ValueError):
            store.query_records(as_of="2026-01-05T22:30:00", strict_tz=True)

        decision_at = market_decision_timestamp(date(2026, 1, 5), "US")  # 17:00 EST = 22:00 UTC
        # Wait: fc_valid created_at is 22:00:05Z > 22:00:00Z -> test exact boundary!
        rows_at_2200 = store.query_records(as_of=decision_at.isoformat(), strict_tz=True)
        assert rows_at_2200 == []

        rows_at_2201 = store.query_records(as_of="2026-01-05T22:01:00Z", strict_tz=True)
        assert [r["forecast"]["forecast_id"] for r in rows_at_2201] == ["fc_valid"]

        # Foundation adapter with normalized alias ("moirai" matches "MOIRAI-2")
        spec = StrategySpec(
            strategy_name="fm_moirai",
            market="US",
            currency="USD",
            signal_source="foundation_model",
            model_name="moirai",
            model_revision="r1",
            model_weight_cutoff_date="2025-12-31",
            forecast_horizon=1,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
        )
        sigs, _, _, meta = generate_foundation_signals(
            spec,
            date(2026, 1, 5),
            ["AAPL", "MSFT", "NVDA", "GOOG", "AMZN"],
            decision_at=datetime(2026, 1, 5, 22, 1, tzinfo=UTC),
            forecast_store=store,
        )
        assert set(sigs.keys()) == {"AAPL"}
        assert sigs["AAPL"]["mu_daily"] == pytest.approx(0.01)
        assert sigs["AAPL"]["pretraining_contaminated"] is False
        assert meta["signal_coverage_ratio"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# 3. Cross-Timezone DST & Pre-Close Rejection
# ---------------------------------------------------------------------------


def test_cross_timezone_dst_and_taipei_morning_preclose_rejection():
    # US DST starts 2026-03-08: 2026-01-15 is EST (-05:00), 2026-03-10 is EDT (-04:00)
    winter_us = market_decision_timestamp(date(2026, 1, 15), "US")
    summer_us = market_decision_timestamp(date(2026, 3, 10), "US")
    tw_dt = market_decision_timestamp(date(2026, 3, 10), "TW")

    assert winter_us.utcoffset() == timedelta(hours=-5)
    assert summer_us.utcoffset() == timedelta(hours=-4)
    assert tw_dt.utcoffset() == timedelta(hours=8)
    assert tw_dt.hour == 18
    assert summer_us.hour == 17

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "dst.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
        try:
            db = DuckDBManager(db_path=db_path)
            cov = CovariateStore(db_path)

            # Populate US VIX & HYG_IEF_PRICE_RATIO bars for 2026-03-09 and 2026-03-10
            # On 2026-03-10, US closes at 16:00 EDT = 20:00 UTC -> available 16:30 EDT = 20:30 UTC
            obs_list = []
            for day_offset in range(1, 26):
                d = date(2026, 2, 13) + timedelta(days=day_offset)
                if d > date(2026, 3, 10):
                    continue
                vix_val = 32.0 if d == date(2026, 3, 10) else 15.0  # spike only on 03-10
                avail = _us_avail(d)
                obs_list.append(Observation("VIX", d, vix_val, "Yahoo", "index_points", avail, avail, "r1", ingested_at=avail))
                ratio_val = 0.80 if d == date(2026, 3, 10) else 1.00
                obs_list.append(Observation("HYG_IEF_PRICE_RATIO", d, ratio_val, "derived", "ratio", avail, avail, "r1", ingested_at=avail))
            cov.upsert_observations(obs_list)

            # Also test US bars directly with Taipei morning decision (2026-03-10 08:30 Asia/Taipei = 2026-03-10 00:30 UTC)
            # At 2026-03-10 00:30 UTC: 2026-03-09 US close (2026-03-09 20:30 UTC) IS available,
            # while 2026-03-10 US close (2026-03-10 20:30 UTC) is NOT available yet!
            taipei_morning = datetime(2026, 3, 10, 8, 30, tzinfo=TZ_TAIPEI)

            us_bars = []
            for i in range(25):
                d = date(2026, 2, 14) + timedelta(days=i)
                us_bars.append(_build_us_bar("AAPL", d, 100.0 + i))
                us_bars.append(_build_us_bar("MSFT", d, 200.0 + i))
                us_bars.append(_build_us_bar("NVDA", d, 150.0 + i))
                us_bars.append(_build_us_bar("GOOG", d, 120.0 + i))
                us_bars.append(_build_us_bar("META", d, 300.0 + i))
            db.append_backtest_daily_bars(us_bars)

            spec = StrategySpec(
                strategy_name="us_dst_test",
                market="US",
                currency="USD",
                signal_source="factor_composite",
                vix_defensive_threshold=25.0,
                hyg_ief_ma_window=10,
                use_macro_regime_gate=True,
                pit_mode="live_pit",
            )
            _, _, macro_exp_morning, meta_morning = generate_factor_signals(
                spec,
                date(2026, 3, 10),
                ["AAPL", "MSFT", "NVDA", "GOOG", "META"],
                decision_at=taipei_morning,
                db_manager=db,
                covariate_store=cov,
            )
            # At Taipei morning 08:30, 2026-03-10 US VIX=32.0 & HYG_IEF=0.80 are NOT visible yet -> macro_exposure stays 1.0!
            assert meta_morning["macro_gate"]["vix_latest"] == pytest.approx(15.0)
            assert meta_morning["macro_gate"]["vix_triggered"] is False
            assert macro_exp_morning == pytest.approx(1.0)

            # After US close on 2026-03-10 (17:00 EDT = 21:00 UTC), 2026-03-10 VIX=32.0 & HYG_IEF=0.80 ARE visible!
            _, _, macro_exp_evening, meta_evening = generate_factor_signals(
                spec,
                date(2026, 3, 10),
                ["AAPL", "MSFT", "NVDA", "GOOG", "META"],
                decision_at=summer_us,
                db_manager=db,
                covariate_store=cov,
            )
            assert meta_evening["macro_gate"]["vix_latest"] == pytest.approx(32.0)
            assert meta_evening["macro_gate"]["vix_triggered"] is True
            assert meta_evening["macro_gate"]["credit_triggered"] is True
            assert macro_exp_evening == pytest.approx(0.25)
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)


# ---------------------------------------------------------------------------
# 4. Pre-Training Cutoff Segmentation
# ---------------------------------------------------------------------------


def test_pretraining_cutoff_segmentation_and_unknown_cutoff():
    assert is_pretraining_contaminated("2025-06-29", "2025-06-30") is True
    assert is_pretraining_contaminated("2025-06-30", "2025-06-30") is True
    assert is_pretraining_contaminated("2025-07-01", "2025-06-30") is False
    assert is_pretraining_contaminated("2026-01-01", None) is True
    assert is_pretraining_contaminated("2026-01-01", "") is True

    assert normalize_model_name("MOIRAI-2") == "moirai"
    assert normalize_model_name("moirai") == "moirai"
    assert normalize_model_name("TimesFM-2.0") == "timesfm"

    with tempfile.TemporaryDirectory() as tmp:
        store = ForecastStore(Path(tmp) / "cutoff.duckdb")
        store.record_run({"run_id": "r1", "model": "MOIRAI-2"})
        for sess_d, target_d in [(date(2025, 6, 30), date(2025, 7, 1)), (date(2025, 7, 1), date(2025, 7, 2))]:
            issued = datetime.combine(sess_d, dtime(16, 30), TZ_NY).astimezone(UTC)
            store.record_forecast({
                "forecast_id": f"fc_{sess_d.isoformat()}",
                "run_id": "r1",
                "ticker": "AAPL",
                "market": "US",
                "model_name": "MOIRAI-2",
                "model_revision": "v2",
                "issued_at": issued.isoformat(),
                "created_at": issued.isoformat(),
                "last_complete_bar": sess_d.isoformat(),
                "target_date": target_d.isoformat(),
                "horizon": 1,
                "current_price": 100.0,
                "predicted_price": 110.0,  # +10% -> clipped to +0.02
            })

        spec_cutoff = StrategySpec(
            strategy_name="fm_cutoff",
            market="US",
            currency="USD",
            signal_source="foundation_model",
            model_name="moirai",
            model_weight_cutoff_date="2025-06-30",
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
        )
        sig_on, _, _, meta_on = generate_signals(spec_cutoff, date(2025, 6, 30), ["AAPL"], forecast_store=store)
        sig_after, _, _, meta_after = generate_signals(spec_cutoff, date(2025, 7, 1), ["AAPL"], forecast_store=store)

        assert meta_on["pretraining_contaminated"] is True
        assert sig_on["AAPL"]["pretraining_contaminated"] is True
        assert sig_on["AAPL"]["mu_daily"] == pytest.approx(0.02)  # clipped

        assert meta_after["pretraining_contaminated"] is False
        assert sig_after["AAPL"]["pretraining_contaminated"] is False

        spec_unknown = StrategySpec(
            strategy_name="fm_unknown",
            market="US",
            currency="USD",
            signal_source="foundation_model",
            model_name="moirai",
            model_weight_cutoff_date=None,
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
        )
        sig_unk, _, _, meta_unk = generate_signals(spec_unknown, date(2025, 7, 1), ["AAPL"], forecast_store=store)
        assert meta_unk["pretraining_contaminated"] is True
        assert sig_unk["AAPL"]["pretraining_contaminated"] is True


# ---------------------------------------------------------------------------
# 5. Zero Look-Ahead Tampering & Factor Engine Edge Cases
# ---------------------------------------------------------------------------


def test_zero_lookahead_tampering_on_bars_inst_sec_mops_and_covariates():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "pit_factor.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
        try:
            db = DuckDBManager(db_path=db_path)
            cov = CovariateStore(db_path)

            tickers = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW", "2882.TW"]
            base_day = date(2026, 1, 2)
            t_decision_day = date(2026, 2, 5)

            bars = []
            inst_rows = []
            for idx, tk in enumerate(tickers):
                for day_i in range(35):
                    d = base_day + timedelta(days=day_i)
                    # Split 2:1 on 2026-01-20 for 2330.TW
                    is_split = tk == "2330.TW" and d == date(2026, 1, 20)
                    split_r = 2.0 if is_split else 1.0
                    vol_shares = 4_000_000 if (tk == "2330.TW" and d >= date(2026, 1, 20)) else 2_000_000
                    px = 100.0 + (idx + 1) * (day_i * 0.5)
                    bars.append(
                        _build_tw_bar(
                            tk,
                            d,
                            px,
                            volume_shares=vol_shares,
                            split_ratio=split_r,
                        )
                    )
                    inst_rows.append({
                        "date": d.isoformat(),
                        "ticker": tk,
                        "raw_code": tk.split(".")[0],
                        "name": tk,
                        "foreign_net": 100 * (idx + 1),
                        "trust_net": 10,
                        "dealer_net": 5,
                        "total_net": 115 * (idx + 1),
                        "foreign_ratio": 0.5,
                        "total_shares": 1_000_000_000,
                        "foreign_shares": 500_000_000,
                        "market": "TW",
                        "created_at": _tw_avail(d).isoformat(),
                    })
            db.append_backtest_daily_bars(bars)
            with db._get_connection(read_only=False) as con:
                for r in inst_rows:
                    con.execute(
                        """INSERT INTO tw_institutional_daily
                           (date, ticker, raw_code, name, foreign_net, trust_net, dealer_net, total_net,
                            foreign_ratio, total_shares, foreign_shares, market, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        [
                            r["date"], r["ticker"], r["raw_code"], r["name"],
                            r["foreign_net"], r["trust_net"], r["dealer_net"], r["total_net"],
                            r["foreign_ratio"], r["total_shares"], r["foreign_shares"], r["market"], r["created_at"],
                        ],
                    )
                # MOPS PIT revenue & clean non-black-swan event before t_decision_day
                mops_revs = [
                    build_mops_revenue_pit_row(
                        tk, "2026-01", 1000.0 * (idx + 1), 5.0 * (idx + 1),
                        date(2026, 2, 2), _tw_avail(date(2026, 2, 3)),
                    )
                    for idx, tk in enumerate(tickers)
                ]
                upsert_mops_revenue(con, mops_revs)

            spec = StrategySpec(
                strategy_name="tw_pit_factor",
                market="TW",
                currency="TWD",
                signal_source="factor_composite",
                momentum_lookback_days=10,
                ma_trend_window=10,
                vol_window=10,
                inst_window=5,
                fundamental_weight=0.15,
                use_sec_mops_fundamentals=True,
                use_black_swan_filter=True,
                use_macro_regime_gate=True,
                pit_mode="live_pit",
            )

            sig_before, bs_before, macro_before, meta_before = generate_factor_signals(
                spec, t_decision_day, tickers, db_manager=db, covariate_store=cov
            )
            assert len(sig_before) == len(tickers)
            assert bs_before == set()

            # Now tamper AFTER t_decision_day: future bars, future MOPS black swan, future VIX spike, retroactive live_pit bar
            future_day = date(2026, 2, 10)
            future_bars = [
                _build_tw_bar(tk, future_day, 9999.0 if idx == 0 else 1.0, volume_shares=999_000_000)
                for idx, tk in enumerate(tickers)
            ]
            # Also insert a retroactive bar on t_decision_day under a second vintage with ingested_at in the future (rejected by live_pit!)
            retro_bar = _build_tw_bar(
                "2330.TW",
                date(2026, 1, 25),
                9999.0,
                vintage_id="v2_retro",
                available_at=_tw_avail(date(2026, 1, 25)),
                ingested_at=datetime(2026, 3, 1, 0, 0, tzinfo=UTC),
            )
            db.append_backtest_daily_bars([*future_bars, retro_bar])

            with db._get_connection(read_only=False) as con:
                # Future MOPS black swan
                bs_evt = build_mops_event_pit_row(
                    "2330.TW", "evt-future", "TWSE_ART4_C32", "Future delisting warning",
                    _tw_avail(future_day), _tw_avail(future_day),
                )
                upsert_mops_events(con, [bs_evt])
                # Future MOPS revenue revision
                fut_rev = build_mops_revenue_pit_row(
                    "2330.TW", "2026-01", 999999.0, 500.0,
                    future_day, _tw_avail(future_day), revision_seq=2,
                )
                upsert_mops_revenue(con, [fut_rev])

            cov.upsert_observations([
                Observation("VIX", future_day, 80.0, "Yahoo", "index_points", _us_avail(future_day), _us_avail(future_day), "r1", ingested_at=_us_avail(future_day))
            ])

            sig_after, bs_after, macro_after, meta_after = generate_factor_signals(
                spec, t_decision_day, tickers, db_manager=db, covariate_store=cov
            )

            assert canonical_json(sig_before) == canonical_json(sig_after)
            assert bs_before == bs_after
            assert macro_before == macro_after
            assert canonical_json(meta_before) == canonical_json(meta_after)
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)


def test_factor_guards_min_tickers_zero_var_missing_policy_and_sec_black_swan():
    d0 = date(2026, 1, 2)
    sess = date(2026, 1, 25)
    tickers_6 = ["A", "B", "C", "D", "E", "F"]

    # Case A: min_valid_tickers=5 guard -> 4 valid tickers produces empty signals
    bars_4 = {
        tk: [_build_us_bar(tk, d0 + timedelta(days=i), 100.0 + (idx + 1) * i) for i in range(20)]
        for idx, tk in enumerate(tickers_6[:4])
    }
    spec = StrategySpec(
        strategy_name="us_guards",
        market="US",
        currency="USD",
        signal_source="factor_composite",
        momentum_lookback_days=10,
        ma_trend_window=10,
        vol_window=10,
        min_valid_tickers=5,
        use_macro_regime_gate=False,
        use_black_swan_filter=False,
    )
    sigs_4, _, _, meta_4 = generate_factor_signals(spec, sess, tickers_6[:4], bars_by_ticker=bars_4)
    assert sigs_4 == {}
    assert meta_4["factor_stats"]["momentum"]["status"] == "insufficient_valid_tickers"

    # Case B: Zero variance -> factor contributes 0.0 instead of dividing by zero
    bars_const = {
        tk: [_build_us_bar(tk, d0 + timedelta(days=i), 100.0) for i in range(20)]
        for tk in tickers_6
    }
    sigs_const, _, _, meta_const = generate_factor_signals(spec, sess, tickers_6, bars_by_ticker=bars_const)
    assert len(sigs_const) == 6
    assert all(v["mu_daily"] == 0.0 for v in sigs_const.values())
    assert meta_const["factor_stats"]["momentum"]["status"] == "zero_variance"

    # Case C: missing_policy="exclude" vs "reweight_available" (never zero-fill missing data)
    bars_partial = {
        tk: [_build_us_bar(tk, d0 + timedelta(days=i), 100.0 + (idx + 1) * i * 0.5) for i in range(20)]
        for idx, tk in enumerate(tickers_6[:5])
    }
    # Ticker F only has 10 bars: enough for ma_trend_window=10 (pullback), NOT enough for momentum_lookback_days=15!
    bars_partial["F"] = [_build_us_bar("F", d0 + timedelta(days=10 + i), 105.0 + i * 0.2) for i in range(10)]

    spec_excl = StrategySpec(
        strategy_name="excl",
        market="US",
        currency="USD",
        signal_source="factor_composite",
        momentum_lookback_days=15,
        ma_trend_window=10,
        vol_window=15,
        missing_policy="exclude",
        use_macro_regime_gate=False,
        use_black_swan_filter=False,
    )
    sigs_excl, _, _, meta_excl = generate_factor_signals(spec_excl, sess, tickers_6, bars_by_ticker=bars_partial)
    assert "F" not in sigs_excl
    assert "F" in meta_excl["excluded_tickers"]

    spec_rew = StrategySpec(
        strategy_name="rew",
        market="US",
        currency="USD",
        signal_source="factor_composite",
        momentum_lookback_days=15,
        ma_trend_window=10,
        vol_window=15,
        missing_policy="reweight_available",
        use_macro_regime_gate=False,
        use_black_swan_filter=False,
    )
    sigs_rew, _, _, _ = generate_factor_signals(spec_rew, sess, tickers_6, bars_by_ticker=bars_partial)
    assert "F" in sigs_rew
    assert list(sigs_rew["F"]["factors"].keys()) == ["pullback"]
    assert sigs_rew["F"]["available_weight_ratio"] < 1.0

    # Case D: SEC EDGAR 8-K black swan + XBRL fundamental factor on in-memory DuckDB
    with duckdb.connect(":memory:") as con:
        ingest_ts = datetime(2026, 1, 20, 22, 0, tzinfo=UTC)
        ingest_submissions_8k_fixture(
            con,
            "A",
            "0000320193",
            {
                "filings": {
                    "recent": {
                        "form": ["8-K"],
                        "accessionNumber": ["0000320193-26-000001"],
                        "filingDate": ["2026-01-23"],
                        "acceptanceDateTime": ["2026-01-23T21:00:00Z"],
                        "items": [["1.03"]],
                    }
                }
            },
            ingest_ts,
        )
        for idx, tk in enumerate(tickers_6[:5]):
            ingest_companyfacts_fixture(
                con,
                tk,
                str(100000 + idx),
                {
                    "facts": {
                        "us-gaap": {
                            "Revenues": {
                                "units": {
                                    "USD": [
                                        {"form": "10-K", "accn": f"acc-{idx}-24", "filed": "2025-02-01", "val": 100.0, "fy": 2024, "fp": "FY"},
                                        {"form": "10-K", "accn": f"acc-{idx}-25", "filed": "2026-01-20", "val": 110.0 + idx * 10.0, "fy": 2025, "fp": "FY"},
                                    ]
                                }
                            }
                        }
                    }
                },
                ingest_ts,
            )

        spec_sec = StrategySpec(
            strategy_name="sec_us",
            market="US",
            currency="USD",
            signal_source="factor_composite",
            momentum_lookback_days=10,
            ma_trend_window=10,
            vol_window=10,
            fundamental_weight=0.25,
            use_sec_mops_fundamentals=True,
            use_black_swan_filter=True,
            use_macro_regime_gate=False,
        )
        sigs_sec, bs_sec, _, _ = generate_factor_signals(
            spec_sec, sess, tickers_6[:5], con=con, bars_by_ticker=bars_partial
        )
        assert bs_sec == {"A"}
        assert sigs_sec["A"]["black_swan"] is True
        assert "fundamental" in sigs_sec["A"]["factors"]


def test_signal_engine_pit_hardening_vintage_naive_dedup_staleness_and_foundation():
    d0 = date(2026, 1, 2)
    sess = date(2026, 1, 25)
    decision_utc = market_decision_timestamp(sess, "US").astimezone(UTC)

    # 1. _filter_bars_pit deterministic deduplication by (available_at, ingested_at, vintage_id) highest
    bar_low = _build_us_bar(
        "AAPL", date(2026, 1, 5), 100.0, vintage_id="v1",
        available_at=datetime(2026, 1, 5, 21, 0, tzinfo=UTC),
        ingested_at=datetime(2026, 1, 5, 21, 0, tzinfo=UTC),
    )
    bar_high = _build_us_bar(
        "AAPL", date(2026, 1, 5), 105.0, vintage_id="v2",
        available_at=datetime(2026, 1, 5, 21, 30, tzinfo=UTC),
        ingested_at=datetime(2026, 1, 5, 21, 30, tzinfo=UTC),
    )
    dedup_1 = _filter_bars_pit([bar_low, bar_high], sess, decision_utc, "live_pit")
    dedup_2 = _filter_bars_pit([bar_high, bar_low], sess, decision_utc, "live_pit")
    assert len(dedup_1) == 1 and len(dedup_2) == 1
    assert dedup_1[0]["adj_close"] == 105.0
    assert dedup_2[0]["adj_close"] == 105.0

    # 2. _load_bars_from_con: explicit vintage_id required in replay_vintage_id mode; naive timestamps rejected
    with duckdb.connect(":memory:") as con:
        con.execute("""
            CREATE TABLE backtest_daily_bars (
                market VARCHAR, ticker VARCHAR, date DATE, vintage_id VARCHAR,
                raw_open DOUBLE, raw_high DOUBLE, raw_low DOUBLE, raw_close DOUBLE,
                adj_close DOUBLE, adj_factor DOUBLE, volume_shares BIGINT,
                open_volume_shares BIGINT, split_ratio DOUBLE, cash_dividend DOUBLE,
                currency VARCHAR, source VARCHAR, available_at TIMESTAMP, ingested_at TIMESTAMP
            )
        """)
        con.execute("""
            INSERT INTO backtest_daily_bars VALUES
            ('US', 'AAPL', '2026-01-05', 'v1', 100, 101, 99, 100, 100, 1, 1000, 100, 1, 0, 'USD', 'fix', TIMESTAMP '2026-01-05 21:00:00', TIMESTAMP '2026-01-05 21:00:00')
        """)
        with pytest.raises(ValueError, match="vintage_id"):
            _load_bars_from_con(con, "US", ["AAPL"], date(2026, 1, 1), sess, decision_utc, "replay_vintage_id", None)

        # Naive TIMESTAMP columns MUST be rejected (not silently coerced to UTC)
        loaded_naive = _load_bars_from_con(con, "US", ["AAPL"], date(2026, 1, 1), sess, decision_utc, "replay_vintage_id", "v1")
        assert loaded_naive == []

    with duckdb.connect(":memory:") as con:
        con.execute("""
            CREATE TABLE backtest_daily_bars (
                market VARCHAR, ticker VARCHAR, date DATE, vintage_id VARCHAR,
                raw_open DOUBLE, raw_high DOUBLE, raw_low DOUBLE, raw_close DOUBLE,
                adj_close DOUBLE, adj_factor DOUBLE, volume_shares BIGINT,
                open_volume_shares BIGINT, split_ratio DOUBLE, cash_dividend DOUBLE,
                currency VARCHAR, source VARCHAR, available_at TIMESTAMPTZ, ingested_at TIMESTAMPTZ
            )
        """)
        con.execute("""
            INSERT INTO backtest_daily_bars VALUES
            ('US', 'MSFT', '2026-01-05', 'v1', 200, 201, 199, 200, 200, 1, 1000, 100, 1, 0, 'USD', 'fix', TIMESTAMPTZ '2026-01-05 21:00:00+00', TIMESTAMPTZ '2026-01-05 21:00:00+00')
        """)
        loaded_tz = _load_bars_from_con(con, "US", ["MSFT"], date(2026, 1, 1), sess, decision_utc, "replay_vintage_id", "v1")
        assert [r["ticker"] for r in loaded_tz] == ["MSFT"]

    # 3. Stale ticker skipped when latest bar > max_bar_staleness_sessions before session_d
    tickers_6 = ["A", "B", "C", "D", "E", "STALE"]
    bars_stale = {
        tk: [_build_us_bar(tk, date(2026, 1, 5) + timedelta(days=i), 100.0 + (idx + 1) * i) for i in range(21)]
        for idx, tk in enumerate(tickers_6[:5])
    }
    # STALE ticker stops at 2026-01-12 (9 trading sessions before 2026-01-25)
    bars_stale["STALE"] = [_build_us_bar("STALE", date(2025, 12, 20) + timedelta(days=i), 50.0 + i) for i in range(20)]
    spec_stale = StrategySpec(
        strategy_name="stale_check",
        market="US",
        currency="USD",
        signal_source="factor_composite",
        momentum_lookback_days=10,
        ma_trend_window=10,
        vol_window=10,
        use_macro_regime_gate=False,
        use_black_swan_filter=False,
    )
    sigs_s, _, _, meta_s = generate_factor_signals(spec_stale, sess, tickers_6, bars_by_ticker=bars_stale)
    assert "STALE" not in sigs_s
    assert meta_s["stale_tickers"] == ["STALE"]
    assert "STALE" in meta_s["excluded_tickers"]

    # 4. _load_tw_institutional_pit: no 15:30 synthesis; strict_pit requires created_at/available_at; tracks pit_rejected_count
    with duckdb.connect(":memory:") as con:
        con.execute("""
            CREATE TABLE tw_institutional_daily (
                date VARCHAR, ticker VARCHAR, raw_code VARCHAR, total_net DOUBLE, created_at VARCHAR
            )
        """)
        con.execute("INSERT INTO tw_institutional_daily VALUES ('2026-01-23', '2330.TW', '2330', 500.0, NULL)")
        tw_decision_1600 = datetime(2026, 1, 23, 16, 0, tzinfo=TZ_TAIPEI).astimezone(UTC)
        stats_strict: dict[str, int] = {"pit_rejected_count": 0}
        res_strict = _load_tw_institutional_pit(
            con, ["2330.TW"], date(2026, 1, 1), date(2026, 1, 23), tw_decision_1600, "replay_vintage_id",
            strict_pit=True, stats=stats_strict,
        )
        assert res_strict == {}
        assert stats_strict["pit_rejected_count"] == 1

        # Non-strict replay uses 17:30 Asia/Taipei (not 15:30!), so 16:00 decision still rejects it!
        stats_1600: dict[str, int] = {"pit_rejected_count": 0}
        res_1600 = _load_tw_institutional_pit(
            con, ["2330.TW"], date(2026, 1, 1), date(2026, 1, 23), tw_decision_1600, "replay_vintage_id",
            strict_pit=False, stats=stats_1600,
        )
        assert res_1600 == {}
        assert stats_1600["pit_rejected_count"] == 1

        # At 18:00 Asia/Taipei, non-strict replay admits the 17:30 row
        tw_decision_1800 = datetime(2026, 1, 23, 18, 0, tzinfo=TZ_TAIPEI).astimezone(UTC)
        res_1800 = _load_tw_institutional_pit(
            con, ["2330.TW"], date(2026, 1, 1), date(2026, 1, 23), tw_decision_1800, "replay_vintage_id",
            strict_pit=False,
        )
        assert len(res_1800["2330.TW"]) == 1

    # 5. Foundation signals reject issued_at < market_session_close(last_complete_bar) and expose pit_rejected_count
    with tempfile.TemporaryDirectory() as tmp:
        store = ForecastStore(Path(tmp) / "fm_pit.duckdb")
        store.record_run({"run_id": "r1", "model": "MOIRAI-2"})
        # Issued at 15:00 NY (< 16:00 NY market close!) on 2026-01-05 -> MUST be rejected
        pre_close_issued = datetime(2026, 1, 5, 15, 0, tzinfo=TZ_NY).astimezone(UTC).isoformat()
        store.record_forecast({
            "forecast_id": "fc_pre_close",
            "run_id": "r1",
            "ticker": "AAPL",
            "market": "US",
            "model_name": "MOIRAI-2",
            "model_revision": "r1",
            "issued_at": pre_close_issued,
            "created_at": pre_close_issued,
            "last_complete_bar": "2026-01-05",
            "target_date": "2026-01-06",
            "horizon": 1,
            "current_price": 100.0,
            "predicted_price": 102.0,
        })
        spec_fm = StrategySpec(
            strategy_name="fm_pit_check",
            market="US",
            currency="USD",
            signal_source="foundation_model",
            model_name="moirai",
            model_weight_cutoff_date="2025-12-31",
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
        )
        fm_sigs, _, _, fm_meta = generate_foundation_signals(
            spec_fm, date(2026, 1, 5), ["AAPL"], forecast_store=store
        )
        assert fm_sigs == {}
        assert fm_meta["pit_rejected_count"] == 1
        assert market_session_close(date(2026, 1, 5), "US").hour == 16


# ---------------------------------------------------------------------------
# 6. Multi-Sleeve StrategySpec Hashing, Round-Trip & Signal Blending
# ---------------------------------------------------------------------------


def test_strategy_spec_golden_hash_and_from_dict_roundtrip():
    import json

    legacy = StrategySpec()
    assert legacy.config_sha256 == "7b612fff029ebb3715045263c975ce7a0a96060f28b84dba3792c128e6474c5d"
    legacy_dict = legacy.to_dict()
    assert "sleeves" not in legacy_dict
    assert "regime_allocator" not in legacy_dict
    assert StrategySpec.from_dict({}) == legacy
    assert StrategySpec.from_dict(legacy_dict) == legacy
    assert StrategySpec.from_dict(legacy_dict).config_sha256 == legacy.config_sha256

    legacy_fm = StrategySpec(
        strategy_name="fm_legacy",
        market="US",
        currency="USD",
        signal_source="foundation_model",
        model_name="moirai",
        model_weight_cutoff_date="2025-06-30",
    )
    fm_dict = legacy_fm.to_dict()
    assert "sleeves" not in fm_dict
    assert "regime_allocator" not in fm_dict
    assert fm_dict["model_weight_cutoff_date"] == "2025-06-30"
    assert StrategySpec.from_dict(fm_dict) == legacy_fm

    # Unknown keys rejected
    with pytest.raises(ValueError, match="unknown StrategySpec keys"):
        StrategySpec.from_dict({**legacy_dict, "unexpected_field": 1})

    # Non-multi_sleeve rejects sleeves or regime_allocator
    s_mom = AlphaSleeveSpec(sleeve_id="mom", sleeve_type="momentum", base_weight=0.5)
    with pytest.raises(ValueError, match="sleeves must be None"):
        StrategySpec(signal_source="factor_composite", sleeves=(s_mom,))
    with pytest.raises(ValueError, match="regime_allocator must be None"):
        StrategySpec(signal_source="factor_composite", regime_allocator=RegimeAllocatorSpec())

    # Multi-sleeve validation guards
    with pytest.raises(ValueError, match="non-empty"):
        StrategySpec(signal_source="multi_sleeve", sleeves=())
    with pytest.raises(ValueError, match="duplicate sleeve_id"):
        StrategySpec(signal_source="multi_sleeve", sleeves=[s_mom, s_mom])
    with pytest.raises(ValueError, match="infeasible sleeve weight bounds"):
        StrategySpec(
            signal_source="multi_sleeve",
            sleeves=[
                AlphaSleeveSpec(sleeve_id="a", sleeve_type="momentum", max_weight=0.4),
                AlphaSleeveSpec(sleeve_id="b", sleeve_type="low_vol", max_weight=0.4),
            ],
        )
    with pytest.raises(ValueError, match="infeasible regime_allocator sleeve weight bounds"):
        StrategySpec(
            signal_source="multi_sleeve",
            sleeves=[
                AlphaSleeveSpec(sleeve_id="a", sleeve_type="momentum"),
                AlphaSleeveSpec(sleeve_id="b", sleeve_type="low_vol"),
            ],
            regime_allocator=RegimeAllocatorSpec(max_sleeve_weight=0.4),
        )

    # Multi-sleeve coercion from list[dict], default regime_allocator, and lossless round-trip
    ms_spec = StrategySpec(
        strategy_name="ms_us_v1",
        market="US",
        currency="USD",
        signal_source="multi_sleeve",
        sleeves=[
            {"sleeve_id": "mom_20", "sleeve_type": "momentum", "base_weight": 0.4},
            {"sleeve_id": "pb_20", "sleeve_type": "ma_pullback", "base_weight": 0.3},
            {
                "sleeve_id": "moirai_v2",
                "sleeve_type": "foundation_model",
                "base_weight": 0.3,
                "model_name": "moirai",
                "model_revision": "r1",
                "model_revision_cutoffs": {"moirai@r1": "2025-12-31"},
            },
        ],
    )
    assert isinstance(ms_spec.sleeves, tuple)
    assert all(isinstance(s, AlphaSleeveSpec) for s in ms_spec.sleeves)
    assert isinstance(ms_spec.regime_allocator, RegimeAllocatorSpec)

    ms_dict = ms_spec.to_dict()
    assert "neutralization_mode" not in ms_dict["sleeves"][0]
    json.dumps(ms_dict, allow_nan=False)
    restored = StrategySpec.from_dict(ms_dict)
    assert restored == ms_spec
    assert restored.config_sha256 == ms_spec.config_sha256
    assert compute_canonical_sha256(ms_spec) == ms_spec.config_sha256


def test_multi_sleeve_generate_signals_no_double_scaling_and_revision_cutoff():
    import json

    tickers = ["AAPL", "MSFT", "NVDA", "GOOG", "META", "AMZN"]
    start_d = date(2025, 11, 1)
    n_days = 75
    sess_d = start_d + timedelta(days=n_days - 1)  # 2026-01-14

    bars_by_ticker: dict[str, list[dict]] = {}
    for idx, tk in enumerate(tickers):
        tk_bars = []
        for i in range(n_days):
            d = start_d + timedelta(days=i)
            # Differentiated trend & pullback trajectories across tickers
            px = 100.0 + (idx + 1) * (i * 0.4) - (3.0 if (i >= n_days - 2 and idx % 2 == 0) else 0.0)
            tk_bars.append(_build_us_bar(tk, d, px))
        bars_by_ticker[tk] = tk_bars

    benchmark_bars = [_build_us_bar("SPY", start_d + timedelta(days=i), 400.0 + i * 0.5) for i in range(n_days)]

    def _macro_obs(vix_last: float, ratio_last: float) -> dict[str, list[dict]]:
        vix_rows = []
        ratio_rows = []
        ust_rows = []
        for i in range(n_days):
            d = start_d + timedelta(days=i)
            avail = _us_avail(d)
            vix_val = vix_last if i == n_days - 1 else 15.0
            ratio_val = ratio_last if i == n_days - 1 else 1.00
            vix_rows.append({"observation_date": d, "value": vix_val, "available_at": avail, "ingested_at": avail, "revision": "r1"})
            ratio_rows.append({"observation_date": d, "value": ratio_val, "available_at": avail, "ingested_at": avail, "revision": "r1"})
            ust_rows.append({"observation_date": d, "value": 0.4, "available_at": avail, "ingested_at": avail, "revision": "r1"})
        return {"VIX": vix_rows, "HYG_IEF_PRICE_RATIO": ratio_rows, "UST_10Y_2Y": ust_rows}

    with tempfile.TemporaryDirectory() as tmp:
        store = ForecastStore(Path(tmp) / "ms_fc.duckdb")
        store.record_run({"run_id": "r_ms", "model": "MOIRAI-2", "model_revision": "r1"})
        issued = _us_avail(sess_d).isoformat()
        target_d = (sess_d + timedelta(days=1)).isoformat()
        for idx, tk in enumerate(tickers):
            store.record_forecast({
                "forecast_id": f"fc_r1_{tk}",
                "run_id": "r_ms",
                "ticker": tk,
                "market": "US",
                "model_name": "MOIRAI-2",
                "model_revision": "r1",
                "issued_at": issued,
                "created_at": issued,
                "last_complete_bar": sess_d.isoformat(),
                "target_date": target_d,
                "horizon": 1,
                "current_price": 100.0,
                "predicted_price": 100.5 + idx * 0.2,
            })
            store.record_forecast({
                "forecast_id": f"fc_unk_{tk}",
                "run_id": "r_ms",
                "ticker": tk,
                "market": "US",
                "model_name": "MOIRAI-2",
                "model_revision": "r_unknown",
                "issued_at": issued,
                "created_at": issued,
                "last_complete_bar": sess_d.isoformat(),
                "target_date": target_d,
                "horizon": 1,
                "current_price": 100.0,
                "predicted_price": 108.0,
            })

        sleeves = (
            AlphaSleeveSpec(sleeve_id="mom", sleeve_type="momentum", base_weight=0.4),
            AlphaSleeveSpec(sleeve_id="pb", sleeve_type="ma_pullback", base_weight=0.3),
            AlphaSleeveSpec(
                sleeve_id="moirai",
                sleeve_type="foundation_model",
                base_weight=0.3,
                model_name="moirai",
                model_revision="r1",
                model_revision_cutoffs={"moirai@r1": "2025-12-31"},
            ),
        )
        # Keep legacy use_macro_regime_gate=True to prove regime_allocator supersedes it without double scaling
        spec = StrategySpec(
            strategy_name="ms_combo",
            market="US",
            currency="USD",
            signal_source="multi_sleeve",
            use_macro_regime_gate=True,
            use_black_swan_filter=False,
            sleeves=sleeves,
            regime_allocator=RegimeAllocatorSpec(mode="regime_ic_hybrid"),
        )

        # 1. Bull low vol -> exposure 1.0, all 3 sleeves active
        sigs, bs, macro_exp, meta = generate_signals(
            spec,
            sess_d,
            tickers,
            bars_by_ticker=bars_by_ticker,
            benchmark_bars=benchmark_bars,
            macro_observations=_macro_obs(15.0, 1.00),
            forecast_store=store,
        )
        assert bs == set()
        assert macro_exp == pytest.approx(1.0)
        assert meta["effective_max_total_weight"] == pytest.approx(1.0)
        assert meta["regime_info"]["regime_id"] == "bull_low_vol"
        assert meta["macro_gate"]["superseded_by"] == "regime_allocator"
        assert meta["no_pretraining_contamination"] is True
        assert meta["no_lookahead_verified"] is True
        assert set(meta["sleeve_results"].keys()) == {"mom", "pb", "moirai"}
        for sid, sdict in meta["sleeve_results"].items():
            reconstructed = SleeveSignalResult.from_dict(sdict)
            assert reconstructed.sleeve_id == sid
            assert reconstructed.is_contaminated is False
        assert sum(meta["sleeve_weights"].values()) == pytest.approx(1.0)
        assert set(sigs.keys()) == set(tickers)
        for tk in tickers:
            expected_mu = sum(
                meta["sleeve_weights"][sid] * meta["sleeve_results"][sid]["mu_daily"][tk]
                for sid in ("mom", "pb", "moirai")
            )
            assert sigs[tk]["mu_daily"] == pytest.approx(expected_mu)

        # 2. Credit stress (VIX=26 >= 22 AND HYG_IEF=0.85 < MA20):
        #    Legacy macro gate would yield 0.25; double-scaling would yield 0.35 * 0.25 = 0.0875.
        #    Regime allocator MUST yield exact 0.35 without double scaling!
        _, _, exp_credit, meta_credit = generate_signals(
            spec,
            sess_d,
            tickers,
            bars_by_ticker=bars_by_ticker,
            benchmark_bars=benchmark_bars,
            macro_observations=_macro_obs(26.0, 0.85),
            forecast_store=store,
        )
        assert meta_credit["regime_info"]["regime_id"] == "credit_stress"
        assert exp_credit == pytest.approx(0.35)
        assert meta_credit["effective_max_total_weight"] == pytest.approx(0.35)

        # 3. High vol stress (VIX=26 >= 25, HYG_IEF healthy): MUST yield exact 0.50 (not 0.25)
        _, _, exp_hvol, meta_hvol = generate_signals(
            spec,
            sess_d,
            tickers,
            bars_by_ticker=bars_by_ticker,
            benchmark_bars=benchmark_bars,
            macro_observations=_macro_obs(26.0, 1.05),
            forecast_store=store,
        )
        assert meta_hvol["regime_info"]["regime_id"] == "high_vol_stress"
        assert exp_hvol == pytest.approx(0.50)

        # 4. Unknown model_revision -> marked contaminated, zeroed & reweighted to clean sleeves
        sleeves_unk = (
            sleeves[0],
            sleeves[1],
            AlphaSleeveSpec(
                sleeve_id="moirai",
                sleeve_type="foundation_model",
                base_weight=0.3,
                model_name="moirai",
                model_revision="r_unknown",
                model_revision_cutoffs={"moirai@r1": "2025-12-31"},
            ),
        )
        spec_unk = StrategySpec(
            strategy_name="ms_unk",
            market="US",
            currency="USD",
            signal_source="multi_sleeve",
            use_black_swan_filter=False,
            sleeves=sleeves_unk,
            regime_allocator=RegimeAllocatorSpec(contaminated_sleeve_policy="zero_and_reweight"),
        )
        _, _, _, meta_unk = generate_signals(
            spec_unk,
            sess_d,
            tickers,
            bars_by_ticker=bars_by_ticker,
            benchmark_bars=benchmark_bars,
            macro_observations=_macro_obs(15.0, 1.00),
            forecast_store=store,
        )
        assert meta_unk["sleeve_results"]["moirai"]["is_contaminated"] is True
        assert meta_unk["sleeve_weights"]["moirai"] == 0.0
        assert meta_unk["sleeve_weights"]["mom"] + meta_unk["sleeve_weights"]["pb"] == pytest.approx(1.0)
        assert meta_unk["no_pretraining_contamination"] is True
        assert meta_unk["pretraining_contaminated"] is True

        # 5. allow_with_flag marks no_pretraining_contamination=False when contaminated sleeve contributes
        spec_allow = StrategySpec(
            strategy_name="ms_allow",
            market="US",
            currency="USD",
            signal_source="multi_sleeve",
            use_black_swan_filter=False,
            sleeves=sleeves_unk,
            regime_allocator=RegimeAllocatorSpec(contaminated_sleeve_policy="allow_with_flag"),
        )
        _, _, _, meta_allow = generate_signals(
            spec_allow,
            sess_d,
            tickers,
            bars_by_ticker=bars_by_ticker,
            benchmark_bars=benchmark_bars,
            macro_observations=_macro_obs(15.0, 1.00),
            forecast_store=store,
        )
        assert meta_allow["sleeve_weights"]["moirai"] > 0.0
        assert meta_allow["no_pretraining_contamination"] is False
        json.dumps(meta_allow, allow_nan=False)


def test_multi_sleeve_all_tw_factor_sleeves_and_oos_allocator_kwargs():
    tw_tickers = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW", "2882.TW"]
    start_d = date(2025, 11, 1)
    n_days = 75
    sess_d = start_d + timedelta(days=n_days - 1)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "tw_ms.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
        try:
            db = DuckDBManager(db_path=db_path)
            cov = CovariateStore(db_path)
            bars = []
            inst_rows = []
            for idx, tk in enumerate(tw_tickers):
                for i in range(n_days):
                    d = start_d + timedelta(days=i)
                    px = 100.0 + (idx + 1) * (i * 0.3)
                    bars.append(_build_tw_bar(tk, d, px))
                    inst_rows.append({
                        "date": d.isoformat(),
                        "ticker": tk,
                        "raw_code": tk.split(".")[0],
                        "name": tk,
                        "foreign_net": 100 * (idx + 1),
                        "trust_net": 10,
                        "dealer_net": 5,
                        "total_net": 115 * (idx + 1),
                        "foreign_ratio": 0.5,
                        "total_shares": 1_000_000_000,
                        "foreign_shares": 500_000_000,
                        "market": "TW",
                        "created_at": _tw_avail(d).isoformat(),
                    })
            for i in range(n_days):
                d = start_d + timedelta(days=i)
                bars.append(_build_tw_bar("0050.TW", d, 150.0 + i * 0.2))
            db.append_backtest_daily_bars(bars)

            with db._get_connection(read_only=False) as con:
                for r in inst_rows:
                    con.execute(
                        """INSERT INTO tw_institutional_daily
                           (date, ticker, raw_code, name, foreign_net, trust_net, dealer_net, total_net,
                            foreign_ratio, total_shares, foreign_shares, market, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        [
                            r["date"], r["ticker"], r["raw_code"], r["name"],
                            r["foreign_net"], r["trust_net"], r["dealer_net"], r["total_net"],
                            r["foreign_ratio"], r["total_shares"], r["foreign_shares"], r["market"], r["created_at"],
                        ],
                    )
                mops_revs = [
                    build_mops_revenue_pit_row(
                        tk, "2025-12", 1000.0 * (idx + 1), 5.0 * (idx + 1),
                        date(2026, 1, 8), _tw_avail(date(2026, 1, 9)),
                    )
                    for idx, tk in enumerate(tw_tickers)
                ]
                upsert_mops_revenue(con, mops_revs)

            obs = []
            for i in range(n_days):
                d = start_d + timedelta(days=i)
                avail = _us_avail(d)
                obs.append(Observation("VIX", d, 15.0, "Yahoo", "index_points", avail, avail, "r1", ingested_at=avail))
                obs.append(Observation("HYG_IEF_PRICE_RATIO", d, 1.0, "derived", "ratio", avail, avail, "r1", ingested_at=avail))
            cov.upsert_observations(obs)

            spec = StrategySpec(
                strategy_name="tw_ms_5factor",
                market="TW",
                currency="TWD",
                signal_source="multi_sleeve",
                pit_mode="live_pit",
                use_black_swan_filter=False,
                sleeves=(
                    AlphaSleeveSpec(sleeve_id="mom", sleeve_type="momentum", base_weight=0.2, eval_horizon=5),
                    AlphaSleeveSpec(sleeve_id="pb", sleeve_type="ma_pullback", base_weight=0.2, eval_horizon=5),
                    AlphaSleeveSpec(sleeve_id="lv", sleeve_type="low_vol", base_weight=0.2, eval_horizon=5),
                    AlphaSleeveSpec(sleeve_id="inst", sleeve_type="institutional_flow", base_weight=0.2, eval_horizon=5),
                    AlphaSleeveSpec(sleeve_id="fund", sleeve_type="fundamental_pit", base_weight=0.2, eval_horizon=5),
                ),
                regime_allocator=RegimeAllocatorSpec(mode="regime_ic_hybrid", min_settled_sessions=5),
            )
            ic_hist = {
                "mom": [(i, 0.25, False) for i in range(10)],
                "pb": [(i, 0.01, False) for i in range(10)],
                "lv": [(i, 0.01, False) for i in range(10)],
                "inst": [(i, 0.01, False) for i in range(10)],
                "fund": [(i, 0.01, False) for i in range(10)],
            }
            sigs, _, exp, meta = generate_multi_sleeve_signals(
                spec,
                sess_d,
                tw_tickers,
                db_manager=db,
                covariate_store=cov,
                session_index=20,
                settled_sleeve_ic_history=ic_hist,
                prev_sleeve_weights={"mom": 0.2, "pb": 0.2, "lv": 0.2, "inst": 0.2, "fund": 0.2},
            )
            assert len(sigs) == len(tw_tickers)
            assert exp == pytest.approx(1.0)
            assert meta["allocator_result"]["allocator_mode_active"] == "regime_ic_hybrid"
            assert meta["sleeve_weights"]["mom"] > 0.2
            for sid in ("mom", "pb", "lv", "inst", "fund"):
                assert meta["sleeve_results"][sid]["coverage_ratio"] == pytest.approx(1.0)
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)


# ---------------------------------------------------------------------------
# 7. Task 2.1: Two-Stage Neutralization, Hash Preservation & Rebalance Wiring
# ---------------------------------------------------------------------------


def _us_trading_days_seq(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if MarketCalendar.is_trading_day(cur, market_or_ticker="US"):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _build_neutralization_panel(
    *,
    n_days: int = 80,
    bs_jump_factor: float = 6.0,
) -> tuple[
    list[date],
    list[str],
    dict[str, str],
    dict[str, list[dict]],
    list[dict],
]:
    days = _us_trading_days_seq(date(2025, 10, 1), n_days)
    rng = np.random.default_rng(20260417)

    bm_rets = rng.normal(0.0008, 0.012, size=n_days)
    bm_bars: list[dict] = []
    bm_px = 400.0
    for i, d in enumerate(days):
        bm_px *= 1.0 + float(bm_rets[i])
        bm_bars.append(_build_us_bar("SPY", d, bm_px, volume_shares=10_000_000))

    sector_map = {
        "T1": "TECH",
        "T2": "TECH",
        "T3": "TECH",
        "T4": "TECH",
        "F1": "FIN",
        "F2": "FIN",
        "F3": "FIN",
        "F4": "FIN",
        "H1": "HLTH",
        "H2": "HLTH",
        "H3": "HLTH",
        "SOLO": "TINY",
        "BS_TK": "TECH",
    }
    tickers = list(sector_map.keys())
    beta_targets = {
        "T1": 1.6, "T2": 1.3, "T3": 1.0, "T4": 0.7,
        "F1": 1.5, "F2": 1.2, "F3": 0.9, "F4": 0.6,
        "H1": 1.4, "H2": 1.1, "H3": 0.8,
        "SOLO": 1.25,
        "BS_TK": 1.5,
    }
    sector_drifts = {"TECH": 0.004, "FIN": -0.002, "HLTH": 0.001, "TINY": 0.003}

    bars_by_ticker: dict[str, list[dict]] = {}
    for tk in tickers:
        b_tgt = beta_targets[tk]
        s_drift = sector_drifts[sector_map[tk]]
        px = 100.0
        tk_bars: list[dict] = []
        for i, d in enumerate(days):
            eps = float(rng.normal(0.0, 0.003))
            ret = s_drift + b_tgt * float(bm_rets[i]) + eps
            px *= max(0.2, 1.0 + ret)
            if tk == "BS_TK" and i == n_days - 2:
                px *= bs_jump_factor
            tk_bars.append(_build_us_bar(tk, d, px, volume_shares=5_000_000))
        bars_by_ticker[tk] = tk_bars
    return days, tickers, sector_map, bars_by_ticker, bm_bars


def _assert_orthogonal(
    scores: dict[str, float],
    sector_map: dict[str, str],
    betas: dict[str, float | None],
    *,
    tol: float = 1e-6,
) -> None:
    tks = sorted(scores.keys())
    z = np.array([scores[tk] for tk in tks], dtype=np.float64)
    assert np.std(z, ddof=0) > 1e-6

    b_vec = np.array([float(betas[tk]) for tk in tks], dtype=np.float64)
    b_corr = float(np.corrcoef(z, b_vec)[0, 1])
    assert abs(b_corr) <= tol

    raw_counts: dict[str, int] = {}
    for tk in tks:
        sec = sector_map.get(tk, "_OTHER_")
        raw_counts[sec] = raw_counts.get(sec, 0) + 1
    merged = [
        sector_map.get(tk, "_OTHER_") if raw_counts.get(sector_map.get(tk, "_OTHER_"), 0) >= 2 else "_OTHER_"
        for tk in tks
    ]
    for sec in sorted(set(merged)):
        ind = np.array([1.0 if s == sec else 0.0 for s in merged], dtype=np.float64)
        if np.std(ind, ddof=0) > 1e-12:
            s_corr = float(np.corrcoef(z, ind)[0, 1])
            assert abs(s_corr) <= tol


def test_strategy_spec_neutralization_mode_hash_and_roundtrip():
    legacy = StrategySpec()
    assert legacy.neutralization_mode == "none"
    assert legacy.config_sha256 == "7b612fff029ebb3715045263c975ce7a0a96060f28b84dba3792c128e6474c5d"
    assert "neutralization_mode" not in legacy.to_dict()
    assert StrategySpec.from_dict({}) == legacy
    assert StrategySpec.from_dict({"neutralization_mode": None}) == legacy

    # Plan 1 multi-sleeve spec hash stays bit-identical when neutralization_mode="none"
    ms_legacy = StrategySpec(
        strategy_name="ms_p1",
        market="US",
        currency="USD",
        signal_source="multi_sleeve",
        sleeves=(
            AlphaSleeveSpec(sleeve_id="mom", sleeve_type="momentum", base_weight=0.5),
            AlphaSleeveSpec(sleeve_id="lv", sleeve_type="low_vol", base_weight=0.5),
        ),
    )
    ms_explicit_none = StrategySpec(
        strategy_name="ms_p1",
        market="US",
        currency="USD",
        signal_source="multi_sleeve",
        neutralization_mode="none",
        sleeves=(
            AlphaSleeveSpec(sleeve_id="mom", sleeve_type="momentum", base_weight=0.5, neutralization_mode="none"),
            AlphaSleeveSpec(sleeve_id="lv", sleeve_type="low_vol", base_weight=0.5, neutralization_mode="none"),
        ),
    )
    assert ms_legacy.config_sha256 == ms_explicit_none.config_sha256
    assert "neutralization_mode" not in ms_legacy.to_dict()

    for mode in ("sector", "beta", "sector_beta"):
        s = StrategySpec(neutralization_mode=mode)
        d = s.to_dict()
        assert d["neutralization_mode"] == mode
        assert s.config_sha256 != legacy.config_sha256
        restored = StrategySpec.from_dict(d)
        assert restored == s
        assert restored.config_sha256 == s.config_sha256

    with pytest.raises(ValueError, match="unsupported neutralization_mode"):
        StrategySpec(neutralization_mode="invalid_mode")
    with pytest.raises(ValueError, match="unsupported neutralization_mode"):
        StrategySpec(neutralization_mode="")


def test_factor_composite_sector_beta_neutralization_and_black_swan_exclusion():
    days, tickers, sector_map, bars_jump, bm_bars = _build_neutralization_panel(bs_jump_factor=6.0)
    _, _, _, bars_crash, _ = _build_neutralization_panel(bs_jump_factor=0.1)
    sess_d = days[-1]

    spec = StrategySpec(
        strategy_name="fc_neut",
        market="US",
        currency="USD",
        signal_source="factor_composite",
        momentum_lookback_days=20,
        ma_trend_window=20,
        vol_window=20,
        use_macro_regime_gate=False,
        use_black_swan_filter=False,
        neutralization_mode="sector_beta",
    )
    sigs_jump, bs_jump, _, meta_jump = generate_signals(
        spec,
        sess_d,
        tickers,
        bars_by_ticker=bars_jump,
        benchmark_bars=bm_bars,
        sector_map=sector_map,
        sector_classification_vintage="current_static_snapshot",
        black_swan_tickers=["BS_TK"],
    )
    sigs_crash, _, _, _ = generate_signals(
        spec,
        sess_d,
        tickers,
        bars_by_ticker=bars_crash,
        benchmark_bars=bm_bars,
        sector_map=sector_map,
        sector_classification_vintage="current_static_snapshot",
        black_swan_tickers=["BS_TK"],
    )

    assert bs_jump == {"BS_TK"}
    assert "BS_TK" not in sigs_jump
    assert "BS_TK" in meta_jump["excluded_tickers"]
    assert meta_jump["neutralization"]["status"] == "ok"
    assert meta_jump["neutralization"]["excluded_hard_count"] == 1
    assert meta_jump["no_lookahead_verified"] is False
    assert meta_jump["sector_classification_vintage"] == "current_static_snapshot"

    # Black swan outlier excluded BEFORE fitting: +500% vs -90% yields identical signals
    assert set(sigs_jump.keys()) == set(sigs_crash.keys())
    for tk in sigs_jump:
        assert sigs_jump[tk]["z_score"] == pytest.approx(sigs_crash[tk]["z_score"], abs=1e-12)

    betas = {
        tk: estimate_rolling_market_beta(bars_jump[tk], bm_bars, sess_d, window=60, min_obs=30)
        for tk in sigs_jump
    }
    _assert_orthogonal(
        {tk: row["z_score"] for tk, row in sigs_jump.items()},
        sector_map,
        betas,
        tol=1e-6,
    )

    # Explicit PIT-versioned sector vintage preserves no_lookahead_verified=True;
    # arbitrary non-allowlisted strings (e.g. "pit_sector_v1") MUST set no_lookahead_verified=False.
    _, _, _, meta_pit = generate_signals(
        spec,
        sess_d,
        tickers,
        bars_by_ticker=bars_jump,
        benchmark_bars=bm_bars,
        sector_map=sector_map,
        sector_classification_vintage="pit_versioned",
        black_swan_tickers=["BS_TK"],
    )
    assert meta_pit["no_lookahead_verified"] is True

    _, _, _, meta_arb = generate_signals(
        spec,
        sess_d,
        tickers,
        bars_by_ticker=bars_jump,
        benchmark_bars=bm_bars,
        sector_map=sector_map,
        sector_classification_vintage="pit_sector_v1",
        black_swan_tickers=["BS_TK"],
    )
    assert meta_arb["no_lookahead_verified"] is False

    # Beta-only neutralization preserves no_lookahead_verified=True even with default static vintage string
    spec_beta = StrategySpec(
        strategy_name="fc_beta",
        market="US",
        currency="USD",
        signal_source="factor_composite",
        use_macro_regime_gate=False,
        use_black_swan_filter=False,
        neutralization_mode="beta",
    )
    sigs_b, _, _, meta_b = generate_signals(
        spec_beta,
        sess_d,
        tickers,
        bars_by_ticker=bars_jump,
        benchmark_bars=bm_bars,
        sector_map=sector_map,
        black_swan_tickers=["BS_TK"],
    )
    assert meta_b["no_lookahead_verified"] is True
    assert abs(meta_b["neutralization"]["beta_abs_corr"]) <= 1e-6
    assert "BS_TK" not in sigs_b


def test_multi_sleeve_per_sleeve_neutralization_preserves_low_vol_and_composite():
    days, tickers, sector_map, bars_by_ticker, bm_bars = _build_neutralization_panel(bs_jump_factor=5.0)
    sess_d = days[-1]
    macro_obs = {
        "VIX": [
            {"observation_date": d, "value": 15.0, "available_at": _us_avail(d), "ingested_at": _us_avail(d)}
            for d in days
        ],
        "HYG_IEF_PRICE_RATIO": [
            {"observation_date": d, "value": 1.0, "available_at": _us_avail(d), "ingested_at": _us_avail(d)}
            for d in days
        ],
    }

    spec_base = StrategySpec(
        strategy_name="ms_base",
        market="US",
        currency="USD",
        signal_source="multi_sleeve",
        use_black_swan_filter=False,
        sleeves=(
            AlphaSleeveSpec(sleeve_id="mom", sleeve_type="momentum", base_weight=0.6, neutralization_mode="none"),
            AlphaSleeveSpec(sleeve_id="lv", sleeve_type="low_vol", base_weight=0.4, neutralization_mode="none"),
        ),
        regime_allocator=RegimeAllocatorSpec(mode="static"),
    )
    _, _, _, meta_base = generate_signals(
        spec_base,
        sess_d,
        tickers,
        bars_by_ticker=bars_by_ticker,
        benchmark_bars=bm_bars,
        macro_observations=macro_obs,
        sector_map=sector_map,
        black_swan_tickers=["BS_TK"],
    )
    assert meta_base["no_lookahead_verified"] is True

    # Per-sleeve: momentum neutralized with sector_beta, low_vol stays "none"
    spec_per_sleeve = StrategySpec(
        strategy_name="ms_per_sleeve",
        market="US",
        currency="USD",
        signal_source="multi_sleeve",
        use_black_swan_filter=False,
        sleeves=(
            AlphaSleeveSpec(sleeve_id="mom", sleeve_type="momentum", base_weight=0.6, neutralization_mode="sector_beta"),
            AlphaSleeveSpec(sleeve_id="lv", sleeve_type="low_vol", base_weight=0.4, neutralization_mode="none"),
        ),
        regime_allocator=RegimeAllocatorSpec(mode="static"),
    )
    sigs_ps, _, _, meta_ps = generate_signals(
        spec_per_sleeve,
        sess_d,
        tickers,
        bars_by_ticker=bars_by_ticker,
        benchmark_bars=bm_bars,
        macro_observations=macro_obs,
        sector_map=sector_map,
        sector_classification_vintage="current_static_snapshot",
        black_swan_tickers=["BS_TK"],
    )
    assert meta_ps["no_lookahead_verified"] is False
    assert meta_ps["sleeve_results"]["mom"]["no_lookahead_verified"] is False
    assert meta_ps["sleeve_results"]["lv"]["no_lookahead_verified"] is True

    # low_vol sleeve scores remain identical to un-neutralized baseline!
    assert meta_ps["sleeve_results"]["lv"]["scores"] == meta_base["sleeve_results"]["lv"]["scores"]

    # mom sleeve is neutralized and excludes BS_TK
    mom_scores = meta_ps["sleeve_results"]["mom"]["scores"]
    assert "BS_TK" not in mom_scores
    betas = {
        tk: estimate_rolling_market_beta(bars_by_ticker[tk], bm_bars, sess_d, window=60, min_obs=30)
        for tk in mom_scores
    }
    _assert_orthogonal(mom_scores, sector_map, betas, tol=1e-6)

    # Explicit allowlisted PIT vintage propagates no_lookahead_verified=True
    _, _, _, meta_ps_pit = generate_signals(
        spec_per_sleeve,
        sess_d,
        tickers,
        bars_by_ticker=bars_by_ticker,
        benchmark_bars=bm_bars,
        macro_observations=macro_obs,
        sector_map=sector_map,
        sector_classification_vintage="pit_versioned",
        black_swan_tickers=["BS_TK"],
    )
    assert meta_ps_pit["no_lookahead_verified"] is True
    assert meta_ps_pit["sleeve_results"]["mom"]["no_lookahead_verified"] is True

    _, _, _, meta_ps_arb = generate_signals(
        spec_per_sleeve,
        sess_d,
        tickers,
        bars_by_ticker=bars_by_ticker,
        benchmark_bars=bm_bars,
        macro_observations=macro_obs,
        sector_map=sector_map,
        sector_classification_vintage="pit_sector_v1",
        black_swan_tickers=["BS_TK"],
    )
    assert meta_ps_arb["no_lookahead_verified"] is False
    assert meta_ps_arb["sleeve_results"]["mom"]["no_lookahead_verified"] is False

    # Composite-level neutralization on multi_sleeve StrategySpec
    spec_comp = StrategySpec(
        strategy_name="ms_comp",
        market="US",
        currency="USD",
        signal_source="multi_sleeve",
        use_black_swan_filter=False,
        neutralization_mode="sector_beta",
        sleeves=(
            AlphaSleeveSpec(sleeve_id="mom", sleeve_type="momentum", base_weight=0.6, neutralization_mode="none"),
            AlphaSleeveSpec(sleeve_id="lv", sleeve_type="low_vol", base_weight=0.4, neutralization_mode="none"),
        ),
        regime_allocator=RegimeAllocatorSpec(mode="static"),
    )
    sigs_comp, _, _, meta_comp = generate_signals(
        spec_comp,
        sess_d,
        tickers,
        bars_by_ticker=bars_by_ticker,
        benchmark_bars=bm_bars,
        macro_observations=macro_obs,
        sector_map=sector_map,
        sector_classification_vintage="current_static_snapshot",
        black_swan_tickers=["BS_TK"],
    )
    assert meta_comp["no_lookahead_verified"] is False
    assert meta_comp["neutralization"]["status"] == "ok"
    assert "BS_TK" not in sigs_comp
    _assert_orthogonal(
        {tk: row["z_score"] for tk, row in sigs_comp.items()},
        sector_map,
        betas,
        tol=1e-6,
    )


def test_two_stage_rebalance_and_backtest_paper_neutralization_wiring():
    days, tickers, sector_map, bars_by_ticker, bm_bars = _build_neutralization_panel(n_days=85, bs_jump_factor=4.0)
    sess_d = days[-2]
    exec_d = days[-1]

    # 1. Two-stage Stage 1 (neutralization + black_swan exclusion) -> Stage 2 (alpha_decay -> ADMM forced_zero)
    spec_rebal = StrategySpec(
        strategy_name="two_stage_test",
        market="US",
        currency="USD",
        signal_source="factor_composite",
        cost_schedule_version="us-equity-v1",
        top_k=4,
        min_rank_keep=3,
        max_single_weight=0.40,
        max_sector_weight=0.80,
        use_macro_regime_gate=False,
        use_black_swan_filter=False,
        neutralization_mode="sector_beta",
    )
    sigs, bs_set, macro_exp, meta = generate_signals(
        spec_rebal,
        sess_d,
        tickers,
        bars_by_ticker=bars_by_ticker,
        benchmark_bars=bm_bars,
        sector_map=sector_map,
        black_swan_tickers=["BS_TK"],
    )
    assert meta["no_lookahead_verified"] is False
    assert "BS_TK" not in sigs

    ranked = sorted(sigs.keys(), key=lambda tk: (-sigs[tk]["mu_daily"], tk))
    decayed_tk = ranked[-1]  # rank > min_rank_keep=3 -> triggers alpha_decay_exit
    pre_bars = {
        tk: [b for b in bars_by_ticker[tk] if b["date"] < exec_d]
        for tk in tickers
    }
    plan = plan_rebalance_session(
        account_id="acct_2stage",
        spec=spec_rebal,
        decision_session=exec_d,
        decision_at=market_decision_timestamp(sess_d, "US"),
        cash=500_000.0,
        held_positions={
            "BS_TK": {"quantity": 100.0, "entry_session": days[-10].isoformat()},
            decayed_tk: {"quantity": 100.0, "entry_session": days[-10].isoformat()},
        },
        position_risk_states={},
        account_risk_state=None,
        signals_by_ticker=sigs,
        black_swan_tickers=bs_set,
        macro_exposure=macro_exp,
        pre_bars_by_ticker=pre_bars,
        trading_sessions=days,
        sector_map=sector_map,
    )
    assert "BS_TK" in plan["forced_zero_tickers"]
    assert decayed_tk in plan["forced_zero_tickers"]
    assert plan["exit_eval"]["exits"][decayed_tk]["primary_reason"] == "alpha_decay_exit"
    assert plan["target_weights"]["BS_TK"] == 0.0
    assert plan["target_weights"][decayed_tk] == 0.0

    # 2. Portfolio backtest & paper rebalancer propagate static sector vintage -> no_lookahead_verified=False
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "bt_neut.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
        try:
            db = DuckDBManager(db_path=db_path)
            all_rows = [b for tk in tickers for b in bars_by_ticker[tk]] + bm_bars
            db.append_backtest_daily_bars(all_rows)

            bt_spec = StrategySpec(
                strategy_name="bt_neut_static",
                market="US",
                currency="USD",
                signal_source="factor_composite",
                benchmark_ticker="SPY",
                cost_schedule_version="us-equity-v1",
                top_k=4,
                max_single_weight=0.40,
                max_sector_weight=0.80,
                use_macro_regime_gate=False,
                use_black_swan_filter=False,
                vintage_id="v1",
                neutralization_mode="sector_beta",
            )
            bt_static = run_portfolio_backtest(
                bt_spec,
                tickers=tickers,
                start_date=days[70],
                end_date=days[-1],
                db_path=db_path,
                db_manager=db,
                sector_map=sector_map,
                sector_classification_vintage="current_static_snapshot",
                persist=False,
            )
            assert bt_static["no_lookahead_verified"] is False
            assert bt_static["anti_cheating_flags"]["no_lookahead_verified"] is False
            assert bt_static["summary"]["disclosures"]["pit_verification"]["no_lookahead_verified"] is False

            bt_pit = run_portfolio_backtest(
                bt_spec,
                tickers=tickers,
                start_date=days[70],
                end_date=days[-1],
                db_path=db_path,
                db_manager=db,
                sector_map=sector_map,
                sector_classification_vintage="pit_versioned",
                persist=False,
            )
            # Multi-date portfolio backtest with flat sector_map cannot certify no_lookahead_verified=True
            assert bt_pit["no_lookahead_verified"] is False
            assert bt_pit["anti_cheating_flags"]["no_lookahead_verified"] is False

            bt_beta_only = run_portfolio_backtest(
                StrategySpec(
                    strategy_name="bt_neut_beta_only",
                    market="US",
                    currency="USD",
                    signal_source="factor_composite",
                    benchmark_ticker="SPY",
                    cost_schedule_version="us-equity-v1",
                    top_k=4,
                    max_single_weight=0.40,
                    max_sector_weight=0.80,
                    use_macro_regime_gate=False,
                    use_black_swan_filter=False,
                    vintage_id="v1",
                    neutralization_mode="beta",
                ),
                tickers=tickers,
                start_date=days[70],
                end_date=days[-1],
                db_path=db_path,
                db_manager=db,
                sector_map=sector_map,
                sector_classification_vintage="pit_versioned",
                persist=False,
            )
            assert bt_beta_only["no_lookahead_verified"] is True
            assert bt_beta_only["anti_cheating_flags"]["no_lookahead_verified"] is True

            bind_strategy_account(db_path, account_id="paper_neut", spec=bt_spec, initial_cash=1_000_000.0)
            paper_static = run_paper_rebalance(
                db_path,
                account_id="paper_neut",
                decision_session=sess_d,
                execution_session=exec_d,
                tickers=tickers,
                sector_map=sector_map,
                sector_classification_vintage="current_static_snapshot",
            )
            assert paper_static["no_lookahead_verified"] is False

            bind_strategy_account(db_path, account_id="paper_neut_pit", spec=bt_spec, initial_cash=1_000_000.0)
            paper_pit = run_paper_rebalance(
                db_path,
                account_id="paper_neut_pit",
                decision_session=sess_d,
                execution_session=exec_d,
                tickers=tickers,
                sector_map=sector_map,
                sector_classification_vintage="pit_versioned",
            )
            assert paper_pit["no_lookahead_verified"] is True
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)


def test_benchmark_pit_rejection_and_beta_lookahead_propagation():
    days, tickers, sector_map, bars_by_ticker, bm_bars = _build_neutralization_panel()
    sess_d = days[-1]
    decision_utc = market_decision_timestamp(sess_d, "US").astimezone(UTC)

    # 1. _filter_benchmark_bars_pit rejects missing available_at, and missing ingested_at in live_pit
    bm_missing_avail = [dict(b) for b in bm_bars]
    bm_missing_avail[-2]["available_at"] = None
    filtered_avail, clean_avail = _filter_benchmark_bars_pit(
        bm_missing_avail, sess_d, decision_utc, "replay_vintage_id"
    )
    assert len(filtered_avail) == len(bm_bars) - 1
    assert clean_avail is True

    bm_missing_ing = [dict(b) for b in bm_bars]
    bm_missing_ing[-2]["ingested_at"] = None
    filtered_live_ing, _ = _filter_benchmark_bars_pit(
        bm_missing_ing, sess_d, decision_utc, "live_pit"
    )
    assert len(filtered_live_ing) == len(bm_bars) - 1

    # 2. By default (without allow_backfill_replay=True), benchmark bars with ingested_at > decision_utc
    # are excluded in BOTH live_pit and replay_vintage_id, and excluded from beta estimation.
    bm_late_ing = [dict(b) for b in bm_bars]
    bm_late_ing[-2]["ingested_at"] = decision_utc + timedelta(days=2)
    filtered_default, clean_default = _filter_benchmark_bars_pit(
        bm_late_ing, sess_d, decision_utc, "replay_vintage_id"
    )
    assert len(filtered_default) == len(bm_bars) - 1
    assert clean_default is True

    bm_many_late = [dict(b) for b in bm_bars]
    for b in bm_many_late[30:]:
        b["ingested_at"] = decision_utc + timedelta(days=2)
    # Strict PIT / default mode excludes those benchmark bars -> insufficient obs -> None
    assert estimate_rolling_market_beta(
        bars_by_ticker["T1"],
        bm_many_late,
        sess_d,
        window=60,
        min_obs=30,
        decision_at=decision_utc,
    ) is None

    # Explicit allow_backfill_replay=True in replay_vintage_id retains ingested_at > decision_utc and sets lookahead_clean=False
    filtered_rep, clean_rep = _filter_benchmark_bars_pit(
        bm_late_ing, sess_d, decision_utc, "replay_vintage_id", allow_backfill_replay=True
    )
    assert len(filtered_rep) == len(bm_bars)
    assert clean_rep is False

    # 3. Propagates into generate_factor_signals(..., neutralization_mode="beta", allow_backfill_replay=True) -> no_lookahead_verified=False
    spec_fc = StrategySpec(
        strategy_name="fc_beta_pit",
        market="US",
        currency="USD",
        signal_source="factor_composite",
        use_macro_regime_gate=False,
        use_black_swan_filter=False,
        pit_mode="replay_vintage_id",
        vintage_id="v1",
        neutralization_mode="beta",
    )
    _, _, _, meta_fc_bm = generate_factor_signals(
        spec_fc,
        sess_d,
        tickers,
        bars_by_ticker=bars_by_ticker,
        benchmark_bars=bm_late_ing,
        sector_map=sector_map,
        black_swan_tickers=["BS_TK"],
        allow_backfill_replay=True,
    )
    assert meta_fc_bm["no_lookahead_verified"] is False

    # Also test stock bar ingested_at > decision_utc consumed in beta estimation -> False
    bars_late_tk = {tk: [dict(b) for b in tk_bars] for tk, tk_bars in bars_by_ticker.items()}
    bars_late_tk["T1"][-3]["ingested_at"] = decision_utc + timedelta(days=3)
    _, _, _, meta_fc_tk = generate_factor_signals(
        spec_fc,
        sess_d,
        tickers,
        bars_by_ticker=bars_late_tk,
        benchmark_bars=bm_bars,
        sector_map=sector_map,
        black_swan_tickers=["BS_TK"],
        allow_backfill_replay=True,
    )
    assert meta_fc_tk["no_lookahead_verified"] is False

    # 4. Propagates into generate_multi_sleeve_signals(..., sleeve neutralization_mode="beta")
    spec_ms = StrategySpec(
        strategy_name="ms_beta_pit",
        market="US",
        currency="USD",
        signal_source="multi_sleeve",
        use_macro_regime_gate=False,
        use_black_swan_filter=False,
        pit_mode="replay_vintage_id",
        vintage_id="v1",
        neutralization_mode="none",
        sleeves=(
            AlphaSleeveSpec(
                sleeve_id="mom",
                sleeve_type="momentum",
                base_weight=1.0,
                neutralization_mode="beta",
            ),
        ),
        regime_allocator=RegimeAllocatorSpec(mode="static"),
    )
    _, _, _, meta_ms_bm = generate_multi_sleeve_signals(
        spec_ms,
        sess_d,
        tickers,
        bars_by_ticker=bars_by_ticker,
        benchmark_bars=bm_late_ing,
        macro_exposure_override=1.0,
        black_swan_tickers=["BS_TK"],
        allow_backfill_replay=True,
    )
    assert meta_ms_bm["no_lookahead_verified"] is False
    assert meta_ms_bm["sleeve_results"]["mom"]["no_lookahead_verified"] is False


def test_standalone_foundation_model_neutralization_and_metadata():
    days, tickers, sector_map, bars_by_ticker, bm_bars = _build_neutralization_panel(n_days=85)
    sess_d = days[-2]
    target_d = days[-1]
    issued_utc = market_session_close(sess_d, "US").astimezone(UTC)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "fm_neut.duckdb"
        store = ForecastStore(db_path)
        store.record_run({"run_id": "run1", "model": "MOIRAI-2", "model_revision": "r1"})
        for i, tk in enumerate(tickers):
            pred_px = 500.0 if tk == "BS_TK" else 100.0 * (1.01 + 0.005 * i)
            store.record_forecast(
                {
                    "forecast_id": f"fc_{tk}",
                    "run_id": "run1",
                    "ticker": tk,
                    "market": "US",
                    "model_name": "MOIRAI-2",
                    "model_revision": "r1",
                    "horizon": 1,
                    "last_complete_bar": sess_d.isoformat(),
                    "target_date": target_d.isoformat(),
                    "issued_at": issued_utc.isoformat(),
                    "created_at": issued_utc.isoformat(),
                    "current_price": 100.0,
                    "predicted_price": pred_px,
                    "target_type": "price",
                },
            )

        spec_fm = StrategySpec(
            strategy_name="fm_neut_test",
            market="US",
            currency="USD",
            signal_source="foundation_model",
            model_name="MOIRAI-2",
            model_revision="r1",
            model_weight_cutoff_date="2024-01-01",
            use_macro_regime_gate=False,
            use_black_swan_filter=False,
            pit_mode="live_pit",
            neutralization_mode="sector_beta",
        )
        sigs, bs_set, _, meta = generate_signals(
            spec_fm,
            sess_d,
            tickers,
            forecast_store=store,
            bars_by_ticker=bars_by_ticker,
            benchmark_bars=bm_bars,
            sector_map=sector_map,
            sector_classification_vintage="pit_versioned",
            black_swan_tickers=["BS_TK"],
        )
        assert bs_set == {"BS_TK"}
        assert "BS_TK" not in sigs
        assert "BS_TK" in meta["excluded_tickers"]
        assert meta["neutralization_mode"] == "sector_beta"
        assert meta["neutralization"]["status"] == "ok"
        assert meta["neutralization"]["excluded_hard_count"] == 1
        assert meta["sector_classification_vintage"] == "pit_versioned"
        assert meta["no_lookahead_verified"] is True

        betas = {
            tk: estimate_rolling_market_beta(
                bars_by_ticker[tk],
                bm_bars,
                sess_d,
                window=60,
                min_obs=30,
                decision_at=market_decision_timestamp(sess_d, "US"),
                pit_mode="live_pit",
            )
            for tk in sigs
        }
        _assert_orthogonal({tk: row["z_score"] for tk, row in sigs.items()}, sector_map, betas, tol=1e-6)

        # Non-allowlisted sector vintage -> no_lookahead_verified=False
        _, _, _, meta_arb = generate_signals(
            spec_fm,
            sess_d,
            tickers,
            forecast_store=store,
            bars_by_ticker=bars_by_ticker,
            benchmark_bars=bm_bars,
            sector_map=sector_map,
            sector_classification_vintage="arbitrary_snapshot",
            black_swan_tickers=["BS_TK"],
        )
        assert meta_arb["no_lookahead_verified"] is False


def test_foundation_beta_neutralization_with_black_swan_filter_and_no_con():
    days, tickers, _, bars_by_ticker, bm_bars = _build_neutralization_panel(n_days=85)
    sess_d = days[-2]
    target_d = days[-1]
    issued_utc = market_session_close(sess_d, "US").astimezone(UTC)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "fm_beta_bs.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
        try:
            db = DuckDBManager(db_path=db_path)
            all_rows = [b for tk in tickers for b in bars_by_ticker[tk]] + bm_bars
            db.append_backtest_daily_bars(all_rows)

            store = ForecastStore(db_path)
            store.record_run({"run_id": "run_beta", "model": "MOIRAI-2", "model_revision": "r1"})
            for i, tk in enumerate(tickers):
                store.record_forecast(
                    {
                        "forecast_id": f"fc_beta_{tk}",
                        "run_id": "run_beta",
                        "ticker": tk,
                        "market": "US",
                        "model_name": "MOIRAI-2",
                        "model_revision": "r1",
                        "horizon": 1,
                        "last_complete_bar": sess_d.isoformat(),
                        "target_date": target_d.isoformat(),
                        "issued_at": issued_utc.isoformat(),
                        "created_at": issued_utc.isoformat(),
                        "current_price": 100.0,
                        "predicted_price": 100.0 * (1.01 + 0.004 * i),
                        "target_type": "price",
                    },
                )

            spec_fm = StrategySpec(
                strategy_name="fm_beta_bs_test",
                market="US",
                currency="USD",
                signal_source="foundation_model",
                model_name="MOIRAI-2",
                model_revision="r1",
                model_weight_cutoff_date="2024-01-01",
                use_macro_regime_gate=False,
                use_black_swan_filter=True,
                pit_mode="live_pit",
                neutralization_mode="beta",
                vintage_id="v1",
            )
            sigs_mgr, _, _, meta_mgr = generate_foundation_signals(
                spec_fm,
                sess_d,
                tickers,
                forecast_store=store,
                db_manager=db,
                con=None,
            )
            assert len(sigs_mgr) == len(tickers)
            assert meta_mgr["neutralization"]["status"] == "ok"
            assert abs(meta_mgr["neutralization"]["beta_abs_corr"]) <= 1e-6
            assert meta_mgr["no_lookahead_verified"] is True

            sigs_path, _, _, meta_path = generate_foundation_signals(
                spec_fm,
                sess_d,
                tickers,
                db_path=db_path,
                con=None,
            )
            assert len(sigs_path) == len(tickers)
            assert meta_path["neutralization"]["status"] == "ok"
            assert abs(meta_path["neutralization"]["beta_abs_corr"]) <= 1e-6
            assert meta_path["no_lookahead_verified"] is True
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
