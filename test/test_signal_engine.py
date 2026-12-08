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
import pytest

from backtest.signal_engine import (
    StrategySpec,
    _filter_bars_pit,
    _load_bars_from_con,
    _load_tw_institutional_pit,
    canonical_json,
    compute_canonical_sha256,
    generate_factor_signals,
    generate_foundation_signals,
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
