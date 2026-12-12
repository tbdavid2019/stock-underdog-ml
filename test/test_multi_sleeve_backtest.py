"""End-to-end integration tests for Plan 1 (`multi-sleeve-regime-allocator`, Tasks 2.2 & 2.3):

1. Legacy 28-column DuckDB auto-upgrades idempotently via `DuckDBManager` and persists a full
   `multi_sleeve` backtest run (`regime_history_json`, `sleeve_weights_history_json`,
   `sleeve_attribution_json`, `allow_nan=False`, and attribution reconciliation).
2. Bit-identical deterministic replay on the same snapshot (`data_snapshot_sha256`, `config_sha256`,
   `equity_curve`, `sleeve_weights_history`, `by_regime`).
3. Zero-exposure and macro cap-reduction liquidation across ALL holdings (even on non-rebalance
   days and for holdings outside the covariance universe) AND `unliquidated_halted_weight`
   disclosure when a held position is suspended or limit-locked.
4. Paper rebalancer multi-sleeve parity: `bind_strategy_account` + `load_verified_binding` via
   `StrategySpec.from_dict()`, multi-session `run_paper_rebalance` persisting
   `paper_sleeve_signal_history` & `paper_allocator_state`, and same-day retry not double-applying EMA.
5. `by_regime` uses `regime(t-1)` alignment and within-episode drawdown; `N < 20` regimes return
   `annualized_return: None` and `excess_sharpe: None`.
"""
from __future__ import annotations

from datetime import date, datetime, time as dtime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
from zoneinfo import ZoneInfo

import duckdb
import pytest

from backtest.paper_rebalancer import (
    bind_strategy_account,
    load_verified_binding,
    run_paper_rebalance,
)
from backtest.portfolio_backtest import run_portfolio_backtest
from backtest.rebalance_core import (
    default_cost_schedule,
    execute_planned_rebalance,
    plan_rebalance_session,
)
from backtest.regime_allocator import (
    AlphaSleeveSpec,
    RegimeAllocatorSpec,
    compute_regime_performance_breakdown,
)
from backtest.signal_engine import StrategySpec
from core.market_calendar import MarketCalendar
from data.covariate_store import CovariateStore
from data.covariates import Observation
from data.duckdb_manager import DuckDBManager

UTC = timezone.utc
TZ_NY = ZoneInfo("America/New_York")

LEGACY_28_COL_BACKTEST_RUNS_DDL = """
    CREATE TABLE backtest_runs (
        run_id VARCHAR PRIMARY KEY,
        parent_run_id VARCHAR,
        sweep_id VARCHAR,
        fold_id VARCHAR,
        trial_id VARCHAR,
        market VARCHAR NOT NULL,
        currency VARCHAR NOT NULL,
        strategy_name VARCHAR NOT NULL,
        run_type VARCHAR NOT NULL,
        report_tier VARCHAR NOT NULL,
        status VARCHAR NOT NULL,
        vintage_id VARCHAR,
        data_snapshot_sha256 VARCHAR NOT NULL,
        code_version VARCHAR NOT NULL,
        cost_schedule_version VARCHAR NOT NULL,
        no_pretraining_contamination BOOLEAN NOT NULL,
        no_oos_parameter_selection BOOLEAN NOT NULL,
        no_survivorship_bias BOOLEAN NOT NULL,
        no_lookahead_verified BOOLEAN NOT NULL,
        trials_tested INTEGER NOT NULL DEFAULT 1,
        capacity_basis VARCHAR,
        risk_free_basis VARCHAR,
        config_sha256 VARCHAR NOT NULL,
        config_json VARCHAR NOT NULL,
        summary_json VARCHAR NOT NULL,
        equity_curve_json VARCHAR,
        trades_json VARCHAR,
        created_at TIMESTAMPTZ NOT NULL
    );
"""


def _us_trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if MarketCalendar.is_trading_day(cur, market_or_ticker="US"):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _us_avail(d: date, hour: int = 16, minute: int = 0) -> datetime:
    return datetime.combine(d, dtime(hour, minute), TZ_NY).astimezone(UTC)


def _make_us_bar(
    ticker: str,
    bar_date: date,
    close_px: float,
    *,
    open_px: float | None = None,
    vintage_id: str = "v-ms-1",
    volume_shares: int = 5_000_000,
    open_volume_shares: int = 500_000,
) -> dict:
    op = float(open_px if open_px is not None else close_px)
    cl = float(close_px)
    avail = _us_avail(bar_date, 16, 0)
    return {
        "market": "US",
        "ticker": ticker,
        "date": bar_date,
        "vintage_id": vintage_id,
        "raw_open": op,
        "raw_high": max(op, cl) * 1.01,
        "raw_low": min(op, cl) * 0.99,
        "raw_close": cl,
        "adj_close": cl,
        "adj_factor": 1.0,
        "volume_shares": int(volume_shares),
        "open_volume_shares": int(open_volume_shares),
        "split_ratio": 1.0,
        "cash_dividend": 0.0,
        "currency": "USD",
        "source": "synthetic_multi_sleeve_test",
        "available_at": avail,
        "ingested_at": avail,
    }


def _seed_us_multi_sleeve_world(
    db_path: str,
    days: list[date],
    *,
    vintage_id: str = "v-ms-1",
    vix_by_idx: dict[int, float] | None = None,
    ratio_by_idx: dict[int, float] | None = None,
    ust_by_idx: dict[int, float] | None = None,
) -> tuple[DuckDBManager, CovariateStore, list[str]]:
    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOG"]
    db = DuckDBManager(db_path=db_path, init_schema=True)
    cov = CovariateStore(db_path)

    slopes = {
        "AAPL": 0.008,
        "MSFT": 0.006,
        "NVDA": 0.010,
        "AMZN": 0.004,
        "GOOG": -0.003,
    }
    bases = {
        "AAPL": 100.0,
        "MSFT": 110.0,
        "NVDA": 120.0,
        "AMZN": 95.0,
        "GOOG": 130.0,
    }

    bar_rows: list[dict] = []
    macro_obs: list[Observation] = []
    for i, d in enumerate(days):
        for tk_idx, tk in enumerate(tickers):
            osc = 0.004 * (((i + tk_idx) % 5) - 2)
            # Mild pullback dip on every 10th day for top tickers so ma_pullback activates cleanly
            pullback_dip = -0.015 if (i % 10 == 8 and tk_idx < 3) else 0.0
            px = round(max(20.0, bases[tk] * (1.0 + slopes[tk] * i + osc + pullback_dip)), 4)
            bar_rows.append(_make_us_bar(tk, d, px, vintage_id=vintage_id))

        spy_px = round(400.0 + 0.5 * i, 4)
        bar_rows.append(_make_us_bar("SPY", d, spy_px, vintage_id=vintage_id))

        macro_ts = _us_avail(d, 16, 30)
        vix_val = float((vix_by_idx or {}).get(i, 14.0))
        ratio_val = float((ratio_by_idx or {}).get(i, 1.0 + 0.0005 * i))
        ust_val = float((ust_by_idx or {}).get(i, 0.40))
        macro_obs.extend(
            [
                Observation("VIX", d, vix_val, "FRED", "index_points", macro_ts, macro_ts, "r1", ingested_at=macro_ts),
                Observation("HYG_IEF_PRICE_RATIO", d, ratio_val, "derived", "ratio", macro_ts, macro_ts, "r1", ingested_at=macro_ts),
                Observation("UST_10Y_2Y", d, ust_val, "FRED", "percent", macro_ts, macro_ts, "r1", ingested_at=macro_ts),
            ]
        )

    db.append_backtest_daily_bars(bar_rows)
    cov.upsert_observations(macro_obs)
    return db, cov, tickers


def _make_multi_sleeve_spec(
    *,
    vintage_id: str = "v-ms-1",
    pit_mode: str = "replay_vintage_id",
    mode: str = "regime_ic_hybrid",
    rebalance_every_n_days: int = 1,
    max_holding_days: int = 10,
    min_settled_sessions: int = 5,
    rolling_window_sessions: int = 20,
    eval_horizon: int = 2,
    benchmark_ma_window: int = 15,
    hyg_ief_ma_window: int = 10,
    regime_exposure_map: dict[str, float] | None = None,
) -> StrategySpec:
    sleeves = (
        AlphaSleeveSpec(
            sleeve_id="mom_10",
            sleeve_type="momentum",
            base_weight=0.40,
            eval_horizon=eval_horizon,
            params={"momentum_lookback_days": 10},
        ),
        AlphaSleeveSpec(
            sleeve_id="pb_15",
            sleeve_type="ma_pullback",
            base_weight=0.35,
            eval_horizon=eval_horizon,
            params={"ma_trend_window": 15},
        ),
        AlphaSleeveSpec(
            sleeve_id="lv_10",
            sleeve_type="low_vol",
            base_weight=0.25,
            eval_horizon=eval_horizon,
            params={"vol_window": 10},
        ),
    )
    alloc = RegimeAllocatorSpec(
        mode=mode,
        rolling_window_sessions=rolling_window_sessions,
        min_settled_sessions=min_settled_sessions,
        weight_smoothing_alpha=0.30,
        benchmark_ma_window=benchmark_ma_window,
        hyg_ief_ma_window=hyg_ief_ma_window,
        regime_exposure_map=regime_exposure_map,
    )
    return StrategySpec(
        strategy_name="us_multi_sleeve_v1",
        market="US",
        currency="USD",
        signal_source="multi_sleeve",
        benchmark_ticker="SPY",
        cost_schedule_version="us-equity-v1",
        top_k=3,
        max_single_weight=0.40,
        max_sector_weight=1.0,
        max_group_weight=1.0,
        max_total_weight=1.0,
        rebalance_every_n_days=rebalance_every_n_days,
        max_holding_days=max_holding_days,
        atr_window=5,
        atr_stop_multiplier=2.5,
        kill_switch_drawdown=0.25,
        use_black_swan_filter=False,
        capacity_mode="adv_proxy",
        adv_participation_rate=0.05,
        max_adv_participation=0.05,
        pit_mode=pit_mode,
        vintage_id=vintage_id,
        sleeves=sleeves,
        regime_allocator=alloc,
    )


def test_legacy_duckdb_auto_upgrade_and_multi_sleeve_backtest_persistence():
    """(a) Legacy 28-column DuckDB upgrades idempotently and persists full multi_sleeve run."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "legacy_upgrade_ms.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
        try:
            # 1. Seed a legacy 28-column backtest_runs DB missing the 2 new paper multi-sleeve tables
            DuckDBManager(db_path=db_path, init_schema=True)
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
            with duckdb.connect(db_path, read_only=False) as con:
                con.execute("DROP TABLE paper_sleeve_signal_history;")
                con.execute("DROP TABLE paper_allocator_state;")
                con.execute("DROP TABLE backtest_runs;")
                con.execute(LEGACY_28_COL_BACKTEST_RUNS_DDL)
                con.execute(
                    """
                    INSERT INTO backtest_runs VALUES (
                        'legacy-run-1', NULL, NULL, NULL, NULL,
                        'US', 'USD', 'factor_composite_v1', 'single', 'exploratory_survivorship_biased_replay',
                        'completed', 'v0', 'snap-legacy', 'v1', 'us-equity-v1',
                        TRUE, TRUE, FALSE, TRUE, 1,
                        'adv_proxy', 'zero', 'cfg-legacy', '{}', '{}',
                        NULL, NULL, TIMESTAMPTZ '2026-01-01 00:00:00+00'
                    )
                    """
                )

            assert DuckDBManager(db_path=db_path, init_schema=False)._schema_ready_read_only() is False

            # Auto-upgrade on init_schema=True + verify idempotency on second pass
            upgraded_mgr = DuckDBManager(db_path=db_path, init_schema=True)
            assert upgraded_mgr._schema_ready_read_only() is True
            with patch.object(upgraded_mgr, "_schema_ready_read_only", return_value=False):
                assert upgraded_mgr._init_schema() is True

            with duckdb.connect(db_path, read_only=True) as con:
                bt_cols = [r[1] for r in con.execute("PRAGMA table_info('backtest_runs')").fetchall()]
                assert len(bt_cols) == 31
                for col in ("regime_history_json", "sleeve_weights_history_json", "sleeve_attribution_json"):
                    assert col in bt_cols
                tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
                assert {"paper_sleeve_signal_history", "paper_allocator_state"}.issubset(tables)
                legacy_row = con.execute(
                    "SELECT run_id, regime_history_json, sleeve_weights_history_json, sleeve_attribution_json "
                    "FROM backtest_runs WHERE run_id = 'legacy-run-1'"
                ).fetchone()
                assert legacy_row == ("legacy-run-1", None, None, None)

            # 2. Run and persist full multi_sleeve backtest on the upgraded DB
            days = _us_trading_days(date(2025, 1, 2), 65)
            # Trigger a regime transition in the final 10 sessions (high_vol_stress)
            vix_overrides = {i: 28.0 for i in range(55, 65)}
            db, cov, tickers = _seed_us_multi_sleeve_world(db_path, days, vix_by_idx=vix_overrides)
            spec = _make_multi_sleeve_spec()

            res = run_portfolio_backtest(
                spec,
                tickers=tickers,
                start_date=days[25],
                end_date=days[-1],
                initial_cash=1_000_000.0,
                db_path=db_path,
                db_manager=db,
                covariate_store=cov,
                persist=True,
                run_id="bt_ms_upgrade_001",
            )
            assert res["status"] == "completed"
            assert res["anti_cheating_flags"]["no_lookahead_verified"] is True
            assert res["anti_cheating_flags"]["no_pretraining_contamination"] is True
            assert len(res["regime_history"]) == len(days) - 25
            assert len(res["sleeve_weights_history"]) == len(days) - 25

            attr = res["sleeve_attribution"]
            assert attr is not None
            assert set(attr["sleeve_contributions"].keys()) == {"mom_10", "pb_15", "lv_10"}
            reconciled = sum(attr["sleeve_contributions"].values()) + attr["interaction_and_cost_residual"]
            assert reconciled == pytest.approx(attr["net_return"], abs=1e-10)
            assert attr["gross_return"] - attr["cost_drag"] == pytest.approx(attr["net_return"], abs=1e-10)
            assert len(attr["top_bottom_tickers"]["top_5"]) > 0
            assert len(attr["top_bottom_tickers"]["bottom_5"]) > 0

            # Verify strict JSON persisted in DuckDB backtest_runs
            with duckdb.connect(db_path, read_only=True) as con:
                persisted = con.execute(
                    """
                    SELECT regime_history_json, sleeve_weights_history_json, sleeve_attribution_json
                    FROM backtest_runs
                    WHERE run_id = 'bt_ms_upgrade_001'
                    """
                ).fetchone()
                assert persisted is not None
                reg_str, w_str, attr_str = persisted
                assert reg_str is not None and w_str is not None and attr_str is not None
                reg_obj = json.loads(reg_str)
                w_obj = json.loads(w_str)
                attr_obj = json.loads(attr_str)
                json.dumps({"r": reg_obj, "w": w_obj, "a": attr_obj}, allow_nan=False)
                assert reg_obj == res["regime_history"]
                assert w_obj == res["sleeve_weights_history"]
                assert attr_obj == res["sleeve_attribution"]
                # Confirm legacy row remained intact
                assert con.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0] == 2
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)


def test_multi_sleeve_deterministic_replay():
    """(b) Running the exact same multi_sleeve backtest twice yields bit-identical outputs."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "ms_replay.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
        try:
            days = _us_trading_days(date(2025, 1, 2), 65)
            vix_overrides = {i: 26.5 for i in range(45, 55)}
            db, cov, tickers = _seed_us_multi_sleeve_world(db_path, days, vix_by_idx=vix_overrides)
            spec = _make_multi_sleeve_spec(mode="regime_ic_hybrid", min_settled_sessions=5, eval_horizon=2)

            res1 = run_portfolio_backtest(
                spec,
                tickers=tickers,
                start_date=days[25],
                end_date=days[-1],
                initial_cash=500_000.0,
                db_path=db_path,
                db_manager=db,
                covariate_store=cov,
                persist=False,
                run_id="bt_ms_det_1",
            )
            res2 = run_portfolio_backtest(
                spec,
                tickers=tickers,
                start_date=days[25],
                end_date=days[-1],
                initial_cash=500_000.0,
                db_path=db_path,
                db_manager=db,
                covariate_store=cov,
                persist=False,
                run_id="bt_ms_det_1",
            )

            assert res1["data_snapshot_sha256"] == res2["data_snapshot_sha256"]
            assert res1["config_sha256"] == res2["config_sha256"]
            assert res1["equity_curve"] == res2["equity_curve"]
            assert res1["sleeve_weights_history"] == res2["sleeve_weights_history"]
            assert res1["sleeve_attribution"]["by_regime"] == res2["sleeve_attribution"]["by_regime"]
            # Also confirm rolling OOS IC actually updated weights away from static base weights
            distinct_weights = {
                tuple(sorted((k, round(v, 8)) for k, v in item["weights"].items()))
                for item in res1["sleeve_weights_history"]
            }
            assert len(distinct_weights) > 1
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)


def test_zero_exposure_cap_reduction_liquidates_all_holdings_and_reports_halted_weight():
    """(c) Macro cap-reduction & zero-exposure liquidate across ALL holdings (even non-rebalance
    days and holdings outside covariance universe) and report `unliquidated_halted_weight`.
    """
    days = _us_trading_days(date(2025, 1, 2), 45)
    decision_d = days[40]
    exec_d = days[41]
    decision_at = _us_avail(decision_d, 17, 0)
    costs = default_cost_schedule("US", "us-equity-v1")

    spec = _make_multi_sleeve_spec(
        rebalance_every_n_days=20,
        max_holding_days=30,
        regime_exposure_map={"credit_stress": 0.0, "high_vol_stress": 0.35},
    )

    # AAA & BBB have 41 pre-decision bars (in covariance universe);
    # OUTSIDE has only 5 bars (excluded from covariance universe!)
    pre_bars = {
        "AAA": [_make_us_bar("AAA", d, 100.0 + i * 0.2) for i, d in enumerate(days[:41])],
        "BBB": [_make_us_bar("BBB", d, 50.0 + i * 0.1) for i, d in enumerate(days[:41])],
        "OUTSIDE": [_make_us_bar("OUTSIDE", d, 25.0 + i * 0.1) for i, d in enumerate(days[36:41])],
    }
    held_positions = {
        "AAA": {"quantity": 400.0, "total_cost": 40_000.0, "last_price": 108.0, "entry_session": days[30].isoformat()},
        "BBB": {"quantity": 400.0, "total_cost": 20_000.0, "last_price": 54.0, "entry_session": days[30].isoformat()},
        "OUTSIDE": {"quantity": 1000.0, "total_cost": 25_000.0, "last_price": 25.4, "entry_session": days[37].isoformat()},
    }
    pos_risk_states = {
        tk: {"entry_session": held_positions[tk]["entry_session"], "peak_adj_close": held_positions[tk]["last_price"]}
        for tk in held_positions
    }
    acct_risk_state = {"peak_equity": 100_000.0, "kill_switch_active": False}
    signals_by_ticker = {
        "AAA": {"mu_daily": 0.005, "z_score": 1.0},
        "BBB": {"mu_daily": 0.003, "z_score": 0.5},
    }

    # 1. Partial cap-reduction (macro_exposure=0.35) on a NON-REBALANCE day (`is_rebalance_day=False`)
    plan_cap = plan_rebalance_session(
        account_id="acct_cap_test",
        spec=spec,
        decision_session=exec_d,
        decision_at=decision_at,
        cash=10_000.0,
        held_positions=held_positions,
        position_risk_states=pos_risk_states,
        account_risk_state=acct_risk_state,
        signals_by_ticker=signals_by_ticker,
        black_swan_tickers=set(),
        macro_exposure=0.35,
        pre_bars_by_ticker=pre_bars,
        trading_sessions=days[:42],
        cost_schedule=costs,
        is_rebalance_day=False,
    )
    assert plan_cap["solver_status"] == "non_rebalance_cap_reduction"
    assert plan_cap["effective_max_total_weight"] == pytest.approx(0.35)
    assert sum(plan_cap["target_weights"].values()) == pytest.approx(0.35, abs=1e-6)
    sell_tickers_cap = {item["order"]["ticker"] for item in plan_cap["planned_orders"] if item["order"]["side"] == "sell"}
    assert sell_tickers_cap == {"AAA", "BBB", "OUTSIDE"}

    # 2. Zero-exposure (macro_exposure=0.0) on a NON-REBALANCE day liquidates 100% of ALL holdings
    plan_zero = plan_rebalance_session(
        account_id="acct_zero_test",
        spec=spec,
        decision_session=exec_d,
        decision_at=decision_at,
        cash=10_000.0,
        held_positions=held_positions,
        position_risk_states=pos_risk_states,
        account_risk_state=acct_risk_state,
        signals_by_ticker=signals_by_ticker,
        black_swan_tickers=set(),
        macro_exposure=0.0,
        pre_bars_by_ticker=pre_bars,
        trading_sessions=days[:42],
        cost_schedule=costs,
        is_rebalance_day=False,
    )
    assert plan_zero["effective_max_total_weight"] == 0.0
    assert all(w == 0.0 for w in plan_zero["target_weights"].values())
    sell_qty_by_tk = {
        item["order"]["ticker"]: item["order"]["quantity"]
        for item in plan_zero["planned_orders"]
        if item["order"]["side"] == "sell"
    }
    assert sell_qty_by_tk == {"AAA": 400, "BBB": 400, "OUTSIDE": 1000}

    # 3. Suspended / limit-locked execution on AAA reports exact `unliquidated_halted_weight`
    exec_bars_halted = {
        "AAA": {**_make_us_bar("AAA", exec_d, 108.0), "open": 108.0, "open_at": _us_avail(exec_d, 9, 30), "suspended": True},
        "BBB": {**_make_us_bar("BBB", exec_d, 54.0), "open": 54.0, "open_at": _us_avail(exec_d, 9, 30)},
        "OUTSIDE": {**_make_us_bar("OUTSIDE", exec_d, 25.4), "open": 25.4, "open_at": _us_avail(exec_d, 9, 30), "limit_locked": True},
    }
    exec_res = execute_planned_rebalance(
        plan=plan_zero,
        spec=spec,
        execution_bars_by_ticker=exec_bars_halted,
        historical_bars_by_ticker=pre_bars,
        starting_cash=10_000.0,
        costs=costs,
    )
    status_by_tk = {ex["order"]["ticker"]: (ex["fill"]["status"], ex["fill"].get("reason")) for ex in exec_res["executions"]}
    assert status_by_tk["AAA"] == ("rejected", "suspended")
    assert status_by_tk["OUTSIDE"] == ("rejected", "limit_locked")
    assert status_by_tk["BBB"][0] == "filled"
    expected_halted_weight = (400.0 * 108.0 + 1000.0 * 25.4) / plan_zero["equity_pre_decision"]
    assert exec_res["unliquidated_halted_weight"] == pytest.approx(expected_halted_weight, abs=1e-6)

    # 4. End-to-end backtest verification: credit_stress (exposure=0.0) hits on a non-rebalance day
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "zero_exp_e2e.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
        try:
            days_bt = _us_trading_days(date(2025, 1, 2), 45)
            # Days 25..34 healthy (bull_low_vol), day 35..44 credit_stress (VIX=26, HYG_IEF=0.70)
            vix_map = {i: 26.0 for i in range(35, 45)}
            ratio_map = {i: 0.70 for i in range(35, 45)}
            db, cov, tickers = _seed_us_multi_sleeve_world(
                db_path, days_bt, vix_by_idx=vix_map, ratio_by_idx=ratio_map
            )
            # Rebalance every 30 days: initial entry at days_bt[25], next scheduled rebalance at 55!
            # So credit_stress on decision day 35 (exec day 36) occurs on a NON-REBALANCE day.
            spec_bt = _make_multi_sleeve_spec(
                rebalance_every_n_days=30,
                max_holding_days=30,
                regime_exposure_map={"credit_stress": 0.0},
                hyg_ief_ma_window=10,
                benchmark_ma_window=15,
            )
            res_bt = run_portfolio_backtest(
                spec_bt,
                tickers=tickers,
                start_date=days_bt[25],
                end_date=days_bt[-1],
                initial_cash=500_000.0,
                db_path=db_path,
                db_manager=db,
                covariate_store=cov,
                persist=False,
            )
            pt_before = next(p for p in res_bt["equity_curve"] if p["date"] == days_bt[35].isoformat())
            pt_after = next(p for p in res_bt["equity_curve"] if p["date"] == days_bt[36].isoformat())
            assert pt_before["positions_value"] > 0.0
            assert pt_after["positions_value"] == pytest.approx(0.0, abs=1e-6)
            assert pt_after["cash_weight"] == pytest.approx(1.0, abs=1e-6)
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)


def test_paper_rebalancer_multi_sleeve_parity_and_no_double_ema_retry():
    """(d) Paper binding via StrategySpec.from_dict(), persistence of sleeve signal history &
    allocator state across sessions, and same-day retry does NOT double-apply EMA.
    """
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "paper_ms_parity.duckdb"
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(str(db_path))
        try:
            days = _us_trading_days(date(2025, 1, 2), 45)
            _, _, tickers = _seed_us_multi_sleeve_world(str(db_path), days)

            spec = _make_multi_sleeve_spec(
                pit_mode="live_pit",
                mode="regime_ic_hybrid",
                rebalance_every_n_days=1,
                min_settled_sessions=2,
                rolling_window_sessions=20,
                eval_horizon=2,
                benchmark_ma_window=10,
                hyg_ief_ma_window=10,
            )

            # Verify StrategySpec.from_dict() round-trip and tamper-evident binding
            rehydrated = StrategySpec.from_dict(spec.to_dict())
            assert rehydrated == spec
            assert rehydrated.config_sha256 == spec.config_sha256

            account_id = "paper_ms_acct_1"
            bind_info = bind_strategy_account(
                db_path,
                account_id=account_id,
                spec=rehydrated,
                initial_cash=200_000.0,
            )
            assert bind_info["config_sha256"] == spec.config_sha256
            loaded_spec, binding = load_verified_binding(db_path, account_id)
            assert loaded_spec == spec
            assert binding["config_sha256"] == spec.config_sha256

            # Run 5 consecutive sessions (days[25]..days[29] -> exec days[26]..days[30])
            results = []
            for idx in range(25, 29):
                r = run_paper_rebalance(
                    db_path,
                    account_id=account_id,
                    decision_session=days[idx],
                    execution_session=days[idx + 1],
                    tickers=tickers,
                )
                results.append(r)

            # Session 4 (index 29) tests crash-before-risk-state followed by same-day retry
            with pytest.raises(RuntimeError, match="injected crash before risk-state"):
                run_paper_rebalance(
                    db_path,
                    account_id=account_id,
                    decision_session=days[29],
                    execution_session=days[30],
                    tickers=tickers,
                    crash_before_risk_state=True,
                )
            r_recovered = run_paper_rebalance(
                db_path,
                account_id=account_id,
                decision_session=days[29],
                execution_session=days[30],
                tickers=tickers,
            )
            assert r_recovered["reused_intent"] is True

            with duckdb.connect(str(db_path), read_only=True) as con:
                sig_count = con.execute(
                    "SELECT COUNT(*) FROM paper_sleeve_signal_history WHERE account_id = ?",
                    [account_id],
                ).fetchone()[0]
                assert sig_count == 5 * 3

                state_before_retry = con.execute(
                    """
                    SELECT prev_sleeve_weights_json, current_sleeve_weights_json, last_decision_session
                    FROM paper_allocator_state
                    WHERE account_id = ?
                    """,
                    [account_id],
                ).fetchone()
                assert state_before_retry is not None
                assert str(state_before_retry[2])[:10] == days[29].isoformat()
                prev_w_before = json.loads(state_before_retry[0])
                curr_w_before = json.loads(state_before_retry[1])
                assert sum(curr_w_before.values()) == pytest.approx(1.0)
                assert curr_w_before == pytest.approx(r_recovered["sleeve_weights"])

            # Same-day retry after completion must NOT double-apply EMA
            r_retry = run_paper_rebalance(
                db_path,
                account_id=account_id,
                decision_session=days[29],
                execution_session=days[30],
                tickers=tickers,
            )
            assert r_retry["reused_intent"] is True
            assert r_retry["orders_committed_now"] == 0
            assert r_retry["sleeve_weights"] == r_recovered["sleeve_weights"]

            with duckdb.connect(str(db_path), read_only=True) as con:
                state_after_retry = con.execute(
                    """
                    SELECT prev_sleeve_weights_json, current_sleeve_weights_json, last_decision_session
                    FROM paper_allocator_state
                    WHERE account_id = ?
                    """,
                    [account_id],
                ).fetchone()
                assert json.loads(state_after_retry[0]) == prev_w_before
                assert json.loads(state_after_retry[1]) == curr_w_before

            # Compare against a clean uninterrupted paper account on the exact same sessions:
            # crash + same-day retry MUST produce identical sleeve_weights & allocator state!
            clean_acct = "paper_ms_acct_clean"
            bind_strategy_account(db_path, account_id=clean_acct, spec=spec, initial_cash=200_000.0)
            clean_last = None
            for idx in range(25, 30):
                clean_last = run_paper_rebalance(
                    db_path,
                    account_id=clean_acct,
                    decision_session=days[idx],
                    execution_session=days[idx + 1],
                    tickers=tickers,
                )
            assert clean_last is not None
            assert r_retry["sleeve_weights"] == pytest.approx(clean_last["sleeve_weights"], abs=1e-12)
            assert r_retry["equity"] == pytest.approx(clean_last["equity"], abs=1e-8)

            # Confirm weights actually shifted from initial base_weight once settled IC kicked in
            assert r_retry["sleeve_weights"] != results[0]["sleeve_weights"]
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(str(db_path))


def test_by_regime_alignment_within_episode_drawdown_and_n_lt_20_guards():
    """(e) `by_regime` uses `regime(t-1)` alignment, within-episode drawdown, and N < 20 guards."""
    # 1. Direct verification of within-episode drawdown vs cross-episode concatenation and N < 20 guard
    # Episode 1 (bull_low_vol): 10 sessions, -10% drawdown on last day (0.01 * 9 then -0.10)
    # Gap (high_vol_stress): 5 sessions with -20% drop each day (N=5 < 20 -> None annualized/sharpe)
    # Episode 2 (bull_low_vol): 10 sessions, -5% drawdown on day 1 (total N=20 >= 20 -> finite annualized/sharpe)
    ep1 = [0.01] * 9 + [-0.10]
    gap = [-0.20] * 5
    ep2 = [-0.05] + [0.01] * 9
    returns = ep1 + gap + ep2
    regimes = ["bull_low_vol"] * 10 + ["high_vol_stress"] * 5 + ["bull_low_vol"] * 10
    dates = [f"2025-02-{i + 1:02d}" for i in range(len(returns))]

    breakdown = compute_regime_performance_breakdown(returns, regimes, dates=dates)
    assert breakdown["high_vol_stress"]["session_count"] == 5
    assert breakdown["high_vol_stress"]["annualized_return"] is None
    assert breakdown["high_vol_stress"]["excess_sharpe"] is None
    assert breakdown["high_vol_stress"]["status"] == "insufficient_samples"
    # N < 10 also keeps cumulative_return / win_rate as None
    assert breakdown["high_vol_stress"]["cumulative_return"] is None

    bull = breakdown["bull_low_vol"]
    assert bull["session_count"] == 20
    assert bull["episode_count"] == 2
    assert bull["status"] == "ok"
    assert bull["annualized_return"] is not None
    assert bull["excess_sharpe"] is not None
    # Worst within-episode drawdown is Episode 1's 10.0% drop (NOT compounded with Episode 2)
    assert bull["max_drawdown"] == pytest.approx(0.10, abs=1e-9)
    assert bull["worst_episode_window"]["start_date"] == "2025-02-01"
    assert bull["worst_episode_window"]["end_date"] == "2025-02-10"

    # 2. End-to-end `run_portfolio_backtest` alignment: decision on t-1 maps to return on t!
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "by_regime_e2e.duckdb")
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
        try:
            # 60 total days; backtest start = days[25], end = days[59] -> 35 execution sessions.
            # Pre-window decision day for days[25] is days[24].
            # Set VIX=28.0 on days[49..53] (5 decision sessions -> high_vol_stress on exec days[50..54], N=5 < 20!)
            # Remaining 30 decision sessions have VIX=14.0 -> bull_low_vol (N=30 >= 20!).
            days = _us_trading_days(date(2025, 1, 2), 60)
            vix_map = {i: 28.0 for i in range(49, 54)}
            db, cov, tickers = _seed_us_multi_sleeve_world(db_path, days, vix_by_idx=vix_map)
            spec = _make_multi_sleeve_spec(mode="regime_rule")

            res = run_portfolio_backtest(
                spec,
                tickers=tickers,
                start_date=days[25],
                end_date=days[-1],
                initial_cash=500_000.0,
                db_path=db_path,
                db_manager=db,
                covariate_store=cov,
                persist=False,
            )

            # Verify regime_history dates match t-1 decision dates days[24..58]
            reg_hist = res["regime_history"]
            assert [r["date"] for r in reg_hist[:3]] == [days[24].isoformat(), days[25].isoformat(), days[26].isoformat()]
            stress_decision_dates = [r["date"] for r in reg_hist if r["regime_id"] == "high_vol_stress"]
            assert stress_decision_dates == [days[i].isoformat() for i in range(49, 54)]

            port_by_reg = res["sleeve_attribution"]["by_regime"]["portfolio"]
            assert set(port_by_reg.keys()) == {"bull_low_vol", "high_vol_stress"}

            stress_stats = port_by_reg["high_vol_stress"]
            assert stress_stats["session_count"] == 5
            assert stress_stats["episode_count"] == 1
            assert stress_stats["annualized_return"] is None
            assert stress_stats["excess_sharpe"] is None
            assert stress_stats["status"] == "insufficient_samples"
            # Worst episode window dates are EXECUTION dates days[50]..days[54] (shifted +1 from decision days[49..53]!)
            assert stress_stats["worst_episode_window"]["start_date"] == days[50].isoformat()
            assert stress_stats["worst_episode_window"]["end_date"] == days[54].isoformat()

            bull_stats = port_by_reg["bull_low_vol"]
            assert bull_stats["session_count"] == 30
            assert bull_stats["episode_count"] == 2
            assert bull_stats["status"] == "ok"
            assert bull_stats["annualized_return"] is not None
            assert bull_stats["excess_sharpe"] is not None
            json.dumps(port_by_reg, allow_nan=False)
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(db_path)
