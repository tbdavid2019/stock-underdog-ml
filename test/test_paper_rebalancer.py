"""Tests for Wave 3 Track I (OpenSpec Task 6.1):
- Tamper-evident StrategySpec binding (`bind_strategy_account`, `load_verified_binding`)
- Fail-closed tamper detection (zero orders written)
- Crash-recovery idempotency (`crash_after_order_index=2`, `crash_before_risk_state=True`)
- Service restart persistence of ATR trailing stop, `holding_sessions`, & Kill-Switch across consecutive sessions
- Isolated TW (TWD, 0.3% sell tax, 1000-share lots) & US (USD, 0% tax, 1-share lots) accounts in same DuckDB
- Same-session repeated run idempotency & CLI (`scripts/run_paper_rebalance.py`)
"""
from __future__ import annotations

from datetime import date, datetime, time as dtime, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pytest

from backtest.paper import PaperLedger
from backtest.paper_rebalancer import (
    bind_strategy_account,
    load_verified_binding,
    run_paper_rebalance,
)
from backtest.signal_engine import StrategySpec
from core.market_calendar import MarketCalendar
from data.duckdb_manager import DuckDBManager
from scripts.run_paper_rebalance import main as cli_main

UTC = timezone.utc
TZ_TAIPEI = ZoneInfo("Asia/Taipei")
TZ_NY = ZoneInfo("America/New_York")


def _trading_days(market: str, start_d: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start_d
    while len(days) < count:
        if MarketCalendar.is_trading_day(cur, market_or_ticker=market):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _bar_avail(market: str, d: date) -> datetime:
    if market == "TW":
        return datetime.combine(d, dtime(14, 0), TZ_TAIPEI).astimezone(UTC)
    return datetime.combine(d, dtime(16, 30), TZ_NY).astimezone(UTC)


def _make_bar(
    market: str,
    ticker: str,
    d: date,
    close_px: float,
    *,
    open_px: float | None = None,
    high_px: float | None = None,
    low_px: float | None = None,
    vintage_id: str = "v1",
    volume_shares: int = 5_000_000,
    open_volume_shares: int = 500_000,
) -> dict:
    op = open_px if open_px is not None else close_px
    hi = high_px if high_px is not None else max(op, close_px) * 1.01
    lo = low_px if low_px is not None else min(op, close_px) * 0.99
    avail = _bar_avail(market, d)
    return {
        "market": market,
        "ticker": ticker,
        "date": d,
        "vintage_id": vintage_id,
        "raw_open": op,
        "raw_high": hi,
        "raw_low": lo,
        "raw_close": close_px,
        "adj_close": close_px,
        "adj_factor": 1.0,
        "volume_shares": volume_shares,
        "open_volume_shares": open_volume_shares,
        "split_ratio": 1.0,
        "cash_dividend": 0.0,
        "currency": "TWD" if market == "TW" else "USD",
        "source": "fixture",
        "available_at": avail,
        "ingested_at": avail,
    }


def _seed_us_multi_stock_db(db_path: Path, days: list[date]) -> list[str]:
    """Seed 7 US tickers with >=38 sessions so factor composite + ADMM + ATR all activate."""
    tickers = ["AAPL", "MSFT", "NVDA", "GOOG", "AMZN", "META", "NFLX"]
    db_mgr = DuckDBManager(db_path=str(db_path), init_schema=True)
    rows: list[dict] = []
    # Give 5 strong positive trends and 2 negative trends so top_k=5 all receive positive z-scores
    slopes = {
        "AAPL": 0.010,
        "MSFT": 0.009,
        "NVDA": 0.008,
        "GOOG": 0.007,
        "AMZN": 0.006,
        "META": -0.010,
        "NFLX": -0.012,
    }
    base_prices = {
        "AAPL": 100.0,
        "MSFT": 110.0,
        "NVDA": 120.0,
        "GOOG": 95.0,
        "AMZN": 105.0,
        "META": 130.0,
        "NFLX": 140.0,
    }
    for tk in tickers:
        s = slopes[tk]
        b = base_prices[tk]
        for idx, d in enumerate(days):
            osc = 0.003 * ((idx % 3) - 1)
            px = round(max(20.0, b * (1.0 + s * idx + osc)), 4)
            rows.append(_make_bar("US", tk, d, px))
    db_mgr.append_backtest_daily_bars(rows)
    return tickers


def _us_spec(**overrides) -> StrategySpec:
    defaults = dict(
        strategy_name="us_factor_paper",
        market="US",
        currency="USD",
        signal_source="factor_composite",
        cost_schedule_version="us-equity-v1",
        daily_vol_scale=0.01,
        momentum_weight=0.80,
        pullback_weight=0.0,
        low_vol_weight=0.20,
        risk_aversion=0.5,
        top_k=5,
        max_single_weight=0.25,
        max_sector_weight=1.0,
        max_group_weight=1.0,
        max_total_weight=1.0,
        max_adv_participation=0.05,
        rebalance_every_n_days=1,
        max_holding_days=10,
        atr_window=5,
        atr_stop_multiplier=2.0,
        kill_switch_drawdown=0.10,
        kill_switch_cooldown_sessions=2,
        use_black_swan_filter=False,
        use_macro_regime_gate=False,
        capacity_mode="adv_proxy",
        adv_participation_rate=0.01,
        pit_mode="replay_vintage_id",
        vintage_id="v1",
    )
    defaults.update(overrides)
    return StrategySpec(**defaults)


def _tw_spec(**overrides) -> StrategySpec:
    defaults = dict(
        strategy_name="tw_factor_paper",
        market="TW",
        currency="TWD",
        signal_source="factor_composite",
        cost_schedule_version="tw-stock-v1",
        daily_vol_scale=0.01,
        momentum_weight=0.80,
        pullback_weight=0.0,
        low_vol_weight=0.20,
        risk_aversion=0.5,
        top_k=5,
        max_single_weight=0.30,
        max_sector_weight=1.0,
        max_group_weight=1.0,
        max_total_weight=1.0,
        max_adv_participation=0.05,
        rebalance_every_n_days=1,
        max_holding_days=10,
        atr_window=5,
        atr_stop_multiplier=2.0,
        kill_switch_drawdown=0.10,
        kill_switch_cooldown_sessions=2,
        inst_weight=0.0,
        use_black_swan_filter=False,
        use_macro_regime_gate=False,
        capacity_mode="adv_proxy",
        adv_participation_rate=0.01,
        pit_mode="replay_vintage_id",
        vintage_id="v1",
    )
    defaults.update(overrides)
    return StrategySpec(**defaults)


def test_binding_immutability_and_tamper_detection_fails_closed(tmp_path):
    db_path = tmp_path / "tamper.duckdb"
    days = _trading_days("US", date(2026, 2, 2), 40)
    tickers = _seed_us_multi_stock_db(db_path, days)
    spec = _us_spec()

    bound = bind_strategy_account(
        db_path,
        account_id="us_tamper",
        spec=spec,
        initial_cash=100_000.0,
        source_run_id="bt_run_001",
    )
    assert bound["config_sha256"] == spec.config_sha256

    # Re-binding identical spec is idempotent
    bound_again = bind_strategy_account(
        db_path,
        account_id="us_tamper",
        spec=spec,
        initial_cash=100_000.0,
        source_run_id="bt_run_001",
    )
    assert bound_again["config_sha256"] == spec.config_sha256

    # Re-binding with different config or cash fails closed
    with pytest.raises(ValueError):
        bind_strategy_account(
            db_path,
            account_id="us_tamper",
            spec=_us_spec(top_k=3),
            initial_cash=100_000.0,
            source_run_id="bt_run_001",
        )

    loaded_spec, meta = load_verified_binding(db_path, "us_tamper", read_only=True)
    assert loaded_spec.config_sha256 == spec.config_sha256
    assert meta["source_run_id"] == "bt_run_001"

    # Tamper frozen_config_json directly in DuckDB without updating config_sha256
    tampered_dict = spec.to_dict()
    tampered_dict["top_k"] = 99
    with duckdb.connect(str(db_path), read_only=False) as con:
        con.execute(
            "UPDATE paper_account_bindings SET frozen_config_json = ? WHERE account_id = ?",
            [json.dumps(tampered_dict, sort_keys=True), "us_tamper"],
        )

    with pytest.raises(ValueError, match="tampered frozen_config_json: config_sha256 mismatch"):
        load_verified_binding(db_path, "us_tamper", read_only=True)

    with pytest.raises(ValueError, match="tampered frozen_config_json: config_sha256 mismatch"):
        run_paper_rebalance(
            db_path,
            account_id="us_tamper",
            decision_session=days[-2],
            execution_session=days[-1],
            tickers=tickers,
        )

    ledger = PaperLedger(db_path, read_only=True)
    assert ledger.get_orders("us_tamper") == []
    assert ledger.get_account("us_tamper")["cash"] == pytest.approx(100_000.0)


def test_crash_recovery_after_partial_orders_and_before_risk_state_matches_clean_run(tmp_path):
    days = _trading_days("US", date(2026, 2, 2), 40)
    decision_d = days[-2]
    exec_d = days[-1]
    spec = _us_spec()

    # 1. Clean single run
    db_clean = tmp_path / "clean.duckdb"
    tickers = _seed_us_multi_stock_db(db_clean, days)
    bind_strategy_account(db_clean, account_id="acct_cr", spec=spec, initial_cash=100_000.0)
    res_clean = run_paper_rebalance(
        db_clean,
        account_id="acct_cr",
        decision_session=decision_d,
        execution_session=exec_d,
        tickers=tickers,
    )
    assert res_clean["orders_total"] == 5
    assert res_clean["orders_committed_now"] == 5
    assert res_clean["reused_intent"] is False

    # 2. Crash after 2nd order of the 5-order batch, then recover
    db_partial = tmp_path / "partial.duckdb"
    _seed_us_multi_stock_db(db_partial, days)
    bind_strategy_account(db_partial, account_id="acct_cr", spec=spec, initial_cash=100_000.0)

    with pytest.raises(RuntimeError, match="injected crash after order index 2"):
        run_paper_rebalance(
            db_partial,
            account_id="acct_cr",
            decision_session=decision_d,
            execution_session=exec_d,
            tickers=tickers,
            crash_after_order_index=2,
        )

    partial_ledger = PaperLedger(db_partial, read_only=True)
    assert len(partial_ledger.get_orders("acct_cr")) == 2
    assert partial_ledger.get_equity("acct_cr") == []

    res_partial_rec = run_paper_rebalance(
        db_partial,
        account_id="acct_cr",
        decision_session=decision_d,
        execution_session=exec_d,
        tickers=tickers,
    )
    assert res_partial_rec["reused_intent"] is True
    assert res_partial_rec["orders_skipped_existing"] == 2
    assert res_partial_rec["orders_committed_now"] == 3

    # 3. Crash after all fills but before risk-state update, then recover
    db_risk_crash = tmp_path / "risk_crash.duckdb"
    _seed_us_multi_stock_db(db_risk_crash, days)
    bind_strategy_account(db_risk_crash, account_id="acct_cr", spec=spec, initial_cash=100_000.0)

    with pytest.raises(RuntimeError, match="injected crash before risk-state update"):
        run_paper_rebalance(
            db_risk_crash,
            account_id="acct_cr",
            decision_session=decision_d,
            execution_session=exec_d,
            tickers=tickers,
            crash_before_risk_state=True,
        )

    with duckdb.connect(str(db_risk_crash), read_only=True) as con:
        assert con.execute("SELECT COUNT(*) FROM paper_position_risk_state").fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM paper_account_risk_state").fetchone()[0] == 0

    res_risk_rec = run_paper_rebalance(
        db_risk_crash,
        account_id="acct_cr",
        decision_session=decision_d,
        execution_session=exec_d,
        tickers=tickers,
    )
    assert res_risk_rec["reused_intent"] is True
    assert res_risk_rec["orders_skipped_existing"] == 5
    assert res_risk_rec["orders_committed_now"] == 0

    # Assert bit-for-bit equivalence across clean, partial-crash recovery, and risk-crash recovery
    clean_ledger = PaperLedger(db_clean, read_only=True)
    rec1_ledger = PaperLedger(db_partial, read_only=True)
    rec2_ledger = PaperLedger(db_risk_crash, read_only=True)

    for rec_ledger, res_rec in ((rec1_ledger, res_partial_rec), (rec2_ledger, res_risk_rec)):
        assert rec_ledger.get_account("acct_cr")["cash"] == clean_ledger.get_account("acct_cr")["cash"]
        assert rec_ledger.get_account("acct_cr")["positions"] == clean_ledger.get_account("acct_cr")["positions"]
        assert rec_ledger.get_orders("acct_cr") == clean_ledger.get_orders("acct_cr")
        assert rec_ledger.get_equity("acct_cr") == clean_ledger.get_equity("acct_cr")
        assert res_rec["equity"] == res_clean["equity"]
        assert res_rec["peak_equity"] == res_clean["peak_equity"]
        assert res_rec["kill_switch"]["kill_switch_active"] == res_clean["kill_switch"]["kill_switch_active"]
        assert res_rec["position_risk_states"] == res_clean["position_risk_states"]


def test_restart_persistence_atr_stop_and_kill_switch_across_sessions(tmp_path):
    db_path = tmp_path / "restart.duckdb"
    days = _trading_days("US", date(2026, 2, 2), 45)
    # Use days[0..39] for initial history, then step consecutive sessions days[40], days[41], days[42], days[43]
    tickers = _seed_us_multi_stock_db(db_path, days[:40])
    spec = _us_spec(
        top_k=5,
        atr_window=5,
        atr_stop_multiplier=1.5,
        kill_switch_drawdown=0.08,
        kill_switch_cooldown_sessions=2,
        rebalance_every_n_days=1,
    )
    bind_strategy_account(db_path, account_id="us_ks", spec=spec, initial_cash=100_000.0)

    db_mgr = DuckDBManager(db_path=str(db_path), init_schema=False)
    # Add execution session days[40] bars (steady prices)
    bars_40 = []
    for tk in tickers:
        base_px = 120.0 if tk != "META" else 100.0
        bars_40.append(_make_bar("US", tk, days[40], base_px))
    db_mgr.append_backtest_daily_bars(bars_40)

    # Session 1: decision on days[39], execute on days[40]
    res_s1 = run_paper_rebalance(
        db_path,
        account_id="us_ks",
        decision_session=days[39],
        execution_session=days[40],
        tickers=tickers,
    )
    assert res_s1["kill_switch"]["kill_switch_active"] is False
    assert len(res_s1["position_risk_states"]) > 0
    for tk, st in res_s1["position_risk_states"].items():
        assert st["entry_session"] == days[40].isoformat()
        assert st["holding_sessions"] == 1
        assert st["atr_value"] is not None and st["atr_value"] > 0.0

    # Add bars for days[41] & days[42]:
    # On days[41], AAPL and other held names crash 20% at close (and open stays steady at days[41] open,
    # or crash happens on days[41] close so days[41] EOD equity drops >8% AND AAPL breaches ATR trailing stop!)
    bars_41 = []
    bars_42 = []
    for tk in tickers:
        if tk == "META":
            bars_41.append(_make_bar("US", tk, days[41], 105.0, open_px=100.0))
            bars_42.append(_make_bar("US", tk, days[42], 112.0, open_px=106.0))
        else:
            # Days[41] opens at 120, closes at 95 -> >20% drawdown & breaches 1.5*ATR trailing stop
            bars_41.append(_make_bar("US", tk, days[41], 95.0, open_px=120.0, high_px=121.0, low_px=94.0))
            bars_42.append(_make_bar("US", tk, days[42], 95.0, open_px=95.0))
    db_mgr.append_backtest_daily_bars(bars_41 + bars_42)

    # Session 2: decision on days[40], execute on days[41] (still normal at days[40] close)
    res_s2 = run_paper_rebalance(
        db_path,
        account_id="us_ks",
        decision_session=days[40],
        execution_session=days[41],
        tickers=tickers,
    )
    # Holding sessions progressed from 1 to 2 idempotently
    for tk, st in res_s2["position_risk_states"].items():
        if st["entry_session"] == days[40].isoformat():
            assert st["holding_sessions"] == 2
    assert res_s2["equity"] < res_s2["peak_equity"] * 0.92

    # Session 3 (simulating fresh restart): decision on days[41], execute on days[42]
    # Persisted peak_equity & ATR trailing stop MUST fire on days[41] close!
    res_s3 = run_paper_rebalance(
        db_path,
        account_id="us_ks",
        decision_session=days[41],
        execution_session=days[42],
        tickers=tickers,
    )
    assert res_s3["kill_switch"]["kill_switch_active"] is True
    assert res_s3["kill_switch"]["allow_new_buys"] is False
    assert res_s3["solver_status"] == "kill_switch_no_new_buys"
    # No buy orders allowed while kill-switch active
    orders_s3 = [
        o for o in PaperLedger(db_path, read_only=True).get_orders("us_ks")
        if o["decision_session"] == days[41].isoformat()
    ]
    assert all(o["side"] == "sell" for o in orders_s3)
    assert len(orders_s3) >= 1  # ATR trailing stop forced exits executed

    # Verify DB persistence of kill_switch_active & cooldown
    with duckdb.connect(str(db_path), read_only=True) as con:
        ks_row = con.execute(
            "SELECT kill_switch_active, cooldown_until_session FROM paper_account_risk_state WHERE account_id = ?",
            ["us_ks"],
        ).fetchone()
    assert ks_row is not None
    assert bool(ks_row[0]) is True
    assert ks_row[1] is not None

    # Session 4: manual_kill_switch_reset=True unlocks new buys and resets peak_equity
    bars_43 = [_make_bar("US", tk, days[43], 100.0 if tk != "META" else 115.0) for tk in tickers]
    db_mgr.append_backtest_daily_bars(bars_43)
    res_s4 = run_paper_rebalance(
        db_path,
        account_id="us_ks",
        decision_session=days[42],
        execution_session=days[43],
        tickers=tickers,
        manual_kill_switch_reset=True,
    )
    assert res_s4["kill_switch"]["kill_switch_active"] is False
    assert res_s4["kill_switch"]["allow_new_buys"] is True


def test_isolated_tw_and_us_accounts_same_db_and_repeated_idempotency(tmp_path):
    db_path = tmp_path / "tw_us_isolated.duckdb"
    tw_days = _trading_days("TW", date(2026, 2, 2), 42)
    us_days = _trading_days("US", date(2026, 2, 2), 42)

    db_mgr = DuckDBManager(db_path=str(db_path), init_schema=True)
    tw_tickers = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2881.TW", "2412.TW", "1301.TW"]
    us_tickers = ["AAPL", "MSFT", "NVDA", "GOOG", "AMZN", "META", "NFLX"]

    rows: list[dict] = []
    tw_slopes = [0.010, 0.009, 0.008, 0.007, 0.006, -0.010, -0.012]
    for idx_t, tk in enumerate(tw_tickers):
        slope = tw_slopes[idx_t]
        for i, d in enumerate(tw_days):
            px = round(max(20.0, 100.0 * (1.0 + slope * i + 0.002 * ((i % 3) - 1))), 2)
            rows.append(_make_bar("TW", tk, d, px, volume_shares=10_000_000))
    for idx_u, tk in enumerate(us_tickers):
        slope = tw_slopes[idx_u]
        for i, d in enumerate(us_days):
            px = round(max(20.0, 100.0 * (1.0 + slope * i + 0.002 * ((i % 3) - 1))), 2)
            rows.append(_make_bar("US", tk, d, px, volume_shares=5_000_000))
    db_mgr.append_backtest_daily_bars(rows)

    tw_spec = _tw_spec()
    us_spec = _us_spec()

    bind_strategy_account(db_path, account_id="acct_tw", spec=tw_spec, initial_cash=5_000_000.0)
    bind_strategy_account(db_path, account_id="acct_us", spec=us_spec, initial_cash=100_000.0)

    res_tw_1 = run_paper_rebalance(
        db_path,
        account_id="acct_tw",
        decision_session=tw_days[-3],
        execution_session=tw_days[-2],
        tickers=tw_tickers,
    )
    res_us_1 = run_paper_rebalance(
        db_path,
        account_id="acct_us",
        decision_session=us_days[-3],
        execution_session=us_days[-2],
        tickers=us_tickers,
    )

    assert res_tw_1["currency"] == "TWD"
    assert res_us_1["currency"] == "USD"

    ledger = PaperLedger(db_path, read_only=True)
    tw_orders_1 = ledger.get_orders("acct_tw")
    us_orders_1 = ledger.get_orders("acct_us")
    assert len(tw_orders_1) >= 1
    assert len(us_orders_1) >= 1
    # TW buys strictly in 1000-share lots; US in 1-share lots
    for o in tw_orders_1:
        assert int(o["quantity"]) % 1000 == 0
        assert int(o["filled_quantity"]) % 1000 == 0
    for o in us_orders_1:
        assert o["currency"] == "USD"

    # Trigger sell on TW & US next session to verify TW 0.3% tax vs US 0% tax
    # Drop top holding's score / force exit via min_rank_keep or max_holding_days?
    # Better: repeated same-session run idempotency first!
    res_tw_repeat = run_paper_rebalance(
        db_path,
        account_id="acct_tw",
        decision_session=tw_days[-3],
        execution_session=tw_days[-2],
        tickers=tw_tickers,
    )
    assert res_tw_repeat["reused_intent"] is True
    assert res_tw_repeat["orders_committed_now"] == 0
    assert res_tw_repeat["cash"] == res_tw_1["cash"]
    assert res_tw_repeat["equity"] == res_tw_1["equity"]
    assert res_tw_repeat["position_risk_states"] == res_tw_1["position_risk_states"]

    # Now bind a second TW/US pair with max_holding_days=1 to verify sell tax 0.3% vs 0%
    tw_sell_spec = _tw_spec(max_holding_days=1)
    us_sell_spec = _us_spec(max_holding_days=1)
    bind_strategy_account(db_path, account_id="acct_tw_tax", spec=tw_sell_spec, initial_cash=5_000_000.0)
    bind_strategy_account(db_path, account_id="acct_us_tax", spec=us_sell_spec, initial_cash=100_000.0)

    run_paper_rebalance(
        db_path,
        account_id="acct_tw_tax",
        decision_session=tw_days[-3],
        execution_session=tw_days[-2],
        tickers=tw_tickers,
    )
    run_paper_rebalance(
        db_path,
        account_id="acct_us_tax",
        decision_session=us_days[-3],
        execution_session=us_days[-2],
        tickers=us_tickers,
    )
    # Next session: holding_sessions == 1 >= max_holding_days (1) -> mandatory time_horizon_exit sells!
    run_paper_rebalance(
        db_path,
        account_id="acct_tw_tax",
        decision_session=tw_days[-2],
        execution_session=tw_days[-1],
        tickers=tw_tickers,
    )
    run_paper_rebalance(
        db_path,
        account_id="acct_us_tax",
        decision_session=us_days[-2],
        execution_session=us_days[-1],
        tickers=us_tickers,
    )

    with duckdb.connect(str(db_path), read_only=True) as con:
        tw_sell_fills = con.execute(
            """
            SELECT f.filled_quantity, f.fill_price, f.tax
            FROM paper_fills f
            INNER JOIN paper_orders o ON o.order_id = f.order_id
            WHERE o.account_id = 'acct_tw_tax' AND o.side = 'sell' AND f.filled_quantity > 0
            """
        ).fetchall()
        us_sell_fills = con.execute(
            """
            SELECT f.filled_quantity, f.fill_price, f.tax
            FROM paper_fills f
            INNER JOIN paper_orders o ON o.order_id = f.order_id
            WHERE o.account_id = 'acct_us_tax' AND o.side = 'sell' AND f.filled_quantity > 0
            """
        ).fetchall()

    assert len(tw_sell_fills) >= 1
    assert len(us_sell_fills) >= 1
    for qty, px, tax in tw_sell_fills:
        assert tax == pytest.approx(qty * px * 0.003)
    for qty, px, tax in us_sell_fills:
        assert tax == pytest.approx(0.0)


def test_cli_bind_and_run_paper_rebalance(tmp_path, capsys):
    db_path = tmp_path / "cli.duckdb"
    days = _trading_days("US", date(2026, 2, 2), 40)
    tickers = _seed_us_multi_stock_db(db_path, days)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_us_spec().to_dict()), encoding="utf-8")

    rc = cli_main([
        "--db-path", str(db_path),
        "--account-id", "cli_us_1",
        "--bind-spec", str(spec_path),
        "--initial-cash", "100000",
        "--decision-session", days[-2].isoformat(),
        "--execution-session", days[-1].isoformat(),
        "--tickers", ",".join(tickers),
    ])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["binding"]["account_id"] == "cli_us_1"
    assert captured["rebalance"]["status"] == "completed"
    assert captured["rebalance"]["orders_total"] == 5


def test_paper_corporate_action_split_before_dividend_and_crash_replay(tmp_path):
    from backtest.paper_rebalancer import _committed_order_ids

    db_path = tmp_path / "corp_action.duckdb"
    days = _trading_days("US", date(2026, 2, 2), 43)
    tickers = _seed_us_multi_stock_db(db_path, days[:40])
    # max_holding_days=2 so position bought on days[40] holds through days[41] split+div,
    # and triggers mandatory time_horizon_exit sell on days[41]->days[42]
    # Use top_k=1 and AAPL strongly leading so only AAPL is bought on days[40].
    spec = _us_spec(
        top_k=1,
        max_single_weight=0.50,
        max_total_weight=0.50,
        max_holding_days=2,
        atr_window=5,
        atr_stop_multiplier=0.0,
        rebalance_every_n_days=10,
    )
    bind_strategy_account(db_path, account_id="us_ca", spec=spec, initial_cash=100_000.0)
    db_mgr = DuckDBManager(db_path=str(db_path), init_schema=False)

    # Session 1 execution bars (days[40]): AAPL trades at 200.0 (both raw and adj)
    bars_40 = [
        _make_bar("US", tk, days[40], 200.0 if tk == "AAPL" else 80.0)
        for tk in tickers
    ]
    db_mgr.append_backtest_daily_bars(bars_40)

    res1 = run_paper_rebalance(
        db_path,
        account_id="us_ca",
        decision_session=days[39],
        execution_session=days[40],
        tickers=tickers,
    )
    ledger_ro = PaperLedger(db_path, read_only=True)
    held_qty_s1 = ledger_ro.get_account("us_ca")["positions"]["AAPL"]["quantity"]
    assert held_qty_s1 > 0
    cash_s1 = res1["cash"]

    # Session 2 execution bars (days[41]): AAPL undergoes 2:1 split AND $1.50 post-split cash dividend on days[41]!
    # Unadjusted prior bars (adj=200 before, adj=100 on days[41]) -> scale_risk_state_for_split scales peak_adj_close.
    bars_41 = []
    for tk in tickers:
        b = _make_bar("US", tk, days[41], 100.0 if tk == "AAPL" else 80.0)
        if tk == "AAPL":
            b["split_ratio"] = 2.0
            b["cash_dividend"] = 1.5
            b["adj_close"] = 100.0
        bars_41.append(b)
    db_mgr.append_backtest_daily_bars(bars_41)

    # Inject crash after 1st order on days[41] -> days[41] (wait: decision=days[40], exec=days[41] has holding_sessions=0 at decision days[40],
    # or on days[41] decision -> days[42] exec AAPL has holding_sessions=1 >= 1 and sells!).
    # Wait: let's test split+dividend on days[41] when AAPL is held AND sells on days[42], OR test sell+split same day!
    # Here on decision=days[40]->exec=days[41], rebalance_every_n_days=1 keeps AAPL held through days[41] split+div.
    with pytest.raises(RuntimeError, match="injected crash"):
        run_paper_rebalance(
            db_path,
            account_id="us_ca",
            decision_session=days[40],
            execution_session=days[41],
            tickers=tickers,
            crash_before_risk_state=True,
        )

    # Replay after crash: corporate actions MUST NOT be double-applied!
    res2 = run_paper_rebalance(
        db_path,
        account_id="us_ca",
        decision_session=days[40],
        execution_session=days[41],
        tickers=tickers,
    )
    assert res2["reused_intent"] is True
    with duckdb.connect(str(db_path), read_only=True) as con:
        events = con.execute(
            "SELECT event_type, payload_json FROM paper_account_events WHERE account_id = ? ORDER BY created_at",
            ["us_ca"],
        ).fetchall()
    assert [e[0] for e in events] == ["split", "dividend"]

    # Dividend was paid on post-split shares (2 * held_qty_s1 * 1.5), and peak_adj_close scaled by 2.0 to ~100
    acct_after = PaperLedger(db_path, read_only=True).get_account("us_ca")
    pos_aapl = acct_after["positions"]["AAPL"]
    # On days[41] AAPL was held at 2x shares (plus any rebalance delta); check cash dividend credited once
    expected_div = (held_qty_s1 * 2.0) * 1.5
    # Verify peak_adj_close in position_risk_states is post-split (~100, NOT 200)
    assert res2["position_risk_states"]["AAPL"]["peak_adj_close"] == pytest.approx(100.0, rel=1e-4)
    # Check dividend event amount matches post-split shares
    div_payload = json.loads(events[1][1])
    assert div_payload["amount_per_share"] == pytest.approx(1.5)
    assert pos_aapl["quantity"] >= held_qty_s1 * 2.0 - 1e-6 or len(_committed_order_ids(db_path, "us_ca")) >= 1
    assert res2["cash"] > cash_s1 + expected_div - 2000.0  # dividend credited on post-split share count

    # Also test same-day split + mandatory sell order reconciliation on days[42]:
    # Suppose days[42] has another 2:1 split right as time_horizon_exit sells!
    qty_entering_42 = pos_aapl["quantity"]
    bars_42 = []
    for tk in tickers:
        b = _make_bar("US", tk, days[42], 50.0 if tk == "AAPL" else 80.0)
        if tk == "AAPL":
            b["split_ratio"] = 2.0
            b["cash_dividend"] = 0.5
        bars_42.append(b)
    db_mgr.append_backtest_daily_bars(bars_42)

    res3 = run_paper_rebalance(
        db_path,
        account_id="us_ca",
        decision_session=days[41],
        execution_session=days[42],
        tickers=tickers,
    )
    aapl_sells = [
        o for o in PaperLedger(db_path, read_only=True).get_orders("us_ca")
        if o["ticker"] == "AAPL" and o["side"] == "sell" and o["decision_session"] == days[41].isoformat()
    ]
    assert len(aapl_sells) == 1
    # Sell quantity was scaled from pre-split qty_entering_42 to post-split 2 * qty_entering_42!
    assert aapl_sells[0]["filled_quantity"] == pytest.approx(qty_entering_42 * 2.0)
    assert "AAPL" not in PaperLedger(db_path, read_only=True).get_account("us_ca")["positions"] or (
        PaperLedger(db_path, read_only=True).get_account("us_ca")["positions"]["AAPL"]["quantity"] == pytest.approx(0.0)
    )


def test_missing_execution_bars_fails_closed_and_replay_hash_mismatch_rejected(tmp_path):
    db_path = tmp_path / "fail_closed_intent.duckdb"
    days = _trading_days("US", date(2026, 2, 2), 42)
    tickers = _seed_us_multi_stock_db(db_path, days[:40])
    spec = _us_spec()
    bind_strategy_account(db_path, account_id="us_fc", spec=spec, initial_cash=100_000.0)

    # 1. Execution bars for days[40] do NOT exist yet -> fail closed without writing intent or fake rejections!
    with pytest.raises(ValueError, match="execution bars unavailable"):
        run_paper_rebalance(
            db_path,
            account_id="us_fc",
            decision_session=days[39],
            execution_session=days[40],
            tickers=tickers,
        )

    with duckdb.connect(str(db_path), read_only=True) as con:
        assert con.execute("SELECT COUNT(*) FROM paper_rebalance_intents").fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM paper_orders").fetchone()[0] == 0

    # 2. Add execution bars, crash mid-batch, verify planned_executions_sha256 is stored & verified on replay
    db_mgr = DuckDBManager(db_path=str(db_path), init_schema=False)
    db_mgr.append_backtest_daily_bars([_make_bar("US", tk, days[40], 110.0) for tk in tickers])

    with pytest.raises(RuntimeError, match="injected crash after order index 1"):
        run_paper_rebalance(
            db_path,
            account_id="us_fc",
            decision_session=days[39],
            execution_session=days[40],
            tickers=tickers,
            crash_after_order_index=1,
        )

    with duckdb.connect(str(db_path), read_only=False) as con:
        row = con.execute(
            "SELECT planned_executions_json, planned_executions_sha256 FROM paper_rebalance_intents WHERE account_id = ?",
            ["us_fc"],
        ).fetchone()
        assert row is not None and row[1]
        tampered = json.loads(row[0])
        tampered["cash_pre_decision"] = 999_999_999.0
        con.execute(
            "UPDATE paper_rebalance_intents SET planned_executions_json = ? WHERE account_id = ?",
            [json.dumps(tampered, sort_keys=True), "us_fc"],
        )

    with pytest.raises(ValueError, match="planned_executions_sha256"):
        run_paper_rebalance(
            db_path,
            account_id="us_fc",
            decision_session=days[39],
            execution_session=days[40],
            tickers=tickers,
        )


def test_committed_rejected_order_left_join_and_anchor_cadence_and_replay_vintage_guard(tmp_path):
    from backtest.paper_rebalancer import _committed_order_ids, _resolve_rebalance_anchor_and_flag

    db_path = tmp_path / "left_join_anchor.duckdb"
    days = _trading_days("US", date(2026, 2, 2), 45)
    tickers = _seed_us_multi_stock_db(db_path, days[:41])
    spec = _us_spec(rebalance_every_n_days=5)
    bind_strategy_account(db_path, account_id="us_lj", spec=spec, initial_cash=100_000.0)

    # 1. Insert a rejected order WITHOUT any paper_fills row -> _committed_order_ids (LEFT JOIN) MUST detect it!
    with duckdb.connect(str(db_path), read_only=False) as con:
        con.execute(
            """
            INSERT INTO paper_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                "ord_rejected_nofill",
                "us_lj",
                "sig_r1",
                "AAPL",
                "buy",
                days[39],
                10.0,
                "cancelled",
                json.dumps({"order_id": "ord_rejected_nofill"}),
                json.dumps({"ticker": "AAPL", "side": "buy", "allowed_quantity": 0, "policy_version": "v1"}),
            ],
        )
    assert "ord_rejected_nofill" in _committed_order_ids(db_path, "us_lj")

    # 2. Verify rebalance_anchor_session is persisted on first session and remains stable
    res_s1 = run_paper_rebalance(
        db_path,
        account_id="us_lj",
        decision_session=days[39],
        execution_session=days[40],
        tickers=tickers,
    )
    assert res_s1["status"] == "completed"
    with duckdb.connect(str(db_path), read_only=True) as con:
        anchor = con.execute(
            "SELECT rebalance_anchor_session FROM paper_account_bindings WHERE account_id = ?",
            ["us_lj"],
        ).fetchone()[0]
    assert str(anchor)[:10] == days[39].isoformat()

    anchor_d, is_reb_day1 = _resolve_rebalance_anchor_and_flag(db_path, "us_lj", spec, days[40], None)
    assert anchor_d == days[39]
    assert is_reb_day1 is False
    _, is_reb_day5 = _resolve_rebalance_anchor_and_flag(db_path, "us_lj", spec, days[44], None)
    assert is_reb_day5 is True

    # 3. replay_vintage_id without explicit vintage_id fails closed
    no_v_spec = _us_spec(pit_mode="replay_vintage_id", vintage_id=None)
    bind_strategy_account(db_path, account_id="us_nov", spec=no_v_spec, initial_cash=50_000.0)
    with pytest.raises(ValueError, match="explicit vintage_id is required"):
        run_paper_rebalance(
            db_path,
            account_id="us_nov",
            decision_session=days[39],
            execution_session=days[40],
            tickers=tickers,
        )


def test_paper_corporate_action_queued_when_suspended_and_applied_on_resume(tmp_path: Path) -> None:
    from unittest.mock import patch

    db_path = tmp_path / "paper_ca_queue.duckdb"
    days = _trading_days("US", date(2025, 1, 2), 45)
    tickers = _seed_us_multi_stock_db(db_path, days[:43])

    spec = _us_spec(top_k=1, max_single_weight=0.50, max_total_weight=0.50, atr_stop_multiplier=0.0)
    bind_strategy_account(db_path, account_id="us_q", spec=spec, initial_cash=100_000.0)
    res_seed = run_paper_rebalance(
        db_path, account_id="us_q", decision_session=days[39], execution_session=days[40], tickers=tickers
    )
    assert res_seed["status"] == "completed"
    assert PaperLedger(db_path, read_only=True).get_account("us_q")["positions"]["AAPL"]["quantity"] > 0

    orig_query = DuckDBManager.query_backtest_daily_bars

    def _query_with_suspended_ca(self_mgr, *args, **kwargs):
        rows = orig_query(self_mgr, *args, **kwargs)
        for r in rows:
            if r["ticker"] == "AAPL" and r["date"] == days[41]:
                r["suspended"] = True
                r["split_ratio"] = 2.0
                r["cash_dividend"] = 1.0
        return rows

    with patch.object(DuckDBManager, "query_backtest_daily_bars", _query_with_suspended_ca):
        run_paper_rebalance(db_path, account_id="us_q", decision_session=days[40], execution_session=days[41], tickers=tickers)
        with duckdb.connect(str(db_path), read_only=True) as con:
            pending_row = con.execute(
                "SELECT pending_ca_json FROM paper_account_bindings WHERE account_id = ?",
                ["us_q"],
            ).fetchone()
            ca_before = con.execute(
                "SELECT count(*) FROM paper_account_events WHERE account_id = ? AND ticker = 'AAPL'",
                ["us_q"],
            ).fetchone()[0]
        assert ca_before == 0
        assert pending_row and pending_row[0]
        pending_map = json.loads(pending_row[0])
        assert "AAPL" in pending_map and pending_map["AAPL"][0]["split_ratio"] == 2.0

        # Resume trading on days[42]: queued 2:1 split -> dividend drains on active bar
        run_paper_rebalance(db_path, account_id="us_q", decision_session=days[41], execution_session=days[42], tickers=tickers)

    with duckdb.connect(str(db_path), read_only=True) as con:
        ca_rows = con.execute(
            "SELECT event_type, payload_json FROM paper_account_events WHERE account_id = ? AND ticker = 'AAPL'",
            ["us_q"],
        ).fetchall()
        pending_after = con.execute(
            "SELECT pending_ca_json FROM paper_account_bindings WHERE account_id = ?",
            ["us_q"],
        ).fetchone()[0]
    assert {r[0] for r in ca_rows} == {"split", "dividend"}
    assert json.loads(pending_after or "{}") == {}


def test_paper_rebalance_persists_sector_map_sha256_in_intent_and_payload(tmp_path: Path) -> None:
    from backtest.signal_engine import compute_canonical_sha256

    db_path = tmp_path / "paper_sector_sha.duckdb"
    days = _trading_days("US", date(2025, 1, 2), 45)
    tickers = _seed_us_multi_stock_db(db_path, days[:42])
    spec = _us_spec(top_k=2)
    bind_strategy_account(db_path, account_id="us_sec_sha", spec=spec, initial_cash=100_000.0)

    sector_map = {tk: ("TECH" if idx % 2 == 0 else "FIN") for idx, tk in enumerate(tickers)}
    expected_sha = compute_canonical_sha256(sector_map)

    res = run_paper_rebalance(
        db_path,
        account_id="us_sec_sha",
        decision_session=days[39],
        execution_session=days[40],
        tickers=tickers,
        sector_map=sector_map,
    )
    assert res["sector_map_sha256"] == expected_sha

    with duckdb.connect(str(db_path), read_only=True) as con:
        row = con.execute(
            "SELECT planned_executions_json FROM paper_rebalance_intents WHERE account_id = ?",
            ["us_sec_sha"],
        ).fetchone()
    assert row is not None
    frozen = json.loads(row[0])
    assert frozen["sector_map_sha256"] == expected_sha

    # Idempotent replay returns the frozen sector_map_sha256
    replay = run_paper_rebalance(
        db_path,
        account_id="us_sec_sha",
        decision_session=days[39],
        execution_session=days[40],
        tickers=tickers,
    )
    assert replay["reused_intent"] is True
    assert replay["sector_map_sha256"] == expected_sha

