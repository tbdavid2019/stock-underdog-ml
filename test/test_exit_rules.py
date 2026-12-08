from datetime import date, datetime, timedelta, timezone

import pytest

from backtest.exit_rules import (
    ExitPolicy,
    MOPS_BLACK_SWAN_CLAUSES,
    SEC_8K_BLACK_SWAN_ITEMS,
    apply_exit_policy_to_risk_policy,
    compute_holding_sessions,
    compute_wilder_atr,
    evaluate_portfolio_kill_switch,
    evaluate_position_exits,
    is_black_swan_event,
    reconcile_position_exit_execution,
    scale_risk_state_for_split,
)
from backtest.risk import RiskPolicy


def _make_bars(days, highs, lows, closes, *, use_raw_and_factor=False, factor=1.0):
    bars = []
    for d, h, l, c in zip(days, highs, lows, closes):
        if use_raw_and_factor:
            bars.append({
                "date": d,
                "raw_high": h / factor,
                "raw_low": l / factor,
                "raw_close": c / factor,
                "adj_close": c,
                "adj_factor": factor,
            })
        else:
            bars.append({
                "date": d,
                "adj_high": h,
                "adj_low": l,
                "adj_close": c,
            })
    return bars


def test_exit_policy_validation_and_risk_override():
    policy = ExitPolicy(
        max_holding_days=0,
        min_rank_keep=0,
        atr_window=0,
        atr_stop_multiplier=0.0,
        kill_switch_drawdown=0.0,
        kill_switch_cooldown_sessions=0,
    )
    assert policy.kill_switch_drawdown == 0.0

    for bad_kwargs in (
        {"max_holding_days": -1},
        {"max_holding_days": True},
        {"min_rank_keep": -1},
        {"atr_window": -1},
        {"atr_stop_multiplier": -0.1},
        {"atr_stop_multiplier": float("nan")},
        {"kill_switch_drawdown": -0.01},
        {"kill_switch_drawdown": 1.01},
        {"kill_switch_drawdown": float("inf")},
        {"kill_switch_cooldown_sessions": -1},
    ):
        with pytest.raises(ValueError):
            ExitPolicy(**bad_kwargs)

    rp = RiskPolicy(max_drawdown=0.25)
    ep = ExitPolicy(kill_switch_drawdown=0.12)
    merged = apply_exit_policy_to_risk_policy(ep, rp)
    assert merged.max_drawdown == pytest.approx(0.12)


def test_compute_wilder_atr_exact_and_strictly_pre_decision():
    days = [(date(2026, 1, 1) + timedelta(days=i)).isoformat() for i in range(6)]
    # 5 bars before decision day 2026-01-06; day 5 (2026-01-06) has huge spike that MUST be ignored
    highs = [102.0, 104.0, 105.0, 107.0, 106.0, 500.0]
    lows = [98.0, 100.0, 101.0, 102.0, 103.0, 50.0]
    closes = [100.0, 103.0, 102.0, 106.0, 104.0, 200.0]
    bars = _make_bars(days, highs, lows, closes, use_raw_and_factor=True, factor=1.2)

    # TRs for bars 1..4:
    # bar1: max(4, |104-100|, |100-100|) = 4
    # bar2: max(4, |105-103|, |101-103|) = 4
    # bar3: max(5, |107-102|, |102-102|) = 5
    # bar4: max(3, |106-106|, |103-106|) = 3
    # For window=3: init=(4+4+5)/3 = 13/3, step=(13/3 * 2 + 3)/3 = 35/9
    atr = compute_wilder_atr(bars, window=3, decision_session="2026-01-06")
    assert atr == pytest.approx(35.0 / 9.0)

    # Insufficient bars -> None (window=5 needs 5 TRs = 6 bars before decision)
    assert compute_wilder_atr(bars, window=5, decision_session="2026-01-06") is None
    assert compute_wilder_atr(bars, window=0, decision_session="2026-01-06") is None


def test_atr_trailing_stop_never_uses_intraday_t_high():
    sessions = [(date(2026, 1, 1) + timedelta(days=i)).isoformat() for i in range(6)]
    # Bars 0..4 have steady prices around 100, ATR(3) = 2.0
    # Bar 5 (decision_session) has intraday high = 150.0 which MUST NOT update peak_adj_close on session 5!
    bars_at_5 = _make_bars(
        sessions,
        highs=[101.0, 101.0, 101.0, 101.0, 101.0, 150.0],
        lows=[99.0, 99.0, 99.0, 99.0, 99.0, 90.0],
        closes=[100.0, 100.0, 100.0, 100.0, 100.0, 95.0],
    )
    policy = ExitPolicy(max_holding_days=20, atr_window=3, atr_stop_multiplier=2.0)
    states = {"AAPL": {"entry_session": sessions[1], "peak_adj_close": 100.0}}

    res = evaluate_position_exits(
        states,
        policy,
        decision_session=sessions[5],
        trading_sessions=sessions,
        adj_bars_by_ticker={"AAPL": bars_at_5},
    )
    # peak remains 100.0 (from t-1 close), stop = 100 - 2*2 = 96.0, prev close = 100.0 -> HOLD
    assert "AAPL" not in res["forced_zero_tickers"]
    assert res["decisions"]["AAPL"]["peak_adj_close"] == pytest.approx(100.0)
    assert res["decisions"]["AAPL"]["stop_price"] == pytest.approx(96.0)

    # On session 6 with a clean drop on session 5 (close=91.0 <= stop_price=91.33), triggers atr_trailing_stop
    sessions.append("2026-01-07")
    bars_drop = _make_bars(
        sessions[:6],
        highs=[101.0, 101.0, 101.0, 101.0, 101.0, 98.0],
        lows=[99.0, 99.0, 99.0, 99.0, 99.0, 91.0],
        closes=[100.0, 100.0, 100.0, 100.0, 100.0, 91.0],
    )
    res_next = evaluate_position_exits(
        res["updated_states"],
        policy,
        decision_session=sessions[6],
        trading_sessions=sessions,
        adj_bars_by_ticker={"AAPL": bars_drop},
    )
    assert "AAPL" in res_next["forced_zero_tickers"]
    assert "atr_trailing_stop" in res_next["exits"]["AAPL"]["reasons"]


def test_missing_signal_never_triggers_alpha_decay_exit():
    policy = ExitPolicy(max_holding_days=30, min_rank_keep=10, atr_window=14, atr_stop_multiplier=2.5)
    states = {
        "MISS_NONE": {"entry_session": "2026-01-02", "peak_adj_close": 100.0},
        "MISS_ABSENT": {"entry_session": "2026-01-02", "peak_adj_close": 100.0},
        "DECAYED": {"entry_session": "2026-01-02", "peak_adj_close": 100.0},
        "KEPT": {"entry_session": "2026-01-02", "peak_adj_close": 100.0},
    }
    ranks = {"MISS_NONE": None, "DECAYED": 15, "KEPT": 5}
    res = evaluate_position_exits(
        states,
        policy,
        decision_session="2026-01-05",
        prev_adj_closes={"MISS_NONE": 100.0, "MISS_ABSENT": 100.0, "DECAYED": 100.0, "KEPT": 100.0},
        ranks=ranks,
    )
    assert res["forced_zero_tickers"] == {"DECAYED"}
    assert "alpha_decay_exit" in res["exits"]["DECAYED"]["reasons"]
    assert set(res["missing_signal_tickers"]) == {"MISS_ABSENT", "MISS_NONE"}
    assert res["notices"]["MISS_NONE"] == ["missing_signal_held"]
    assert res["notices"]["MISS_ABSENT"] == ["missing_signal_held"]
    assert "KEPT" not in res["notices"]


def test_time_horizon_idempotent_and_excludes_suspended_days():
    sessions = [f"2026-01-{d:02d}" for d in range(5, 16)]  # 11 days: Jan 5..15
    suspended = ["2026-01-07", "2026-01-08"]
    # Entry Jan 5, decision Jan 10 -> [5,6,7,8,9] minus [7,8] = 3 sessions
    h1 = compute_holding_sessions("2026-01-05", "2026-01-10", sessions, suspended_sessions=suspended)
    h2 = compute_holding_sessions("2026-01-05", "2026-01-10", sessions, suspended_sessions=suspended)
    assert h1 == h2 == 3

    policy = ExitPolicy(max_holding_days=5, atr_stop_multiplier=0.0)
    states = {"2330.TW": {"entry_session": "2026-01-05", "peak_adj_close": 100.0}}
    # At Jan 12: [5,6,7,8,9,10,11] minus [7,8] = 5 sessions -> exits!
    res = evaluate_position_exits(
        states,
        policy,
        decision_session="2026-01-12",
        trading_sessions=sessions,
        suspended_sessions_by_ticker={"2330.TW": suspended},
    )
    assert "2330.TW" in res["forced_zero_tickers"]
    assert "time_horizon_exit" in res["exits"]["2330.TW"]["reasons"]


def test_black_swan_whitelist_and_pending_mandatory_exit_reschedule():
    decision_at = "2026-01-10T10:00:00+00:00"
    assert SEC_8K_BLACK_SWAN_ITEMS == frozenset({"1.03", "3.01", "4.02"})
    assert "TWSE_ART4_C32" in MOPS_BLACK_SWAN_CLAUSES

    events = [
        {"ticker": "BAD8K", "item_code": "4.02", "available_at": "2026-01-10T09:00:00+00:00"},
        {"ticker": "OK8K", "item_code": "9.01", "available_at": "2026-01-10T09:00:00+00:00"},
        {"ticker": "FUTURE8K", "item_code": "1.03", "available_at": "2026-01-10T11:00:00+00:00"},
        {"ticker": "BADMOPS", "clause_code": "TWSE_ART4_C35", "available_at": "2026-01-10T08:00:00+00:00"},
        {"ticker": "OKMOPS", "clause_code": "TWSE_ART4_C99", "available_at": "2026-01-10T08:00:00+00:00"},
    ]
    assert is_black_swan_event(events[0], decision_at=decision_at) is True
    assert is_black_swan_event(events[1], decision_at=decision_at) is False
    assert is_black_swan_event(events[2], decision_at=decision_at) is False

    policy = ExitPolicy(max_holding_days=30, atr_stop_multiplier=0.0)
    states = {tk: {"entry_session": "2026-01-05", "peak_adj_close": 50.0} for tk in ("BAD8K", "OK8K", "FUTURE8K", "BADMOPS", "OKMOPS")}
    res = evaluate_position_exits(
        states,
        policy,
        decision_session="2026-01-10",
        black_swan_events=events,
        decision_at=decision_at,
    )
    assert res["forced_zero_tickers"] == {"BAD8K", "BADMOPS"}

    # Simulate limit_locked reject on BADMOPS exit order -> pending_mandatory_exit preserved
    failed_exec = {"status": "rejected", "reason": "limit_locked", "cancelled_quantity": 1000}
    carried_state = reconcile_position_exit_execution(
        res["updated_states"]["BADMOPS"],
        failed_exec,
        exit_reason="black_swan_exit",
    )
    assert carried_state["pending_mandatory_exit"] is True

    # Next session without new black_swan_events still forces BADMOPS to zero!
    res_next = evaluate_position_exits(
        {"BADMOPS": carried_state},
        policy,
        decision_session="2026-01-11",
    )
    assert "BADMOPS" in res_next["forced_zero_tickers"]
    assert "black_swan_exit" in res_next["exits"]["BADMOPS"]["reasons"]

    # When finally filled -> pending_mandatory_exit clears
    filled_exec = {"status": "filled", "cancelled_quantity": 0}
    cleared = reconcile_position_exit_execution(res_next["updated_states"]["BADMOPS"], filled_exec)
    assert cleared["pending_mandatory_exit"] is False
    assert cleared["closed"] is True


def test_scale_risk_state_for_split():
    state = {"entry_session": "2026-01-02", "peak_adj_close": 200.0, "atr_value": 8.0, "pending_mandatory_exit": False}
    scaled = scale_risk_state_for_split(state, 2.0)
    assert scaled["peak_adj_close"] == pytest.approx(100.0)
    assert scaled["atr_value"] == pytest.approx(4.0)
    assert scaled["entry_session"] == "2026-01-02"
    assert state["peak_adj_close"] == pytest.approx(200.0)  # original untouched

    for bad in (0.0, -2.0, float("nan"), True):
        with pytest.raises(ValueError):
            scale_risk_state_for_split(state, bad)


def test_evaluate_portfolio_kill_switch_lifecycle_and_manual_reset():
    sessions = [(date(2026, 1, 1) + timedelta(days=i)).isoformat() for i in range(15)]
    policy = ExitPolicy(kill_switch_drawdown=0.10, kill_switch_cooldown_sessions=3)

    # Day 0: peak = 100k, drawdown = 0 -> ok
    s0 = evaluate_portfolio_kill_switch(100_000.0, policy, decision_session=sessions[0], trading_sessions=sessions)
    assert s0["kill_switch_active"] is False
    assert s0["allow_new_buys"] is True
    assert s0["allow_reductions"] is True

    # Day 1: equity drops to 89k (11% dd >= 10%) -> triggers kill switch, cooldown until sessions[4]
    s1 = evaluate_portfolio_kill_switch(89_000.0, policy, decision_session=sessions[1], state=s0, trading_sessions=sessions)
    assert s1["kill_switch_active"] is True
    assert s1["allow_new_buys"] is False
    assert s1["allow_reductions"] is True
    assert s1["cooldown_until_session"] == sessions[4]
    assert s1["trigger_reason"] is not None

    # Day 2: equity recovers to 95k (5% dd < 10%), still inside cooldown -> stays active!
    s2 = evaluate_portfolio_kill_switch(95_000.0, policy, decision_session=sessions[2], state=s1, trading_sessions=sessions)
    assert s2["kill_switch_active"] is True
    assert s2["allow_new_buys"] is False

    # Day 4: cooldown reached and drawdown < 10% -> auto-deactivates
    s4 = evaluate_portfolio_kill_switch(95_000.0, policy, decision_session=sessions[4], state=s2, trading_sessions=sessions)
    assert s4["kill_switch_active"] is False
    assert s4["allow_new_buys"] is True

    # Historical peak from ledger triggers kill switch even if state started fresh
    s_hist = evaluate_portfolio_kill_switch(
        85_000.0,
        policy,
        decision_session=sessions[5],
        historical_peak_equity=100_000.0,
        trading_sessions=sessions,
    )
    assert s_hist["kill_switch_active"] is True
    assert s_hist["peak_equity"] == pytest.approx(100_000.0)

    # Manual reset clears kill switch immediately and re-anchors peak_equity
    s_reset = evaluate_portfolio_kill_switch(
        85_000.0,
        policy,
        decision_session=sessions[6],
        state=s_hist,
        manual_reset=True,
        manual_reset_by="risk_admin",
    )
    assert s_reset["kill_switch_active"] is False
    assert s_reset["allow_new_buys"] is True
    assert s_reset["peak_equity"] == pytest.approx(85_000.0)
    assert s_reset["manual_reset_by"] == "risk_admin"


def test_black_swan_missing_pit_timestamps_fails_closed():
    decision_at = "2026-01-10T10:00:00+00:00"
    # Event with neither available_at nor ingested_at MUST fail closed when decision_at is given
    undated_evt = {"ticker": "BAD8K", "item_code": "4.02"}
    assert is_black_swan_event(undated_evt, decision_at=decision_at) is False

    # Event with ingested_at <= decision_at passes; > decision_at fails
    ingested_ok = {"ticker": "BAD8K", "item_code": "4.02", "ingested_at": "2026-01-10T09:30:00+00:00"}
    ingested_late = {"ticker": "BAD8K", "item_code": "4.02", "ingested_at": "2026-01-10T10:30:00+00:00"}
    assert is_black_swan_event(ingested_ok, decision_at=decision_at) is True
    assert is_black_swan_event(ingested_late, decision_at=decision_at) is False


def test_undated_bars_dropped_and_prev_adj_closes_fallback_validation():
    # Undated bar must be dropped so it cannot trigger ATR or prev_adj_close
    bars_with_undated = [
        {"adj_high": 999.0, "adj_low": 1.0, "adj_close": 1.0},  # undated -> dropped
        {"date": "2026-01-01", "adj_high": 102.0, "adj_low": 98.0, "adj_close": 100.0},
        {"date": "2026-01-02", "adj_high": 102.0, "adj_low": 98.0, "adj_close": 100.0},
        {"date": "2026-01-03", "adj_high": 102.0, "adj_low": 98.0, "adj_close": 100.0},
    ]
    atr = compute_wilder_atr(bars_with_undated, window=2, decision_session="2026-01-04")
    assert atr == pytest.approx(4.0)

    # When adj_bars_by_ticker IS provided for ticker (with only future bars), prev_adj_closes fallback MUST NOT be used
    policy = ExitPolicy(max_holding_days=30, atr_window=2, atr_stop_multiplier=0.0)
    res_bars_given = evaluate_position_exits(
        {"AAPL": {"entry_session": "2026-01-02"}},
        policy,
        decision_session="2026-01-05",
        adj_bars_by_ticker={"AAPL": [{"date": "2026-01-05", "adj_close": 50.0}]},
        prev_adj_closes={"AAPL": 100.0},
    )
    assert res_bars_given["decisions"]["AAPL"]["prev_adj_close"] is None

    # When adj_bars_by_ticker is NOT provided, (date, value) tuple rejects date >= decision_session
    res_tuple = evaluate_position_exits(
        {"OK": {"entry_session": "2026-01-02"}, "FUTURE": {"entry_session": "2026-01-02"}},
        policy,
        decision_session="2026-01-05",
        prev_adj_closes={
            "OK": ("2026-01-04", 105.0),
            "FUTURE": ("2026-01-05", 200.0),
        },
    )
    assert res_tuple["decisions"]["OK"]["prev_adj_close"] == pytest.approx(105.0)
    assert res_tuple["decisions"]["FUTURE"]["prev_adj_close"] is None
