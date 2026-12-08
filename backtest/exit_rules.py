"""Deterministic single-name exit rules and authoritative portfolio kill-switch state machine.

All calculations strictly enforce pre-decision boundaries (`<= t-1` adjusted bars and
PIT-visible filing events). `ExitPolicy.kill_switch_drawdown` serves as the single
authoritative drawdown threshold overriding `RiskPolicy.max_drawdown`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
import math
from typing import Any, Iterable, Mapping, Sequence

from backtest.risk import RiskPolicy

SEC_8K_BLACK_SWAN_ITEMS: frozenset[str] = frozenset({"1.03", "3.01", "4.02"})
MOPS_BLACK_SWAN_CLAUSES: frozenset[str] = frozenset({
    "TWSE_ART4_C01",
    "TWSE_ART4_C02",
    "TWSE_ART4_C03",
    "TWSE_ART4_C32",
    "TWSE_ART4_C35",
})


def _finite_num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _finite_pos(value: Any) -> float | None:
    num = _finite_num(value)
    return num if num is not None and num > 0.0 else None


def _day(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _when(value: Any) -> datetime:
    result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return result.astimezone(timezone.utc)


def _int_nonneg(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class ExitPolicy:
    max_holding_days: int = 10
    min_rank_keep: int | None = None
    atr_window: int = 14
    atr_stop_multiplier: float = 2.5
    kill_switch_drawdown: float = 0.10
    kill_switch_cooldown_sessions: int = 10

    def __post_init__(self) -> None:
        _int_nonneg(self.max_holding_days, "max_holding_days")
        if self.min_rank_keep is not None:
            _int_nonneg(self.min_rank_keep, "min_rank_keep")
        _int_nonneg(self.atr_window, "atr_window")
        _int_nonneg(self.kill_switch_cooldown_sessions, "kill_switch_cooldown_sessions")

        atr_mult = _finite_num(self.atr_stop_multiplier)
        if atr_mult is None or atr_mult < 0.0:
            raise ValueError("atr_stop_multiplier must be finite and non-negative")

        dd = _finite_num(self.kill_switch_drawdown)
        if dd is None or not 0.0 <= dd <= 1.0:
            raise ValueError("kill_switch_drawdown must be finite and in [0, 1]")


def apply_exit_policy_to_risk_policy(exit_policy: ExitPolicy, risk_policy: RiskPolicy) -> RiskPolicy:
    """Override RiskPolicy.max_drawdown with the single authoritative ExitPolicy.kill_switch_drawdown."""
    return replace(risk_policy, max_drawdown=float(exit_policy.kill_switch_drawdown))


def is_black_swan_event(
    event: Mapping[str, Any],
    *,
    decision_at: datetime | str | None = None,
) -> bool:
    """Return True only if an event matches the explicit SEC 8-K / MOPS whitelist and is PIT-visible."""
    if decision_at is not None:
        decision_utc = _when(decision_at)
        has_pit_ts = False
        for ts_key in ("available_at", "ingested_at"):
            if event.get(ts_key) is not None:
                has_pit_ts = True
                try:
                    if _when(event[ts_key]) > decision_utc:
                        return False
                except ValueError:
                    return False
        if not has_pit_ts:
            return False

    item_code = event.get("item_code")
    if item_code is not None:
        return str(item_code).strip() in SEC_8K_BLACK_SWAN_ITEMS
    clause_code = event.get("clause_code")
    if clause_code is not None:
        return str(clause_code).strip() in MOPS_BLACK_SWAN_CLAUSES
    return bool(event.get("is_black_swan", False))


def _extract_adjusted_hlc(bar: Mapping[str, Any]) -> tuple[float, float, float] | None:
    adj_h = _finite_pos(bar.get("adj_high"))
    adj_l = _finite_pos(bar.get("adj_low"))
    adj_c = _finite_pos(bar.get("adj_close"))
    if adj_h is not None and adj_l is not None and adj_c is not None and adj_h >= adj_l:
        return adj_h, adj_l, adj_c

    raw_h = _finite_pos(bar.get("raw_high"))
    raw_l = _finite_pos(bar.get("raw_low"))
    adj_factor = _finite_pos(bar.get("adj_factor"))
    if raw_h is not None and raw_l is not None and adj_factor is not None:
        h = raw_h * adj_factor
        l = raw_l * adj_factor
        c = adj_c
        if c is None:
            raw_c = _finite_pos(bar.get("raw_close"))
            if raw_c is not None:
                c = raw_c * adj_factor
        if c is not None and h >= l > 0.0:
            return h, l, c

    h = _finite_pos(bar.get("high"))
    l = _finite_pos(bar.get("low"))
    c = _finite_pos(bar.get("close"))
    if h is not None and l is not None and c is not None and h >= l:
        return h, l, c
    return None


def _extract_adjusted_close(bar: Mapping[str, Any]) -> float | None:
    adj_c = _finite_pos(bar.get("adj_close"))
    if adj_c is not None:
        return adj_c
    raw_c = _finite_pos(bar.get("raw_close"))
    adj_factor = _finite_pos(bar.get("adj_factor"))
    if raw_c is not None and adj_factor is not None:
        return raw_c * adj_factor
    return _finite_pos(bar.get("close"))


def _filter_bars_before_decision(
    bars: Sequence[Mapping[str, Any]],
    decision_session: date | str | None,
) -> list[tuple[date, Mapping[str, Any]]]:
    cutoff = _day(decision_session) if decision_session is not None else None
    dated: list[tuple[date, int, Mapping[str, Any]]] = []
    for idx, bar in enumerate(bars):
        raw_date = bar.get("date")
        if raw_date is None:
            continue
        try:
            bar_day = _day(raw_date)
        except (TypeError, ValueError):
            continue
        if cutoff is not None and bar_day >= cutoff:
            continue
        dated.append((bar_day, idx, bar))
    dated.sort(key=lambda item: (item[0], item[1]))
    return [(d, b) for d, _, b in dated]


def _extract_prev_adj_close_fallback(
    entry: Any,
    decision_day: date,
    *,
    allow_undated: bool,
) -> float | None:
    if entry is None:
        return None
    if isinstance(entry, (tuple, list)) and len(entry) == 2:
        try:
            obs_day = _day(entry[0])
        except (TypeError, ValueError):
            return None
        if obs_day >= decision_day:
            return None
        return _finite_pos(entry[1])
    if isinstance(entry, Mapping):
        raw_d = entry.get("date")
        if raw_d is None:
            return None
        try:
            obs_day = _day(raw_d)
        except (TypeError, ValueError):
            return None
        if obs_day >= decision_day:
            return None
        raw_val = entry.get("adj_close") if entry.get("adj_close") is not None else entry.get("value")
        return _finite_pos(raw_val)
    if not allow_undated:
        return None
    return _finite_pos(entry)


def compute_wilder_atr(
    bars: Sequence[Mapping[str, Any]],
    *,
    window: int = 14,
    decision_session: date | str | None = None,
) -> float | None:
    """Compute Wilder's Average True Range from adjusted bars strictly before `decision_session`.

    Returns `None` when `window <= 0` or fewer than `window + 1` valid bars are available.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        return None
    filtered = _filter_bars_before_decision(bars, decision_session)
    hlc_series: list[tuple[float, float, float]] = []
    for _, bar in filtered:
        hlc = _extract_adjusted_hlc(bar)
        if hlc is not None:
            hlc_series.append(hlc)

    if len(hlc_series) < window + 1:
        return None

    true_ranges: list[float] = []
    prev_close = hlc_series[0][2]
    for high, low, close in hlc_series[1:]:
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        true_ranges.append(tr)
        prev_close = close

    if len(true_ranges) < window:
        return None

    atr = sum(true_ranges[:window]) / float(window)
    for tr in true_ranges[window:]:
        atr = (atr * float(window - 1) + tr) / float(window)
    return float(atr) if math.isfinite(atr) else None


def compute_holding_sessions(
    entry_session: date | str,
    decision_session: date | str,
    trading_sessions: Sequence[date | str] | None = None,
    *,
    suspended_sessions: Iterable[date | str] | None = None,
) -> int:
    """Idempotently compute tradable holding sessions in `[entry_session, decision_session)`.

    Suspended sessions are excluded so halted days do not artificially exhaust the horizon.
    """
    entry_day = _day(entry_session)
    decision_day = _day(decision_session)
    if decision_day <= entry_day:
        return 0
    suspended = {_day(s) for s in (suspended_sessions or ())}

    if trading_sessions is not None:
        unique_sessions = sorted({_day(s) for s in trading_sessions})
        return sum(1 for d in unique_sessions if entry_day <= d < decision_day and d not in suspended)

    count = 0
    cur = entry_day
    while cur < decision_day:
        if cur.weekday() < 5 and cur not in suspended:
            count += 1
        cur += timedelta(days=1)
    return count


def scale_risk_state_for_split(state: Mapping[str, Any], split_ratio: float) -> dict[str, Any]:
    """Scale price-denominated risk state levels after a split (`new_price = old_price / split_ratio`)."""
    ratio = _finite_pos(split_ratio)
    if ratio is None:
        raise ValueError("split_ratio must be finite and positive")
    updated = dict(state)
    for key in ("peak_adj_close", "atr_value", "entry_price", "stop_price"):
        if key in updated and updated[key] is not None:
            val = _finite_num(updated[key])
            if val is not None:
                updated[key] = float(val / ratio)
    return updated


def evaluate_position_exits(
    position_states: Mapping[str, Mapping[str, Any]],
    policy: ExitPolicy,
    *,
    decision_session: date | str,
    trading_sessions: Sequence[date | str] | None = None,
    adj_bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    prev_adj_closes: Mapping[str, float | tuple[date | str, float]] | None = None,
    ranks: Mapping[str, int | float | None] | None = None,
    black_swan_tickers: Iterable[str] | None = None,
    black_swan_events: Sequence[Mapping[str, Any]] | None = None,
    suspended_sessions_by_ticker: Mapping[str, Iterable[date | str]] | None = None,
    decision_at: datetime | str | None = None,
) -> dict[str, Any]:
    """Evaluate all single-name exit rules before session `decision_session` open.

    Strictly uses bars `< decision_session` (`<= t-1`). Missing signal on `t-1` never
    triggers `alpha_decay_exit`; the position is preserved with a `missing_signal_held` notice.
    """
    decision_day = _day(decision_session)
    black_swan_set: set[str] = {str(tk) for tk in (black_swan_tickers or ())}
    for evt in black_swan_events or ():
        tk = evt.get("ticker")
        if tk and is_black_swan_event(evt, decision_at=decision_at):
            black_swan_set.add(str(tk))

    forced_zero_tickers: set[str] = set()
    exits: dict[str, dict[str, Any]] = {}
    decisions: dict[str, dict[str, Any]] = {}
    updated_states: dict[str, dict[str, Any]] = {}
    missing_signal_tickers: list[str] = []
    notices_by_ticker: dict[str, list[str]] = {}

    for ticker in sorted(position_states):
        state = dict(position_states[ticker])
        raw_entry = state.get("entry_session")
        entry_day = _day(raw_entry) if raw_entry is not None else None

        ticker_bars_present = adj_bars_by_ticker is not None and ticker in adj_bars_by_ticker
        raw_bars = adj_bars_by_ticker.get(ticker, ()) if ticker_bars_present else ()
        pre_bars = _filter_bars_before_decision(raw_bars, decision_day)

        prev_adj_close: float | None = None
        if pre_bars:
            for _, b in reversed(pre_bars):
                prev_adj_close = _extract_adjusted_close(b)
                if prev_adj_close is not None:
                    break
        if prev_adj_close is None and not ticker_bars_present and prev_adj_closes is not None:
            prev_adj_close = _extract_prev_adj_close_fallback(
                prev_adj_closes.get(ticker),
                decision_day,
                allow_undated=(adj_bars_by_ticker is None),
            )

        peak_adj_close = _finite_pos(state.get("peak_adj_close"))
        if peak_adj_close is None and pre_bars:
            candidate_closes = []
            for bar_day, b in pre_bars:
                if entry_day is None or bar_day >= entry_day:
                    c_val = _extract_adjusted_close(b)
                    if c_val is not None:
                        candidate_closes.append(c_val)
            if candidate_closes:
                peak_adj_close = max(candidate_closes)
        if prev_adj_close is not None:
            peak_adj_close = prev_adj_close if peak_adj_close is None else max(peak_adj_close, prev_adj_close)

        if ticker_bars_present:
            atr_value = compute_wilder_atr(
                raw_bars,
                window=policy.atr_window,
                decision_session=decision_day,
            )
        else:
            atr_value = _finite_pos(state.get("atr_value"))

        susp = suspended_sessions_by_ticker.get(ticker) if suspended_sessions_by_ticker else state.get("suspended_sessions")
        holding_sessions = (
            compute_holding_sessions(
                entry_day,
                decision_day,
                trading_sessions=trading_sessions,
                suspended_sessions=susp,
            )
            if entry_day is not None
            else 0
        )

        reasons: list[str] = []
        notices: list[str] = []

        if state.get("pending_mandatory_exit"):
            prior_reason = state.get("pending_exit_reason")
            reasons.append(str(prior_reason) if prior_reason else "pending_mandatory_exit")

        if ticker in black_swan_set and "black_swan_exit" not in reasons:
            reasons.append("black_swan_exit")

        stop_price: float | None = None
        if (
            policy.atr_stop_multiplier > 0.0
            and atr_value is not None
            and atr_value > 0.0
            and peak_adj_close is not None
            and prev_adj_close is not None
        ):
            stop_price = peak_adj_close - float(policy.atr_stop_multiplier) * atr_value
            if prev_adj_close <= stop_price and "atr_trailing_stop" not in reasons:
                reasons.append("atr_trailing_stop")

        if policy.max_holding_days > 0 and holding_sessions >= policy.max_holding_days:
            if "time_horizon_exit" not in reasons:
                reasons.append("time_horizon_exit")

        if policy.min_rank_keep is not None:
            rank_val = _finite_num(ranks.get(ticker)) if ranks is not None and ticker in ranks else None
            if rank_val is None:
                notices.append("missing_signal_held")
                missing_signal_tickers.append(ticker)
            elif rank_val > float(policy.min_rank_keep) and "alpha_decay_exit" not in reasons:
                reasons.append("alpha_decay_exit")

        should_exit = bool(reasons)
        primary_reason = reasons[0] if reasons else None
        if should_exit:
            forced_zero_tickers.add(ticker)

        decision_entry = {
            "ticker": ticker,
            "should_exit": should_exit,
            "reasons": reasons,
            "primary_reason": primary_reason,
            "notices": notices,
            "holding_sessions": holding_sessions,
            "prev_adj_close": prev_adj_close,
            "peak_adj_close": peak_adj_close,
            "atr_value": atr_value,
            "stop_price": stop_price,
            "pending_mandatory_exit": should_exit,
        }
        decisions[ticker] = decision_entry
        if should_exit:
            exits[ticker] = decision_entry
        if notices:
            notices_by_ticker[ticker] = notices

        new_state = dict(state)
        new_state["peak_adj_close"] = peak_adj_close
        new_state["atr_value"] = atr_value
        new_state["holding_sessions"] = holding_sessions
        new_state["pending_mandatory_exit"] = should_exit
        if primary_reason is not None:
            new_state["pending_exit_reason"] = primary_reason
        updated_states[ticker] = new_state

    return {
        "decision_session": decision_day.isoformat(),
        "forced_zero_tickers": forced_zero_tickers,
        "exits": exits,
        "decisions": decisions,
        "updated_states": updated_states,
        "missing_signal_tickers": missing_signal_tickers,
        "notices": notices_by_ticker,
    }


def reconcile_position_exit_execution(
    state: Mapping[str, Any],
    execution: Mapping[str, Any],
    *,
    exit_reason: str | None = None,
) -> dict[str, Any]:
    """Update `pending_mandatory_exit` after an exit execution attempt.

    If the exit order was rejected (e.g. `limit_locked`, `suspended`) or only partially
    filled, `pending_mandatory_exit` remains True so the next session reschedules it.
    """
    updated = dict(state)
    status = execution.get("status")
    cancelled = int(execution.get("cancelled_quantity") or 0)
    if status == "filled" and cancelled == 0:
        updated["pending_mandatory_exit"] = False
        updated["pending_exit_reason"] = None
        updated["closed"] = True
        return updated

    updated["pending_mandatory_exit"] = True
    updated["pending_exit_reason"] = (
        exit_reason
        or updated.get("pending_exit_reason")
        or execution.get("reason")
        or "pending_mandatory_exit"
    )
    updated["closed"] = False
    return updated


def _advance_sessions(
    start_day: date,
    cooldown_sessions: int,
    trading_sessions: Sequence[date | str] | None,
) -> str:
    if cooldown_sessions <= 0:
        return start_day.isoformat()
    if trading_sessions is not None:
        ordered = sorted({_day(s) for s in trading_sessions})
        later = [d for d in ordered if d > start_day]
        if len(later) >= cooldown_sessions:
            return later[cooldown_sessions - 1].isoformat()

    remaining = cooldown_sessions
    cur = start_day
    while remaining > 0:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            remaining -= 1
    return cur.isoformat()


def evaluate_portfolio_kill_switch(
    equity: float,
    policy: ExitPolicy,
    *,
    decision_session: date | str,
    state: Mapping[str, Any] | None = None,
    trading_sessions: Sequence[date | str] | None = None,
    historical_peak_equity: float | None = None,
    manual_reset: bool = False,
    manual_reset_by: str | None = None,
    manual_reset_at: datetime | str | None = None,
    decision_at: datetime | str | None = None,
) -> dict[str, Any]:
    """Evaluate the portfolio kill-switch using `ExitPolicy.kill_switch_drawdown`.

    Tracks `peak_equity`, `kill_switch_active`, `trigger_reason`, `cooldown_until_session`,
    and `manual_reset`. While active, new buys are blocked (`allow_new_buys=False`) while
    position reductions remain allowed (`allow_reductions=True`).
    """
    eq = _finite_num(equity)
    if eq is None or eq < 0.0:
        raise ValueError("equity must be finite and non-negative")

    decision_day = _day(decision_session)
    prior = dict(state or {})

    candidates = [eq]
    prev_peak = _finite_num(prior.get("peak_equity"))
    if prev_peak is not None and prev_peak >= 0.0:
        candidates.append(prev_peak)
    hist_peak = _finite_num(historical_peak_equity)
    if hist_peak is not None and hist_peak >= 0.0:
        candidates.append(hist_peak)
    peak_equity = max(candidates)

    drawdown = 0.0 if peak_equity <= 0.0 else max(0.0, (peak_equity - eq) / peak_equity)

    was_active = bool(prior.get("kill_switch_active", False))
    trigger_reason: str | None = prior.get("trigger_reason")
    triggered_at: str | None = prior.get("triggered_at")
    cooldown_until: str | None = prior.get("cooldown_until_session")
    reset_by: str | None = prior.get("manual_reset_by")
    reset_at: str | None = prior.get("manual_reset_at")

    if manual_reset:
        kill_switch_active = False
        trigger_reason = None
        triggered_at = None
        cooldown_until = None
        peak_equity = eq
        drawdown = 0.0
        reset_by = manual_reset_by or "manual_operator"
        if manual_reset_at is not None:
            reset_at = _when(manual_reset_at).isoformat() if isinstance(manual_reset_at, (datetime, str)) and "T" in str(manual_reset_at) else str(manual_reset_at)
        elif decision_at is not None:
            reset_at = _when(decision_at).isoformat()
        else:
            reset_at = decision_day.isoformat()
    else:
        breached = (
            drawdown > 0.0
            if policy.kill_switch_drawdown == 0.0
            else drawdown >= policy.kill_switch_drawdown
        )
        if breached:
            kill_switch_active = True
            if not was_active or not trigger_reason:
                trigger_reason = f"drawdown_limit:{drawdown:.6f}>={policy.kill_switch_drawdown:.6f}"
            if not was_active or not triggered_at:
                triggered_at = _when(decision_at).isoformat() if decision_at is not None else decision_day.isoformat()
            if not was_active or cooldown_until is None:
                cooldown_until = _advance_sessions(
                    decision_day,
                    policy.kill_switch_cooldown_sessions,
                    trading_sessions,
                )
        elif was_active:
            in_cooldown = cooldown_until is not None and decision_day < _day(cooldown_until)
            if in_cooldown:
                kill_switch_active = True
            else:
                kill_switch_active = False
                trigger_reason = None
                triggered_at = None
                cooldown_until = None
        else:
            kill_switch_active = False
            trigger_reason = None
            triggered_at = None
            cooldown_until = None

    return {
        "peak_equity": float(peak_equity),
        "equity": float(eq),
        "drawdown": float(drawdown),
        "kill_switch_drawdown": float(policy.kill_switch_drawdown),
        "kill_switch_active": kill_switch_active,
        "allow_new_buys": not kill_switch_active,
        "allow_reductions": True,
        "trigger_reason": trigger_reason,
        "triggered_at": triggered_at,
        "cooldown_until_session": cooldown_until,
        "manual_reset": bool(manual_reset),
        "manual_reset_by": reset_by,
        "manual_reset_at": reset_at,
        "decision_session": decision_day.isoformat(),
    }
