"""Shared deterministic rebalance, lot-sizing, risk-gate, and execution core.

Used identically by both historical portfolio backtesting (`backtest/portfolio_backtest.py`)
and daily forward paper trading (`backtest/paper_rebalancer.py`) so simulated fills,
costs, four-layer exits, kill-switch, and odd-lot rules never diverge.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

from backtest.exit_rules import (
    ExitPolicy,
    apply_exit_policy_to_risk_policy,
    evaluate_portfolio_kill_switch,
    evaluate_position_exits,
    reconcile_position_exit_execution,
)
from backtest.risk import RiskPolicy, assess_order, build_correlation_groups
from backtest.signal_engine import StrategySpec, canonical_json
from backtest.simulation import CostSchedule, execute_open
from backtest.turnover_optimizer import optimize_portfolio_weights_admm


def default_cost_schedule(
    market: str,
    version: str = "",
    *,
    is_etf: bool = False,
    effective_from: date = date(2000, 1, 1),
) -> CostSchedule:
    """Return versioned market-specific fee/tax/lot schedule."""
    mkt = str(market).strip().upper()
    if mkt == "TW":
        if is_etf:
            return CostSchedule(
                market="TW",
                instrument="etf",
                effective_from=effective_from,
                commission_rate=0.001425,
                minimum_commission=20.0,
                tax_rate=0.001,
                slippage_bps=5.0,
                impact_bps=10.0,
                lot_size=1000,
                version=version or "tw-etf-v1",
            )
        return CostSchedule(
            market="TW",
            instrument="equity",
            effective_from=effective_from,
            commission_rate=0.001425,
            minimum_commission=20.0,
            tax_rate=0.003,
            slippage_bps=5.0,
            impact_bps=10.0,
            lot_size=1000,
            version=version or "tw-stock-v1",
        )
    if mkt == "US":
        return CostSchedule(
            market="US",
            instrument="etf" if is_etf else "equity",
            effective_from=effective_from,
            commission_rate=0.0005,
            minimum_commission=1.0,
            tax_rate=0.0,
            slippage_bps=5.0,
            impact_bps=10.0,
            lot_size=1,
            version=version or "us-equity-v1",
        )
    raise ValueError(f"unsupported market for CostSchedule: {market!r}")


def deterministic_order_id(
    account_id: str,
    decision_session: str,
    ticker: str,
    side: str,
    config_sha256: str,
) -> str:
    """Generate a deterministic, collision-resistant order ID for crash-recovery idempotency."""
    raw = f"{account_id}|{decision_session}|{ticker.upper()}|{side.lower()}|{config_sha256}"
    return "ord_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def deterministic_fill_id(order_id: str) -> str:
    return "fil_" + hashlib.sha256(f"fill|{order_id}".encode("utf-8")).hexdigest()[:24]


def deterministic_signal_id(config_sha256: str, decision_session: str, ticker: str) -> str:
    raw = f"sig|{config_sha256}|{decision_session}|{ticker.upper()}"
    return "sig_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _finite_pos(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) and f > 0.0 else None
    except (TypeError, ValueError):
        return None


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _build_returns_matrix(
    tickers: Sequence[str],
    adj_bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]],
    decision_session: date,
    lookback_days: int,
) -> tuple[list[str], np.ndarray, list[str]]:
    """Build aligned pre-decision adjusted close return matrix & dates for optimizer & correlation."""
    per_ticker_dates: dict[str, dict[date, float]] = {}
    for tk in tickers:
        series: dict[date, float] = {}
        for bar in adj_bars_by_ticker.get(tk, ()):
            raw_d = bar.get("date")
            if raw_d is None:
                continue
            d_obj = raw_d if isinstance(raw_d, date) else date.fromisoformat(str(raw_d)[:10])
            if d_obj >= decision_session:
                continue
            c_val = _finite_pos(bar.get("adj_close"))
            if c_val is not None:
                series[d_obj] = c_val
        if len(series) >= 3:
            per_ticker_dates[tk] = series

    valid_tks = [tk for tk in tickers if tk in per_ticker_dates]
    if not valid_tks:
        return [], np.zeros((0, 0), dtype=np.float64), []

    common = sorted(set.intersection(*(set(per_ticker_dates[tk].keys()) for tk in valid_tks)))
    if len(common) < 3:
        return [], np.zeros((0, 0), dtype=np.float64), []
    if len(common) > lookback_days + 1:
        common = common[-(lookback_days + 1):]

    n_rows = len(common) - 1
    mat = np.zeros((n_rows, len(valid_tks)), dtype=np.float64)
    for col, tk in enumerate(valid_tks):
        px = np.array([per_ticker_dates[tk][d] for d in common], dtype=np.float64)
        mat[:, col] = (px[1:] - px[:-1]) / px[:-1]
    return valid_tks, mat, [d.isoformat() for d in common[1:]]


def _estimate_adv_shares(
    bars: Sequence[Mapping[str, Any]],
    decision_session: date,
    window: int = 20,
) -> float | None:
    dated_bars: list[tuple[date, Mapping[str, Any]]] = []
    for bar in bars:
        raw_d = bar.get("date")
        if raw_d is None:
            continue
        d_obj = raw_d if isinstance(raw_d, date) else date.fromisoformat(str(raw_d)[:10])
        if d_obj >= decision_session:
            continue
        dated_bars.append((d_obj, bar))
    dated_bars.sort(key=lambda item: item[0])

    has_split_event = False
    missing_cum_factor = False
    vols: list[float] = []
    for _, bar in dated_bars:
        raw_sr = bar.get("split_ratio")
        if raw_sr is not None:
            if isinstance(raw_sr, bool):
                continue
            try:
                sr_val = float(raw_sr)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(sr_val) or sr_val <= 0.0:
                continue
            if abs(sr_val - 1.0) > 1e-12:
                has_split_event = True

        raw_cum = bar.get("cumulative_split_factor")
        if raw_cum is None:
            missing_cum_factor = True
            if has_split_event:
                raise ValueError("cumulative_split_factor required when split_ratio != 1.0")
            cum_factor = 1.0
        else:
            cum_factor_opt = _finite_pos(raw_cum)
            if has_split_event and missing_cum_factor:
                raise ValueError("cumulative_split_factor required when split_ratio != 1.0")
            if cum_factor_opt is None:
                continue
            cum_factor = cum_factor_opt

        v = _finite_pos(bar.get("volume_shares") if bar.get("volume_shares") is not None else bar.get("volume"))
        if v is not None:
            vols.append(v * cum_factor)

    if has_split_event and missing_cum_factor:
        raise ValueError("cumulative_split_factor required when split_ratio != 1.0")

    recent = vols[-window:]
    if len(recent) < 10:
        return None
    return float(np.median(np.array(recent, dtype=np.float64)))


def _data_available_at_for_bars(
    bars: Sequence[Mapping[str, Any]],
    decision_session: date,
    fallback_iso: str,
) -> str:
    latest: datetime | None = None
    for bar in bars:
        raw_d = bar.get("date")
        if raw_d is None:
            continue
        d_obj = raw_d if isinstance(raw_d, date) else date.fromisoformat(str(raw_d)[:10])
        if d_obj >= decision_session:
            continue
        av = bar.get("available_at")
        if av is not None:
            dt = av if isinstance(av, datetime) else datetime.fromisoformat(str(av).replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                utc_dt = dt.astimezone(timezone.utc)
                if latest is None or utc_dt > latest:
                    latest = utc_dt
    return latest.isoformat() if latest is not None else fallback_iso


def plan_rebalance_session(
    *,
    account_id: str,
    spec: StrategySpec,
    decision_session: date,
    decision_at: datetime,
    cash: float,
    held_positions: Mapping[str, Mapping[str, Any]],
    position_risk_states: Mapping[str, Mapping[str, Any]],
    account_risk_state: Mapping[str, Any] | None,
    signals_by_ticker: Mapping[str, Mapping[str, Any]],
    black_swan_tickers: set[str],
    macro_exposure: float,
    pre_bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]],
    trading_sessions: Sequence[date | str] | None = None,
    sector_map: Mapping[str, str] | None = None,
    cost_schedule: CostSchedule | None = None,
    is_rebalance_day: bool = True,
    historical_peak_equity: float | None = None,
    manual_kill_switch_reset: bool = False,
) -> dict[str, Any]:
    """Compute exits, kill-switch, ADMM weights, lot-sized orders, and pre-trade risk decisions.

    Two-stage ordering eliminates circular dependency between neutralization and exits:
    - Stage 1 (upstream in `signal_engine`): hard exclusions (`black_swan_tickers`, stale/unpriced/missing-Beta)
      are removed before cross-sectional neutralization, so `signals_by_ticker` arrives already neutralized.
    - Stage 2 (here): `ranks` is computed from the final Stage 1 neutralized `signals_by_ticker`,
      `evaluate_position_exits` evaluates `alpha_decay` (`min_rank_keep`) on those final ranks, and
      its exits are merged with Stage 1 hard exclusions into `forced_zero` passed to ADMM so
      forced-zero tickers remain strictly `0.0` without ever feeding back into neutralization.
    """
    decision_iso = decision_session.isoformat()
    decision_utc_iso = decision_at.astimezone(timezone.utc).isoformat()
    exit_policy = spec.to_exit_policy()
    risk_policy = apply_exit_policy_to_risk_policy(exit_policy, spec.to_risk_policy())
    costs = cost_schedule or default_cost_schedule(spec.market, spec.cost_schedule_version)

    # 1. Pre-decision unadjusted close prices & market values
    prev_raw_closes: dict[str, float] = {}
    for tk, bars in pre_bars_by_ticker.items():
        valid_bars = [
            b for b in sorted(bars, key=lambda row: str(row.get("date", "")))
            if (b.get("date") if isinstance(b.get("date"), date) else date.fromisoformat(str(b.get("date"))[:10])) < decision_session
        ]
        if valid_bars:
            px = _finite_pos(valid_bars[-1].get("raw_close") or valid_bars[-1].get("close"))
            if px is not None:
                prev_raw_closes[tk] = px

    # Compute mark-to-market pre-decision equity
    pos_market_values: dict[str, float] = {}
    missing_price_tickers: list[str] = []
    total_pos_val = 0.0
    for tk, pos in held_positions.items():
        qty = float(pos.get("quantity") or 0.0)
        if qty <= 0.0:
            continue
        if tk not in prev_raw_closes:
            missing_price_tickers.append(tk)
        px = prev_raw_closes.get(tk) or _finite_pos(pos.get("last_price")) or (
            float(pos.get("total_cost") or 0.0) / qty if qty > 0 else 0.0
        )
        mv = qty * px
        pos_market_values[tk] = mv
        total_pos_val += mv
    data_fresh = len(missing_price_tickers) == 0
    equity = float(cash) + total_pos_val

    # 2. Evaluate Kill-Switch (authoritative)
    ks_state = evaluate_portfolio_kill_switch(
        equity=equity,
        policy=exit_policy,
        decision_session=decision_session,
        state=account_risk_state,
        trading_sessions=trading_sessions,
        historical_peak_equity=historical_peak_equity,
        manual_reset=manual_kill_switch_reset,
        decision_at=decision_at,
    )

    # 3. Stage 2: Rank map from already-neutralized Stage 1 `signals_by_ticker`,
    #    then evaluate `alpha_decay` (`min_rank_keep`) and merge into `forced_zero` for ADMM.
    sorted_sig_tks = sorted(
        signals_by_ticker.keys(),
        key=lambda tk: (-float(signals_by_ticker[tk].get("mu_daily", 0.0)), tk),
    )
    ranks: dict[str, int] = {tk: idx + 1 for idx, tk in enumerate(sorted_sig_tks)}

    # Ensure every currently held positive position has a risk state entry
    active_states: dict[str, dict[str, Any]] = {}
    for tk, pos in held_positions.items():
        if float(pos.get("quantity") or 0.0) > 0.0:
            st = dict(position_risk_states.get(tk) or {})
            st.setdefault("entry_session", pos.get("entry_session") or decision_iso)
            active_states[tk] = st

    exit_eval = evaluate_position_exits(
        position_states=active_states,
        policy=exit_policy,
        decision_session=decision_session,
        trading_sessions=trading_sessions,
        adj_bars_by_ticker=pre_bars_by_ticker,
        ranks=ranks,
        black_swan_tickers=black_swan_tickers,
        decision_at=decision_at,
    )
    forced_zero: set[str] = set(exit_eval["forced_zero_tickers"])
    forced_zero.update(
        tk for tk in black_swan_tickers if tk in active_states or tk in signals_by_ticker
    )

    # 4. Target weights via ADMM (or hold / exit-only if not rebalance day / kill-switch)
    current_weights: dict[str, float] = {}
    if equity > 0.0:
        for tk, mv in pos_market_values.items():
            current_weights[tk] = mv / equity

    top_candidates = sorted_sig_tks[: spec.top_k]
    universe_tks = list(dict.fromkeys(list(active_states.keys()) + top_candidates))
    ret_tks, ret_mat, ret_dates = _build_returns_matrix(
        universe_tks,
        pre_bars_by_ticker,
        decision_session,
        spec.cov_lookback_days,
    )

    exp_rets: dict[str, float] = {}
    for tk in universe_tks:
        if tk in forced_zero:
            exp_rets[tk] = -0.02
        elif tk in signals_by_ticker:
            exp_rets[tk] = float(signals_by_ticker[tk].get("mu_daily", 0.0))
        else:
            exp_rets[tk] = 0.0

    # Group / sector mapping
    sec_map = {tk: str((sector_map or {}).get(tk) or "general") for tk in universe_tks}
    excluded_from_optimizer: list[str] = []

    macro_exp_val = float(macro_exposure)
    if not math.isfinite(macro_exp_val):
        raise ValueError(f"macro_exposure must be finite, got {macro_exposure!r}")
    base_max_total = min(float(spec.max_total_weight), float(risk_policy.max_total))
    effective_cap = max(
        0.0,
        min(base_max_total, macro_exp_val),
    )
    macro_cap_reduced = effective_cap < base_max_total - 1e-12 or effective_cap <= 0.0
    current_invested_weight = sum(current_weights.get(tk, 0.0) for tk in active_states)
    remaining_invested_weight = sum(
        current_weights.get(tk, 0.0)
        for tk in active_states
        if tk not in forced_zero
    )

    def _cap_scale(weight_sum: float) -> float:
        if effective_cap <= 0.0:
            return 0.0
        if weight_sum > effective_cap + 1e-9:
            return effective_cap / weight_sum
        return 1.0

    if not ks_state["allow_new_buys"]:
        # Kill-switch blocks all new buys; allow reductions, cap scaling & forced exits only
        hold_scale = _cap_scale(remaining_invested_weight) if macro_cap_reduced else 1.0
        target_weights = {
            tk: (0.0 if tk in forced_zero else current_weights.get(tk, 0.0) * hold_scale)
            for tk in universe_tks
        }
        solver_status = "kill_switch_no_new_buys"
    elif not is_rebalance_day:
        hold_scale = _cap_scale(remaining_invested_weight) if macro_cap_reduced else 1.0
        target_weights = {
            tk: (0.0 if tk in forced_zero else current_weights.get(tk, 0.0) * hold_scale)
            for tk in universe_tks
        }
        if hold_scale < 1.0 - 1e-12 and remaining_invested_weight > 0.0:
            solver_status = "non_rebalance_cap_reduction"
        else:
            solver_status = "non_rebalance_exit_only"
    elif len(ret_tks) >= 1 and ret_mat.shape[0] >= 30:
        # Align optimizer universe to tickers with covariance history; scale/preserve held weights outside ret_tks
        ret_tk_set = set(ret_tks)
        excluded_from_optimizer = sorted(tk for tk in universe_tks if tk not in ret_tk_set)
        preserved_scale = _cap_scale(remaining_invested_weight)
        preserved_weight = sum(
            current_weights.get(tk, 0.0) * preserved_scale
            for tk in active_states
            if tk not in ret_tk_set and tk not in forced_zero
        )
        opt_max_total = max(0.0, effective_cap - preserved_weight)
        opt_res = optimize_portfolio_weights_admm(
            expected_returns={tk: exp_rets[tk] for tk in ret_tks},
            returns_history=ret_mat,
            current_weights={tk: current_weights.get(tk, 0.0) for tk in ret_tks},
            tickers=ret_tks,
            gamma_buy=costs.commission_rate + costs.slippage_bps / 10000.0,
            gamma_sell=costs.commission_rate + costs.tax_rate + costs.slippage_bps / 10000.0,
            risk_aversion=spec.risk_aversion,
            max_single_weight=min(spec.max_single_weight, risk_policy.max_single),
            max_total_weight=opt_max_total,
            sector_map={tk: sec_map[tk] for tk in ret_tks},
            max_sector_weight=min(spec.max_sector_weight, risk_policy.max_sector),
            forced_zero_tickers=forced_zero,
        )
        opt_w = opt_res.get("weights", {})
        target_weights = {}
        for tk in universe_tks:
            if tk in forced_zero or effective_cap <= 0.0:
                target_weights[tk] = 0.0
            elif tk in ret_tk_set:
                target_weights[tk] = float(opt_w.get(tk, 0.0))
            elif tk in active_states:
                target_weights[tk] = float(current_weights.get(tk, 0.0)) * preserved_scale
            else:
                target_weights[tk] = 0.0
        solver_status = str(opt_res.get("solver_status", "unknown"))
    else:
        # Fallback deterministic equal weight across non-forced top candidates; scale/preserve held positions outside top_candidates
        top_candidate_set = set(top_candidates)
        excluded_from_optimizer = sorted(
            tk for tk in active_states if tk not in top_candidate_set and tk not in forced_zero
        )
        preserved_scale = _cap_scale(remaining_invested_weight)
        preserved_weight = sum(
            current_weights.get(tk, 0.0) * preserved_scale for tk in excluded_from_optimizer
        )
        eligible = [tk for tk in top_candidates if tk not in forced_zero and exp_rets.get(tk, 0.0) > 0.0]
        cap_total = max(0.0, effective_cap - preserved_weight)
        target_weights = {}
        for tk in universe_tks:
            if tk in forced_zero or effective_cap <= 0.0:
                target_weights[tk] = 0.0
            elif tk in active_states and tk not in top_candidate_set:
                target_weights[tk] = float(current_weights.get(tk, 0.0)) * preserved_scale
            else:
                target_weights[tk] = 0.0
        if eligible and cap_total > 0.0:
            raw_w = min(spec.max_single_weight, cap_total / float(len(eligible)))
            for tk in eligible:
                target_weights[tk] = raw_w
        solver_status = "insufficient_cov_equal_weight_fallback"

    # Enforce forced-zero, same-session no-rebuy guarantee, and global exposure cap
    for tk in forced_zero:
        target_weights[tk] = 0.0
    if effective_cap <= 0.0:
        for tk in target_weights:
            target_weights[tk] = 0.0
    elif is_rebalance_day or macro_cap_reduced:
        total_target_w = sum(max(0.0, float(w)) for w in target_weights.values())
        if total_target_w > effective_cap + 1e-9:
            norm_scale = effective_cap / total_target_w
            for tk in target_weights:
                target_weights[tk] = max(0.0, float(target_weights[tk])) * norm_scale

    # 5. Correlation groups & account snapshot for RiskPolicy.assess_order
    if ret_mat.shape[0] >= 20 and len(ret_tks) >= 2:
        corr_ret_series = {
            tk: list(zip(ret_dates, ret_mat[:, i].tolist()))
            for i, tk in enumerate(ret_tks)
        }
        eff_window = max(20, min(60, len(ret_dates)))
        eff_min_samples = min(40, len(ret_dates))
        corr_info = build_correlation_groups(
            corr_ret_series,
            decision_session=decision_iso,
            window=eff_window,
            min_samples=eff_min_samples,
        )
        corr_avail = bool(corr_info.get("correlation_available", False))
        corr_degraded = not corr_avail
    elif len(universe_tks) <= 1:
        corr_info = {"groups": {tk: f"solo_{tk}" for tk in universe_tks}}
        corr_avail = True
        corr_degraded = False
    else:
        corr_info = {"groups": {tk: f"solo_{tk}" for tk in universe_tks}}
        corr_avail = False
        corr_degraded = True
    corr_groups = dict(corr_info.get("groups") or {})
    for tk in universe_tks:
        corr_groups.setdefault(tk, f"solo_{tk}")

    risk_positions = [
        {
            "ticker": tk,
            "quantity": float(held_positions[tk].get("quantity") or 0.0),
            "market_value": pos_market_values.get(tk, 0.0),
            "sector": sec_map.get(tk, "general"),
            "group": corr_groups.get(tk, f"solo_{tk}"),
        }
        for tk in sorted(active_states)
    ]
    account_snapshot = {
        "account_id": account_id,
        "currency": spec.currency,
        "equity": equity,
        "cash": float(cash),
        "peak_equity": ks_state["peak_equity"],
        "macro_exposure": float(macro_exposure),
        "data_fresh": data_fresh,
        "correlation_available": corr_avail,
        "data_as_of": decision_utc_iso,
        "positions": risk_positions,
    }

    # 6. Lot-sized order generation (sells first, then buys)
    lot = int(costs.lot_size)
    cash_buf = max(0.0, 1.0 - float(spec.cash_buffer_bps) / 10000.0)
    sell_orders: list[dict[str, Any]] = []
    buy_orders: list[dict[str, Any]] = []
    unorderable_sell_weight = 0.0
    pre_rejected_sell_weight = 0.0
    unmet_cap_reduction_weight = 0.0
    is_cap_reduction_active = remaining_invested_weight > effective_cap + 1e-9

    for tk in sorted(universe_tks):
        held_qty = float((held_positions.get(tk) or {}).get("quantity") or 0.0)
        tgt_w = float(target_weights.get(tk, 0.0))
        tgt_val = tgt_w * equity
        cur_val = pos_market_values.get(tk, 0.0)
        ref_px = prev_raw_closes.get(tk)
        if ref_px is None or ref_px <= 0.0:
            if held_qty > 0.0 and equity > 0.0 and (
                tk in forced_zero or tgt_w == 0.0 or tgt_val < cur_val
            ):
                unorderable_sell_weight += max(0.0, current_weights.get(tk, 0.0) - tgt_w)
            continue

        if tk in forced_zero or tgt_w == 0.0:
            if held_qty > 0.0:
                is_odd_lot_closeout = held_qty < float(lot) or abs(held_qty - math.floor(held_qty / lot) * lot) > 1e-9
                sell_qty = int(round(held_qty)) if is_odd_lot_closeout else int(math.floor(held_qty / lot) * lot)
                if sell_qty <= 0:
                    continue
                eff_lot = 1 if is_odd_lot_closeout else lot
                order_id = deterministic_order_id(account_id, decision_iso, tk, "sell", spec.config_sha256)
                is_mandatory = tk in forced_zero
                order = {
                    "order_id": order_id,
                    "account_id": account_id,
                    "signal_id": deterministic_signal_id(spec.config_sha256, decision_iso, tk),
                    "ticker": tk,
                    "side": "sell",
                    "decision_session": decision_iso,
                    "issued_at": decision_utc_iso,
                    "quantity": sell_qty,
                    "lot_size": eff_lot,
                    "odd_lot_exempt": bool(is_odd_lot_closeout),
                    "price": ref_px,
                    "sector": sec_map.get(tk, "general"),
                    "group": corr_groups.get(tk, f"solo_{tk}"),
                    "market": spec.market,
                    "currency": spec.currency,
                    "exit_reason": (exit_eval["exits"].get(tk) or {}).get("primary_reason") or "target_zero",
                    "is_mandatory_exit": is_mandatory,
                }
                risk_dec = assess_order(account_snapshot, order, risk_policy)
                allowed = int(risk_dec.get("allowed_quantity") or 0)
                if is_mandatory:
                    mandatory_bypass = bool(risk_dec.get("reasons")) or allowed < sell_qty
                    sell_orders.append({
                        "order": order,
                        "risk_decision": risk_dec,
                        "mandatory_bypass": mandatory_bypass,
                    })
                else:
                    if allowed < eff_lot:
                        sell_orders.append({"order": order, "risk_decision": risk_dec, "pre_rejected": True})
                        if equity > 0.0:
                            pre_rejected_sell_weight += (float(order["quantity"]) * ref_px) / equity
                    elif allowed < sell_qty:
                        adj_qty = int(math.floor(allowed / eff_lot) * eff_lot)
                        if adj_qty < eff_lot:
                            sell_orders.append({"order": order, "risk_decision": risk_dec, "pre_rejected": True})
                            if equity > 0.0:
                                pre_rejected_sell_weight += (float(order["quantity"]) * ref_px) / equity
                        else:
                            order["quantity"] = adj_qty
                            sell_orders.append({"order": order, "risk_decision": risk_dec})
                    else:
                        sell_orders.append({"order": order, "risk_decision": risk_dec})
        elif tgt_val < cur_val and held_qty > 0.0:
            diff_shares = (cur_val - tgt_val) / ref_px
            trim_qty = int(math.floor(diff_shares / lot) * lot)
            held_lots = int(math.floor(held_qty / lot) * lot)
            trim_qty = min(trim_qty, held_lots)
            if trim_qty >= lot:
                order_id = deterministic_order_id(account_id, decision_iso, tk, "sell", spec.config_sha256)
                order = {
                    "order_id": order_id,
                    "account_id": account_id,
                    "signal_id": deterministic_signal_id(spec.config_sha256, decision_iso, tk),
                    "ticker": tk,
                    "side": "sell",
                    "decision_session": decision_iso,
                    "issued_at": decision_utc_iso,
                    "quantity": trim_qty,
                    "lot_size": lot,
                    "odd_lot_exempt": False,
                    "price": ref_px,
                    "sector": sec_map.get(tk, "general"),
                    "group": corr_groups.get(tk, f"solo_{tk}"),
                    "market": spec.market,
                    "currency": spec.currency,
                    "exit_reason": "rebalance_trim",
                    "is_mandatory_exit": False,
                }
                risk_dec = assess_order(account_snapshot, order, risk_policy)
                allowed = int(risk_dec.get("allowed_quantity") or 0)
                if allowed < lot:
                    sell_orders.append({"order": order, "risk_decision": risk_dec, "pre_rejected": True})
                    if equity > 0.0:
                        pre_rejected_sell_weight += (float(order["quantity"]) * ref_px) / equity
                elif allowed < trim_qty:
                    adj_qty = int(math.floor(allowed / lot) * lot)
                    if adj_qty < lot:
                        sell_orders.append({"order": order, "risk_decision": risk_dec, "pre_rejected": True})
                        if equity > 0.0:
                            pre_rejected_sell_weight += (float(order["quantity"]) * ref_px) / equity
                    else:
                        order["quantity"] = adj_qty
                        sell_orders.append({"order": order, "risk_decision": risk_dec})
                else:
                    sell_orders.append({"order": order, "risk_decision": risk_dec})
            elif is_cap_reduction_active and equity > 0.0:
                unmet_cap_reduction_weight += max(0.0, (cur_val - tgt_val) / equity)

    # Estimate post-sell cash budget conservatively using cash_buffer_bps on available_cash
    expected_sell_proceeds = 0.0
    for item in sell_orders:
        if item.get("pre_rejected"):
            continue
        o = item["order"]
        gross_sell = float(o["quantity"]) * float(o["price"])
        net_sell = max(
            0.0,
            gross_sell * (1.0 - costs.commission_rate - costs.tax_rate - costs.slippage_bps / 10000.0)
            - costs.minimum_commission,
        )
        expected_sell_proceeds += net_sell
    available_cash_budget = max(0.0, float(cash) + expected_sell_proceeds) * cash_buf

    buy_candidates: list[tuple[str, float, float, float]] = []
    total_desired_buy_cost = 0.0
    for tk in sorted(universe_tks):
        if tk in forced_zero or not ks_state["allow_new_buys"]:
            continue
        tgt_w = float(target_weights.get(tk, 0.0))
        if tgt_w <= 0.0:
            continue
        ref_px = prev_raw_closes.get(tk)
        if ref_px is None or ref_px <= 0.0:
            continue
        tgt_val = tgt_w * equity
        cur_val = pos_market_values.get(tk, 0.0)
        if tgt_val <= cur_val:
            continue
        adv_shares = _estimate_adv_shares(pre_bars_by_ticker.get(tk, ()), decision_session)
        if adv_shares is None or adv_shares <= 0.0:
            continue
        desired_val = tgt_val - cur_val
        buy_candidates.append((tk, ref_px, adv_shares, desired_val))
        total_desired_buy_cost += desired_val * (1.0 + costs.commission_rate + costs.slippage_bps / 10000.0)

    budget_scale = (
        min(1.0, available_cash_budget / total_desired_buy_cost)
        if total_desired_buy_cost > 0.0
        else 1.0
    )

    for tk, ref_px, adv_shares, desired_val in buy_candidates:
        add_qty = int(math.floor(((desired_val * budget_scale) / ref_px) / lot) * lot)
        if add_qty < lot:
            continue
        bars_avail = _data_available_at_for_bars(pre_bars_by_ticker.get(tk, ()), decision_session, decision_utc_iso)
        order_id = deterministic_order_id(account_id, decision_iso, tk, "buy", spec.config_sha256)
        order = {
            "order_id": order_id,
            "account_id": account_id,
            "signal_id": deterministic_signal_id(spec.config_sha256, decision_iso, tk),
            "ticker": tk,
            "side": "buy",
            "decision_session": decision_iso,
            "issued_at": decision_utc_iso,
            "decision_at": decision_utc_iso,
            "data_available_at": bars_avail,
            "quantity": add_qty,
            "lot_size": lot,
            "odd_lot_exempt": False,
            "price": ref_px,
            "average_volume": adv_shares,
            "sector": sec_map.get(tk, "general"),
            "group": corr_groups.get(tk, f"solo_{tk}"),
            "market": spec.market,
            "currency": spec.currency,
            "is_mandatory_exit": False,
        }
        risk_dec = assess_order(account_snapshot, order, risk_policy)
        allowed = int(risk_dec.get("allowed_quantity") or 0)
        if allowed >= lot:
            order["quantity"] = allowed
            buy_orders.append({"order": order, "risk_decision": risk_dec})
        elif risk_dec.get("reasons"):
            # Keep rejected plan record for transparent reporting if desired
            buy_orders.append({"order": order, "risk_decision": risk_dec, "pre_rejected": True})

    if not math.isfinite(unorderable_sell_weight):
        unorderable_sell_weight = 0.0
    unorderable_sell_weight = max(0.0, min(1.0, float(unorderable_sell_weight)))
    if not math.isfinite(unmet_cap_reduction_weight):
        unmet_cap_reduction_weight = 0.0
    unmet_cap_reduction_weight = max(0.0, min(1.0, float(unmet_cap_reduction_weight)))
    plan_unliquidated_weight = unorderable_sell_weight + pre_rejected_sell_weight + unmet_cap_reduction_weight
    if not math.isfinite(plan_unliquidated_weight):
        plan_unliquidated_weight = 0.0
    plan_unliquidated_weight = max(0.0, min(1.0, float(plan_unliquidated_weight)))

    return {
        "decision_session": decision_iso,
        "decision_at": decision_utc_iso,
        "equity_pre_decision": equity,
        "cash_pre_decision": float(cash),
        "available_cash_budget": available_cash_budget,
        "effective_max_total_weight": float(effective_cap),
        "current_invested_weight": float(current_invested_weight),
        "unorderable_sell_weight": float(unorderable_sell_weight),
        "unmet_cap_reduction_weight": float(unmet_cap_reduction_weight),
        "unliquidated_halted_weight": float(plan_unliquidated_weight),
        "data_fresh": data_fresh,
        "missing_price_tickers": sorted(missing_price_tickers),
        "correlation_degraded": corr_degraded,
        "excluded_from_optimizer": excluded_from_optimizer,
        "kill_switch": ks_state,
        "exit_eval": exit_eval,
        "forced_zero_tickers": sorted(forced_zero),
        "target_weights": target_weights,
        "solver_status": solver_status,
        "planned_orders": sell_orders + buy_orders,
        "cost_schedule": costs,
    }


def _recompute_buy_fill_for_cash(
    fill: Mapping[str, Any],
    order: Mapping[str, Any],
    available_cash: float,
    costs: CostSchedule,
    capacity_mode: str,
) -> dict[str, Any]:
    """Scale down a buy fill by `lot_size` if overnight open gap exceeds available cash."""
    filled_qty = int(fill.get("filled_quantity") or 0)
    if filled_qty <= 0:
        return dict(fill)

    price = float(fill["fill_price"])
    requested = int(order["quantity"])
    lot = int(order.get("lot_size") or costs.lot_size)
    total_outflow = abs(float(fill["net_cash_change"]))
    if total_outflow <= available_cash + 1e-9:
        return dict(fill)

    # Scale down in lot increments until affordable
    cap = float(fill.get("capacity") or filled_qty)
    affordable_qty = 0
    for q in range(filled_qty - lot, 0, -lot):
        slip_bps = costs.slippage_bps + (costs.impact_bps * q / cap if cap > 0 else 0.0)
        exec_px = float(fill.get("fill_price") or price)
        # Keep original execution price or recompute consistently if bar price known
        notional = exec_px * q
        comm = max(costs.minimum_commission, notional * costs.commission_rate)
        if notional + comm <= available_cash + 1e-9:
            affordable_qty = q
            break

    if affordable_qty < lot:
        return {
            "fill_id": fill["fill_id"],
            "ticker": order["ticker"],
            "side": "buy",
            "requested_quantity": requested,
            "filled_quantity": 0,
            "cancelled_quantity": requested,
            "remaining_quantity": 0,
            "status": "rejected",
            "reason": "insufficient_cash_at_open",
            "cost_version": fill.get("cost_version", costs.version),
            "session": fill.get("session"),
            "capacity_basis": capacity_mode,
            "fill_price": 0.0,
            "gross_value": 0.0,
            "commission": 0.0,
            "tax": 0.0,
            "slippage_bps": 0.0,
            "net_cash_change": 0.0,
        }

    exec_px = float(fill["fill_price"])
    notional = exec_px * affordable_qty
    comm = max(costs.minimum_commission, notional * costs.commission_rate)
    return {
        **dict(fill),
        "status": "partially_filled" if affordable_qty < requested else "filled",
        "reason": "insufficient_cash_at_open",
        "filled_quantity": affordable_qty,
        "cancelled_quantity": requested - affordable_qty,
        "remaining_quantity": 0,
        "gross_value": notional,
        "commission": comm,
        "tax": 0.0,
        "net_cash_change": -notional - comm,
        "capacity_basis": capacity_mode,
    }


def _recompute_buy_fill_for_exposure_cap(
    fill: Mapping[str, Any],
    order: Mapping[str, Any],
    remaining_buy_notional: float,
    costs: CostSchedule,
    capacity_mode: str,
) -> dict[str, Any]:
    """Scale down a buy fill by `lot_size` so post-fill invested weight stays within `effective_max_total_weight`."""
    filled_qty = int(fill.get("filled_quantity") or 0)
    if filled_qty <= 0:
        return dict(fill)

    gross_val = float(fill.get("gross_value") or 0.0)
    if gross_val <= remaining_buy_notional + 1e-9:
        return dict(fill)

    requested = int(order["quantity"])
    lot = int(order.get("lot_size") or costs.lot_size)
    exec_px = float(fill["fill_price"])
    affordable_qty = 0
    if exec_px > 0.0 and remaining_buy_notional > 0.0:
        cand = min(
            filled_qty,
            int(math.floor(((remaining_buy_notional + 1e-9) / exec_px) / lot)) * lot,
        )
        while cand >= lot and cand * exec_px > remaining_buy_notional + 1e-9:
            cand -= lot
        if cand >= lot:
            affordable_qty = cand

    if affordable_qty < lot:
        return {
            "fill_id": fill["fill_id"],
            "ticker": order["ticker"],
            "side": "buy",
            "requested_quantity": requested,
            "filled_quantity": 0,
            "cancelled_quantity": requested,
            "remaining_quantity": 0,
            "status": "rejected",
            "reason": "exposure_cap_exceeded",
            "cost_version": fill.get("cost_version", costs.version),
            "session": fill.get("session"),
            "capacity_basis": capacity_mode,
            "fill_price": 0.0,
            "gross_value": 0.0,
            "commission": 0.0,
            "tax": 0.0,
            "slippage_bps": 0.0,
            "net_cash_change": 0.0,
        }

    notional = exec_px * affordable_qty
    comm = max(costs.minimum_commission, notional * costs.commission_rate)
    return {
        **dict(fill),
        "status": "partially_filled" if affordable_qty < requested else "filled",
        "reason": "exposure_cap_exceeded",
        "filled_quantity": affordable_qty,
        "cancelled_quantity": requested - affordable_qty,
        "remaining_quantity": 0,
        "gross_value": notional,
        "commission": comm,
        "tax": 0.0,
        "net_cash_change": -notional - comm,
        "capacity_basis": capacity_mode,
    }


def execute_planned_rebalance(
    *,
    plan: Mapping[str, Any],
    spec: StrategySpec,
    execution_bars_by_ticker: Mapping[str, Mapping[str, Any]],
    historical_bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]],
    starting_cash: float,
    costs: CostSchedule,
) -> dict[str, Any]:
    """Execute planned orders against next-session open bars (sells before buys)."""
    running_cash = float(starting_cash)
    executions: list[dict[str, Any]] = []
    updated_pos_states = {
        k: dict(v) for k, v in (plan["exit_eval"].get("updated_states") or {}).items()
    }
    equity_ref = _finite_pos(plan.get("equity_pre_decision"))
    if equity_ref is None:
        sell_notional_sum = sum(
            float(item["order"].get("quantity") or 0.0) * float(item["order"].get("price") or 0.0)
            for item in plan["planned_orders"]
            if item["order"].get("side") == "sell"
        )
        fallback_eq = float(starting_cash) + sell_notional_sum
        if math.isfinite(fallback_eq) and fallback_eq > 0.0:
            equity_ref = fallback_eq
    unliquidated_sell_notional = 0.0

    raw_eff_cap = _finite_float(plan.get("effective_max_total_weight"))
    if raw_eff_cap is None:
        raw_eff_cap = min(float(spec.max_total_weight), float(spec.to_risk_policy().max_total))
    effective_cap = max(0.0, float(raw_eff_cap))

    cur_inv_w = _finite_float(plan.get("current_invested_weight"))
    if equity_ref is not None and equity_ref > 0.0:
        if cur_inv_w is not None:
            invested_notional = max(0.0, float(cur_inv_w) * float(equity_ref))
        else:
            cash_pre = _finite_float(plan.get("cash_pre_decision"))
            cash_ref = cash_pre if cash_pre is not None else float(starting_cash)
            invested_notional = max(0.0, float(equity_ref) - float(cash_ref))
    else:
        invested_notional = 0.0

    for item in plan["planned_orders"]:
        order = dict(item["order"])
        risk_dec = dict(item["risk_decision"])
        tk = order["ticker"]
        fill_id = deterministic_fill_id(order["order_id"])

        if item.get("pre_rejected"):
            if order.get("side") == "sell":
                req_qty = int(order.get("quantity") or 0)
                ref_px = _finite_pos(order.get("price"))
                if req_qty > 0 and ref_px is not None:
                    unliquidated_sell_notional += float(req_qty) * ref_px
            executions.append({
                "order": order,
                "risk_decision": risk_dec,
                "filled_above_allowed": False,
                "fill": {
                    "fill_id": fill_id,
                    "ticker": tk,
                    "side": order["side"],
                    "requested_quantity": int(order["quantity"]),
                    "filled_quantity": 0,
                    "cancelled_quantity": int(order["quantity"]),
                    "remaining_quantity": 0,
                    "status": "rejected",
                    "reason": ",".join(risk_dec.get("reasons") or ["risk_rejected"]),
                    "cost_version": costs.version,
                    "capacity_basis": spec.capacity_mode,
                    "fill_price": 0.0,
                    "gross_value": 0.0,
                    "commission": 0.0,
                    "tax": 0.0,
                    "slippage_bps": 0.0,
                    "net_cash_change": 0.0,
                },
            })
            continue

        exec_bar = execution_bars_by_ticker.get(tk)
        if exec_bar is None:
            fill = {
                "fill_id": fill_id,
                "ticker": tk,
                "side": order["side"],
                "requested_quantity": int(order["quantity"]),
                "filled_quantity": 0,
                "cancelled_quantity": int(order["quantity"]),
                "remaining_quantity": 0,
                "status": "rejected",
                "reason": "open_unavailable",
                "cost_version": costs.version,
                "capacity_basis": spec.capacity_mode,
                "fill_price": 0.0,
                "gross_value": 0.0,
                "commission": 0.0,
                "tax": 0.0,
                "slippage_bps": 0.0,
                "net_cash_change": 0.0,
            }
        else:
            # Normalize bar open field for execute_open (uses unadjusted raw_open!)
            bar_for_exec = dict(exec_bar)
            if "open" not in bar_for_exec and bar_for_exec.get("raw_open") is not None:
                bar_for_exec["open"] = bar_for_exec["raw_open"]
            hist_vols = [
                {
                    **dict(b),
                    "volume": b.get("volume_shares") if b.get("volume_shares") is not None else b.get("volume"),
                }
                for b in historical_bars_by_ticker.get(tk, ())
            ]
            # Odd-lot closeouts override lot_size=1 on a temporary CostSchedule copy
            order_costs = (
                CostSchedule(
                    market=costs.market,
                    instrument=costs.instrument,
                    effective_from=costs.effective_from,
                    effective_to=costs.effective_to,
                    commission_rate=costs.commission_rate,
                    minimum_commission=costs.minimum_commission,
                    tax_rate=costs.tax_rate,
                    slippage_bps=costs.slippage_bps,
                    impact_bps=costs.impact_bps,
                    lot_size=1,
                    version=costs.version,
                )
                if order.get("odd_lot_exempt")
                else costs
            )
            fill = execute_open(
                order,
                bar_for_exec,
                hist_vols,
                order_costs,
                capacity_mode=spec.capacity_mode,
                adv_participation_rate=spec.adv_participation_rate,
                max_adv_participation=spec.max_adv_participation,
                require_ingested_before_issued=(spec.pit_mode == "live_pit"),
            )
            fill["fill_id"] = fill_id
            if fill.get("status") in {"rejected"}:
                fill.setdefault("fill_price", 0.0)
                fill.setdefault("gross_value", 0.0)
                fill.setdefault("commission", 0.0)
                fill.setdefault("tax", 0.0)
                fill.setdefault("slippage_bps", 0.0)
                fill.setdefault("net_cash_change", 0.0)
            if order["side"] == "buy":
                fill = _recompute_buy_fill_for_cash(fill, order, running_cash, order_costs, spec.capacity_mode)
                if equity_ref is not None and equity_ref > 0.0:
                    max_invested_notional = effective_cap * float(equity_ref)
                    remaining_buy_notional = max(0.0, max_invested_notional - invested_notional)
                    fill = _recompute_buy_fill_for_exposure_cap(
                        fill, order, remaining_buy_notional, order_costs, spec.capacity_mode
                    )

        allowed_qty = int(risk_dec.get("allowed_quantity") or 0)
        filled_qty = int(fill.get("filled_quantity") or 0)
        filled_above_allowed = filled_qty > allowed_qty

        running_cash += float(fill.get("net_cash_change") or 0.0)
        if order["side"] == "sell":
            if filled_qty > 0:
                sell_ref_px = _finite_pos(order.get("price")) or _finite_pos(fill.get("fill_price"))
                if sell_ref_px is not None:
                    invested_notional = max(0.0, invested_notional - float(filled_qty) * sell_ref_px)
            req_qty = int(order.get("quantity") or 0)
            unfilled_qty = max(0, req_qty - filled_qty)
            if unfilled_qty > 0:
                ref_px = _finite_pos(order.get("price")) or _finite_pos(fill.get("fill_price"))
                if ref_px is not None:
                    unliquidated_sell_notional += float(unfilled_qty) * ref_px
        elif order["side"] == "buy" and filled_qty > 0:
            invested_notional += float(fill.get("gross_value") or 0.0)
        if order["side"] == "sell" and order.get("is_mandatory_exit") and tk in updated_pos_states:
            updated_pos_states[tk] = reconcile_position_exit_execution(
                updated_pos_states[tk],
                fill,
                exit_reason=order.get("exit_reason"),
            )
        executions.append({
            "order": order,
            "risk_decision": risk_dec,
            "filled_above_allowed": filled_above_allowed,
            "fill": fill,
        })

    base_unorderable = _finite_pos(plan.get("unorderable_sell_weight")) or 0.0
    base_unmet_cap = _finite_pos(plan.get("unmet_cap_reduction_weight")) or 0.0
    exec_unliquidated_w = (
        (unliquidated_sell_notional / equity_ref)
        if (equity_ref is not None and equity_ref > 0.0)
        else 0.0
    )
    unliquidated_halted_weight = base_unorderable + base_unmet_cap + exec_unliquidated_w
    if not math.isfinite(unliquidated_halted_weight):
        unliquidated_halted_weight = 0.0
    unliquidated_halted_weight = max(0.0, min(1.0, float(unliquidated_halted_weight)))

    return {
        "executions": executions,
        "ending_cash_estimated": running_cash,
        "updated_position_risk_states": updated_pos_states,
        "kill_switch": plan["kill_switch"],
        "unmet_cap_reduction_weight": float(base_unmet_cap),
        "unliquidated_halted_weight": float(unliquidated_halted_weight),
    }
