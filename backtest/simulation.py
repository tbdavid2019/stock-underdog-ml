"""Deterministic, conservative primitives shared by historical and paper trading.

Prices used by this module are unadjusted.  The caller supplies a versioned,
market-specific fee schedule and opening-auction observations available before
the order decision.  Missing cost or opening-volume history is never filled in.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import math
from statistics import median
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

_MARKET_TIMEZONES: dict[str, ZoneInfo] = {
    "TW": ZoneInfo("Asia/Taipei"),
    "TWSE": ZoneInfo("Asia/Taipei"),
    "TPEX": ZoneInfo("Asia/Taipei"),
    "US": ZoneInfo("America/New_York"),
    "NYSE": ZoneInfo("America/New_York"),
    "NASDAQ": ZoneInfo("America/New_York"),
}


@dataclass(frozen=True)
class CostSchedule:
    market: str
    instrument: str
    effective_from: date
    commission_rate: float
    minimum_commission: float
    tax_rate: float
    slippage_bps: float
    impact_bps: float
    lot_size: int
    version: str
    effective_to: date | None = None

    def __post_init__(self):
        for field in ("commission_rate", "minimum_commission", "tax_rate", "slippage_bps", "impact_bps"):
            v = getattr(self, field)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"invalid cost schedule {field}")
        if self.lot_size < 1 or not self.version or not self.market or not self.instrument:
            raise ValueError("cost schedule requires market, instrument, positive lot size and version")
        if self.effective_to is not None and self.effective_to < self.effective_from:
            raise ValueError("cost schedule effective_to precedes effective_from")


def _when(value: Any) -> datetime:
    result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return result.astimezone(timezone.utc)


def _day(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _number(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    return _number(value)


def _int_param(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def execute_open(
    signal: Mapping[str, Any],
    bar: Mapping[str, Any],
    historical_volumes: Sequence[Mapping[str, Any]],
    costs: CostSchedule | None,
    *,
    capacity_mode: str = "strict_open_volume",
    adv_participation_rate: float = 0.0005,
    max_adv_participation: float | None = None,
    require_ingested_before_issued: bool = False,
) -> dict[str, Any]:
    """Execute against the next eligible open using exclusively pre-decision liquidity.

    `historical_volumes` carries date, volume (or volume_shares), open_volume, and
    optional timezone-aware available_at. Rows without available_at are accepted only
    from dates strictly before the signal's decision session and the target session.
    An order remainder is cancelled in that session.
    """
    if costs is None:
        raise ValueError("cost schedule is required")
    if capacity_mode not in {"strict_open_volume", "adv_proxy"}:
        raise ValueError(f"unsupported capacity_mode: {capacity_mode}")
    adv_rate = _finite_number(adv_participation_rate)
    if adv_rate is None or adv_rate <= 0 or adv_rate > 0.10:
        raise ValueError("adv_participation_rate must be finite and in (0, 0.10]")
    max_adv_rate: float | None = None
    if max_adv_participation is not None:
        max_adv_rate = _finite_number(max_adv_participation)
        if max_adv_rate is None or max_adv_rate <= 0 or max_adv_rate > 1.0:
            raise ValueError("max_adv_participation must be finite and in (0, 1.0]")

    issued = _when(signal["issued_at"])
    raw_market = signal.get("market")
    mkt_key = str(raw_market).strip().upper() if raw_market is not None else ""
    if mkt_key in _MARKET_TIMEZONES:
        issued_market_date = issued.astimezone(_MARKET_TIMEZONES[mkt_key]).date()
    else:
        issued_market_date = issued.date()
    opened = _when(bar["open_at"])
    session = _day(bar["date"])
    if session < costs.effective_from or (costs.effective_to is not None and session > costs.effective_to):
        raise ValueError("cost schedule is not effective for the session")
    side = signal.get("side")
    if side not in {"buy", "sell"}:
        raise ValueError("side must be buy or sell")
    quantity = _number(signal.get("quantity"))
    if quantity is None or quantity <= 0 or quantity != int(quantity):
        raise ValueError("quantity must be a positive integer")
    qty = int(quantity)
    if qty % costs.lot_size:
        raise ValueError("quantity does not satisfy lot size")
    base = {
        "ticker": signal.get("ticker"),
        "side": side,
        "requested_quantity": qty,
        "filled_quantity": 0,
        "cancelled_quantity": qty,
        "remaining_quantity": 0,
        "status": "rejected",
        "cost_version": costs.version,
        "session": session.isoformat(),
        "capacity_basis": capacity_mode,
    }

    def reject(reason: str):
        return {**base, "reason": reason}

    if opened <= issued:
        return reject("signal_not_available_before_open")
    if bar.get("suspended"):
        return reject("suspended")
    if bar.get("limit_locked"):
        return reject("limit_locked")
    price = _number(bar.get("open"))
    if price is None or price <= 0:
        return reject("open_unavailable")

    daily: dict[date, Any] = {}
    has_split_event = False
    missing_cum_factor = False
    for row in historical_volumes:
        try:
            observed = _day(row["date"])
            # A historical row from the target session can never serve as an opening capacity estimate.
            if observed >= session or observed > issued_market_date:
                continue
            if row.get("available_at"):
                if _when(row["available_at"]) > issued:
                    continue
            elif observed >= issued_market_date:
                continue
            if require_ingested_before_issued and row.get("ingested_at") is not None:
                if _when(row["ingested_at"]) > issued:
                    continue
        except (KeyError, TypeError, ValueError):
            continue

        if capacity_mode == "strict_open_volume":
            ov, dv = _number(row.get("open_volume")), _number(row.get("volume"))
            if ov is None or dv is None or ov <= 0 or dv <= 0:
                continue
            entry: Any = (ov, dv)
        else:
            raw_sr = row.get("split_ratio")
            sr_val: float | None = None
            if raw_sr is not None:
                sr_val = _finite_number(raw_sr)
                if sr_val is None or sr_val <= 0:
                    continue
                if abs(sr_val - 1.0) > 1e-12:
                    has_split_event = True
            raw_cum = row.get("cumulative_split_factor")
            if raw_cum is None:
                missing_cum_factor = True
                if has_split_event:
                    raise ValueError("cumulative_split_factor required when split_ratio != 1.0")
                split_factor: float | None = 1.0
            else:
                split_factor = _finite_number(raw_cum)
                if has_split_event and missing_cum_factor:
                    raise ValueError("cumulative_split_factor required when split_ratio != 1.0")
            raw_vol = row.get("volume_shares")
            if raw_vol is None:
                raw_vol = row.get("volume")
            dv = _number(raw_vol)
            if dv is None or dv <= 0 or split_factor is None or split_factor <= 0:
                continue
            entry = dv * split_factor

        # Duplicate dates are ambiguous rather than an extra observation.
        if observed in daily:
            daily[observed] = None
        else:
            daily[observed] = entry

    if capacity_mode == "adv_proxy" and has_split_event and missing_cum_factor:
        raise ValueError("cumulative_split_factor required when split_ratio != 1.0")

    values = [x for _, x in sorted(daily.items()) if x is not None][-20:]
    if len(values) < 10:
        return reject("capacity_unavailable")

    if capacity_mode == "strict_open_volume":
        strict_rate = 0.01 if max_adv_rate is None else min(0.01, max_adv_rate)
        capacity = min(median(x[0] for x in values) * strict_rate,
                       sum(x[1] for x in values) / len(values) * strict_rate)
    else:
        effective_rate = adv_rate if max_adv_rate is None else min(adv_rate, max_adv_rate)
        capacity = median(values) * effective_rate

    filled = min(qty, math.floor(capacity / costs.lot_size) * costs.lot_size)
    if filled < costs.lot_size:
        return reject("capacity_unavailable")
    # Impact is a configurable non-negative bps per unit of participation.
    slip_bps = costs.slippage_bps + costs.impact_bps * filled / capacity
    execution_price = price * (1 + slip_bps / 10000 * (1 if side == "buy" else -1))
    if execution_price <= 0:
        return reject("invalid_execution_price")
    notional = execution_price * filled
    commission = max(costs.minimum_commission, notional * costs.commission_rate)
    tax = notional * costs.tax_rate if side == "sell" else 0.0
    return {
        **base,
        "status": "filled" if filled == qty else "partially_filled",
        "reason": None if filled == qty else "capacity_limited",
        "filled_quantity": filled,
        "cancelled_quantity": qty - filled,
        "fill_price": execution_price,
        "gross_value": notional,
        "commission": commission,
        "tax": tax,
        "slippage_bps": slip_bps,
        "capacity": capacity,
        "capacity_sample_count": len(values),
        "net_cash_change": (-notional - commission - tax) if side == "buy" else (notional - commission - tax),
    }


def validate_portfolio_walk_forward_params(
    test: int,
    horizon: int,
    max_holding_days: int,
    purge_sessions: int,
) -> None:
    """Enforce OOS sample-size and label-purge floors for portfolio backtests."""
    test_n = _int_param(test, "test")
    horizon_n = _int_param(horizon, "horizon")
    hold_n = _int_param(max_holding_days, "max_holding_days")
    purge_n = _int_param(purge_sessions, "purge_sessions")
    if test_n < 30:
        raise ValueError("portfolio walk-forward test window must be >= 30 sessions")
    if horizon_n <= 0 or hold_n < 0:
        raise ValueError("horizon must be > 0 and max_holding_days must be >= 0")
    required_purge = max(horizon_n, hold_n)
    if purge_n < required_purge:
        raise ValueError(
            f"purge_sessions ({purge_n}) must be >= max(horizon, max_holding_days) ({required_purge})"
        )


def walk_forward_windows(
    sessions: Sequence[str],
    *,
    calibration: int = 120,
    test: int = 20,
    horizon: int = 1,
    purge_sessions: int | None = None,
    embargo_sessions: int = 0,
) -> list[dict[str, list[str]]]:
    """Return ordered OOS folds with purged labels before test and embargoed indices excluded from subsequent train."""
    calibration_n = _int_param(calibration, "calibration")
    test_n = _int_param(test, "test")
    horizon_n = _int_param(horizon, "horizon")
    embargo_n = _int_param(embargo_sessions, "embargo_sessions")
    purge_n = horizon_n if purge_sessions is None else _int_param(purge_sessions, "purge_sessions")

    if calibration_n <= 0 or test_n <= 0 or horizon_n <= 0:
        raise ValueError("calibration, test and horizon must be positive")
    if purge_n < 0 or embargo_n < 0:
        raise ValueError("purge_sessions and embargo_sessions must be non-negative")
    if horizon_n >= calibration_n or purge_n >= calibration_n:
        raise ValueError("calibration, test and horizon must define a nonempty train window")

    dates = [_day(s).isoformat() for s in sessions]
    if dates != sorted(set(dates)):
        raise ValueError("sessions must be unique and strictly chronological")

    folds: list[dict[str, list[str]]] = []
    prior_embargo_indices: set[int] = set()
    for start in range(calibration_n, len(dates) - test_n + 1, test_n):
        train_start = start - calibration_n
        train_end = start - purge_n
        train_indices = [idx for idx in range(train_start, train_end) if idx not in prior_embargo_indices]
        if not train_indices:
            raise ValueError("embargo leaves an empty train window")
        test_end = start + test_n
        embargo_end = min(len(dates), test_end + embargo_n)
        folds.append({
            "train": [dates[idx] for idx in train_indices],
            "purged": dates[train_end:start],
            "test": dates[start:test_end],
            "embargo": dates[test_end:embargo_end],
        })
        if embargo_n > 0:
            prior_embargo_indices.update(range(test_end, embargo_end))
    return folds
