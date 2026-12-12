"""Strict Point-in-Time (PIT) signal engine, canonical StrategySpec, and Foundation Model adapter.

Enforces:
- Deterministic `canonical_json` & `compute_canonical_sha256` (`sort_keys=True`,
  `allow_nan=False`, `round(float, 10)`, `set` -> sorted `list`, `date`/`datetime` -> UTC ISO-8601).
- Frozen `StrategySpec` capturing full economic, factor, macro, exit, risk, and
  foundation-model cutoff configuration (`config_sha256`).
- Market-aware decision timestamps (`18:00 Asia/Taipei` for TW, `17:00 America/New_York` for US)
  respecting DST and `core/market_calendar.py`.
- Dynamic factor engine reading strictly `<= decision_at` from `backtest_daily_bars`,
  `CovariateStore`, `sec_edgar_pit`, `mops_pit`, and `tw_institutional_daily`
  (never legacy `predictions` or `load_local_close_series`).
- Foundation model adapter reading ONLY immutable `ForecastStore` (`forecast_records`)
  with `strict_tz=True` and per-day `model_weight_cutoff_date` contamination checks.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import duckdb
import numpy as np

from backtest.exit_rules import ExitPolicy, apply_exit_policy_to_risk_policy
from backtest.factor_lab import estimate_rolling_market_beta, neutralize_factor_cross_section
from backtest.regime_allocator import (
    AlphaSleeveSpec,
    RegimeAllocatorSpec,
    SleeveSignalResult,
    allocate_sleeve_weights,
    classify_pit_regime,
)
from backtest.risk import RiskPolicy
from core.duckdb_lock import DuckDBBusyError
from core.market_calendar import MarketCalendar
from data.covariate_store import CovariateStore
from data.forecast_store import ForecastStore, _as_utc as forecast_as_utc
from data.mops_pit import MOPS_BLACK_SWAN_CLAUSES, query_mops_black_swans_pit, query_mops_revenue_pit
from data.sec_edgar_pit import BLACK_SWAN_8K_ITEMS, query_sec_black_swans_pit, query_sec_facts_pit

TZ_TAIPEI = ZoneInfo("Asia/Taipei")
TZ_NY = ZoneInfo("America/New_York")

_MARKET_DECISION_HOUR: dict[str, tuple[ZoneInfo, int, int]] = {
    "TW": (TZ_TAIPEI, 18, 0),
    "US": (TZ_NY, 17, 0),
}
_MARKET_CLOSE_HOUR: dict[str, tuple[ZoneInfo, int, int]] = {
    "TW": (TZ_TAIPEI, 13, 30),
    "US": (TZ_NY, 16, 0),
}
_MARKET_DEFAULT_CURRENCY: dict[str, str] = {"TW": "TWD", "US": "USD"}
_MARKET_DEFAULT_BENCHMARK: dict[str, str] = {"TW": "0050.TW", "US": "SPY"}
_SUPPORTED_SIGNAL_SOURCES = ("factor_composite", "foundation_model", "multi_sleeve")
_SUPPORTED_MISSING_POLICIES = ("exclude", "reweight_available")
_SUPPORTED_PIT_MODES = ("replay_vintage_id", "live_pit")
_SUPPORTED_CAPACITY_MODES = ("strict_open_volume", "adv_proxy")
_SUPPORTED_NEUTRALIZATION_MODES = ("none", "sector", "beta", "sector_beta")
_PIT_VERIFIED_SECTOR_VINTAGES: frozenset[str] = frozenset({"pit_versioned"})

_MODEL_ALIASES: dict[str, str] = {
    "moirai": "moirai",
    "moirai-1": "moirai",
    "moirai-1.0": "moirai",
    "moirai-2": "moirai",
    "moirai2": "moirai",
    "moirai-2.0": "moirai",
    "timesfm": "timesfm",
    "timesfm-1": "timesfm",
    "timesfm-1.0": "timesfm",
    "timesfm-2": "timesfm",
    "timesfm-2.0": "timesfm",
    "timestral": "timestral",
    "chronos": "chronos",
    "chronos-bolt": "chronos",
}

_SEC_REVENUE_CONCEPTS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
)
_SEC_INCOME_CONCEPTS: tuple[str, ...] = (
    "NetIncomeLoss",
    "EarningsPerShareDiluted",
)
_SEC_EQUITY_CONCEPTS: tuple[str, ...] = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)


def _require_aware_datetime(value: Any, name: str = "timestamp") -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = forecast_as_utc(value, reject_naive=True)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return parsed


def _parse_date(value: date | datetime | str, name: str = "date") -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{name} must not be empty")
        return date.fromisoformat(text[:10])
    raise ValueError(f"invalid {name}: {value!r}")


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _normalize_canonical(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"non-finite float is not allowed in canonical JSON: {obj!r}")
        rounded = round(val, 10)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, datetime):
        if obj.tzinfo is None or obj.utcoffset() is None:
            raise ValueError("naive datetime is not allowed in canonical JSON")
        return obj.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Enum):
        return _normalize_canonical(obj.value)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _normalize_canonical(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return _normalize_canonical(asdict(obj))
    if isinstance(obj, Mapping):
        normalized_dict: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = k.isoformat() if isinstance(k, (date, datetime)) else str(k)
            normalized_dict[key_str] = _normalize_canonical(v)
        return normalized_dict
    if isinstance(obj, (set, frozenset)):
        items = [_normalize_canonical(item) for item in obj]
        return sorted(
            items,
            key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False),
        )
    if isinstance(obj, (list, tuple)):
        return [_normalize_canonical(item) for item in obj]
    raise TypeError(f"unsupported type for canonical JSON: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Serialize `obj` deterministically with sorted keys, finite rounded floats, and UTC ISO dates."""
    normalized = _normalize_canonical(obj)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)


def compute_canonical_sha256(obj: Any) -> str:
    """Return lowercase hex SHA-256 of `canonical_json(obj)`."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def normalize_model_name(name: str | None) -> str:
    """Normalize foundation model aliases (e.g. 'MOIRAI-2' / 'moirai' -> 'moirai')."""
    raw = str(name or "").strip().lower()
    if not raw:
        return ""
    slug = re.sub(r"[\s_]+", "-", raw)
    return _MODEL_ALIASES.get(slug, slug)


def is_pretraining_contaminated(
    signal_date: date | datetime | str,
    model_weight_cutoff_date: date | datetime | str | None,
) -> bool:
    """Return True if `signal_date <= cutoff` or if `model_weight_cutoff_date` is unknown (`None`)."""
    if model_weight_cutoff_date is None or (
        isinstance(model_weight_cutoff_date, str) and not model_weight_cutoff_date.strip()
    ):
        return True
    sig_d = _parse_date(signal_date, "signal_date")
    cutoff_d = _parse_date(model_weight_cutoff_date, "model_weight_cutoff_date")
    return sig_d <= cutoff_d


def market_decision_timestamp(
    session_date: date | datetime | str,
    market: str,
    *,
    require_trading_day: bool = False,
) -> datetime:
    """Return timezone-aware daily decision timestamp for `market` on `session_date`.

    - TW: 18:00 Asia/Taipei
    - US: 17:00 America/New_York (DST-aware via ZoneInfo)
    """
    mkt = MarketCalendar.resolve_market(market)
    if mkt not in _MARKET_DECISION_HOUR:
        raise ValueError(f"unsupported market for signal decision timestamp: {market!r}")
    sess_d = _parse_date(session_date, "session_date")
    if require_trading_day and not MarketCalendar.is_trading_day(sess_d, market_or_ticker=mkt):
        raise ValueError(f"{sess_d.isoformat()} is not a trading day for market {mkt}")
    tz, hour, minute = _MARKET_DECISION_HOUR[mkt]
    return datetime.combine(sess_d, dtime(hour, minute), tz)


def market_session_close(
    session_date: date | datetime | str,
    market: str,
) -> datetime:
    """Return timezone-aware regular market close timestamp for `market` on `session_date`."""
    mkt = MarketCalendar.resolve_market(market)
    if mkt not in _MARKET_CLOSE_HOUR:
        raise ValueError(f"unsupported market for session close timestamp: {market!r}")
    sess_d = _parse_date(session_date, "session_date")
    tz, hour, minute = _MARKET_CLOSE_HOUR[mkt]
    return datetime.combine(sess_d, dtime(hour, minute), tz)


def _count_trading_sessions_after(
    latest_bar_d: date,
    session_d: date,
    market: str,
) -> int:
    if latest_bar_d >= session_d:
        return 0
    count = 0
    cur = latest_bar_d + timedelta(days=1)
    while cur <= session_d:
        if MarketCalendar.is_trading_day(cur, market_or_ticker=market):
            count += 1
        cur += timedelta(days=1)
    return count


@dataclass(frozen=True)
class StrategySpec:
    """Frozen, tamper-hashed full economic strategy configuration."""

    strategy_name: str = "factor_composite_v1"
    market: str = "TW"
    currency: str = "TWD"
    signal_source: str = "factor_composite"
    benchmark_ticker: str = ""
    risk_free_source: str = "zero"
    risk_free_constant_annual_pct: float = 0.0
    cost_schedule_version: str = "tw-stock-v1"

    # Portfolio & optimizer configuration
    max_holding_days: int = 10
    rebalance_every_n_days: int = 5
    top_k: int = 10
    max_single_weight: float = 0.10
    max_sector_weight: float = 0.30
    max_group_weight: float = 0.40
    max_total_weight: float = 1.0
    max_adv_participation: float = 0.01
    risk_aversion: float = 1.0
    turnover_penalty: float = 0.0
    cov_lookback_days: int = 60
    daily_vol_scale: float = 0.002
    missing_policy: str = "reweight_available"
    min_valid_tickers: int = 5

    # Dynamic factor windows & weights
    momentum_lookback_days: int = 20
    ma_trend_window: int = 20
    pullback_band: float = 0.05
    vol_window: int = 20
    inst_window: int = 5
    momentum_weight: float = 0.35
    pullback_weight: float = 0.25
    low_vol_weight: float = 0.20
    inst_weight: float = 0.20
    fundamental_weight: float = 0.0
    use_sec_mops_fundamentals: bool = False
    use_black_swan_filter: bool = True
    black_swan_lookback_days: int = 5
    use_macro_regime_gate: bool = True
    vix_defensive_threshold: float = 25.0
    vix_defensive_exposure: float = 0.5
    hyg_ief_ma_window: int = 20
    hyg_ief_defensive_exposure: float = 0.5

    # Foundation model configuration
    model_name: str | None = None
    model_revision: str | None = None
    model_weight_hash: str | None = None
    model_weight_cutoff_date: date | str | None = None
    model_cutoff_source: str | None = None
    forecast_horizon: int = 1
    target_type: str = "price"

    # ExitPolicy / RiskPolicy / PIT / Execution binding
    min_rank_keep: int | None = None
    atr_window: int = 14
    atr_stop_multiplier: float = 2.5
    kill_switch_drawdown: float = 0.10
    kill_switch_cooldown_sessions: int = 10
    risk_policy_version: str = "risk-v1"
    cash_buffer_bps: float = 50.0
    capacity_mode: str = "strict_open_volume"
    adv_participation_rate: float = 0.0005
    pit_mode: str = "replay_vintage_id"
    vintage_id: str | None = None

    # Optional multi-sleeve & PIT regime allocator configuration
    sleeves: tuple[AlphaSleeveSpec, ...] | None = None
    regime_allocator: RegimeAllocatorSpec | None = None
    neutralization_mode: str = "none"

    def __post_init__(self) -> None:
        if not str(self.strategy_name or "").strip():
            raise ValueError("strategy_name must not be empty")
        mkt = str(self.market or "").strip().upper()
        if mkt not in _MARKET_DEFAULT_CURRENCY:
            raise ValueError(f"unsupported market: {self.market!r}; expected 'TW' or 'US'")
        object.__setattr__(self, "market", mkt)

        ccy = str(self.currency or "").strip().upper()
        expected_ccy = _MARKET_DEFAULT_CURRENCY[mkt]
        if ccy != expected_ccy:
            raise ValueError(f"currency {ccy!r} does not match market {mkt!r} (expected {expected_ccy!r})")
        object.__setattr__(self, "currency", ccy)

        if not str(self.benchmark_ticker or "").strip():
            object.__setattr__(self, "benchmark_ticker", _MARKET_DEFAULT_BENCHMARK[mkt])
        else:
            object.__setattr__(self, "benchmark_ticker", str(self.benchmark_ticker).strip().upper())

        if self.signal_source not in _SUPPORTED_SIGNAL_SOURCES:
            raise ValueError(f"unsupported signal_source: {self.signal_source!r}")
        if self.missing_policy not in _SUPPORTED_MISSING_POLICIES:
            raise ValueError(f"unsupported missing_policy: {self.missing_policy!r}")
        if self.pit_mode not in _SUPPORTED_PIT_MODES:
            raise ValueError(f"unsupported pit_mode: {self.pit_mode!r}")
        if self.capacity_mode not in _SUPPORTED_CAPACITY_MODES:
            raise ValueError(f"unsupported capacity_mode: {self.capacity_mode!r}")
        if self.neutralization_mode not in _SUPPORTED_NEUTRALIZATION_MODES:
            raise ValueError(f"unsupported neutralization_mode: {self.neutralization_mode!r}")

        if not str(self.cost_schedule_version or "").strip():
            raise ValueError("cost_schedule_version must not be empty")
        if not str(self.risk_free_source or "").strip():
            raise ValueError("risk_free_source must not be empty")
        if not str(self.risk_policy_version or "").strip():
            raise ValueError("risk_policy_version must not be empty")

        int_positive = (
            ("rebalance_every_n_days", 1),
            ("top_k", 1),
            ("cov_lookback_days", 2),
            ("min_valid_tickers", 1),
            ("momentum_lookback_days", 1),
            ("ma_trend_window", 1),
            ("vol_window", 2),
            ("inst_window", 1),
            ("forecast_horizon", 1),
            ("hyg_ief_ma_window", 2),
        )
        for name, minimum in int_positive:
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        int_nonneg = (
            "max_holding_days",
            "black_swan_lookback_days",
            "atr_window",
            "kill_switch_cooldown_sessions",
        )
        for name in int_nonneg:
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative integer")

        if self.min_rank_keep is not None:
            if isinstance(self.min_rank_keep, bool) or not isinstance(self.min_rank_keep, int) or self.min_rank_keep < 0:
                raise ValueError("min_rank_keep must be None or a non-negative integer")

        unit_bounds = (
            ("max_single_weight", 0.0, 1.0, False),
            ("max_sector_weight", 0.0, 1.0, False),
            ("max_group_weight", 0.0, 1.0, False),
            ("max_total_weight", 0.0, 1.0, False),
            ("max_adv_participation", 0.0, 1.0, False),
            ("kill_switch_drawdown", 0.0, 1.0, True),
            ("vix_defensive_exposure", 0.0, 1.0, True),
            ("hyg_ief_defensive_exposure", 0.0, 1.0, True),
            ("adv_participation_rate", 0.0, 0.10, False),
        )
        for name, lo, hi, allow_zero in unit_bounds:
            num = _finite_float(getattr(self, name))
            if num is None or num > hi or (num < lo if allow_zero else num <= lo):
                raise ValueError(f"{name} out of valid range ({lo}, {hi}]")

        nonneg_floats = (
            "risk_aversion",
            "turnover_penalty",
            "pullback_band",
            "momentum_weight",
            "pullback_weight",
            "low_vol_weight",
            "inst_weight",
            "fundamental_weight",
            "vix_defensive_threshold",
            "atr_stop_multiplier",
            "cash_buffer_bps",
        )
        for name in nonneg_floats:
            num = _finite_float(getattr(self, name))
            if num is None or num < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")

        for name in ("daily_vol_scale",):
            num = _finite_float(getattr(self, name))
            if num is None or num <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")

        rf_pct = _finite_float(self.risk_free_constant_annual_pct)
        if rf_pct is None:
            raise ValueError("risk_free_constant_annual_pct must be finite")

        if self.model_weight_cutoff_date is not None:
            if isinstance(self.model_weight_cutoff_date, str) and not self.model_weight_cutoff_date.strip():
                object.__setattr__(self, "model_weight_cutoff_date", None)
            else:
                object.__setattr__(
                    self,
                    "model_weight_cutoff_date",
                    _parse_date(self.model_weight_cutoff_date, "model_weight_cutoff_date"),
                )

        if self.sleeves is not None:
            if not isinstance(self.sleeves, (list, tuple)):
                raise ValueError("sleeves must be a sequence of AlphaSleeveSpec or mappings")
            coerced_sleeves: list[AlphaSleeveSpec] = []
            for item in self.sleeves:
                if isinstance(item, AlphaSleeveSpec):
                    coerced_sleeves.append(item)
                elif isinstance(item, Mapping):
                    coerced_sleeves.append(AlphaSleeveSpec.from_dict(item))
                else:
                    raise ValueError(f"invalid sleeve entry: {item!r}")
            object.__setattr__(self, "sleeves", tuple(coerced_sleeves))

        if self.regime_allocator is not None:
            if isinstance(self.regime_allocator, Mapping):
                object.__setattr__(self, "regime_allocator", RegimeAllocatorSpec.from_dict(self.regime_allocator))
            elif not isinstance(self.regime_allocator, RegimeAllocatorSpec):
                raise ValueError(f"invalid regime_allocator: {self.regime_allocator!r}")

        if self.signal_source == "multi_sleeve":
            if not self.sleeves:
                raise ValueError("sleeves must be non-empty when signal_source='multi_sleeve'")
            seen_sleeve_ids: set[str] = set()
            for sleeve in self.sleeves:
                if sleeve.sleeve_id in seen_sleeve_ids:
                    raise ValueError(f"duplicate sleeve_id: {sleeve.sleeve_id!r}")
                seen_sleeve_ids.add(sleeve.sleeve_id)
            if self.regime_allocator is None:
                object.__setattr__(self, "regime_allocator", RegimeAllocatorSpec())
            alloc_spec = self.regime_allocator
            sum_min = sum(s.min_weight for s in self.sleeves)
            sum_max = sum(s.max_weight for s in self.sleeves)
            if sum_min > 1.0 + 1e-9 or sum_max < 1.0 - 1e-9:
                raise ValueError(
                    f"infeasible sleeve weight bounds: sum(min_weight)={sum_min}, sum(max_weight)={sum_max}; "
                    "require sum(min_weight) <= 1.0 <= sum(max_weight)"
                )
            n_sleeves = len(self.sleeves)
            if (
                n_sleeves * alloc_spec.min_sleeve_weight > 1.0 + 1e-9
                or n_sleeves * alloc_spec.max_sleeve_weight < 1.0 - 1e-9
            ):
                raise ValueError(
                    f"infeasible regime_allocator sleeve weight bounds for {n_sleeves} sleeves: "
                    f"min_sleeve_weight={alloc_spec.min_sleeve_weight}, max_sleeve_weight={alloc_spec.max_sleeve_weight}"
                )
        else:
            if self.sleeves is not None:
                raise ValueError("sleeves must be None when signal_source != 'multi_sleeve'")
            if self.regime_allocator is not None:
                raise ValueError("regime_allocator must be None when signal_source != 'multi_sleeve'")

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic plain dict representation of the full spec."""
        raw: dict[str, Any] = {}
        for f in fields(self):
            if f.name in ("sleeves", "regime_allocator"):
                continue
            if f.name == "neutralization_mode" and self.neutralization_mode == "none":
                continue
            raw[f.name] = getattr(self, f.name)
        if self.sleeves is not None:
            raw["sleeves"] = [s.to_dict() for s in self.sleeves]
        if self.regime_allocator is not None:
            raw["regime_allocator"] = self.regime_allocator.to_dict()
        return _normalize_canonical(raw)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StrategySpec:
        """Deserialize `StrategySpec`, rejecting unknown keys while tolerating omitted optional defaults."""
        if not isinstance(data, Mapping):
            raise ValueError("StrategySpec payload must be a mapping")
        allowed = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise ValueError(f"unknown StrategySpec keys: {sorted(unknown)}")
        kwargs: dict[str, Any] = dict(data)
        if "neutralization_mode" in kwargs and kwargs["neutralization_mode"] is None:
            kwargs["neutralization_mode"] = "none"
        if "sleeves" in kwargs and kwargs["sleeves"] is not None:
            raw_sleeves = kwargs["sleeves"]
            if not isinstance(raw_sleeves, (list, tuple)):
                raise ValueError("sleeves must be a list or tuple of sleeve specs")
            kwargs["sleeves"] = tuple(
                s if isinstance(s, AlphaSleeveSpec) else AlphaSleeveSpec.from_dict(s)
                for s in raw_sleeves
            )
        if "regime_allocator" in kwargs and kwargs["regime_allocator"] is not None:
            raw_alloc = kwargs["regime_allocator"]
            if not isinstance(raw_alloc, RegimeAllocatorSpec):
                kwargs["regime_allocator"] = RegimeAllocatorSpec.from_dict(raw_alloc)
        if "model_weight_cutoff_date" in kwargs and kwargs["model_weight_cutoff_date"] is not None:
            raw_cutoff = kwargs["model_weight_cutoff_date"]
            if isinstance(raw_cutoff, str) and not raw_cutoff.strip():
                kwargs["model_weight_cutoff_date"] = None
            else:
                kwargs["model_weight_cutoff_date"] = _parse_date(raw_cutoff, "model_weight_cutoff_date")
        return cls(**kwargs)

    def to_canonical_json(self) -> str:
        """Return canonical JSON string for this spec."""
        return canonical_json(self.to_dict())

    @property
    def config_sha256(self) -> str:
        """Deterministic SHA-256 hash of the complete economic strategy configuration."""
        return compute_canonical_sha256(self.to_dict())

    def to_exit_policy(self) -> ExitPolicy:
        """Build `ExitPolicy` consistent with this frozen strategy configuration."""
        return ExitPolicy(
            max_holding_days=self.max_holding_days,
            min_rank_keep=self.min_rank_keep,
            atr_window=self.atr_window,
            atr_stop_multiplier=self.atr_stop_multiplier,
            kill_switch_drawdown=self.kill_switch_drawdown,
            kill_switch_cooldown_sessions=self.kill_switch_cooldown_sessions,
        )

    def to_risk_policy(self) -> RiskPolicy:
        """Build `RiskPolicy` with `ExitPolicy.kill_switch_drawdown` overriding `max_drawdown`."""
        base = RiskPolicy(
            max_single=self.max_single_weight,
            max_sector=self.max_sector_weight,
            max_group=self.max_group_weight,
            max_total=self.max_total_weight,
            max_adv_participation=self.max_adv_participation,
            max_drawdown=self.kill_switch_drawdown,
            version=self.risk_policy_version,
        )
        return apply_exit_policy_to_risk_policy(self.to_exit_policy(), base)


def _table_exists(con: Any, table_name: str) -> bool:
    try:
        row = con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = ? LIMIT 1",
            [table_name],
        ).fetchone()
        return row is not None
    except Exception:
        return False


def _filter_bars_pit(
    raw_bars: Sequence[Mapping[str, Any]],
    session_d: date,
    decision_utc: datetime,
    pit_mode: str,
    stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    by_date: dict[date, tuple[tuple[datetime, datetime, str], dict[str, Any]]] = {}
    min_utc = datetime.min.replace(tzinfo=timezone.utc)
    for row in raw_bars:
        try:
            bar_d = _parse_date(row["date"], "bar.date")
        except (KeyError, TypeError, ValueError):
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        if bar_d > session_d:
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        avail_raw = row.get("available_at")
        if avail_raw is None:
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        try:
            avail_utc = _require_aware_datetime(avail_raw, "bar.available_at").astimezone(timezone.utc)
        except (TypeError, ValueError):
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        if avail_utc > decision_utc:
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        ingest_raw = row.get("ingested_at")
        if pit_mode == "live_pit":
            if ingest_raw is None:
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue
            try:
                ingest_utc = _require_aware_datetime(ingest_raw, "bar.ingested_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue
            if ingest_utc > decision_utc:
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue
        else:
            if ingest_raw is not None:
                try:
                    ingest_utc = _require_aware_datetime(ingest_raw, "bar.ingested_at").astimezone(timezone.utc)
                except (TypeError, ValueError):
                    if stats is not None:
                        stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                    continue
            else:
                ingest_utc = min_utc
        adj_c = _finite_float(row.get("adj_close"))
        if adj_c is None or adj_c <= 0.0:
            continue
        vol = row.get("volume_shares")
        vol_int = int(vol) if vol is not None and not isinstance(vol, bool) else None
        split_r = _finite_float(row.get("split_ratio"))
        if split_r is None or split_r <= 0.0:
            split_r = 1.0
        vintage_str = str(row.get("vintage_id") or "")
        dedup_key = (avail_utc, ingest_utc, vintage_str)
        existing = by_date.get(bar_d)
        if existing is None or dedup_key > existing[0]:
            normalized = {
                **dict(row),
                "date": bar_d,
                "adj_close": adj_c,
                "volume_shares": vol_int,
                "split_ratio": split_r,
                "available_at": avail_utc,
            }
            if ingest_raw is not None:
                normalized["ingested_at"] = ingest_utc
            by_date[bar_d] = (dedup_key, normalized)
    return [by_date[d][1] for d in sorted(by_date)]


def _load_bars_from_con(
    con: Any,
    market: str,
    tickers: Sequence[str],
    start_d: date,
    end_d: date,
    decision_utc: datetime,
    pit_mode: str,
    vintage_id: str | None,
    stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    if not _table_exists(con, "backtest_daily_bars"):
        return []
    clean_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
    if not clean_tickers:
        return []
    placeholders = ",".join("?" for _ in clean_tickers)
    where_parts = [
        "market = ?",
        "date >= ?",
        "date <= ?",
        "available_at <= ?",
        f"ticker IN ({placeholders})",
    ]
    params: list[Any] = [market, start_d, end_d, decision_utc, *clean_tickers]
    if pit_mode == "replay_vintage_id":
        target_v = str(vintage_id).strip() if vintage_id else ""
        if not target_v:
            raise ValueError("vintage_id must be explicitly provided when pit_mode='replay_vintage_id'")
        where_parts.append("vintage_id = ?")
        params.append(target_v)
        sql = f"""
            SELECT market, ticker, date, vintage_id, raw_open, raw_high, raw_low, raw_close,
                   adj_close, adj_factor, volume_shares, open_volume_shares,
                   split_ratio, cash_dividend, currency, source, available_at, ingested_at
            FROM backtest_daily_bars
            WHERE {' AND '.join(where_parts)}
            ORDER BY ticker ASC, date ASC
        """
    else:
        where_parts.append("ingested_at <= ?")
        params.append(decision_utc)
        target_v = str(vintage_id).strip() if vintage_id else ""
        if not target_v:
            # Resolve ONE consistent market vintage visible <= decision_utc instead of mixing rows per-day
            v_row = con.execute(
                """
                SELECT vintage_id, MAX(ingested_at) AS max_ingested_at
                FROM backtest_daily_bars
                WHERE market = ? AND available_at <= ?
                GROUP BY vintage_id
                HAVING MAX(ingested_at) <= ?
                ORDER BY max_ingested_at DESC, vintage_id DESC
                LIMIT 1
                """,
                [market, decision_utc, decision_utc],
            ).fetchone()
            if not v_row or not v_row[0]:
                return []
            target_v = str(v_row[0])
        where_parts.append("vintage_id = ?")
        params.append(target_v)
        sql = f"""
            SELECT market, ticker, date, vintage_id, raw_open, raw_high, raw_low, raw_close,
                   adj_close, adj_factor, volume_shares, open_volume_shares,
                   split_ratio, cash_dividend, currency, source, available_at, ingested_at
            FROM backtest_daily_bars
            WHERE {' AND '.join(where_parts)}
            ORDER BY ticker ASC, date ASC
        """
    rows = con.execute(sql, params).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d_val = r[2].date() if isinstance(r[2], datetime) else r[2]
        if r[16] is None or r[17] is None:
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        try:
            avail = _require_aware_datetime(r[16], "bar.available_at").astimezone(timezone.utc)
            ingest = _require_aware_datetime(r[17], "bar.ingested_at").astimezone(timezone.utc)
        except (TypeError, ValueError):
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        if avail > decision_utc or (pit_mode == "live_pit" and ingest > decision_utc):
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        out.append({
            "market": r[0],
            "ticker": r[1],
            "date": d_val,
            "vintage_id": r[3],
            "raw_open": float(r[4]),
            "raw_high": float(r[5]),
            "raw_low": float(r[6]),
            "raw_close": float(r[7]),
            "adj_close": float(r[8]),
            "adj_factor": float(r[9]),
            "volume_shares": int(r[10]),
            "open_volume_shares": int(r[11]) if r[11] is not None else None,
            "split_ratio": float(r[12]) if r[12] is not None else 1.0,
            "cash_dividend": float(r[13]) if r[13] is not None else 0.0,
            "currency": r[14],
            "source": r[15],
            "available_at": avail,
            "ingested_at": ingest,
        })
    return out


def _compute_cum_split_after(bars: Sequence[Mapping[str, Any]]) -> list[float]:
    """Return multiplier per bar index to normalize pre-split share counts to latest bar share units."""
    n = len(bars)
    mult = [1.0] * n
    running = 1.0
    for idx in range(n - 1, -1, -1):
        mult[idx] = running
        sr = _finite_float(bars[idx].get("split_ratio"))
        if sr is not None and sr > 0.0:
            running *= sr
    return mult


def _split_multiplier_after_date(bars: Sequence[Mapping[str, Any]], target_d: date) -> float:
    mult = 1.0
    for bar in bars:
        if bar["date"] > target_d:
            sr = _finite_float(bar.get("split_ratio"))
            if sr is not None and sr > 0.0:
                mult *= sr
    return mult


def _parse_inst_date(raw: Any) -> date | None:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    s = str(raw or "").strip()
    if not s:
        return None
    if len(s) == 8 and s.isdigit():
        try:
            return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        except ValueError:
            return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _table_columns(con: Any, table_name: str) -> set[str]:
    try:
        rows = con.execute(f"PRAGMA table_info('{table_name}')").fetchall()
        return {str(r[1]).lower() for r in rows}
    except Exception:
        return set()


def _load_tw_institutional_pit(
    con: Any,
    tickers: Sequence[str],
    start_d: date,
    session_d: date,
    decision_utc: datetime,
    pit_mode: str,
    *,
    strict_pit: bool = True,
    stats: dict[str, int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    if not _table_exists(con, "tw_institutional_daily"):
        return {}
    clean_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
    if not clean_tickers:
        return {}
    code_to_tickers: dict[str, list[str]] = {}
    for tk in clean_tickers:
        base = tk.split(".")[0]
        code_to_tickers.setdefault(base, []).append(tk)

    cols = _table_columns(con, "tw_institutional_daily")
    avail_col = "available_at" if "available_at" in cols else "NULL AS available_at"
    ingest_col = "ingested_at" if "ingested_at" in cols else "NULL AS ingested_at"

    raw_codes = sorted(code_to_tickers)
    tk_ph = ",".join("?" for _ in clean_tickers)
    rc_ph = ",".join("?" for _ in raw_codes)
    rows = con.execute(
        f"""
        SELECT date, ticker, raw_code, total_net, created_at, {avail_col}, {ingest_col}
        FROM tw_institutional_daily
        WHERE UPPER(ticker) IN ({tk_ph}) OR UPPER(raw_code) IN ({rc_ph})
        """,
        [*clean_tickers, *raw_codes],
    ).fetchall()

    out: dict[str, list[dict[str, Any]]] = {}
    for raw_date, row_ticker, raw_code, total_net, created_at, avail_raw, ingest_raw in rows:
        inst_d = _parse_inst_date(raw_date)
        if inst_d is None or inst_d < start_d or inst_d > session_d:
            if inst_d is not None and inst_d > session_d and stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        net_val = _finite_float(total_net)
        if net_val is None:
            continue

        # Parse created_at / ingested_at if present
        created_utc: datetime | None = None
        if created_at is not None:
            try:
                created_utc = _require_aware_datetime(created_at, "tw_institutional_daily.created_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue

        ingest_utc: datetime | None = None
        if ingest_raw is not None:
            try:
                ingest_utc = _require_aware_datetime(ingest_raw, "tw_institutional_daily.ingested_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue

        # Determine available_at without silently fabricating 15:30 Asia/Taipei
        if avail_raw is not None:
            try:
                avail_utc = _require_aware_datetime(avail_raw, "tw_institutional_daily.available_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue
        elif strict_pit:
            if created_utc is None:
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue
            avail_utc = created_utc
        else:
            avail_utc = datetime.combine(inst_d, dtime(17, 30), TZ_TAIPEI).astimezone(timezone.utc)

        if avail_utc > decision_utc:
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue

        if pit_mode == "live_pit":
            eff_ingest = ingest_utc if ingest_utc is not None else created_utc
            if eff_ingest is None or eff_ingest > decision_utc:
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue

        matched_tickers: set[str] = set()
        rt_up = str(row_ticker or "").strip().upper()
        if rt_up in clean_tickers:
            matched_tickers.add(rt_up)
        rc_up = str(raw_code or "").strip().upper()
        for tk in code_to_tickers.get(rc_up, []):
            matched_tickers.add(tk)
        for tk in matched_tickers:
            out.setdefault(tk, []).append({
                "date": inst_d,
                "total_net": net_val,
                "available_at": avail_utc,
                "created_at": created_at,
                "ingested_at": ingest_raw,
            })
    return out


def _is_ingest_verified(
    row: Mapping[str, Any],
    decision_utc: datetime,
    pit_mode: str,
    field_label: str,
) -> bool:
    """Return False in replay mode when `ingested_at` is missing-parseable or strictly after `decision_utc`."""
    if pit_mode == "live_pit":
        return True
    ingest_raw = row.get("ingested_at")
    if ingest_raw is None:
        return True
    try:
        ingest_utc = _require_aware_datetime(ingest_raw, field_label).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return False
    return ingest_utc <= decision_utc


def _compute_inst_flow_factor_with_pit(
    inst_rows: Sequence[Mapping[str, Any]],
    bars: Sequence[Mapping[str, Any]],
    session_d: date,
    decision_utc: datetime,
    pit_mode: str,
    inst_window: int,
    *,
    strict_pit: bool = True,
    stats: dict[str, int] | None = None,
) -> tuple[float | None, bool]:
    if len(bars) < 10:
        return None, True
    cum_splits = _compute_cum_split_after(bars)
    adv_vols: list[float] = []
    for bar, mult in zip(bars, cum_splits):
        vol = bar.get("volume_shares")
        if vol is not None and vol > 0:
            adv_vols.append(float(vol) * mult)
    recent_vols = adv_vols[-20:]
    if len(recent_vols) < 10:
        return None, True
    adv_20d = sum(recent_vols) / float(len(recent_vols))
    if not math.isfinite(adv_20d) or adv_20d <= 0.0:
        return None, True

    min_utc = datetime.min.replace(tzinfo=timezone.utc)
    visible_by_date: dict[date, tuple[tuple[bool, datetime, datetime], float, bool]] = {}
    for row in inst_rows:
        inst_d = _parse_inst_date(row.get("date"))
        if inst_d is None or inst_d > session_d:
            if inst_d is not None and inst_d > session_d and stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue

        created_raw = row.get("created_at")
        created_utc: datetime | None = None
        if created_raw is not None:
            try:
                created_utc = _require_aware_datetime(created_raw, "inst.created_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue

        ingest_raw = row.get("ingested_at")
        ingest_utc: datetime | None = None
        if ingest_raw is not None:
            try:
                ingest_utc = _require_aware_datetime(ingest_raw, "inst.ingested_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue

        avail_raw = row.get("available_at")
        if avail_raw is not None:
            try:
                avail_utc = _require_aware_datetime(avail_raw, "inst.available_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue
        elif strict_pit:
            if created_utc is None:
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue
            avail_utc = created_utc
        else:
            avail_utc = datetime.combine(inst_d, dtime(17, 30), TZ_TAIPEI).astimezone(timezone.utc)

        if avail_utc > decision_utc:
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        eff_ingest = ingest_utc if ingest_utc is not None else created_utc
        if pit_mode == "live_pit":
            if eff_ingest is None or eff_ingest > decision_utc:
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue
            row_verified = True
        else:
            row_verified = eff_ingest is None or eff_ingest <= decision_utc

        if row.get("total_net_shares") is not None:
            net_shares = _finite_float(row.get("total_net_shares"))
        else:
            raw_net = _finite_float(row.get("total_net"))
            if raw_net is None:
                continue
            unit = str(row.get("unit") or "lots").strip().lower()
            net_shares = raw_net if unit == "shares" else raw_net * 1000.0
        if net_shares is None:
            continue
        mult = _split_multiplier_after_date(bars, inst_d)
        dedup_key = (row_verified, avail_utc, eff_ingest or min_utc)
        existing = visible_by_date.get(inst_d)
        if existing is None or dedup_key > existing[0]:
            visible_by_date[inst_d] = (dedup_key, net_shares * mult, row_verified)

    if len(visible_by_date) < inst_window:
        return None, True
    recent_dates = sorted(visible_by_date)[-inst_window:]
    recent_inst = [visible_by_date[d][1] for d in recent_dates]
    inst_verified = all(visible_by_date[d][2] for d in recent_dates)
    avg_net_shares = sum(recent_inst) / float(inst_window)
    ratio = avg_net_shares / adv_20d
    if not math.isfinite(ratio):
        return None, True
    return float(ratio), inst_verified


def _compute_inst_flow_factor(
    inst_rows: Sequence[Mapping[str, Any]],
    bars: Sequence[Mapping[str, Any]],
    session_d: date,
    decision_utc: datetime,
    pit_mode: str,
    inst_window: int,
    *,
    strict_pit: bool = True,
    stats: dict[str, int] | None = None,
) -> float | None:
    val, _ = _compute_inst_flow_factor_with_pit(
        inst_rows,
        bars,
        session_d,
        decision_utc,
        pit_mode,
        inst_window,
        strict_pit=strict_pit,
        stats=stats,
    )
    return val


def _query_sec_facts_ro_safe(
    con: Any,
    ticker: str,
    decision_utc: datetime,
    sub_mode: str,
) -> list[dict[str, Any]]:
    try:
        return query_sec_facts_pit(con, ticker, decision_utc, mode=sub_mode)
    except duckdb.InvalidInputException:
        if not _table_exists(con, "sec_edgar_pit_facts"):
            return []
        where_clauses = ["ticker = ?", "available_at <= ?"]
        params: list[Any] = [str(ticker).strip().upper(), decision_utc]
        if sub_mode == "live_pit":
            where_clauses.append("ingested_at <= ?")
            params.append(decision_utc)
        sql = f"""
            WITH ranked AS (
                SELECT ticker, cik, concept, fiscal_period, form, unit, value,
                       filed_date, available_at, ingested_at, accession_no,
                       ROW_NUMBER() OVER (
                           PARTITION BY ticker, concept, fiscal_period
                           ORDER BY available_at DESC, filed_date DESC, accession_no DESC
                       ) AS rn
                FROM sec_edgar_pit_facts
                WHERE {' AND '.join(where_clauses)}
            )
            SELECT ticker, cik, concept, fiscal_period, form, unit, value,
                   filed_date, available_at, ingested_at, accession_no
            FROM ranked
            WHERE rn = 1
            ORDER BY concept ASC, fiscal_period DESC
        """
        rows = con.execute(sql, params).fetchall()
        return [
            {
                "ticker": r[0], "cik": r[1], "concept": r[2], "fiscal_period": r[3],
                "form": r[4], "unit": r[5], "value": r[6], "filed_date": r[7],
                "available_at": r[8], "ingested_at": r[9], "accession_no": r[10],
            }
            for r in rows
        ]


def _query_sec_black_swans_ro_safe(
    con: Any,
    ticker: str,
    decision_utc: datetime,
    sub_mode: str,
    lookback_days: int,
) -> list[dict[str, Any]]:
    try:
        return query_sec_black_swans_pit(con, ticker, decision_utc, mode=sub_mode, lookback_days=lookback_days)
    except duckdb.InvalidInputException:
        if not _table_exists(con, "sec_edgar_pit_events"):
            return []
        where_clauses = [
            "ticker = ?",
            "available_at <= ?",
            "is_black_swan = TRUE",
            "available_at >= ?",
        ]
        params: list[Any] = [
            str(ticker).strip().upper(),
            decision_utc,
            decision_utc - timedelta(days=lookback_days),
        ]
        if sub_mode == "live_pit":
            where_clauses.append("ingested_at <= ?")
            params.append(decision_utc)
        rows = con.execute(
            f"""
            SELECT ticker, cik, accession_no, form, item_code,
                   acceptance_ts_utc, available_at, ingested_at, is_black_swan
            FROM sec_edgar_pit_events
            WHERE {' AND '.join(where_clauses)}
            """,
            params,
        ).fetchall()
        return [
            {"ticker": r[0], "item_code": r[4], "is_black_swan": bool(r[8])}
            for r in rows
            if str(r[4]).strip() in BLACK_SWAN_8K_ITEMS
        ]


def _query_mops_revenue_ro_safe(
    con: Any,
    ticker: str,
    decision_utc: datetime,
    sub_mode: str,
) -> list[dict[str, Any]]:
    try:
        return query_mops_revenue_pit(con, ticker, decision_utc, mode=sub_mode)
    except duckdb.InvalidInputException:
        if not _table_exists(con, "mops_pit_revenue"):
            return []
        where_clauses = ["ticker = ?", "available_at <= ?"]
        params: list[Any] = [str(ticker).strip().upper(), decision_utc]
        if sub_mode == "live_pit":
            where_clauses.append("ingested_at <= ?")
            params.append(decision_utc)
        sql = f"""
            WITH ranked AS (
                SELECT ticker, revenue_ym, revenue, yoy_pct, published_date,
                       available_at, ingested_at, revision_seq,
                       ROW_NUMBER() OVER (
                           PARTITION BY ticker, revenue_ym
                           ORDER BY available_at DESC, revision_seq DESC
                       ) AS rn
                FROM mops_pit_revenue
                WHERE {' AND '.join(where_clauses)}
            )
            SELECT ticker, revenue_ym, revenue, yoy_pct, published_date,
                   available_at, ingested_at, revision_seq
            FROM ranked
            WHERE rn = 1
            ORDER BY revenue_ym DESC
        """
        rows = con.execute(sql, params).fetchall()
        return [
            {
                "ticker": r[0], "revenue_ym": r[1], "revenue": r[2], "yoy_pct": r[3],
                "published_date": r[4], "available_at": r[5], "ingested_at": r[6], "revision_seq": r[7],
            }
            for r in rows
        ]


def _query_mops_black_swans_ro_safe(
    con: Any,
    ticker: str,
    decision_utc: datetime,
    sub_mode: str,
    lookback_days: int,
) -> list[dict[str, Any]]:
    try:
        return query_mops_black_swans_pit(con, ticker, decision_utc, mode=sub_mode, lookback_days=lookback_days)
    except duckdb.InvalidInputException:
        if not _table_exists(con, "mops_pit_events"):
            return []
        where_clauses = ["ticker = ?", "available_at <= ?", "available_at >= ?"]
        params: list[Any] = [
            str(ticker).strip().upper(),
            decision_utc,
            decision_utc - timedelta(days=lookback_days),
        ]
        if sub_mode == "live_pit":
            where_clauses.append("ingested_at <= ?")
            params.append(decision_utc)
        sql = f"""
            WITH ranked AS (
                SELECT ticker, event_id, revision_seq, clause_code, headline,
                       available_at, ingested_at, is_black_swan,
                       ROW_NUMBER() OVER (
                           PARTITION BY event_id
                           ORDER BY available_at DESC, revision_seq DESC
                       ) AS rn
                FROM mops_pit_events
                WHERE {' AND '.join(where_clauses)}
            )
            SELECT ticker, event_id, revision_seq, clause_code, headline,
                   available_at, ingested_at, is_black_swan
            FROM ranked
            WHERE rn = 1 AND is_black_swan = TRUE
        """
        rows = con.execute(sql, params).fetchall()
        out = []
        for r in rows:
            codes = {c.strip() for c in str(r[3] or "").split(",") if c.strip()}
            if codes & MOPS_BLACK_SWAN_CLAUSES:
                out.append({"ticker": r[0], "event_id": r[1], "clause_code": r[3], "is_black_swan": True})
        return out


def _sec_fundamental_score_with_pit(
    facts: Sequence[Mapping[str, Any]],
    decision_utc: datetime,
    pit_mode: str,
) -> tuple[float | None, bool]:
    by_concept_period: dict[str, dict[str, tuple[float, bool]]] = {}
    for row in facts:
        concept = str(row.get("concept") or "")
        fp = str(row.get("fiscal_period") or "")
        val = _finite_float(row.get("value"))
        if not concept or not fp or val is None:
            continue
        ok = _is_ingest_verified(row, decision_utc, pit_mode, "sec.ingested_at")
        by_concept_period.setdefault(concept, {})[fp] = (val, ok)

    def _yoy_growth(concepts: tuple[str, ...]) -> tuple[float | None, bool]:
        for concept in concepts:
            periods = by_concept_period.get(concept)
            if not periods:
                continue
            for fp in sorted(periods, reverse=True):
                m = re.fullmatch(r"(\d{4})-(Q[1-4]|FY)", fp)
                if not m:
                    continue
                prev_fp = f"{int(m.group(1)) - 1}-{m.group(2)}"
                if prev_fp in periods and abs(periods[prev_fp][0]) > 1e-12:
                    cur_v, cur_ok = periods[fp]
                    prev_v, prev_ok = periods[prev_fp]
                    g = (cur_v - prev_v) / abs(prev_v)
                    if math.isfinite(g):
                        return float(g), bool(cur_ok and prev_ok)
        return None, True

    rev_yoy, rev_ok = _yoy_growth(_SEC_REVENUE_CONCEPTS)
    if rev_yoy is not None:
        return rev_yoy, rev_ok
    inc_yoy, inc_ok = _yoy_growth(_SEC_INCOME_CONCEPTS)
    if inc_yoy is not None:
        return inc_yoy, inc_ok

    for inc_c in ("NetIncomeLoss",):
        incomes = by_concept_period.get(inc_c, {})
        for eq_c in _SEC_EQUITY_CONCEPTS:
            equities = by_concept_period.get(eq_c, {})
            common = sorted(incomes.keys() & equities.keys(), reverse=True)
            for fp in common:
                eq_v, eq_ok = equities[fp]
                if eq_v > 1e-12:
                    inc_v, inc_ok = incomes[fp]
                    roe = inc_v / eq_v
                    if math.isfinite(roe):
                        return float(roe), bool(inc_ok and eq_ok)
    return None, True


def _sec_fundamental_score(facts: Sequence[Mapping[str, Any]]) -> float | None:
    val, _ = _sec_fundamental_score_with_pit(facts, datetime.max.replace(tzinfo=timezone.utc), "live_pit")
    return val


def _mops_fundamental_score_with_pit(
    rev_rows: Sequence[Mapping[str, Any]],
    decision_utc: datetime,
    pit_mode: str,
) -> tuple[float | None, bool]:
    if not rev_rows:
        return None, True
    latest = rev_rows[0]
    latest_ok = _is_ingest_verified(latest, decision_utc, pit_mode, "mops.ingested_at")
    yoy_pct = _finite_float(latest.get("yoy_pct"))
    if yoy_pct is not None:
        return float(yoy_pct / 100.0), latest_ok
    ym = str(latest.get("revenue_ym") or "")
    rev_cur = _finite_float(latest.get("revenue"))
    if re.fullmatch(r"\d{4}-\d{2}", ym) and rev_cur is not None:
        prev_ym = f"{int(ym[:4]) - 1}-{ym[5:7]}"
        for row in rev_rows[1:]:
            if str(row.get("revenue_ym") or "") == prev_ym:
                rev_prev = _finite_float(row.get("revenue"))
                if rev_prev is not None and rev_prev > 1e-12:
                    prev_ok = _is_ingest_verified(row, decision_utc, pit_mode, "mops.ingested_at")
                    return float((rev_cur - rev_prev) / rev_prev), bool(latest_ok and prev_ok)
    return None, True


def _mops_fundamental_score(rev_rows: Sequence[Mapping[str, Any]]) -> float | None:
    val, _ = _mops_fundamental_score_with_pit(rev_rows, datetime.max.replace(tzinfo=timezone.utc), "live_pit")
    return val


def _evaluate_macro_regime_gate(
    spec: StrategySpec,
    session_d: date,
    decision_utc: datetime,
    covariate_store: CovariateStore | None,
) -> tuple[float, dict[str, Any]]:
    if not spec.use_macro_regime_gate:
        return 1.0, {"enabled": False, "macro_exposure": 1.0}
    if covariate_store is None:
        return 1.0, {"enabled": True, "status": "covariate_store_unavailable", "macro_exposure": 1.0}

    sub_mode = "live_pit" if spec.pit_mode == "live_pit" else "replay"

    def _visible_obs(series_id: str) -> list[tuple[date, float]]:
        try:
            obs = covariate_store.get_observations(series_id, as_of=decision_utc, mode=sub_mode)
        except Exception:
            return []
        valid: dict[date, float] = {}
        for o in obs:
            if o.observation_date > session_d:
                continue
            val = _finite_float(o.value)
            if val is None:
                continue
            if o.available_at is None:
                continue
            try:
                avail_utc = _require_aware_datetime(o.available_at, "cov.available_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                continue
            if avail_utc > decision_utc:
                continue
            if sub_mode == "live_pit":
                if o.ingested_at is None:
                    continue
                try:
                    ing_utc = _require_aware_datetime(o.ingested_at, "cov.ingested_at").astimezone(timezone.utc)
                except (TypeError, ValueError):
                    continue
                if ing_utc > decision_utc:
                    continue
            valid[o.observation_date] = val
        return [(d, valid[d]) for d in sorted(valid)]

    exposure = 1.0
    vix_series = _visible_obs("VIX")
    vix_latest = vix_series[-1][1] if vix_series else None
    vix_triggered = vix_latest is not None and vix_latest >= spec.vix_defensive_threshold
    if vix_triggered:
        exposure *= spec.vix_defensive_exposure

    ratio_series = _visible_obs("HYG_IEF_PRICE_RATIO")
    if not ratio_series:
        hyg_map = dict(_visible_obs("HYG"))
        ief_map = dict(_visible_obs("IEF"))
        common_days = sorted(hyg_map.keys() & ief_map.keys())
        ratio_series = [
            (d, hyg_map[d] / ief_map[d])
            for d in common_days
            if ief_map[d] > 1e-12
        ]

    hyg_ief_latest: float | None = None
    hyg_ief_ma: float | None = None
    credit_triggered = False
    if len(ratio_series) >= spec.hyg_ief_ma_window:
        window_vals = [v for _, v in ratio_series[-spec.hyg_ief_ma_window:]]
        hyg_ief_latest = window_vals[-1]
        hyg_ief_ma = sum(window_vals) / float(len(window_vals))
        credit_triggered = hyg_ief_latest < hyg_ief_ma
        if credit_triggered:
            exposure *= spec.hyg_ief_defensive_exposure

    exposure = max(0.0, min(1.0, float(exposure)))
    return exposure, {
        "enabled": True,
        "vix_latest": vix_latest,
        "vix_triggered": vix_triggered,
        "hyg_ief_latest": hyg_ief_latest,
        "hyg_ief_ma": hyg_ief_ma,
        "credit_triggered": credit_triggered,
        "macro_exposure": exposure,
    }


def _cross_sectional_zscores(
    raw_by_ticker: Mapping[str, float | None],
    min_valid_tickers: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    valid = {
        tk: float(val)
        for tk, val in raw_by_ticker.items()
        if val is not None and math.isfinite(float(val))
    }
    n = len(valid)
    if n < min_valid_tickers:
        return {}, {
            "valid_count": n,
            "mean": None,
            "std": None,
            "status": "no_data" if n == 0 else "insufficient_valid_tickers",
        }
    vals = np.array(list(valid.values()), dtype=np.float64)
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals, ddof=0))
    if not math.isfinite(std_v) or std_v <= 1e-12:
        return {tk: 0.0 for tk in valid}, {
            "valid_count": n,
            "mean": mean_v,
            "std": std_v,
            "status": "zero_variance",
        }
    z_map = {
        tk: float(max(-3.0, min(3.0, (val - mean_v) / std_v)))
        for tk, val in valid.items()
    }
    return z_map, {
        "valid_count": n,
        "mean": mean_v,
        "std": std_v,
        "status": "ok",
    }


def _collect_black_swans(
    spec: StrategySpec,
    tickers: Sequence[str],
    decision_utc: datetime,
    con: Any | None,
    caller_black_swans: Iterable[str] | None,
) -> set[str]:
    black_swan_set = {str(tk).strip().upper() for tk in (caller_black_swans or ()) if str(tk).strip()}
    if not spec.use_black_swan_filter or con is None:
        return black_swan_set
    sub_mode = "live_pit" if spec.pit_mode == "live_pit" else "replay"
    for tk in tickers:
        if spec.market == "US":
            evts = _query_sec_black_swans_ro_safe(
                con, tk, decision_utc, sub_mode, spec.black_swan_lookback_days
            )
        else:
            evts = _query_mops_black_swans_ro_safe(
                con, tk, decision_utc, sub_mode, spec.black_swan_lookback_days
            )
        if evts:
            black_swan_set.add(tk)
    return black_swan_set


def _compute_raw_momentum(closes: Sequence[float], lookback_days: int) -> float | None:
    if len(closes) >= lookback_days + 1:
        base_px = closes[-(lookback_days + 1)]
        if base_px > 0.0:
            val = (closes[-1] / base_px) - 1.0
            return float(val) if math.isfinite(val) else None
    return None


def _compute_raw_pullback(closes: Sequence[float], ma_trend_window: int, pullback_band: float) -> float | None:
    if len(closes) >= ma_trend_window:
        ma = sum(closes[-ma_trend_window:]) / float(ma_trend_window)
        if ma > 0.0:
            dist = (closes[-1] / ma) - 1.0
            if pullback_band > 0.0:
                val = max(-pullback_band, min(pullback_band, -dist))
            else:
                val = -dist
            return float(val) if math.isfinite(val) else None
    return None


def _compute_raw_low_vol(closes: Sequence[float], vol_window: int) -> float | None:
    if len(closes) >= vol_window + 1:
        win_closes = closes[-(vol_window + 1) :]
        rets = [
            (win_closes[i] / win_closes[i - 1]) - 1.0
            for i in range(1, len(win_closes))
            if win_closes[i - 1] > 0.0
        ]
        if len(rets) == vol_window:
            vol = float(np.std(np.array(rets, dtype=np.float64), ddof=1))
            if math.isfinite(vol):
                return -vol
    return None


def _load_pit_market_inputs(
    spec: StrategySpec,
    clean_tickers: Sequence[str],
    start_d: date,
    session_d: date,
    decision_utc: datetime,
    *,
    need_bars: bool = True,
    need_inst: bool,
    need_fundamentals: bool,
    db_manager: Any | None = None,
    con: Any | None = None,
    bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    inst_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    fundamentals_by_ticker: Mapping[str, float | None] | None = None,
    black_swan_tickers: Iterable[str] | None = None,
    strict_pit: bool = True,
    benchmark_start_d: date | None = None,
    fund_verified_out: dict[str, bool] | None = None,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, list[Mapping[str, Any]]],
    dict[str, float | None],
    set[str],
    list[Mapping[str, Any]],
    dict[str, int],
]:
    pit_stats: dict[str, int] = {"pit_rejected_count": 0}
    raw_bars_map: dict[str, list[Mapping[str, Any]]] = {tk: [] for tk in clean_tickers} if need_bars else {}
    if need_bars:
        if bars_by_ticker is not None:
            for tk in clean_tickers:
                raw_bars_map[tk] = list(bars_by_ticker.get(tk, ()))
        elif db_manager is not None and clean_tickers:
            rows = db_manager.query_backtest_daily_bars(
                market=spec.market,
                tickers=clean_tickers,
                start_date=start_d,
                end_date=session_d,
                decision_at=decision_utc,
                mode=spec.pit_mode,
                vintage_id=spec.vintage_id,
            )
            for row in rows:
                raw_bars_map.setdefault(str(row["ticker"]).upper(), []).append(row)

    managed_ctx = None
    active_con = con
    if active_con is None and db_manager is not None and getattr(db_manager, "enabled", True):
        managed_ctx = db_manager._get_connection(read_only=True)
        active_con = managed_ctx.__enter__()

    loaded_benchmark_bars: list[Mapping[str, Any]] = []
    try:
        if need_bars and bars_by_ticker is None and db_manager is None and active_con is not None and clean_tickers:
            rows = _load_bars_from_con(
                active_con,
                spec.market,
                clean_tickers,
                start_d,
                session_d,
                decision_utc,
                spec.pit_mode,
                spec.vintage_id,
                stats=pit_stats,
            )
            for row in rows:
                raw_bars_map.setdefault(str(row["ticker"]).upper(), []).append(row)

        if benchmark_start_d is not None and spec.benchmark_ticker:
            if bars_by_ticker is not None and bars_by_ticker.get(spec.benchmark_ticker):
                loaded_benchmark_bars = list(bars_by_ticker[spec.benchmark_ticker])
            elif db_manager is not None:
                loaded_benchmark_bars = list(
                    db_manager.query_backtest_daily_bars(
                        market=spec.market,
                        tickers=[spec.benchmark_ticker],
                        start_date=benchmark_start_d,
                        end_date=session_d,
                        decision_at=decision_utc,
                        mode=spec.pit_mode,
                        vintage_id=spec.vintage_id,
                    )
                )
            elif active_con is not None:
                loaded_benchmark_bars = _load_bars_from_con(
                    active_con,
                    spec.market,
                    [spec.benchmark_ticker],
                    benchmark_start_d,
                    session_d,
                    decision_utc,
                    spec.pit_mode,
                    spec.vintage_id,
                    stats=pit_stats,
                )

        filtered_bars: dict[str, list[dict[str, Any]]] = (
            {
                tk: _filter_bars_pit(raw_bars_map.get(tk, ()), session_d, decision_utc, spec.pit_mode, stats=pit_stats)
                for tk in clean_tickers
            }
            if need_bars
            else {}
        )

        raw_inst_map: dict[str, list[Mapping[str, Any]]] = {}
        if need_inst:
            if inst_by_ticker is not None:
                raw_inst_map = {tk: list(inst_by_ticker.get(tk, ())) for tk in clean_tickers}
            elif spec.market == "TW" and active_con is not None:
                raw_inst_map = _load_tw_institutional_pit(
                    active_con,
                    clean_tickers,
                    start_d,
                    session_d,
                    decision_utc,
                    spec.pit_mode,
                    strict_pit=strict_pit,
                    stats=pit_stats,
                )

        sub_mode = "live_pit" if spec.pit_mode == "live_pit" else "replay"
        raw_fund_map: dict[str, float | None] = {}
        if need_fundamentals:
            if fundamentals_by_ticker is not None:
                raw_fund_map = {tk: _finite_float(fundamentals_by_ticker.get(tk)) for tk in clean_tickers}
                if fund_verified_out is not None:
                    for tk in clean_tickers:
                        fund_verified_out[tk] = True
            elif active_con is not None:
                for tk in clean_tickers:
                    if spec.market == "US":
                        facts = _query_sec_facts_ro_safe(active_con, tk, decision_utc, sub_mode)
                        score, ok = _sec_fundamental_score_with_pit(facts, decision_utc, spec.pit_mode)
                    else:
                        revs = _query_mops_revenue_ro_safe(active_con, tk, decision_utc, sub_mode)
                        score, ok = _mops_fundamental_score_with_pit(revs, decision_utc, spec.pit_mode)
                    raw_fund_map[tk] = score
                    if fund_verified_out is not None:
                        fund_verified_out[tk] = ok

        black_swan_set = _collect_black_swans(spec, clean_tickers, decision_utc, active_con, black_swan_tickers)
    finally:
        if managed_ctx is not None:
            managed_ctx.__exit__(None, None, None)

    return filtered_bars, raw_inst_map, raw_fund_map, black_swan_set, loaded_benchmark_bars, pit_stats


def _resolve_sector_classification_vintage(sector_classification_vintage: str | None) -> str:
    text = str(sector_classification_vintage).strip() if sector_classification_vintage is not None else ""
    return text if text else "current_static_snapshot"


def _filter_benchmark_bars_pit(
    raw_bars: Sequence[Mapping[str, Any]],
    session_d: date,
    decision_utc: datetime,
    pit_mode: str = "live_pit",
    *,
    allow_backfill_replay: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    by_date: dict[date, tuple[tuple[datetime, datetime, str], dict[str, Any]]] = {}
    min_utc = datetime.min.replace(tzinfo=timezone.utc)
    for row in raw_bars:
        try:
            bar_d = _parse_date(row["date"], "benchmark_bar.date")
        except (KeyError, TypeError, ValueError):
            continue
        if bar_d > session_d:
            continue
        avail_raw = row.get("available_at")
        if avail_raw is None:
            continue
        try:
            avail_utc = _require_aware_datetime(avail_raw, "benchmark_bar.available_at").astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        if avail_utc > decision_utc:
            continue
        ingest_raw = row.get("ingested_at")
        if pit_mode == "live_pit":
            if ingest_raw is None:
                continue
            try:
                ingest_utc = _require_aware_datetime(ingest_raw, "benchmark_bar.ingested_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                continue
            if ingest_utc > decision_utc:
                continue
        else:
            if ingest_raw is not None:
                try:
                    ingest_utc = _require_aware_datetime(ingest_raw, "benchmark_bar.ingested_at").astimezone(timezone.utc)
                except (TypeError, ValueError):
                    continue
                if ingest_utc > decision_utc and not allow_backfill_replay:
                    continue
            else:
                ingest_utc = min_utc
        adj_c = _finite_float(row.get("adj_close"))
        if adj_c is None or adj_c <= 0.0:
            continue
        vintage_str = str(row.get("vintage_id") or "")
        dedup_key = (avail_utc, ingest_utc, vintage_str)
        existing = by_date.get(bar_d)
        if existing is None or dedup_key > existing[0]:
            normalized = {
                **dict(row),
                "date": bar_d,
                "adj_close": adj_c,
                "available_at": avail_utc,
            }
            if ingest_raw is not None:
                normalized["ingested_at"] = ingest_utc
            by_date[bar_d] = (dedup_key, normalized)

    bars_out = [by_date[d][1] for d in sorted(by_date)]
    lookahead_clean = True
    if pit_mode != "live_pit" and allow_backfill_replay:
        for bar in bars_out:
            ing = bar.get("ingested_at")
            if ing is not None and ing > decision_utc:
                lookahead_clean = False
                break
    return bars_out, lookahead_clean


def _compute_beta_map_for_tickers(
    tickers: Sequence[str],
    filtered_bars: Mapping[str, Sequence[Mapping[str, Any]]],
    benchmark_bars: Sequence[Mapping[str, Any]],
    session_d: date,
    *,
    excluded_tickers: Iterable[str] = (),
    window: int = 60,
    min_obs: int = 30,
    decision_at: datetime | None = None,
    pit_mode: str = "live_pit",
    lookahead_flag_out: list[bool] | None = None,
    allow_backfill_replay: bool = False,
) -> dict[str, float | None]:
    excluded_set = {str(tk).strip().upper() for tk in excluded_tickers if str(tk).strip()}
    betas: dict[str, float | None] = {}
    if not benchmark_bars:
        for tk in tickers:
            if tk not in excluded_set:
                betas[tk] = None
        return betas
    for tk in tickers:
        if tk in excluded_set:
            continue
        betas[tk] = estimate_rolling_market_beta(
            filtered_bars.get(tk, ()),
            benchmark_bars,
            session_d,
            window=window,
            min_obs=min_obs,
            decision_at=decision_at,
            pit_mode=pit_mode,
            lookahead_flag_out=lookahead_flag_out,
            allow_backfill_replay=allow_backfill_replay,
        )
    return betas


def _strip_neutralization_scores(neut_res: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in neut_res.items() if k != "scores"}


def generate_factor_signals(
    spec: StrategySpec,
    session_date: date | datetime | str,
    tickers: Sequence[str],
    *,
    decision_at: datetime | None = None,
    db_manager: Any | None = None,
    covariate_store: CovariateStore | None = None,
    con: Any | None = None,
    bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    inst_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    fundamentals_by_ticker: Mapping[str, float | None] | None = None,
    black_swan_tickers: Iterable[str] | None = None,
    macro_exposure_override: float | None = None,
    max_bar_staleness_sessions: int | None = 5,
    strict_pit: bool = True,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    benchmark_bars: Sequence[Mapping[str, Any]] | None = None,
    allow_backfill_replay: bool = False,
) -> tuple[dict[str, dict[str, Any]], set[str], float, dict[str, Any]]:
    """Compute PIT-verified cross-sectional factor signals for `session_date`.

    Returns `(signals_by_ticker, black_swan_tickers, macro_exposure, metadata)`.
    Never reads `predictions` or `load_local_close_series`, and never zero-fills missing factors.
    """
    session_d = _parse_date(session_date, "session_date")
    decision_dt = (
        _require_aware_datetime(decision_at, "decision_at")
        if decision_at is not None
        else market_decision_timestamp(session_d, spec.market)
    )
    decision_utc = decision_dt.astimezone(timezone.utc)
    clean_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))

    need_beta = "beta" in spec.neutralization_mode
    need_sector = "sector" in spec.neutralization_mode
    resolved_sector_vintage = _resolve_sector_classification_vintage(sector_classification_vintage)

    max_bars_needed = max(
        spec.momentum_lookback_days + 1,
        spec.ma_trend_window,
        spec.vol_window + 1,
        62 if need_beta else 20,
        20,
    )
    start_d = session_d - timedelta(days=max_bars_needed * 3 + 30)
    bm_start_d = (
        session_d - timedelta(days=max(62, spec.cov_lookback_days) * 3 + 30)
        if (need_beta and benchmark_bars is None)
        else None
    )

    filtered_bars, raw_inst_map, raw_fund_map, black_swan_set, loaded_bm_bars, pit_stats = _load_pit_market_inputs(
        spec,
        clean_tickers,
        start_d,
        session_d,
        decision_utc,
        need_inst=(spec.market == "TW" and spec.inst_weight > 0.0),
        need_fundamentals=(spec.use_sec_mops_fundamentals and spec.fundamental_weight > 0.0),
        db_manager=db_manager,
        con=con,
        bars_by_ticker=bars_by_ticker,
        inst_by_ticker=inst_by_ticker,
        fundamentals_by_ticker=fundamentals_by_ticker,
        black_swan_tickers=black_swan_tickers,
        strict_pit=strict_pit,
        benchmark_start_d=bm_start_d,
    )

    # 5. Macro regime exposure gate
    if macro_exposure_override is not None:
        exp_val = _finite_float(macro_exposure_override)
        if exp_val is None or not 0.0 <= exp_val <= 1.0:
            raise ValueError("macro_exposure_override must be finite and in [0, 1]")
        macro_exposure = float(exp_val)
        macro_gate_meta: dict[str, Any] = {"enabled": spec.use_macro_regime_gate, "override": True, "macro_exposure": macro_exposure}
    else:
        macro_exposure, macro_gate_meta = _evaluate_macro_regime_gate(
            spec, session_d, decision_utc, covariate_store
        )

    # 6. Compute raw factor values per ticker (never zero-fill missing)
    raw_factors: dict[str, dict[str, float | None]] = {
        "momentum": {},
        "pullback": {},
        "low_vol": {},
        "inst_flow": {},
        "fundamental": {},
    }
    stale_tickers: list[str] = []
    for tk in clean_tickers:
        bars = filtered_bars.get(tk, [])
        if bars and max_bar_staleness_sessions is not None:
            latest_bar_d = bars[-1]["date"]
            if _count_trading_sessions_after(latest_bar_d, session_d, spec.market) > max_bar_staleness_sessions:
                stale_tickers.append(tk)
                for fname in raw_factors:
                    raw_factors[fname][tk] = None
                continue
        if spec.neutralization_mode != "none" and tk in black_swan_set:
            # Stage 1 pre-signal hard exclusion before factor standardization & neutralization
            for fname in raw_factors:
                raw_factors[fname][tk] = None
            continue
        closes = [b["adj_close"] for b in bars]

        raw_factors["momentum"][tk] = _compute_raw_momentum(closes, spec.momentum_lookback_days)
        raw_factors["pullback"][tk] = _compute_raw_pullback(closes, spec.ma_trend_window, spec.pullback_band)
        raw_factors["low_vol"][tk] = _compute_raw_low_vol(closes, spec.vol_window)

        # TW institutional net flow normalized by 20D split-normalized ADV (shares)
        if spec.market == "TW" and spec.inst_weight > 0.0:
            raw_factors["inst_flow"][tk] = _compute_inst_flow_factor(
                raw_inst_map.get(tk, ()),
                bars,
                session_d,
                decision_utc,
                spec.pit_mode,
                spec.inst_window,
                strict_pit=strict_pit,
                stats=pit_stats,
            )
        else:
            raw_factors["inst_flow"][tk] = None

        # SEC / MOPS fundamentals
        if spec.use_sec_mops_fundamentals and spec.fundamental_weight > 0.0:
            raw_factors["fundamental"][tk] = raw_fund_map.get(tk)
        else:
            raw_factors["fundamental"][tk] = None

    # 7. Cross-sectional Z-score per factor on valid tickers
    factor_weights: dict[str, float] = {
        "momentum": spec.momentum_weight,
        "pullback": spec.pullback_weight,
        "low_vol": spec.low_vol_weight,
        "inst_flow": spec.inst_weight if spec.market == "TW" else 0.0,
        "fundamental": spec.fundamental_weight if spec.use_sec_mops_fundamentals else 0.0,
    }

    z_by_factor: dict[str, dict[str, float]] = {}
    factor_stats: dict[str, Any] = {}
    active_factors: list[str] = []
    for fname, weight in factor_weights.items():
        if weight <= 0.0:
            continue
        z_map, stats = _cross_sectional_zscores(raw_factors[fname], spec.min_valid_tickers)
        factor_stats[fname] = {**stats, "weight": weight}
        if z_map:
            z_by_factor[fname] = z_map
            active_factors.append(fname)

    # 8. Combine factors with strict missing_policy (never zero-fill missing)
    signals_by_ticker: dict[str, dict[str, Any]] = {}
    excluded_tickers: list[str] = []
    total_active_weight = sum(factor_weights[f] for f in active_factors)

    if active_factors and total_active_weight > 0.0:
        for tk in clean_tickers:
            avail = [f for f in active_factors if tk in z_by_factor[f]]
            if spec.missing_policy == "exclude":
                if len(avail) != len(active_factors):
                    excluded_tickers.append(tk)
                    continue
            else:  # reweight_available
                if not avail:
                    excluded_tickers.append(tk)
                    continue
            avail_w = sum(factor_weights[f] for f in avail)
            if avail_w <= 0.0:
                excluded_tickers.append(tk)
                continue
            z_comp = sum(factor_weights[f] * z_by_factor[f][tk] for f in avail) / avail_w
            mu_daily = max(-0.02, min(0.02, z_comp * spec.daily_vol_scale))
            signals_by_ticker[tk] = {
                "ticker": tk,
                "session_date": session_d.isoformat(),
                "decision_at": decision_utc.isoformat(),
                "z_score": float(z_comp),
                "mu_daily": float(mu_daily),
                "factors": {f: float(z_by_factor[f][tk]) for f in avail},
                "raw_factors": {f: float(raw_factors[f][tk]) for f in avail if raw_factors[f][tk] is not None},
                "available_weight_ratio": float(avail_w / total_active_weight),
                "black_swan": tk in black_swan_set,
            }
    else:
        excluded_tickers = list(clean_tickers)

    beta_lookahead_ok = True
    neut_diag: dict[str, Any] | None = None
    if spec.neutralization_mode != "none":
        hard_excluded = black_swan_set | set(stale_tickers)
        beta_map: dict[str, float | None] | None = None
        if need_beta:
            raw_bm = list(benchmark_bars) if benchmark_bars is not None else loaded_bm_bars
            pit_bm, bm_lookahead_clean = _filter_benchmark_bars_pit(
                raw_bm,
                session_d,
                decision_utc,
                spec.pit_mode,
                allow_backfill_replay=allow_backfill_replay,
            )
            beta_flags: list[bool] = []
            beta_map = _compute_beta_map_for_tickers(
                clean_tickers,
                filtered_bars,
                pit_bm,
                session_d,
                excluded_tickers=hard_excluded,
                decision_at=decision_utc,
                pit_mode=spec.pit_mode,
                lookahead_flag_out=beta_flags,
                allow_backfill_replay=allow_backfill_replay,
            )
            if (not bm_lookahead_clean) or (False in beta_flags):
                beta_lookahead_ok = False
        raw_composite = {
            tk: (signals_by_ticker[tk]["z_score"] if tk in signals_by_ticker else None)
            for tk in clean_tickers
            if tk in signals_by_ticker or tk in hard_excluded
        }
        neut_res = neutralize_factor_cross_section(
            raw_composite,
            mode=spec.neutralization_mode,
            sector_map=sector_map,
            beta_map=beta_map,
            excluded_tickers=hard_excluded,
        )
        neut_diag = _strip_neutralization_scores(neut_res)
        if neut_res["status"] == "ok":
            neut_scores = neut_res["scores"]
            updated_signals: dict[str, dict[str, Any]] = {}
            for tk, z_neut in neut_scores.items():
                entry = dict(signals_by_ticker[tk])
                z_val = float(z_neut)
                entry["pre_neutralization_z_score"] = float(entry["z_score"])
                entry["z_score"] = z_val
                entry["mu_daily"] = float(max(-0.02, min(0.02, z_val * spec.daily_vol_scale)))
                updated_signals[tk] = entry
            signals_by_ticker = updated_signals
        else:
            # Fail-closed: invalid/non-orthogonal neutralization emits zero signals
            signals_by_ticker = {}
        excluded_tickers = [tk for tk in clean_tickers if tk not in signals_by_ticker]

    no_lookahead_verified = (
        (not need_sector or resolved_sector_vintage in _PIT_VERIFIED_SECTOR_VINTAGES)
        and beta_lookahead_ok
    )
    coverage = float(len(signals_by_ticker) / len(clean_tickers)) if clean_tickers else 0.0
    metadata: dict[str, Any] = {
        "signal_source": "factor_composite",
        "config_sha256": spec.config_sha256,
        "session_date": session_d.isoformat(),
        "decision_at": decision_utc.isoformat(),
        "pit_mode": spec.pit_mode,
        "vintage_id": spec.vintage_id,
        "universe_size": len(clean_tickers),
        "signaled_count": len(signals_by_ticker),
        "signal_coverage_ratio": coverage,
        "excluded_tickers": sorted(excluded_tickers),
        "stale_tickers": sorted(stale_tickers),
        "pit_rejected_count": int(pit_stats["pit_rejected_count"]),
        "black_swan_tickers": sorted(black_swan_set),
        "macro_exposure": macro_exposure,
        "macro_gate": macro_gate_meta,
        "active_factors": active_factors,
        "factor_stats": factor_stats,
        "neutralization_mode": spec.neutralization_mode,
        "sector_classification_vintage": resolved_sector_vintage if need_sector else "not_applicable",
        "no_lookahead_verified": no_lookahead_verified,
    }
    if neut_diag is not None:
        metadata["neutralization"] = neut_diag
    return signals_by_ticker, black_swan_set, macro_exposure, metadata


def generate_foundation_signals(
    spec: StrategySpec,
    session_date: date | datetime | str,
    tickers: Sequence[str],
    *,
    decision_at: datetime | None = None,
    forecast_store: ForecastStore | None = None,
    db_path: str | Path | None = None,
    db_manager: Any | None = None,
    covariate_store: CovariateStore | None = None,
    con: Any | None = None,
    black_swan_tickers: Iterable[str] | None = None,
    macro_exposure_override: float | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    benchmark_bars: Sequence[Mapping[str, Any]] | None = None,
    bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    allow_backfill_replay: bool = False,
) -> tuple[dict[str, dict[str, Any]], set[str], float, dict[str, Any]]:
    """Load strictly PIT-visible immutable `forecast_records` and calibrate to `mu_daily`.

    Reads ONLY `ForecastStore.query_records(as_of=decision_at, strict_tz=True)`.
    NEVER reads legacy `predictions` table or `load_local_close_series`.
    Evaluates `is_pretraining_contaminated(session_date, spec.model_weight_cutoff_date)` per day.
    """
    session_d = _parse_date(session_date, "session_date")
    decision_dt = (
        _require_aware_datetime(decision_at, "decision_at")
        if decision_at is not None
        else market_decision_timestamp(session_d, spec.market)
    )
    decision_utc = decision_dt.astimezone(timezone.utc)
    clean_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    ticker_set = set(clean_tickers)

    store = forecast_store
    if store is None and db_path is not None:
        store = ForecastStore(db_path, read_only=True)
    elif store is None and db_manager is not None and getattr(db_manager, "db_path", None):
        store = ForecastStore(db_manager.db_path, read_only=True)

    rows: list[dict[str, Any]] = []
    if store is not None:
        rows = store.query_records(as_of=decision_utc.isoformat(), strict_tz=True)

    need_beta = "beta" in spec.neutralization_mode
    need_sector = "sector" in spec.neutralization_mode
    resolved_sector_vintage = _resolve_sector_classification_vintage(sector_classification_vintage)

    managed_ctx = None
    managed_db_con = None
    active_con = con
    if active_con is None and (spec.use_black_swan_filter or need_beta):
        if db_manager is not None and getattr(db_manager, "enabled", True):
            managed_ctx = db_manager._get_connection(read_only=True)
            active_con = managed_ctx.__enter__()
        elif db_manager is None and db_path is not None and str(db_path) != ":memory:" and Path(db_path).exists():
            managed_db_con = duckdb.connect(str(db_path), read_only=True)
            active_con = managed_db_con

    try:
        black_swan_set = _collect_black_swans(spec, clean_tickers, decision_utc, active_con, black_swan_tickers)
        if not need_beta:
            if managed_ctx is not None:
                managed_ctx.__exit__(None, None, None)
                managed_ctx = None
                active_con = con
            if managed_db_con is not None:
                managed_db_con.close()
                managed_db_con = None
                active_con = con

        if macro_exposure_override is not None:
            exp_val = _finite_float(macro_exposure_override)
            if exp_val is None or not 0.0 <= exp_val <= 1.0:
                raise ValueError("macro_exposure_override must be finite and in [0, 1]")
            macro_exposure = float(exp_val)
            macro_gate_meta: dict[str, Any] = {"enabled": spec.use_macro_regime_gate, "override": True, "macro_exposure": macro_exposure}
        else:
            macro_exposure, macro_gate_meta = _evaluate_macro_regime_gate(
                spec, session_d, decision_utc, covariate_store
            )

        contaminated = is_pretraining_contaminated(session_d, spec.model_weight_cutoff_date)
        spec_model_norm = normalize_model_name(spec.model_name)

        best_by_ticker: dict[str, tuple[tuple[datetime, date, str], dict[str, Any]]] = {}
        pit_rejected_count = 0
        for entry in rows:
            f = entry.get("forecast")
            if not isinstance(f, Mapping):
                continue
            tk = str(f.get("ticker") or "").strip().upper()
            if tk not in ticker_set:
                continue
            rec_market = MarketCalendar.resolve_market(str(f.get("market") or spec.market))
            if rec_market != spec.market:
                continue

            if spec_model_norm:
                rec_model = normalize_model_name(f.get("model_name") or f.get("model"))
                if not rec_model or rec_model != spec_model_norm:
                    continue
            if spec.model_revision is not None and str(f.get("model_revision") or "") != spec.model_revision:
                continue
            if spec.target_type and f.get("target_type") is not None and str(f.get("target_type")) != spec.target_type:
                continue

            try:
                horizon = int(f.get("horizon", spec.forecast_horizon))
            except (TypeError, ValueError):
                continue
            if horizon != spec.forecast_horizon or horizon < 1:
                continue

            created_raw = entry.get("created_at") if entry.get("created_at") is not None else f.get("created_at")
            if created_raw is None:
                pit_rejected_count += 1
                continue
            try:
                created_utc = _require_aware_datetime(created_raw, "created_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                pit_rejected_count += 1
                continue
            if created_utc > decision_utc:
                pit_rejected_count += 1
                continue

            try:
                last_bar_d = _parse_date(f["last_complete_bar"], "last_complete_bar")
                target_d = _parse_date(f["target_date"], "target_date")
                issued_utc = _require_aware_datetime(f["issued_at"], "issued_at").astimezone(timezone.utc)
            except (KeyError, TypeError, ValueError):
                pit_rejected_count += 1
                continue

            # Must be based on bars <= session_d, visible <= decision_utc, issued >= bar close, targeting a future session
            bar_close_utc = market_session_close(last_bar_d, spec.market).astimezone(timezone.utc)
            if last_bar_d > session_d or target_d <= session_d or issued_utc > decision_utc or issued_utc < bar_close_utc:
                pit_rejected_count += 1
                continue

            pred_px = _finite_float(f.get("predicted_price", f.get("prediction")))
            cur_px = _finite_float(f.get("current_price", f.get("price_basis_value")))
            if pred_px is None or cur_px is None or cur_px <= 0.0:
                continue

            raw_mu = ((pred_px - cur_px) / cur_px) / float(horizon)
            mu_daily = max(-0.02, min(0.02, raw_mu))
            fid = str(f.get("forecast_id") or "")
            sort_key = (issued_utc, last_bar_d, fid)
            existing = best_by_ticker.get(tk)
            if existing is None or sort_key > existing[0]:
                best_by_ticker[tk] = (
                    sort_key,
                    {
                        "ticker": tk,
                        "session_date": session_d.isoformat(),
                        "decision_at": decision_utc.isoformat(),
                        "forecast_id": fid,
                        "model_name": normalize_model_name(f.get("model_name") or f.get("model")) or spec_model_norm,
                        "model_revision": f.get("model_revision"),
                        "horizon": horizon,
                        "current_price": float(cur_px),
                        "predicted_price": float(pred_px),
                        "raw_expected_daily_return": float(raw_mu),
                        "mu_daily": float(mu_daily),
                        "pretraining_contaminated": contaminated,
                        "black_swan": tk in black_swan_set,
                    },
                )

        signals_by_ticker = {tk: pair[1] for tk, pair in best_by_ticker.items()}

        beta_lookahead_ok = True
        neut_diag: dict[str, Any] | None = None

        if spec.neutralization_mode != "none":
            hard_excluded = set(black_swan_set)
            beta_map: dict[str, float | None] | None = None
            if need_beta:
                beta_start_d = session_d - timedelta(days=max(62, spec.cov_lookback_days) * 3 + 30)
                bm_start_d = beta_start_d if benchmark_bars is None else None
                if active_con is not None or db_manager is not None or bars_by_ticker is not None:
                    filtered_bars, _, _, _, loaded_bm_bars, _ = _load_pit_market_inputs(
                        spec,
                        clean_tickers,
                        beta_start_d,
                        session_d,
                        decision_utc,
                        need_bars=True,
                        need_inst=False,
                        need_fundamentals=False,
                        db_manager=db_manager,
                        con=active_con,
                        bars_by_ticker=bars_by_ticker,
                        black_swan_tickers=black_swan_set,
                        benchmark_start_d=bm_start_d,
                    )
                else:
                    filtered_bars = {tk: [] for tk in clean_tickers}
                    loaded_bm_bars = []
                if managed_ctx is not None:
                    managed_ctx.__exit__(None, None, None)
                    managed_ctx = None
                    active_con = con
                if managed_db_con is not None:
                    managed_db_con.close()
                    managed_db_con = None
                    active_con = con

                raw_bm = list(benchmark_bars) if benchmark_bars is not None else loaded_bm_bars
                pit_bm, bm_lookahead_clean = _filter_benchmark_bars_pit(
                    raw_bm,
                    session_d,
                    decision_utc,
                    spec.pit_mode,
                    allow_backfill_replay=allow_backfill_replay,
                )
                beta_flags: list[bool] = []
                beta_map = _compute_beta_map_for_tickers(
                    clean_tickers,
                    filtered_bars,
                    pit_bm,
                    session_d,
                    excluded_tickers=hard_excluded,
                    decision_at=decision_utc,
                    pit_mode=spec.pit_mode,
                    lookahead_flag_out=beta_flags,
                    allow_backfill_replay=allow_backfill_replay,
                )
                if (not bm_lookahead_clean) or (False in beta_flags):
                    beta_lookahead_ok = False

            raw_scores: dict[str, float | None] = {}
            for tk in clean_tickers:
                if tk in signals_by_ticker:
                    raw_val = _finite_float(signals_by_ticker[tk].get("raw_expected_daily_return"))
                    raw_scores[tk] = (
                        float(raw_val) if raw_val is not None else float(signals_by_ticker[tk]["mu_daily"])
                    )
                elif tk in hard_excluded:
                    raw_scores[tk] = None

            neut_res = neutralize_factor_cross_section(
                raw_scores,
                mode=spec.neutralization_mode,
                sector_map=sector_map,
                beta_map=beta_map,
                excluded_tickers=hard_excluded,
            )
            neut_diag = _strip_neutralization_scores(neut_res)
            if neut_res["status"] == "ok":
                updated_signals: dict[str, dict[str, Any]] = {}
                for tk, z_neut in neut_res["scores"].items():
                    entry = dict(signals_by_ticker[tk])
                    z_val = float(z_neut)
                    entry["pre_neutralization_mu_daily"] = float(entry["mu_daily"])
                    entry["z_score"] = z_val
                    entry["mu_daily"] = float(max(-0.02, min(0.02, z_val * spec.daily_vol_scale)))
                    updated_signals[tk] = entry
                signals_by_ticker = updated_signals
            else:
                signals_by_ticker = {}
    finally:
        if managed_ctx is not None:
            managed_ctx.__exit__(None, None, None)
            active_con = con
        if managed_db_con is not None:
            managed_db_con.close()
            active_con = con

    no_lookahead_verified = (
        (not need_sector or resolved_sector_vintage in _PIT_VERIFIED_SECTOR_VINTAGES)
        and beta_lookahead_ok
    )
    excluded_tickers = sorted(tk for tk in clean_tickers if tk not in signals_by_ticker)
    coverage = float(len(signals_by_ticker) / len(clean_tickers)) if clean_tickers else 0.0

    metadata: dict[str, Any] = {
        "signal_source": "foundation_model",
        "config_sha256": spec.config_sha256,
        "session_date": session_d.isoformat(),
        "decision_at": decision_utc.isoformat(),
        "model_name": spec_model_norm or None,
        "model_revision": spec.model_revision,
        "model_weight_hash": spec.model_weight_hash,
        "model_weight_cutoff_date": spec.model_weight_cutoff_date.isoformat() if spec.model_weight_cutoff_date else None,
        "pretraining_contaminated": contaminated,
        "universe_size": len(clean_tickers),
        "signaled_count": len(signals_by_ticker),
        "signal_coverage_ratio": coverage,
        "excluded_tickers": excluded_tickers,
        "pit_rejected_count": pit_rejected_count,
        "black_swan_tickers": sorted(black_swan_set),
        "macro_exposure": macro_exposure,
        "macro_gate": macro_gate_meta,
        "neutralization_mode": spec.neutralization_mode,
        "sector_classification_vintage": resolved_sector_vintage if need_sector else "not_applicable",
        "no_lookahead_verified": no_lookahead_verified,
    }
    if neut_diag is not None:
        metadata["neutralization"] = neut_diag
    return signals_by_ticker, black_swan_set, macro_exposure, metadata


def _sleeve_int_param(
    sleeve: AlphaSleeveSpec,
    keys: tuple[str, ...],
    default: int,
    minimum: int,
) -> int:
    params = sleeve.params or {}
    for k in keys:
        if k in params and params[k] is not None:
            val = params[k]
            if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
                raise ValueError(f"sleeve {sleeve.sleeve_id!r} param {k!r} must be an integer >= {minimum}")
            return int(val)
    return int(default)


def _sleeve_float_param(
    sleeve: AlphaSleeveSpec,
    keys: tuple[str, ...],
    default: float,
    minimum: float = 0.0,
) -> float:
    params = sleeve.params or {}
    for k in keys:
        if k in params and params[k] is not None:
            fv = _finite_float(params[k])
            if fv is None or fv < minimum:
                raise ValueError(f"sleeve {sleeve.sleeve_id!r} param {k!r} must be finite and >= {minimum}")
            return float(fv)
    return float(default)


def _lookup_revision_cutoff(
    cutoffs: Mapping[str, str],
    model_norm: str,
    revision: str | None,
) -> str | None:
    if not revision:
        return None
    rev = str(revision).strip()
    if not rev:
        return None
    if model_norm:
        key_full = f"{model_norm}@{rev}"
        if key_full in cutoffs:
            return cutoffs[key_full]
    if rev in cutoffs:
        return cutoffs[rev]
    for k, v in cutoffs.items():
        if "@" in k:
            k_model, k_rev = k.split("@", 1)
            if normalize_model_name(k_model) == model_norm and k_rev.strip() == rev:
                return v
    return None


def _evaluate_factor_sleeve(
    sleeve: AlphaSleeveSpec,
    spec: StrategySpec,
    session_d: date,
    decision_utc: datetime,
    clean_tickers: Sequence[str],
    filtered_bars: Mapping[str, Sequence[Mapping[str, Any]]],
    raw_inst_map: Mapping[str, Sequence[Mapping[str, Any]]],
    raw_fund_map: Mapping[str, float | None],
    stale_set: set[str],
    *,
    strict_pit: bool,
    pit_stats: dict[str, int],
    bars_no_lookahead: bool,
    raw_fund_verified: Mapping[str, bool] | None = None,
    black_swan_set: set[str] | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    beta_map: Mapping[str, float | None] | None = None,
    beta_lookahead_ok: bool = True,
) -> SleeveSignalResult:
    min_valid = _sleeve_int_param(sleeve, ("min_valid_tickers",), spec.min_valid_tickers, 1)
    raw_values: dict[str, float | None] = {}
    sleeve_no_lookahead = bars_no_lookahead
    hard_excluded = set(stale_set) | set(black_swan_set or ())

    if sleeve.sleeve_type == "momentum":
        lookback = _sleeve_int_param(sleeve, ("momentum_lookback_days", "lookback_days", "window"), spec.momentum_lookback_days, 1)
        for tk in clean_tickers:
            if tk in stale_set:
                raw_values[tk] = None
                continue
            closes = [b["adj_close"] for b in filtered_bars.get(tk, ())]
            raw_values[tk] = _compute_raw_momentum(closes, lookback)
    elif sleeve.sleeve_type == "ma_pullback":
        ma_win = _sleeve_int_param(sleeve, ("ma_trend_window", "ma_window", "window"), spec.ma_trend_window, 1)
        pb_band = _sleeve_float_param(sleeve, ("pullback_band", "band"), spec.pullback_band, 0.0)
        for tk in clean_tickers:
            if tk in stale_set:
                raw_values[tk] = None
                continue
            closes = [b["adj_close"] for b in filtered_bars.get(tk, ())]
            raw_values[tk] = _compute_raw_pullback(closes, ma_win, pb_band)
    elif sleeve.sleeve_type == "low_vol":
        vol_win = _sleeve_int_param(sleeve, ("vol_window", "lookback_days", "window"), spec.vol_window, 2)
        for tk in clean_tickers:
            if tk in stale_set:
                raw_values[tk] = None
                continue
            closes = [b["adj_close"] for b in filtered_bars.get(tk, ())]
            raw_values[tk] = _compute_raw_low_vol(closes, vol_win)
    elif sleeve.sleeve_type == "institutional_flow":
        inst_win = _sleeve_int_param(sleeve, ("inst_window", "window"), spec.inst_window, 1)
        for tk in clean_tickers:
            if tk in stale_set:
                raw_values[tk] = None
                continue
            bars = filtered_bars.get(tk, ())
            if spec.market == "TW" or raw_inst_map.get(tk):
                val, tk_inst_ok = _compute_inst_flow_factor_with_pit(
                    raw_inst_map.get(tk, ()),
                    bars,
                    session_d,
                    decision_utc,
                    spec.pit_mode,
                    inst_win,
                    strict_pit=strict_pit,
                    stats=pit_stats,
                )
                raw_values[tk] = val
                if val is not None and not tk_inst_ok:
                    sleeve_no_lookahead = False
            else:
                raw_values[tk] = None
    elif sleeve.sleeve_type == "fundamental_pit":
        for tk in clean_tickers:
            if tk in stale_set:
                raw_values[tk] = None
                continue
            val = raw_fund_map.get(tk)
            raw_values[tk] = val
            if val is not None and raw_fund_verified is not None and not raw_fund_verified.get(tk, True):
                sleeve_no_lookahead = False
    else:
        raise ValueError(f"unsupported factor sleeve_type: {sleeve.sleeve_type!r}")

    sleeve_nmode = sleeve.neutralization_mode
    resolved_vintage = _resolve_sector_classification_vintage(sector_classification_vintage)
    sleeve_meta: dict[str, Any] = {"neutralization_mode": sleeve_nmode}

    if sleeve_nmode == "none":
        z_scores, z_stats = _cross_sectional_zscores(raw_values, min_valid)
        sleeve_meta["factor_stats"] = z_stats
        sleeve_meta["sector_classification_vintage"] = "not_applicable"
        source_tier = "pit_verified" if sleeve_no_lookahead else "replay_unverified_ingest"
    else:
        neut_res = neutralize_factor_cross_section(
            raw_values,
            mode=sleeve_nmode,
            sector_map=sector_map,
            beta_map=beta_map,
            excluded_tickers=hard_excluded,
        )
        z_scores = dict(neut_res["scores"]) if neut_res["status"] == "ok" else {}
        sleeve_meta["neutralization"] = _strip_neutralization_scores(neut_res)
        sleeve_meta["factor_stats"] = {
            "valid_count": len(z_scores),
            "status": neut_res["status"],
        }
        uses_non_pit_sector = ("sector" in sleeve_nmode) and (resolved_vintage not in _PIT_VERIFIED_SECTOR_VINTAGES)
        sleeve_meta["sector_classification_vintage"] = resolved_vintage if "sector" in sleeve_nmode else "not_applicable"
        if "beta" in sleeve_nmode and not beta_lookahead_ok:
            sleeve_no_lookahead = False
        if uses_non_pit_sector:
            sleeve_no_lookahead = False
            source_tier = "static_sector_snapshot"
        elif not sleeve_no_lookahead:
            source_tier = "replay_unverified_ingest"
        else:
            source_tier = "pit_verified"

    mu_daily = {
        tk: float(max(-0.02, min(0.02, z_val * spec.daily_vol_scale)))
        for tk, z_val in z_scores.items()
    }
    coverage = float(len(mu_daily) / len(clean_tickers)) if clean_tickers else 0.0
    provenance = compute_canonical_sha256(
        {
            "sleeve": sleeve.to_dict(),
            "session_date": session_d.isoformat(),
            "tickers": sorted(mu_daily.keys()),
        }
    )
    return SleeveSignalResult(
        sleeve_id=sleeve.sleeve_id,
        sleeve_type=sleeve.sleeve_type,
        decision_session=session_d,
        scores=z_scores,
        mu_daily=mu_daily,
        coverage_ratio=coverage,
        is_contaminated=False,
        cutoff_date=None,
        model_revision=None,
        source_tier=source_tier,
        no_lookahead_verified=sleeve_no_lookahead,
        provenance_digest=provenance,
        metadata=sleeve_meta,
    )


def _evaluate_foundation_sleeve(
    sleeve: AlphaSleeveSpec,
    spec: StrategySpec,
    session_d: date,
    decision_dt: datetime,
    clean_tickers: Sequence[str],
    store: ForecastStore | None,
    *,
    hard_excluded: set[str] | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    beta_map: Mapping[str, float | None] | None = None,
    beta_lookahead_ok: bool = True,
) -> tuple[SleeveSignalResult, int]:
    eff_model = normalize_model_name(sleeve.model_name or spec.model_name)
    eff_revision = sleeve.model_revision or spec.model_revision
    eff_horizon = _sleeve_int_param(sleeve, ("forecast_horizon", "horizon"), spec.forecast_horizon, 1)
    params = sleeve.params or {}
    eff_target_type = str(params.get("target_type") or spec.target_type)

    fm_spec = StrategySpec(
        strategy_name=f"{spec.strategy_name}:{sleeve.sleeve_id}",
        market=spec.market,
        currency=spec.currency,
        signal_source="foundation_model",
        benchmark_ticker=spec.benchmark_ticker,
        daily_vol_scale=spec.daily_vol_scale,
        use_black_swan_filter=False,
        use_macro_regime_gate=False,
        model_name=eff_model or None,
        model_revision=eff_revision,
        model_weight_cutoff_date=sleeve.model_weight_cutoff_date,
        forecast_horizon=eff_horizon,
        target_type=eff_target_type,
        pit_mode=spec.pit_mode,
        vintage_id=spec.vintage_id,
    )
    sigs, _, _, fm_meta = generate_foundation_signals(
        fm_spec,
        session_d,
        clean_tickers,
        decision_at=decision_dt,
        forecast_store=store,
        macro_exposure_override=1.0,
    )

    cutoffs = sleeve.model_revision_cutoffs
    resolved_cutoff: str | None = None
    if cutoffs is not None:
        if eff_revision is not None:
            resolved_cutoff = _lookup_revision_cutoff(cutoffs, eff_model, eff_revision)
            is_contaminated = is_pretraining_contaminated(session_d, resolved_cutoff)
        else:
            if not sigs:
                resolved_cutoff = None
                is_contaminated = True
            else:
                matched_cutoffs: list[str] = []
                is_contaminated = False
                for row in sigs.values():
                    rec_model = normalize_model_name(row.get("model_name") or eff_model)
                    rec_rev = str(row.get("model_revision") or "").strip() or None
                    fc_cutoff = _lookup_revision_cutoff(cutoffs, rec_model, rec_rev)
                    if is_pretraining_contaminated(session_d, fc_cutoff):
                        is_contaminated = True
                    if fc_cutoff is not None:
                        matched_cutoffs.append(fc_cutoff)
                resolved_cutoff = max(matched_cutoffs) if matched_cutoffs else None
    else:
        resolved_cutoff = (
            sleeve.model_weight_cutoff_date.isoformat()
            if isinstance(sleeve.model_weight_cutoff_date, date)
            else sleeve.model_weight_cutoff_date
        )
        is_contaminated = is_pretraining_contaminated(session_d, resolved_cutoff)

    scores: dict[str, float] = {}
    mu_daily: dict[str, float] = {}
    for tk, row in sigs.items():
        mu_val = float(row["mu_daily"])
        raw_val = _finite_float(row.get("raw_expected_daily_return"))
        scores[tk] = float(raw_val) if raw_val is not None else mu_val
        mu_daily[tk] = mu_val

    sleeve_nmode = sleeve.neutralization_mode
    resolved_vintage = _resolve_sector_classification_vintage(sector_classification_vintage)
    sleeve_no_lookahead = True
    source_tier = "pit_verified"
    sleeve_meta: dict[str, Any] = {
        "model_name": eff_model or None,
        "forecast_horizon": eff_horizon,
        "pit_rejected_count": int(fm_meta.get("pit_rejected_count", 0)),
        "neutralization_mode": sleeve_nmode,
        "sector_classification_vintage": "not_applicable",
    }
    if sleeve_nmode != "none":
        neut_res = neutralize_factor_cross_section(
            scores,
            mode=sleeve_nmode,
            sector_map=sector_map,
            beta_map=beta_map,
            excluded_tickers=hard_excluded or (),
        )
        sleeve_meta["neutralization"] = _strip_neutralization_scores(neut_res)
        if neut_res["status"] == "ok":
            scores = dict(neut_res["scores"])
            mu_daily = {
                tk: float(max(-0.02, min(0.02, z_val * spec.daily_vol_scale)))
                for tk, z_val in scores.items()
            }
        else:
            scores = {}
            mu_daily = {}
        if "beta" in sleeve_nmode and not beta_lookahead_ok:
            sleeve_no_lookahead = False
            source_tier = "replay_unverified_ingest"
        if "sector" in sleeve_nmode:
            sleeve_meta["sector_classification_vintage"] = resolved_vintage
            if resolved_vintage not in _PIT_VERIFIED_SECTOR_VINTAGES:
                sleeve_no_lookahead = False
                source_tier = "static_sector_snapshot"

    coverage = float(len(mu_daily) / len(clean_tickers)) if clean_tickers else 0.0
    provenance = compute_canonical_sha256(
        {
            "sleeve": sleeve.to_dict(),
            "session_date": session_d.isoformat(),
            "model_name": eff_model or None,
            "model_revision": eff_revision,
            "cutoff_date": resolved_cutoff,
            "tickers": sorted(mu_daily.keys()),
        }
    )
    res = SleeveSignalResult(
        sleeve_id=sleeve.sleeve_id,
        sleeve_type=sleeve.sleeve_type,
        decision_session=session_d,
        scores=scores,
        mu_daily=mu_daily,
        coverage_ratio=coverage,
        is_contaminated=is_contaminated,
        cutoff_date=resolved_cutoff,
        model_revision=eff_revision,
        source_tier=source_tier,
        no_lookahead_verified=sleeve_no_lookahead,
        provenance_digest=provenance,
        metadata=sleeve_meta,
    )
    return res, int(fm_meta.get("pit_rejected_count", 0))


def generate_multi_sleeve_signals(
    spec: StrategySpec,
    session_date: date | datetime | str,
    tickers: Sequence[str],
    *,
    decision_at: datetime | None = None,
    db_manager: Any | None = None,
    covariate_store: CovariateStore | None = None,
    forecast_store: ForecastStore | None = None,
    db_path: str | Path | None = None,
    con: Any | None = None,
    bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    benchmark_bars: Sequence[Mapping[str, Any]] | None = None,
    macro_observations: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    inst_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    fundamentals_by_ticker: Mapping[str, float | None] | None = None,
    black_swan_tickers: Iterable[str] | None = None,
    macro_exposure_override: float | None = None,
    max_bar_staleness_sessions: int | None = 5,
    strict_pit: bool = True,
    session_index: int | None = None,
    settled_sleeve_ic_history: Mapping[str, Sequence[tuple[int, float, bool]]] | None = None,
    prev_sleeve_weights: Mapping[str, float] | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    allow_backfill_replay: bool = False,
) -> tuple[dict[str, dict[str, Any]], set[str], float, dict[str, Any]]:
    """Evaluate all configured alpha sleeves, classify PIT macro regime, and blend clean signals."""
    if spec.signal_source != "multi_sleeve" or not spec.sleeves:
        raise ValueError("generate_multi_sleeve_signals requires StrategySpec with signal_source='multi_sleeve'")
    allocator_spec = spec.regime_allocator if spec.regime_allocator is not None else RegimeAllocatorSpec()

    session_d = _parse_date(session_date, "session_date")
    decision_dt = (
        _require_aware_datetime(decision_at, "decision_at")
        if decision_at is not None
        else market_decision_timestamp(session_d, spec.market)
    )
    decision_utc = decision_dt.astimezone(timezone.utc)
    clean_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))

    factor_sleeve_types = {"momentum", "ma_pullback", "low_vol", "institutional_flow", "fundamental_pit"}
    supported_multi_types = factor_sleeve_types | {"foundation_model"}
    for sleeve in spec.sleeves:
        if sleeve.sleeve_type not in supported_multi_types:
            raise ValueError(f"unsupported sleeve_type in generate_multi_sleeve_signals: {sleeve.sleeve_type!r}")
        if sleeve.neutralization_mode not in _SUPPORTED_NEUTRALIZATION_MODES:
            raise ValueError(f"unsupported sleeve neutralization_mode: {sleeve.neutralization_mode!r}")

    need_factor_bars = any(s.sleeve_type in factor_sleeve_types for s in spec.sleeves)
    need_inst = any(s.sleeve_type == "institutional_flow" for s in spec.sleeves)
    need_fundamentals = any(s.sleeve_type == "fundamental_pit" for s in spec.sleeves)
    need_foundation = any(s.sleeve_type == "foundation_model" for s in spec.sleeves)
    any_needs_beta = ("beta" in spec.neutralization_mode) or any(
        "beta" in s.neutralization_mode for s in spec.sleeves
    )
    any_needs_sector = ("sector" in spec.neutralization_mode) or any(
        "sector" in s.neutralization_mode for s in spec.sleeves
    )
    need_bars = need_factor_bars or any_needs_beta
    resolved_sector_vintage = _resolve_sector_classification_vintage(sector_classification_vintage)

    max_bars_needed = max(
        spec.momentum_lookback_days + 1,
        spec.ma_trend_window,
        spec.vol_window + 1,
        62 if any_needs_beta else 20,
        20,
    )
    for sleeve in spec.sleeves:
        if sleeve.sleeve_type == "momentum":
            lb = _sleeve_int_param(sleeve, ("momentum_lookback_days", "lookback_days", "window"), spec.momentum_lookback_days, 1)
            max_bars_needed = max(max_bars_needed, lb + 1)
        elif sleeve.sleeve_type == "ma_pullback":
            mw = _sleeve_int_param(sleeve, ("ma_trend_window", "ma_window", "window"), spec.ma_trend_window, 1)
            max_bars_needed = max(max_bars_needed, mw)
        elif sleeve.sleeve_type == "low_vol":
            vw = _sleeve_int_param(sleeve, ("vol_window", "lookback_days", "window"), spec.vol_window, 2)
            max_bars_needed = max(max_bars_needed, vw + 1)

    start_d = session_d - timedelta(days=max_bars_needed * 3 + 30)
    bm_start_d = session_d - timedelta(
        days=max(allocator_spec.benchmark_ma_window, 62 if any_needs_beta else 60) * 3 + 30
    )

    raw_fund_verified: dict[str, bool] = {}
    filtered_bars, raw_inst_map, raw_fund_map, black_swan_set, loaded_bm_bars, pit_stats = _load_pit_market_inputs(
        spec,
        clean_tickers if (need_bars or spec.use_black_swan_filter) else [],
        start_d,
        session_d,
        decision_utc,
        need_bars=need_bars,
        need_inst=need_inst,
        need_fundamentals=need_fundamentals,
        db_manager=db_manager,
        con=con,
        bars_by_ticker=bars_by_ticker,
        inst_by_ticker=inst_by_ticker,
        fundamentals_by_ticker=fundamentals_by_ticker,
        black_swan_tickers=black_swan_tickers,
        strict_pit=strict_pit,
        benchmark_start_d=bm_start_d if benchmark_bars is None else None,
        fund_verified_out=raw_fund_verified,
    )
    resolved_bm_bars = list(benchmark_bars) if benchmark_bars is not None else loaded_bm_bars

    stale_tickers: list[str] = []
    if need_bars and max_bar_staleness_sessions is not None:
        for tk in clean_tickers:
            bars = filtered_bars.get(tk, [])
            if bars:
                latest_bar_d = bars[-1]["date"]
                if _count_trading_sessions_after(latest_bar_d, session_d, spec.market) > max_bar_staleness_sessions:
                    stale_tickers.append(tk)
    stale_set = set(stale_tickers)
    hard_excluded = black_swan_set | stale_set

    beta_map: dict[str, float | None] | None = None
    beta_lookahead_ok = True
    if any_needs_beta:
        pit_bm_for_beta, bm_lookahead_clean = _filter_benchmark_bars_pit(
            resolved_bm_bars,
            session_d,
            decision_utc,
            spec.pit_mode,
            allow_backfill_replay=allow_backfill_replay,
        )
        beta_flags: list[bool] = []
        beta_map = _compute_beta_map_for_tickers(
            clean_tickers,
            filtered_bars,
            pit_bm_for_beta,
            session_d,
            excluded_tickers=hard_excluded,
            decision_at=decision_utc,
            pit_mode=spec.pit_mode,
            lookahead_flag_out=beta_flags,
            allow_backfill_replay=allow_backfill_replay,
        )
        if (not bm_lookahead_clean) or (False in beta_flags):
            beta_lookahead_ok = False

    bars_no_lookahead = True
    if spec.pit_mode != "live_pit":
        for tk_bars in filtered_bars.values():
            for b in tk_bars:
                ing = b.get("ingested_at")
                if ing is not None and ing > decision_utc:
                    bars_no_lookahead = False
                    break
            if not bars_no_lookahead:
                break

    store = forecast_store
    if need_foundation and store is None:
        if db_path is not None:
            store = ForecastStore(db_path, read_only=True)
        elif db_manager is not None and getattr(db_manager, "db_path", None):
            store = ForecastStore(db_manager.db_path, read_only=True)

    sleeve_results_obj: dict[str, SleeveSignalResult] = {}
    total_pit_rejected = int(pit_stats["pit_rejected_count"])

    for sleeve in spec.sleeves:
        if sleeve.sleeve_type in factor_sleeve_types:
            res = _evaluate_factor_sleeve(
                sleeve,
                spec,
                session_d,
                decision_utc,
                clean_tickers,
                filtered_bars,
                raw_inst_map,
                raw_fund_map,
                stale_set,
                strict_pit=strict_pit,
                pit_stats=pit_stats,
                bars_no_lookahead=bars_no_lookahead,
                raw_fund_verified=raw_fund_verified,
                black_swan_set=black_swan_set,
                sector_map=sector_map,
                sector_classification_vintage=resolved_sector_vintage,
                beta_map=beta_map,
                beta_lookahead_ok=beta_lookahead_ok,
            )
            sleeve_results_obj[sleeve.sleeve_id] = res
        else:
            res, fm_rejected = _evaluate_foundation_sleeve(
                sleeve,
                spec,
                session_d,
                decision_dt,
                clean_tickers,
                store,
                hard_excluded=hard_excluded,
                sector_map=sector_map,
                sector_classification_vintage=resolved_sector_vintage,
                beta_map=beta_map,
                beta_lookahead_ok=beta_lookahead_ok,
            )
            total_pit_rejected += fm_rejected
            sleeve_results_obj[sleeve.sleeve_id] = res

    total_pit_rejected = int(pit_stats["pit_rejected_count"]) + sum(
        int(r.metadata.get("pit_rejected_count", 0))
        for r in sleeve_results_obj.values()
        if r.sleeve_type == "foundation_model"
    )

    if macro_observations is not None:
        resolved_macro_obs = macro_observations
    elif covariate_store is not None:
        cov_mode = "live_pit" if spec.pit_mode == "live_pit" else "replay"
        resolved_macro_obs = covariate_store.get_observations_batch(
            ("VIX", "HYG_IEF_PRICE_RATIO", "HYG", "IEF", "UST_10Y_2Y", "UST_10Y", "UST_2Y"),
            as_of=decision_utc,
            include_revisions=True,
            mode=cov_mode,
        )
    else:
        resolved_macro_obs = {}

    regime_info = classify_pit_regime(
        decision_at=decision_dt,
        market=spec.market,
        macro_observations=resolved_macro_obs,
        benchmark_bars=resolved_bm_bars,
        spec=allocator_spec,
        pit_mode=spec.pit_mode,
    )

    if macro_exposure_override is not None:
        exp_val = _finite_float(macro_exposure_override)
        if exp_val is None or not 0.0 <= exp_val <= 1.0:
            raise ValueError("macro_exposure_override must be finite and in [0, 1]")
        regime_info_for_alloc = {**regime_info, "exposure_cap": float(exp_val)}
    else:
        regime_info_for_alloc = regime_info

    resolved_session_index = 0 if session_index is None else session_index
    current_contaminated = {sid: res.is_contaminated for sid, res in sleeve_results_obj.items()}
    alloc_result = allocate_sleeve_weights(
        spec.sleeves,
        regime_info_for_alloc,
        allocator_spec,
        session_index=resolved_session_index,
        settled_sleeve_ic_history=settled_sleeve_ic_history,
        current_contaminated=current_contaminated,
        prev_weights=prev_sleeve_weights,
        max_total_weight=spec.max_total_weight,
    )

    sleeve_weights: dict[str, float] = dict(alloc_result["weights"])
    active_weighted = [
        (s, float(sleeve_weights[s.sleeve_id]))
        for s in spec.sleeves
        if float(sleeve_weights[s.sleeve_id]) > 1e-12
    ]
    total_active_weight = sum(w for _, w in active_weighted)

    signals_by_ticker: dict[str, dict[str, Any]] = {}
    excluded_tickers: list[str] = []
    if active_weighted and total_active_weight > 0.0:
        for tk in clean_tickers:
            avail = [
                (s, w)
                for s, w in active_weighted
                if tk in sleeve_results_obj[s.sleeve_id].mu_daily
            ]
            if spec.missing_policy == "exclude":
                if len(avail) != len(active_weighted):
                    excluded_tickers.append(tk)
                    continue
            else:
                if not avail:
                    excluded_tickers.append(tk)
                    continue
            avail_w = sum(w for _, w in avail)
            if avail_w <= 0.0:
                excluded_tickers.append(tk)
                continue
            blended_mu = sum(w * sleeve_results_obj[s.sleeve_id].mu_daily[tk] for s, w in avail) / avail_w
            blended_mu = float(max(-0.02, min(0.02, blended_mu)))
            blended_score = sum(w * sleeve_results_obj[s.sleeve_id].scores[tk] for s, w in avail) / avail_w
            signals_by_ticker[tk] = {
                "ticker": tk,
                "session_date": session_d.isoformat(),
                "decision_at": decision_utc.isoformat(),
                "z_score": float(blended_score),
                "mu_daily": blended_mu,
                "sleeve_mu_daily": {
                    s.sleeve_id: float(sleeve_results_obj[s.sleeve_id].mu_daily[tk]) for s, _ in avail
                },
                "sleeve_scores": {
                    s.sleeve_id: float(sleeve_results_obj[s.sleeve_id].scores[tk]) for s, _ in avail
                },
                "available_weight_ratio": float(avail_w / total_active_weight),
                "black_swan": tk in black_swan_set,
            }
    else:
        excluded_tickers = list(clean_tickers)

    comp_neut_diag: dict[str, Any] | None = None
    if spec.neutralization_mode != "none":
        raw_composite = {
            tk: (signals_by_ticker[tk]["z_score"] if tk in signals_by_ticker else None)
            for tk in clean_tickers
            if tk in signals_by_ticker or tk in hard_excluded
        }
        comp_neut = neutralize_factor_cross_section(
            raw_composite,
            mode=spec.neutralization_mode,
            sector_map=sector_map,
            beta_map=beta_map,
            excluded_tickers=hard_excluded,
        )
        comp_neut_diag = _strip_neutralization_scores(comp_neut)
        if comp_neut["status"] == "ok":
            updated_signals: dict[str, dict[str, Any]] = {}
            for tk, z_neut in comp_neut["scores"].items():
                entry = dict(signals_by_ticker[tk])
                z_val = float(z_neut)
                entry["pre_neutralization_z_score"] = float(entry["z_score"])
                entry["z_score"] = z_val
                entry["mu_daily"] = float(max(-0.02, min(0.02, z_val * spec.daily_vol_scale)))
                updated_signals[tk] = entry
            signals_by_ticker = updated_signals
        else:
            signals_by_ticker = {}
        excluded_tickers = [tk for tk in clean_tickers if tk not in signals_by_ticker]

    effective_max_total_weight = float(alloc_result["effective_max_total_weight"])
    coverage = float(len(signals_by_ticker) / len(clean_tickers)) if clean_tickers else 0.0
    no_pretraining_contamination = not bool(alloc_result["any_contaminated_contributing"])
    composite_lookahead_ok = (
        ("sector" not in spec.neutralization_mode)
        or (resolved_sector_vintage in _PIT_VERIFIED_SECTOR_VINTAGES)
    )
    if "beta" in spec.neutralization_mode and not beta_lookahead_ok:
        composite_lookahead_ok = False
    no_lookahead_verified = (
        bool(regime_info["no_lookahead_verified"])
        and composite_lookahead_ok
        and all(r.no_lookahead_verified for r in sleeve_results_obj.values())
    )

    metadata: dict[str, Any] = {
        "signal_source": "multi_sleeve",
        "config_sha256": spec.config_sha256,
        "session_date": session_d.isoformat(),
        "decision_at": decision_utc.isoformat(),
        "pit_mode": spec.pit_mode,
        "vintage_id": spec.vintage_id,
        "universe_size": len(clean_tickers),
        "signaled_count": len(signals_by_ticker),
        "signal_coverage_ratio": coverage,
        "excluded_tickers": sorted(excluded_tickers),
        "stale_tickers": sorted(stale_tickers),
        "pit_rejected_count": total_pit_rejected,
        "black_swan_tickers": sorted(black_swan_set),
        "macro_exposure": effective_max_total_weight,
        "macro_gate": {
            "enabled": False,
            "superseded_by": "regime_allocator",
            "legacy_use_macro_regime_gate": bool(spec.use_macro_regime_gate),
        },
        "sleeve_results": {sid: res.to_dict() for sid, res in sleeve_results_obj.items()},
        "sleeve_weights": sleeve_weights,
        "regime_info": regime_info,
        "allocator_result": alloc_result,
        "effective_max_total_weight": effective_max_total_weight,
        "pretraining_contaminated": bool(any(r.is_contaminated for r in sleeve_results_obj.values())),
        "no_pretraining_contamination": no_pretraining_contamination,
        "no_lookahead_verified": no_lookahead_verified,
        "neutralization_mode": spec.neutralization_mode,
        "sector_classification_vintage": resolved_sector_vintage if any_needs_sector else "not_applicable",
    }
    if comp_neut_diag is not None:
        metadata["neutralization"] = comp_neut_diag
    json.dumps(metadata, allow_nan=False)
    json.dumps(signals_by_ticker, allow_nan=False)
    return signals_by_ticker, black_swan_set, effective_max_total_weight, metadata


def generate_signals(
    spec: StrategySpec,
    session_date: date | datetime | str,
    tickers: Sequence[str],
    *,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    benchmark_bars: Sequence[Mapping[str, Any]] | None = None,
    **kwargs: Any,
) -> tuple[dict[str, dict[str, Any]], set[str], float, dict[str, Any]]:
    """Dispatch signal generation according to `spec.signal_source`."""
    if spec.signal_source == "factor_composite":
        return generate_factor_signals(
            spec,
            session_date,
            tickers,
            sector_map=sector_map,
            sector_classification_vintage=sector_classification_vintage,
            benchmark_bars=benchmark_bars,
            **kwargs,
        )
    if spec.signal_source == "foundation_model":
        return generate_foundation_signals(
            spec,
            session_date,
            tickers,
            sector_map=sector_map,
            sector_classification_vintage=sector_classification_vintage,
            benchmark_bars=benchmark_bars,
            **kwargs,
        )
    if spec.signal_source == "multi_sleeve":
        return generate_multi_sleeve_signals(
            spec,
            session_date,
            tickers,
            sector_map=sector_map,
            sector_classification_vintage=sector_classification_vintage,
            benchmark_bars=benchmark_bars,
            **kwargs,
        )
    raise ValueError(f"unsupported signal_source: {spec.signal_source!r}")
