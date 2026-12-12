"""Pure Python + NumPy multi-sleeve contract, PIT macro regime classifier, and rolling OOS allocator.

Enforces:
- Strict Point-in-Time (PIT) covariate and benchmark filtering (`available_at <= decision_at`,
  and `ingested_at <= decision_at` in `live_pit` mode) with explicit naive-timestamp rejection.
- Fail-safe regime classification priority:
  `credit_stress > high_vol_stress > insufficient_macro_data > choppy_neutral > bull_low_vol`.
- Exact 0-based trading-session settlement boundary (`s + H <= t`) and contamination isolation.
- Deterministic water-filling box-simplex projection (`project_simplex_box`) with cash fallback.
- Regime-conditioned performance breakdown (within-episode drawdown, N>=10/N>=20 guards) and
  rolling decay window diagnostics.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

SUPPORTED_SLEEVE_TYPES: tuple[str, ...] = (
    "momentum",
    "ma_pullback",
    "low_vol",
    "institutional_flow",
    "fundamental_pit",
    "foundation_model",
    "broker_concentration",
    "supply_chain_momentum",
    "model_consensus",
)

SUPPORTED_ALLOCATOR_MODES: tuple[str, ...] = (
    "static",
    "regime_rule",
    "rolling_oos_ic",
    "regime_ic_hybrid",
)

SUPPORTED_CONTAMINATED_POLICIES: tuple[str, ...] = (
    "zero_and_reweight",
    "allow_with_flag",
)

SUPPORTED_REGIME_IDS: tuple[str, ...] = (
    "credit_stress",
    "high_vol_stress",
    "insufficient_macro_data",
    "choppy_neutral",
    "bull_low_vol",
)

DEFAULT_REGIME_EXPOSURE_MAP: dict[str, float] = {
    "credit_stress": 0.35,
    "high_vol_stress": 0.50,
    "insufficient_macro_data": 0.50,
    "choppy_neutral": 0.75,
    "bull_low_vol": 1.0,
}

_SUPPORTED_PIT_MODES: tuple[str, ...] = ("live_pit", "replay_vintage_id")
_TRADING_SESSIONS_PER_YEAR: float = 252.0
_EPS: float = 1e-12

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


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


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


def _require_aware_datetime(value: Any, name: str = "timestamp") -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{name} must not be empty")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    else:
        raise ValueError(f"{name} must be a timezone-aware datetime or ISO-8601 string")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return parsed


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
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _normalize_canonical(obj.to_dict())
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


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def _deep_freeze(obj: Any) -> Any:
    """Recursively freeze mappings to `MappingProxyType` and lists/tuples to `tuple`."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _deep_freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_deep_freeze(v) for v in obj)
    return obj


def _unfreeze(obj: Any) -> Any:
    """Recursively convert `MappingProxyType`/mappings to `dict` and tuples/lists to `list`."""
    if isinstance(obj, Mapping):
        return {k: _unfreeze(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_unfreeze(v) for v in obj]
    return obj


@dataclass(frozen=True)
class AlphaSleeveSpec:
    """Frozen configuration for a single alpha sleeve in a multi-sleeve strategy."""

    sleeve_id: str
    sleeve_type: str
    base_weight: float = 1.0
    eval_horizon: int = 5
    model_name: str | None = None
    model_revision: str | None = None
    model_weight_cutoff_date: date | str | None = None
    model_revision_cutoffs: Mapping[str, str] | None = None
    neutralization_mode: str = "none"
    params: Mapping[str, Any] | None = None
    min_weight: float = 0.0
    max_weight: float = 1.0

    def __post_init__(self) -> None:
        sid = str(self.sleeve_id or "").strip()
        if not sid:
            raise ValueError("sleeve_id must not be empty")
        object.__setattr__(self, "sleeve_id", sid)

        stype = str(self.sleeve_type or "").strip()
        if stype not in SUPPORTED_SLEEVE_TYPES:
            raise ValueError(f"unsupported sleeve_type: {self.sleeve_type!r}")
        object.__setattr__(self, "sleeve_type", stype)

        bw = _finite_float(self.base_weight)
        if bw is None or bw < 0.0:
            raise ValueError("base_weight must be finite and >= 0.0")
        object.__setattr__(self, "base_weight", bw)

        if isinstance(self.eval_horizon, bool) or not isinstance(self.eval_horizon, int) or self.eval_horizon < 1:
            raise ValueError("eval_horizon must be an integer >= 1")

        min_w = _finite_float(self.min_weight)
        max_w = _finite_float(self.max_weight)
        if min_w is None or max_w is None or min_w < 0.0 or max_w > 1.0 or min_w > max_w:
            raise ValueError(
                f"invalid sleeve weight bounds: min_weight={self.min_weight!r}, max_weight={self.max_weight!r}; "
                "require 0.0 <= min_weight <= max_weight <= 1.0"
            )
        object.__setattr__(self, "min_weight", min_w)
        object.__setattr__(self, "max_weight", max_w)

        if self.model_name is not None:
            mn = str(self.model_name).strip()
            object.__setattr__(self, "model_name", mn if mn else None)

        if self.model_revision is not None:
            mr = str(self.model_revision).strip()
            object.__setattr__(self, "model_revision", mr if mr else None)

        if self.model_weight_cutoff_date is not None:
            if isinstance(self.model_weight_cutoff_date, str) and not self.model_weight_cutoff_date.strip():
                object.__setattr__(self, "model_weight_cutoff_date", None)
            else:
                object.__setattr__(
                    self,
                    "model_weight_cutoff_date",
                    _parse_date(self.model_weight_cutoff_date, "model_weight_cutoff_date"),
                )

        if self.model_revision_cutoffs is not None:
            if not isinstance(self.model_revision_cutoffs, Mapping):
                raise ValueError("model_revision_cutoffs must be a mapping or None")
            norm_cutoffs: dict[str, str] = {}
            for k, v in self.model_revision_cutoffs.items():
                key = str(k or "").strip()
                if not key:
                    raise ValueError("model_revision_cutoffs keys must not be empty")
                norm_cutoffs[key] = _parse_date(v, f"model_revision_cutoffs[{key!r}]").isoformat()
            object.__setattr__(self, "model_revision_cutoffs", MappingProxyType(norm_cutoffs))

        nmode = str(self.neutralization_mode if self.neutralization_mode is not None else "none").strip()
        if not nmode:
            nmode = "none"
        object.__setattr__(self, "neutralization_mode", nmode)

        if self.params is not None:
            if not isinstance(self.params, Mapping):
                raise ValueError("params must be a mapping or None")
            norm_params = _normalize_canonical(dict(self.params))
            object.__setattr__(self, "params", _deep_freeze(norm_params))

    def to_dict(self) -> dict[str, Any]:
        """Serialize deterministically, omitting `None` fields and `neutralization_mode == 'none'`."""
        out: dict[str, Any] = {
            "sleeve_id": self.sleeve_id,
            "sleeve_type": self.sleeve_type,
            "base_weight": self.base_weight,
            "eval_horizon": self.eval_horizon,
            "min_weight": self.min_weight,
            "max_weight": self.max_weight,
        }
        if self.model_name is not None:
            out["model_name"] = self.model_name
        if self.model_revision is not None:
            out["model_revision"] = self.model_revision
        if self.model_weight_cutoff_date is not None:
            out["model_weight_cutoff_date"] = self.model_weight_cutoff_date
        if self.model_revision_cutoffs is not None:
            out["model_revision_cutoffs"] = _unfreeze(self.model_revision_cutoffs)
        if self.neutralization_mode != "none":
            out["neutralization_mode"] = self.neutralization_mode
        if self.params is not None:
            out["params"] = _unfreeze(self.params)
        return _normalize_canonical(out)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AlphaSleeveSpec:
        """Deserialize `AlphaSleeveSpec`, rejecting unknown keys while tolerating omitted defaults."""
        if not isinstance(payload, Mapping):
            raise ValueError("AlphaSleeveSpec payload must be a mapping")
        allowed = {
            "sleeve_id",
            "sleeve_type",
            "base_weight",
            "eval_horizon",
            "model_name",
            "model_revision",
            "model_weight_cutoff_date",
            "model_revision_cutoffs",
            "neutralization_mode",
            "params",
            "min_weight",
            "max_weight",
        }
        unknown = set(payload.keys()) - allowed
        if unknown:
            raise ValueError(f"unknown AlphaSleeveSpec keys: {sorted(unknown)}")
        for req in ("sleeve_id", "sleeve_type"):
            if req not in payload:
                raise ValueError(f"missing required AlphaSleeveSpec key: {req}")
        kwargs: dict[str, Any] = dict(payload)
        return cls(**kwargs)


@dataclass(frozen=True)
class RegimeAllocatorSpec:
    """Frozen configuration for the PIT macro regime classifier and rolling OOS sleeve allocator."""

    mode: str = "regime_ic_hybrid"
    rolling_window_sessions: int = 60
    min_settled_sessions: int = 20
    ic_temperature: float = 0.05
    ic_shrinkage_lambda: float = 0.35
    weight_smoothing_alpha: float = 0.30
    min_sleeve_weight: float = 0.0
    max_sleeve_weight: float = 1.0
    contaminated_sleeve_policy: str = "zero_and_reweight"
    vix_credit_threshold: float = 22.0
    vix_stress_threshold: float = 25.0
    hyg_ief_ma_window: int = 20
    benchmark_ma_window: int = 60
    regime_exposure_map: Mapping[str, float] | None = None
    regime_prior_weights: Mapping[str, Mapping[str, float]] | None = None

    def __post_init__(self) -> None:
        mode = str(self.mode or "").strip()
        if mode not in SUPPORTED_ALLOCATOR_MODES:
            raise ValueError(f"unsupported allocator mode: {self.mode!r}")
        object.__setattr__(self, "mode", mode)

        for name in ("rolling_window_sessions", "min_settled_sessions", "hyg_ief_ma_window", "benchmark_ma_window"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be an integer >= 1")

        tau = _finite_float(self.ic_temperature)
        if tau is None or tau <= 0.0:
            raise ValueError("ic_temperature must be finite and > 0.0")
        object.__setattr__(self, "ic_temperature", tau)

        lam = _finite_float(self.ic_shrinkage_lambda)
        if lam is None or lam < 0.0 or lam > 1.0:
            raise ValueError("ic_shrinkage_lambda must be finite and in [0.0, 1.0]")
        object.__setattr__(self, "ic_shrinkage_lambda", lam)

        alpha = _finite_float(self.weight_smoothing_alpha)
        if alpha is None or alpha < 0.0 or alpha > 1.0:
            raise ValueError("weight_smoothing_alpha must be finite and in [0.0, 1.0]")
        object.__setattr__(self, "weight_smoothing_alpha", alpha)

        min_sw = _finite_float(self.min_sleeve_weight)
        max_sw = _finite_float(self.max_sleeve_weight)
        if min_sw is None or max_sw is None or min_sw < 0.0 or max_sw > 1.0 or min_sw > max_sw:
            raise ValueError("require 0.0 <= min_sleeve_weight <= max_sleeve_weight <= 1.0")
        object.__setattr__(self, "min_sleeve_weight", min_sw)
        object.__setattr__(self, "max_sleeve_weight", max_sw)

        cpol = str(self.contaminated_sleeve_policy or "").strip()
        if cpol not in SUPPORTED_CONTAMINATED_POLICIES:
            raise ValueError(f"unsupported contaminated_sleeve_policy: {self.contaminated_sleeve_policy!r}")
        object.__setattr__(self, "contaminated_sleeve_policy", cpol)

        for name in ("vix_credit_threshold", "vix_stress_threshold"):
            val = _finite_float(getattr(self, name))
            if val is None or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0")
            object.__setattr__(self, name, val)

        if self.regime_exposure_map is not None:
            if not isinstance(self.regime_exposure_map, Mapping):
                raise ValueError("regime_exposure_map must be a mapping or None")
            norm_exp: dict[str, float] = {}
            for k, v in self.regime_exposure_map.items():
                rid = str(k or "").strip()
                if rid not in SUPPORTED_REGIME_IDS:
                    raise ValueError(f"unknown regime_id in regime_exposure_map: {k!r}")
                fv = _finite_float(v)
                if fv is None or fv < 0.0 or fv > 1.0:
                    raise ValueError(f"regime_exposure_map[{rid!r}] must be finite and in [0.0, 1.0]")
                norm_exp[rid] = fv
            object.__setattr__(self, "regime_exposure_map", MappingProxyType(norm_exp))

        if self.regime_prior_weights is not None:
            if not isinstance(self.regime_prior_weights, Mapping):
                raise ValueError("regime_prior_weights must be a mapping or None")
            norm_priors: dict[str, Mapping[str, float]] = {}
            for k, inner in self.regime_prior_weights.items():
                rid = str(k or "").strip()
                if rid not in SUPPORTED_REGIME_IDS and rid != "default":
                    raise ValueError(f"unknown regime key in regime_prior_weights: {k!r}")
                if not isinstance(inner, Mapping):
                    raise ValueError(f"regime_prior_weights[{rid!r}] must be a mapping")
                norm_inner: dict[str, float] = {}
                for sk, sv in inner.items():
                    sid = str(sk or "").strip()
                    if not sid:
                        raise ValueError("sleeve_id key in regime_prior_weights must not be empty")
                    fv = _finite_float(sv)
                    if fv is None or fv < 0.0:
                        raise ValueError(f"prior weight for {sid!r} in {rid!r} must be finite and >= 0.0")
                    norm_inner[sid] = fv
                norm_priors[rid] = MappingProxyType(norm_inner)
            object.__setattr__(self, "regime_prior_weights", MappingProxyType(norm_priors))

    def effective_exposure_map(self) -> dict[str, float]:
        """Return complete exposure map merging `DEFAULT_REGIME_EXPOSURE_MAP` with overrides."""
        merged = dict(DEFAULT_REGIME_EXPOSURE_MAP)
        if self.regime_exposure_map:
            merged.update(self.regime_exposure_map)
        return merged

    def to_dict(self) -> dict[str, Any]:
        """Serialize deterministically, omitting optional `None` overrides."""
        out: dict[str, Any] = {
            "mode": self.mode,
            "rolling_window_sessions": self.rolling_window_sessions,
            "min_settled_sessions": self.min_settled_sessions,
            "ic_temperature": self.ic_temperature,
            "ic_shrinkage_lambda": self.ic_shrinkage_lambda,
            "weight_smoothing_alpha": self.weight_smoothing_alpha,
            "min_sleeve_weight": self.min_sleeve_weight,
            "max_sleeve_weight": self.max_sleeve_weight,
            "contaminated_sleeve_policy": self.contaminated_sleeve_policy,
            "vix_credit_threshold": self.vix_credit_threshold,
            "vix_stress_threshold": self.vix_stress_threshold,
            "hyg_ief_ma_window": self.hyg_ief_ma_window,
            "benchmark_ma_window": self.benchmark_ma_window,
        }
        if self.regime_exposure_map is not None:
            out["regime_exposure_map"] = _unfreeze(self.regime_exposure_map)
        if self.regime_prior_weights is not None:
            out["regime_prior_weights"] = _unfreeze(self.regime_prior_weights)
        return _normalize_canonical(out)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RegimeAllocatorSpec:
        """Deserialize `RegimeAllocatorSpec`, rejecting unknown keys while tolerating omitted defaults."""
        if not isinstance(payload, Mapping):
            raise ValueError("RegimeAllocatorSpec payload must be a mapping")
        allowed = {
            "mode",
            "rolling_window_sessions",
            "min_settled_sessions",
            "ic_temperature",
            "ic_shrinkage_lambda",
            "weight_smoothing_alpha",
            "min_sleeve_weight",
            "max_sleeve_weight",
            "contaminated_sleeve_policy",
            "vix_credit_threshold",
            "vix_stress_threshold",
            "hyg_ief_ma_window",
            "benchmark_ma_window",
            "regime_exposure_map",
            "regime_prior_weights",
        }
        unknown = set(payload.keys()) - allowed
        if unknown:
            raise ValueError(f"unknown RegimeAllocatorSpec keys: {sorted(unknown)}")
        return cls(**dict(payload))


@dataclass(frozen=True)
class SleeveSignalResult:
    """Unified output contract for a single alpha sleeve on a single decision session."""

    sleeve_id: str
    sleeve_type: str
    decision_session: date
    scores: dict[str, float]
    mu_daily: dict[str, float]
    coverage_ratio: float
    is_contaminated: bool = False
    cutoff_date: str | None = None
    model_revision: str | None = None
    source_tier: str = "pit_verified"
    no_lookahead_verified: bool = True
    provenance_digest: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sid = str(self.sleeve_id or "").strip()
        if not sid:
            raise ValueError("sleeve_id must not be empty")
        object.__setattr__(self, "sleeve_id", sid)

        stype = str(self.sleeve_type or "").strip()
        if stype not in SUPPORTED_SLEEVE_TYPES:
            raise ValueError(f"unsupported sleeve_type: {self.sleeve_type!r}")
        object.__setattr__(self, "sleeve_type", stype)

        sess_d = _parse_date(self.decision_session, "decision_session")
        object.__setattr__(self, "decision_session", sess_d)

        if not isinstance(self.scores, Mapping):
            raise ValueError("scores must be a mapping")
        clean_scores: dict[str, float] = {}
        for k, v in self.scores.items():
            fv = _finite_float(v)
            if fv is None:
                raise ValueError(f"non-finite score for {k!r}: {v!r}")
            clean_scores[str(k)] = fv
        object.__setattr__(self, "scores", clean_scores)

        if not isinstance(self.mu_daily, Mapping):
            raise ValueError("mu_daily must be a mapping")
        clean_mu: dict[str, float] = {}
        for k, v in self.mu_daily.items():
            fv = _finite_float(v)
            if fv is None:
                raise ValueError(f"non-finite mu_daily for {k!r}: {v!r}")
            clean_mu[str(k)] = fv
        object.__setattr__(self, "mu_daily", clean_mu)

        cov = _finite_float(self.coverage_ratio)
        if cov is None or cov < 0.0 or cov > 1.0:
            raise ValueError(f"coverage_ratio must be finite and in [0.0, 1.0], got {self.coverage_ratio!r}")
        object.__setattr__(self, "coverage_ratio", cov)

        object.__setattr__(self, "is_contaminated", bool(self.is_contaminated))

        if self.cutoff_date is not None:
            if isinstance(self.cutoff_date, str) and not self.cutoff_date.strip():
                object.__setattr__(self, "cutoff_date", None)
            else:
                object.__setattr__(self, "cutoff_date", _parse_date(self.cutoff_date, "cutoff_date").isoformat())

        if self.model_revision is not None:
            mr = str(self.model_revision).strip()
            object.__setattr__(self, "model_revision", mr if mr else None)

        object.__setattr__(self, "source_tier", str(self.source_tier or "pit_verified"))
        object.__setattr__(self, "no_lookahead_verified", bool(self.no_lookahead_verified))
        object.__setattr__(self, "provenance_digest", str(self.provenance_digest or ""))

        if self.metadata is None:
            object.__setattr__(self, "metadata", {})
        elif not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        else:
            object.__setattr__(self, "metadata", _normalize_canonical(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize `SleeveSignalResult` deterministically with finite floats and ISO dates."""
        out: dict[str, Any] = {
            "sleeve_id": self.sleeve_id,
            "sleeve_type": self.sleeve_type,
            "decision_session": self.decision_session,
            "scores": self.scores,
            "mu_daily": self.mu_daily,
            "coverage_ratio": self.coverage_ratio,
            "is_contaminated": self.is_contaminated,
            "source_tier": self.source_tier,
            "no_lookahead_verified": self.no_lookahead_verified,
            "provenance_digest": self.provenance_digest,
            "metadata": self.metadata,
        }
        if self.cutoff_date is not None:
            out["cutoff_date"] = self.cutoff_date
        if self.model_revision is not None:
            out["model_revision"] = self.model_revision
        return _normalize_canonical(out)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SleeveSignalResult:
        """Deserialize `SleeveSignalResult`, rejecting unknown keys while tolerating omitted defaults."""
        if not isinstance(payload, Mapping):
            raise ValueError("SleeveSignalResult payload must be a mapping")
        allowed = {
            "sleeve_id",
            "sleeve_type",
            "decision_session",
            "scores",
            "mu_daily",
            "coverage_ratio",
            "is_contaminated",
            "cutoff_date",
            "model_revision",
            "source_tier",
            "no_lookahead_verified",
            "provenance_digest",
            "metadata",
        }
        unknown = set(payload.keys()) - allowed
        if unknown:
            raise ValueError(f"unknown SleeveSignalResult keys: {sorted(unknown)}")
        for req in ("sleeve_id", "sleeve_type", "decision_session", "scores", "mu_daily", "coverage_ratio"):
            if req not in payload:
                raise ValueError(f"missing required SleeveSignalResult key: {req}")
        return cls(**dict(payload))


def derive_adj_open(bar: Mapping[str, Any]) -> float | None:
    """Return `adj_open` if finite > 0, else `raw_open * (adj_close / raw_close)` if valid, else `None`."""
    if not isinstance(bar, Mapping):
        return None
    adj_open = _finite_float(bar.get("adj_open"))
    if adj_open is not None and adj_open > 0.0:
        return adj_open
    raw_open = _finite_float(bar.get("raw_open"))
    adj_close = _finite_float(bar.get("adj_close"))
    raw_close = _finite_float(bar.get("raw_close"))
    if (
        raw_open is not None
        and adj_close is not None
        and raw_close is not None
        and raw_open > 0.0
        and adj_close > 0.0
        and raw_close > 0.0
    ):
        derived = float(raw_open * (adj_close / raw_close))
        if math.isfinite(derived) and derived > 0.0:
            return derived
    return None


def _average_ranks(values: np.ndarray) -> np.ndarray:
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_ic(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Compute pure NumPy average-rank Spearman correlation; None if <3 finite pairs or std <= 1e-12."""
    if len(x) != len(y):
        raise ValueError(f"spearman_rank_ic requires equal lengths, got {len(x)} and {len(y)}")
    xs: list[float] = []
    ys: list[float] = []
    for xi, yi in zip(x, y):
        fx = _finite_float(xi)
        fy = _finite_float(yi)
        if fx is not None and fy is not None:
            xs.append(fx)
            ys.append(fy)
    if len(xs) < 3:
        return None

    ax = np.asarray(xs, dtype=np.float64)
    ay = np.asarray(ys, dtype=np.float64)
    if float(np.std(ax)) <= _EPS or float(np.std(ay)) <= _EPS:
        return None

    rx = _average_ranks(ax)
    ry = _average_ranks(ay)
    if float(np.std(rx)) <= _EPS or float(np.std(ry)) <= _EPS:
        return None

    rx_c = rx - float(np.mean(rx))
    ry_c = ry - float(np.mean(ry))
    denom = float(np.sqrt(float(np.dot(rx_c, rx_c)) * float(np.dot(ry_c, ry_c))))
    if not math.isfinite(denom) or denom <= _EPS:
        return None
    corr = float(np.dot(rx_c, ry_c) / denom)
    if not math.isfinite(corr):
        return None
    return float(max(-1.0, min(1.0, corr)))


def project_simplex_box(
    weights: Sequence[float],
    lower_bounds: Sequence[float],
    upper_bounds: Sequence[float],
    target_sum: float,
) -> list[float]:
    """Exact deterministic Euclidean water-filling projection onto `[l_i, u_i]` summing to `target_sum`."""
    n = len(weights)
    if len(lower_bounds) != n or len(upper_bounds) != n:
        raise ValueError("weights, lower_bounds, and upper_bounds must have identical lengths")
    t_sum = _finite_float(target_sum)
    if t_sum is None:
        raise ValueError(f"target_sum must be finite, got {target_sum!r}")
    if n == 0:
        if abs(t_sum) <= 1e-9:
            return []
        raise ValueError("cannot project empty vector to non-zero target_sum")

    w_arr = np.empty(n, dtype=np.float64)
    l_arr = np.empty(n, dtype=np.float64)
    u_arr = np.empty(n, dtype=np.float64)
    for idx in range(n):
        wi = _finite_float(weights[idx])
        li = _finite_float(lower_bounds[idx])
        ui = _finite_float(upper_bounds[idx])
        if wi is None or li is None or ui is None:
            raise ValueError("weights and bounds must all be finite")
        if li > ui + 1e-9:
            raise ValueError(f"infeasible box bounds at index {idx}: l={li} > u={ui}")
        if li > ui:
            ui = li
        w_arr[idx] = wi
        l_arr[idx] = li
        u_arr[idx] = ui

    sum_l = float(np.sum(l_arr))
    sum_u = float(np.sum(u_arr))
    if t_sum < sum_l - 1e-9 or t_sum > sum_u + 1e-9:
        raise ValueError(f"target_sum={t_sum} outside feasible range [{sum_l}, {sum_u}]")

    if t_sum <= sum_l + 1e-12:
        return [float(x) for x in l_arr]
    if t_sum >= sum_u - 1e-12:
        return [float(x) for x in u_arr]

    breakpoints = np.unique(np.concatenate([w_arr - u_arr, w_arr - l_arr]))

    def _eval_sum(lam: float) -> float:
        return float(np.sum(np.clip(w_arr - lam, l_arr, u_arr)))

    lo = 0
    hi = len(breakpoints) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _eval_sum(float(breakpoints[mid])) >= t_sum:
            lo = mid
        else:
            hi = mid

    lam_lo = float(breakpoints[lo])
    lam_hi = float(breakpoints[hi])
    f_lo = _eval_sum(lam_lo)
    f_hi = _eval_sum(lam_hi)

    if abs(f_lo - t_sum) <= _EPS:
        lam_star = lam_lo
    elif abs(f_hi - t_sum) <= _EPS:
        lam_star = lam_hi
    elif abs(f_lo - f_hi) <= _EPS:
        lam_star = 0.5 * (lam_lo + lam_hi)
    else:
        lam_star = lam_lo + ((f_lo - t_sum) / (f_lo - f_hi)) * (lam_hi - lam_lo)

    proj = np.clip(w_arr - lam_star, l_arr, u_arr)

    # Polish tiny floating-point residual strictly inside free coordinates.
    residual = float(t_sum - np.sum(proj))
    if abs(residual) > 1e-12:
        for _ in range(4):
            residual = float(t_sum - np.sum(proj))
            if abs(residual) <= 1e-12:
                break
            if residual > 0.0:
                slack = u_arr - proj
            else:
                slack = proj - l_arr
            active = slack > 1e-14
            if not np.any(active):
                break
            total_slack = float(np.sum(slack[active]))
            if total_slack <= 0.0:
                break
            frac = min(1.0, abs(residual) / total_slack)
            step = frac * slack[active] if residual > 0.0 else -frac * slack[active]
            proj[active] = np.clip(proj[active] + step, l_arr[active], u_arr[active])

    return [0.0 if abs(float(x)) <= 1e-15 else float(x) for x in proj]


def _filter_macro_series_pit(
    rows: Sequence[Any],
    decision_utc: datetime,
    pit_mode: str,
) -> tuple[list[tuple[date, float]], bool]:
    """Filter covariate observations strictly by PIT visibility; return sorted (obs_date, value) & verified flag."""
    min_utc = datetime.min.replace(tzinfo=timezone.utc)
    by_date_verified: dict[date, tuple[tuple[datetime, datetime, str], float]] = {}
    by_date_backfill: dict[date, tuple[tuple[datetime, datetime, str], float]] = {}

    for row in rows:
        val = _finite_float(_row_get(row, "value"))
        if val is None:
            continue
        obs_d_raw = _row_get(row, "observation_date")
        if obs_d_raw is None:
            obs_d_raw = _row_get(row, "date")
        try:
            obs_d = _parse_date(obs_d_raw, "observation_date")
        except (TypeError, ValueError):
            continue

        avail_raw = _row_get(row, "available_at")
        if avail_raw is None:
            continue
        try:
            avail_utc = _require_aware_datetime(avail_raw, "available_at").astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        if avail_utc > decision_utc:
            continue

        pub_raw = _row_get(row, "published_at")
        if pub_raw is not None:
            try:
                pub_utc = _require_aware_datetime(pub_raw, "published_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                continue
            if pub_utc > decision_utc:
                continue

        ingest_raw = _row_get(row, "ingested_at")
        row_verified = True
        if pit_mode == "live_pit":
            if ingest_raw is None:
                continue
            try:
                ingest_utc = _require_aware_datetime(ingest_raw, "ingested_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                continue
            if ingest_utc > decision_utc:
                continue
        else:
            if ingest_raw is not None:
                try:
                    ingest_utc = _require_aware_datetime(ingest_raw, "ingested_at").astimezone(timezone.utc)
                except (TypeError, ValueError):
                    continue
                if ingest_utc > decision_utc:
                    row_verified = False
            else:
                ingest_utc = min_utc

        rev = str(_row_get(row, "revision") or "")
        dedup_key = (avail_utc, ingest_utc, rev)
        # Never let a backfilled row (ingested_at > decision_at) overwrite or outrank a verified row for the same date
        target = by_date_verified if row_verified else by_date_backfill
        existing = target.get(obs_d)
        if existing is None or dedup_key > existing[0]:
            target[obs_d] = (dedup_key, val)

    all_dates = sorted(by_date_verified.keys() | by_date_backfill.keys())
    no_lookahead_verified = all(d in by_date_verified for d in all_dates)
    series = [
        (d, by_date_verified[d][1] if d in by_date_verified else by_date_backfill[d][1])
        for d in all_dates
    ]
    return series, no_lookahead_verified


def _filter_benchmark_bars_pit(
    benchmark_bars: Sequence[Mapping[str, Any]],
    decision_utc: datetime,
    pit_mode: str,
) -> tuple[list[tuple[date, float]], bool]:
    """Filter benchmark bars strictly by PIT visibility; return sorted (bar_date, adj_close) & verified flag."""
    min_utc = datetime.min.replace(tzinfo=timezone.utc)
    by_date_verified: dict[date, tuple[tuple[datetime, datetime, str], float]] = {}
    by_date_backfill: dict[date, tuple[tuple[datetime, datetime, str], float]] = {}

    for row in benchmark_bars:
        if not isinstance(row, Mapping):
            continue
        adj_c = _finite_float(row.get("adj_close"))
        if adj_c is None or adj_c <= 0.0:
            continue
        bar_d_raw = row.get("date", row.get("observation_date"))
        try:
            bar_d = _parse_date(bar_d_raw, "bar.date")
        except (TypeError, ValueError):
            continue

        avail_raw = row.get("available_at")
        if avail_raw is None:
            continue
        try:
            avail_utc = _require_aware_datetime(avail_raw, "bar.available_at").astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        if avail_utc > decision_utc:
            continue

        ingest_raw = row.get("ingested_at")
        row_verified = True
        if pit_mode == "live_pit":
            if ingest_raw is None:
                continue
            try:
                ingest_utc = _require_aware_datetime(ingest_raw, "bar.ingested_at").astimezone(timezone.utc)
            except (TypeError, ValueError):
                continue
            if ingest_utc > decision_utc:
                continue
        else:
            if ingest_raw is not None:
                try:
                    ingest_utc = _require_aware_datetime(ingest_raw, "bar.ingested_at").astimezone(timezone.utc)
                except (TypeError, ValueError):
                    continue
                if ingest_utc > decision_utc:
                    row_verified = False
            else:
                ingest_utc = min_utc

        vintage_str = str(row.get("vintage_id") or "")
        dedup_key = (avail_utc, ingest_utc, vintage_str)
        # Never let a backfilled row (ingested_at > decision_at) overwrite or outrank a verified row for the same date
        target = by_date_verified if row_verified else by_date_backfill
        existing = target.get(bar_d)
        if existing is None or dedup_key > existing[0]:
            target[bar_d] = (dedup_key, adj_c)

    all_dates = sorted(by_date_verified.keys() | by_date_backfill.keys())
    no_lookahead_verified = all(d in by_date_verified for d in all_dates)
    series = [
        (d, by_date_verified[d][1] if d in by_date_verified else by_date_backfill[d][1])
        for d in all_dates
    ]
    return series, no_lookahead_verified


def classify_pit_regime(
    decision_at: datetime,
    market: str,
    macro_observations: Mapping[str, Sequence[Mapping[str, Any]]],
    benchmark_bars: Sequence[Mapping[str, Any]],
    spec: RegimeAllocatorSpec | None = None,
    *,
    pit_mode: str = "live_pit",
) -> dict[str, Any]:
    """Classify macro/trend regime strictly using PIT-visible observations at `decision_at`.

    Fail-safe priority order:
    1. `credit_stress` (`0.35`): valid `HYG_IEF_PRICE_RATIO < MA(hyg_ief_ma_window)` AND valid `VIX >= vix_credit_threshold`
    2. `high_vol_stress` (`0.50`): valid `VIX >= vix_stress_threshold`
    3. `insufficient_macro_data` (`0.50`): ANY required series (`VIX`, `HYG_IEF_PRICE_RATIO` MA, or benchmark MA) missing
    4. `choppy_neutral` (`0.75`): benchmark `adj_close < MA(benchmark_ma_window)` OR valid `UST_10Y_2Y < 0.0`
    5. `bull_low_vol` (`1.00`): all required indicators present and healthy
    """
    decision_utc = _require_aware_datetime(decision_at, "decision_at").astimezone(timezone.utc)
    if pit_mode not in _SUPPORTED_PIT_MODES:
        raise ValueError(f"unsupported pit_mode: {pit_mode!r}; expected one of {_SUPPORTED_PIT_MODES}")

    resolved_spec = spec if spec is not None else RegimeAllocatorSpec()
    exposure_map = resolved_spec.effective_exposure_map()
    mkt = str(market or "").strip().upper() or "UNKNOWN"

    no_lookahead_verified = True

    vix_series, vix_ok = _filter_macro_series_pit(
        macro_observations.get("VIX", ()), decision_utc, pit_mode
    )
    no_lookahead_verified = no_lookahead_verified and vix_ok
    vix_latest = vix_series[-1][1] if vix_series else None
    vix_obs_date = vix_series[-1][0].isoformat() if vix_series else None

    ratio_series, ratio_ok = _filter_macro_series_pit(
        macro_observations.get("HYG_IEF_PRICE_RATIO", ()), decision_utc, pit_mode
    )
    if ratio_series:
        no_lookahead_verified = no_lookahead_verified and ratio_ok
    else:
        hyg_series, hyg_ok = _filter_macro_series_pit(
            macro_observations.get("HYG", ()), decision_utc, pit_mode
        )
        ief_series, ief_ok = _filter_macro_series_pit(
            macro_observations.get("IEF", ()), decision_utc, pit_mode
        )
        if hyg_series or ief_series:
            no_lookahead_verified = no_lookahead_verified and hyg_ok and ief_ok
        hyg_map = dict(hyg_series)
        ief_map = dict(ief_series)
        common_days = sorted(hyg_map.keys() & ief_map.keys())
        ratio_series = [
            (d, hyg_map[d] / ief_map[d])
            for d in common_days
            if ief_map[d] > _EPS
        ]

    hyg_ief_latest: float | None = None
    hyg_ief_ma: float | None = None
    hyg_ief_obs_date: str | None = None
    if len(ratio_series) >= resolved_spec.hyg_ief_ma_window:
        win = ratio_series[-resolved_spec.hyg_ief_ma_window :]
        hyg_ief_latest = float(win[-1][1])
        hyg_ief_ma = float(np.mean([v for _, v in win]))
        hyg_ief_obs_date = win[-1][0].isoformat()

    bm_series, bm_ok = _filter_benchmark_bars_pit(benchmark_bars, decision_utc, pit_mode)
    no_lookahead_verified = no_lookahead_verified and bm_ok
    bm_latest: float | None = None
    bm_ma: float | None = None
    bm_obs_date: str | None = None
    if len(bm_series) >= resolved_spec.benchmark_ma_window:
        bm_win = bm_series[-resolved_spec.benchmark_ma_window :]
        bm_latest = float(bm_win[-1][1])
        bm_ma = float(np.mean([v for _, v in bm_win]))
        bm_obs_date = bm_win[-1][0].isoformat()

    ust_series, ust_ok = _filter_macro_series_pit(
        macro_observations.get("UST_10Y_2Y", ()), decision_utc, pit_mode
    )
    if ust_series:
        no_lookahead_verified = no_lookahead_verified and ust_ok
    else:
        u10, u10_ok = _filter_macro_series_pit(
            macro_observations.get("UST_10Y", ()), decision_utc, pit_mode
        )
        u2, u2_ok = _filter_macro_series_pit(
            macro_observations.get("UST_2Y", ()), decision_utc, pit_mode
        )
        if u10 or u2:
            no_lookahead_verified = no_lookahead_verified and u10_ok and u2_ok
        u10_map = dict(u10)
        u2_map = dict(u2)
        ust_series = [(d, u10_map[d] - u2_map[d]) for d in sorted(u10_map.keys() & u2_map.keys())]

    ust_latest = float(ust_series[-1][1]) if ust_series else None
    ust_obs_date = ust_series[-1][0].isoformat() if ust_series else None

    missing_required: list[str] = []
    if vix_latest is None:
        missing_required.append("vix")
    if hyg_ief_latest is None or hyg_ief_ma is None:
        missing_required.append("hyg_ief_ma")
    if bm_latest is None or bm_ma is None:
        missing_required.append("benchmark_ma")

    # Strict fail-safe priority evaluation
    if (
        hyg_ief_latest is not None
        and hyg_ief_ma is not None
        and hyg_ief_latest < hyg_ief_ma
        and vix_latest is not None
        and vix_latest >= resolved_spec.vix_credit_threshold
    ):
        regime_id = "credit_stress"
    elif vix_latest is not None and vix_latest >= resolved_spec.vix_stress_threshold:
        regime_id = "high_vol_stress"
    elif missing_required:
        regime_id = "insufficient_macro_data"
    elif (bm_latest is not None and bm_ma is not None and bm_latest < bm_ma) or (
        ust_latest is not None and ust_latest < 0.0
    ):
        regime_id = "choppy_neutral"
    else:
        regime_id = "bull_low_vol"

    exposure_cap = float(exposure_map[regime_id])
    status = "insufficient_macro_data" if missing_required else "ok"

    result = {
        "regime_id": regime_id,
        "exposure_cap": exposure_cap,
        "no_lookahead_verified": bool(no_lookahead_verified),
        "status": status,
        "indicators": {
            "market": mkt,
            "pit_mode": pit_mode,
            "decision_at_utc": decision_utc.isoformat().replace("+00:00", "Z"),
            "vix_latest": vix_latest,
            "vix_obs_date": vix_obs_date,
            "hyg_ief_latest": hyg_ief_latest,
            "hyg_ief_ma": hyg_ief_ma,
            "hyg_ief_obs_date": hyg_ief_obs_date,
            "benchmark_latest": bm_latest,
            "benchmark_ma": bm_ma,
            "benchmark_obs_date": bm_obs_date,
            "ust_10y_2y_latest": ust_latest,
            "ust_10y_2y_obs_date": ust_obs_date,
            "missing_required": missing_required,
        },
    }
    json.dumps(result, allow_nan=False)
    return result


def _resolve_prior_weights(
    eligible: Sequence[AlphaSleeveSpec],
    regime_id: str,
    allocator_spec: RegimeAllocatorSpec,
    lower_bounds: Sequence[float],
    upper_bounds: Sequence[float],
    target_sum: float,
    *,
    use_regime_priors: bool,
) -> list[float]:
    k = len(eligible)
    raw = np.zeros(k, dtype=np.float64)
    prior_map: Mapping[str, float] | None = None
    if use_regime_priors and allocator_spec.regime_prior_weights:
        prior_map = allocator_spec.regime_prior_weights.get(regime_id)
        if prior_map is None:
            prior_map = allocator_spec.regime_prior_weights.get("default")

    if prior_map is not None:
        for i, s in enumerate(eligible):
            raw[i] = max(0.0, float(prior_map.get(s.sleeve_id, 0.0)))
        if float(np.sum(raw)) <= _EPS:
            for i, s in enumerate(eligible):
                raw[i] = max(0.0, float(s.base_weight))
    else:
        for i, s in enumerate(eligible):
            raw[i] = max(0.0, float(s.base_weight))

    total = float(np.sum(raw))
    if total > _EPS:
        scaled = (raw / total) * target_sum
    else:
        scaled = np.full(k, target_sum / float(k), dtype=np.float64)
    return project_simplex_box(scaled.tolist(), lower_bounds, upper_bounds, target_sum)


def allocate_sleeve_weights(
    sleeves: Sequence[AlphaSleeveSpec],
    regime_info: Mapping[str, Any],
    allocator_spec: RegimeAllocatorSpec,
    *,
    session_index: int,
    settled_sleeve_ic_history: Mapping[str, Sequence[tuple[int, float, bool]]] | None = None,
    current_contaminated: Mapping[str, bool] | None = None,
    prev_weights: Mapping[str, float] | None = None,
    max_total_weight: float = 1.0,
) -> dict[str, Any]:
    """Allocate sleeve weights using PIT regime priors, settled rolling OOS RankIC, and box-simplex projection."""
    if not sleeves:
        raise ValueError("sleeves must not be empty")
    if isinstance(session_index, bool) or not isinstance(session_index, int) or session_index < 0:
        raise ValueError("session_index must be a non-negative integer")
    max_tot = _finite_float(max_total_weight)
    if max_tot is None or max_tot < 0.0 or max_tot > 1.0:
        raise ValueError("max_total_weight must be finite and in [0.0, 1.0]")

    seen_ids: set[str] = set()
    for s in sleeves:
        if s.sleeve_id in seen_ids:
            raise ValueError(f"duplicate sleeve_id: {s.sleeve_id!r}")
        seen_ids.add(s.sleeve_id)

    regime_id = str(regime_info.get("regime_id") or "insufficient_macro_data")
    exp_cap = _finite_float(regime_info.get("exposure_cap"))
    if exp_cap is None:
        exp_cap = float(allocator_spec.effective_exposure_map().get(regime_id, 0.50))
    exp_cap = max(0.0, min(1.0, exp_cap))

    contam_map = {
        s.sleeve_id: bool((current_contaminated or {}).get(s.sleeve_id, False))
        for s in sleeves
    }
    all_sleeves_contaminated = all(contam_map.values())

    if allocator_spec.contaminated_sleeve_policy == "zero_and_reweight":
        eligible = [s for s in sleeves if not contam_map[s.sleeve_id]]
    else:
        eligible = list(sleeves)

    k = len(eligible)
    if k == 0:
        result = {
            "weights": {s.sleeve_id: 0.0 for s in sleeves},
            "effective_max_total_weight": 0.0,
            "target_weight_sum": 0.0,
            "cash_buffer_from_caps": 1.0,
            "allocator_mode_active": "all_contaminated_zero",
            "all_sleeves_contaminated": True,
            "any_contaminated_contributing": False,
            "active_sleeves": [],
            "regime_id": regime_id,
            "regime_exposure_cap": exp_cap,
        }
        json.dumps(result, allow_nan=False)
        return result

    raw_min_bounds: list[float] = []
    max_bounds: list[float] = []
    for s in eligible:
        lo = max(s.min_weight, allocator_spec.min_sleeve_weight)
        hi = min(s.max_weight, allocator_spec.max_sleeve_weight)
        if lo > hi:
            lo = hi
        raw_min_bounds.append(lo)
        max_bounds.append(hi)

    target_sum = min(1.0, float(sum(max_bounds)))
    min_bounds = [min(lo, target_sum / float(k)) for lo in raw_min_bounds]
    effective_max_total_weight = min(max_tot, exp_cap * target_sum)
    cash_buffer_from_caps = max(0.0, 1.0 - effective_max_total_weight)

    mode = allocator_spec.mode
    if mode == "static":
        w_elig = _resolve_prior_weights(
            eligible,
            regime_id,
            allocator_spec,
            min_bounds,
            max_bounds,
            target_sum,
            use_regime_priors=False,
        )
        allocator_mode_active = "static"
    elif mode == "regime_rule":
        w_elig = _resolve_prior_weights(
            eligible,
            regime_id,
            allocator_spec,
            min_bounds,
            max_bounds,
            target_sum,
            use_regime_priors=True,
        )
        allocator_mode_active = "regime_rule"
    else:
        # Rolling OOS IC / Regime-IC Hybrid
        w_prior = _resolve_prior_weights(
            eligible,
            regime_id,
            allocator_spec,
            min_bounds,
            max_bounds,
            target_sum,
            use_regime_priors=True,
        )

        ic_history = settled_sleeve_ic_history or {}
        window_ics: dict[str, list[float]] = {}
        for s in eligible:
            raw_entries = ic_history.get(s.sleeve_id, ())
            by_sig_idx: dict[int, float] = {}
            for entry in raw_entries:
                sig_idx, ic_val, was_contam = entry
                if isinstance(sig_idx, bool) or not isinstance(sig_idx, int):
                    raise ValueError(f"signal_session_idx must be int, got {sig_idx!r}")
                settle_idx = sig_idx + s.eval_horizon
                if (
                    settle_idx > session_index
                    or settle_idx <= session_index - allocator_spec.rolling_window_sessions
                ):
                    continue
                if allocator_spec.contaminated_sleeve_policy == "zero_and_reweight" and bool(was_contam):
                    continue
                fv = _finite_float(ic_val)
                if fv is None:
                    continue
                by_sig_idx[sig_idx] = fv
            sorted_idx = sorted(by_sig_idx.keys())[-allocator_spec.rolling_window_sessions :]
            window_ics[s.sleeve_id] = [by_sig_idx[idx] for idx in sorted_idx]

        min_settled = min(len(window_ics[s.sleeve_id]) for s in eligible)
        if min_settled < allocator_spec.min_settled_sessions:
            w_elig = w_prior
            allocator_mode_active = "regime_prior_warmup"
        else:
            scores = np.array(
                [float(np.mean(window_ics[s.sleeve_id])) for s in eligible],
                dtype=np.float64,
            )
            logits = scores / float(allocator_spec.ic_temperature)
            logits = logits - float(np.max(logits))
            exp_vals = np.exp(logits)
            w_oos_raw = (exp_vals / float(np.sum(exp_vals))) * target_sum
            w_oos = project_simplex_box(w_oos_raw.tolist(), min_bounds, max_bounds, target_sum)

            if mode == "rolling_oos_ic":
                w_target = np.asarray(w_oos, dtype=np.float64)
                allocator_mode_active = "rolling_oos_ic"
            else:
                lam = float(allocator_spec.ic_shrinkage_lambda)
                w_target = (1.0 - lam) * np.asarray(w_prior, dtype=np.float64) + lam * np.asarray(
                    w_oos, dtype=np.float64
                )
                allocator_mode_active = "regime_ic_hybrid"

            if prev_weights is not None:
                prev_raw = np.array(
                    [max(0.0, float(_finite_float(prev_weights.get(s.sleeve_id)) or 0.0)) for s in eligible],
                    dtype=np.float64,
                )
                prev_sum = float(np.sum(prev_raw))
                if prev_sum > _EPS:
                    prev_scaled = (prev_raw / prev_sum) * target_sum
                    alpha = float(allocator_spec.weight_smoothing_alpha)
                    blended = alpha * w_target + (1.0 - alpha) * prev_scaled
                else:
                    blended = w_target
            else:
                blended = w_target

            w_elig = project_simplex_box(blended.tolist(), min_bounds, max_bounds, target_sum)

    elig_map = {s.sleeve_id: float(w) for s, w in zip(eligible, w_elig)}
    weights = {s.sleeve_id: elig_map.get(s.sleeve_id, 0.0) for s in sleeves}
    active_sleeves = [s.sleeve_id for s in sleeves if weights[s.sleeve_id] > _EPS]
    any_contaminated_contributing = any(
        contam_map[s.sleeve_id] and weights[s.sleeve_id] > _EPS for s in sleeves
    )

    result = {
        "weights": weights,
        "effective_max_total_weight": float(effective_max_total_weight),
        "target_weight_sum": float(target_sum),
        "cash_buffer_from_caps": float(cash_buffer_from_caps),
        "allocator_mode_active": allocator_mode_active,
        "all_sleeves_contaminated": bool(all_sleeves_contaminated),
        "any_contaminated_contributing": bool(any_contaminated_contributing),
        "active_sleeves": active_sleeves,
        "regime_id": regime_id,
        "regime_exposure_cap": exp_cap,
    }
    json.dumps(result, allow_nan=False)
    return result


def _episode_drawdown(returns: Sequence[float]) -> float:
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in returns:
        eq *= 1.0 + float(r)
        if eq > peak:
            peak = eq
        if peak > 0.0:
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd
    return float(max(0.0, max_dd))


def compute_regime_performance_breakdown(
    daily_returns: Sequence[float],
    decision_regimes: Sequence[str],
    *,
    rf_returns: Sequence[float] | None = None,
    benchmark_returns: Sequence[float] | None = None,
    dates: Sequence[str] | None = None,
    active_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute regime-conditioned metrics aligned by `decision_regimes[t]` with within-episode MDD."""
    n_total = len(daily_returns)
    if len(decision_regimes) != n_total:
        raise ValueError("daily_returns and decision_regimes must have equal length")
    if rf_returns is not None and len(rf_returns) != n_total:
        raise ValueError("rf_returns must have equal length to daily_returns")
    if benchmark_returns is not None and len(benchmark_returns) != n_total:
        raise ValueError("benchmark_returns must have equal length to daily_returns")
    if dates is not None and len(dates) != n_total:
        raise ValueError("dates must have equal length to daily_returns")
    if active_mask is not None and len(active_mask) != n_total:
        raise ValueError("active_mask must have equal length to daily_returns")

    clean_ret: list[float] = []
    clean_rf: list[float] = []
    clean_bm: list[float] | None = [] if benchmark_returns is not None else None
    for idx in range(n_total):
        rv = _finite_float(daily_returns[idx])
        if rv is None:
            raise ValueError(f"non-finite daily_return at index {idx}: {daily_returns[idx]!r}")
        clean_ret.append(rv)
        if rf_returns is not None:
            rfv = _finite_float(rf_returns[idx])
            if rfv is None:
                raise ValueError(f"non-finite rf_return at index {idx}: {rf_returns[idx]!r}")
            clean_rf.append(rfv)
        else:
            clean_rf.append(0.0)
        if benchmark_returns is not None and clean_bm is not None:
            bmv = _finite_float(benchmark_returns[idx])
            if bmv is None:
                raise ValueError(f"non-finite benchmark_return at index {idx}: {benchmark_returns[idx]!r}")
            clean_bm.append(bmv)

    episodes_by_regime: dict[str, list[list[int]]] = {}
    cur_regime: str | None = None
    cur_ep: list[int] = []

    for idx in range(n_total):
        is_active = True if active_mask is None else bool(active_mask[idx])
        reg = str(decision_regimes[idx])
        if not is_active:
            if cur_regime is not None and cur_ep:
                episodes_by_regime.setdefault(cur_regime, []).append(cur_ep)
            cur_regime = None
            cur_ep = []
            continue
        if reg == cur_regime:
            cur_ep.append(idx)
        else:
            if cur_regime is not None and cur_ep:
                episodes_by_regime.setdefault(cur_regime, []).append(cur_ep)
            cur_regime = reg
            cur_ep = [idx]

    if cur_regime is not None and cur_ep:
        episodes_by_regime.setdefault(cur_regime, []).append(cur_ep)

    breakdown: dict[str, Any] = {}
    for reg in sorted(episodes_by_regime.keys()):
        episodes = episodes_by_regime[reg]
        all_indices = [i for ep in episodes for i in ep]
        n = len(all_indices)
        r_arr = np.asarray([clean_ret[i] for i in all_indices], dtype=np.float64)
        rf_arr = np.asarray([clean_rf[i] for i in all_indices], dtype=np.float64)

        worst_ep_dd = -1.0
        worst_ep: list[int] = episodes[0]
        for ep in episodes:
            ep_dd = _episode_drawdown([clean_ret[i] for i in ep])
            if ep_dd > worst_ep_dd:
                worst_ep_dd = ep_dd
                worst_ep = ep

        worst_window: dict[str, Any] = {
            "start_index": int(worst_ep[0]),
            "end_index": int(worst_ep[-1]),
            "start_date": str(dates[worst_ep[0]]) if dates is not None else None,
            "end_date": str(dates[worst_ep[-1]]) if dates is not None else None,
            "sessions": int(len(worst_ep)),
            "max_drawdown": float(max(0.0, worst_ep_dd)),
        }

        if n >= 10:
            cum_ret = float(np.prod(1.0 + r_arr) - 1.0)
            win_rate = float(np.mean(r_arr > 0.0))
            if clean_bm is not None:
                bm_arr = np.asarray([clean_bm[i] for i in all_indices], dtype=np.float64)
                bm_cum = float(np.prod(1.0 + bm_arr) - 1.0)
                bm_excess: float | None = float(cum_ret - bm_cum)
            else:
                bm_excess = None
        else:
            cum_ret = None
            win_rate = None
            bm_excess = None

        if n < 20:
            annualized_return: float | None = None
            excess_sharpe: float | None = None
            status = "insufficient_samples"
        else:
            excess_arr = r_arr - rf_arr
            ret_std = float(np.std(r_arr, ddof=1))
            excess_std = float(np.std(excess_arr, ddof=1))
            if ret_std <= _EPS or excess_std <= _EPS:
                annualized_return = None
                excess_sharpe = None
                status = "zero_variance"
            else:
                base_eq = float(np.prod(1.0 + r_arr))
                if base_eq > 0.0:
                    annualized_return = float(base_eq ** (_TRADING_SESSIONS_PER_YEAR / float(n)) - 1.0)
                else:
                    annualized_return = -1.0
                excess_sharpe = float(
                    np.mean(excess_arr) / excess_std * math.sqrt(_TRADING_SESSIONS_PER_YEAR)
                )
                status = "ok"

        breakdown[reg] = {
            "session_count": n,
            "episode_count": len(episodes),
            "max_drawdown": float(max(0.0, worst_ep_dd)),
            "worst_episode_window": worst_window,
            "cumulative_return": cum_ret,
            "win_rate": win_rate,
            "benchmark_excess_return": bm_excess,
            "annualized_return": annualized_return,
            "excess_sharpe": excess_sharpe,
            "status": status,
        }

    json.dumps(breakdown, allow_nan=False)
    return breakdown


def compute_rolling_decay_windows(
    series: Sequence[float | None],
    dates: Sequence[str],
    regimes: Sequence[str],
    *,
    entity_id: str,
    metric_type: str,
    window: int = 60,
    min_consecutive: int = 20,
) -> list[dict[str, Any]]:
    """Detect contiguous runs of >= `min_consecutive` sessions where rolling `window`-session metric <= 0.0."""
    n = len(series)
    if len(dates) != n or len(regimes) != n:
        raise ValueError("series, dates, and regimes must have equal length")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be an integer >= 1")
    if isinstance(min_consecutive, bool) or not isinstance(min_consecutive, int) or min_consecutive < 1:
        raise ValueError("min_consecutive must be an integer >= 1")
    if not str(entity_id or "").strip():
        raise ValueError("entity_id must not be empty")
    if not str(metric_type or "").strip():
        raise ValueError("metric_type must not be empty")

    if n < window + min_consecutive - 1:
        return []

    is_ic_metric = "ic" in metric_type.lower() and "return" not in metric_type.lower()
    rolling_vals: list[float | None] = [None] * n
    clean_series: list[float | None] = [_finite_float(v) for v in series]

    for idx in range(window - 1, n):
        win_slice = clean_series[idx - window + 1 : idx + 1]
        if any(v is None for v in win_slice):
            rolling_vals[idx] = None
            continue
        vals = [float(v) for v in win_slice if v is not None]
        if is_ic_metric:
            rolling_vals[idx] = float(np.mean(vals))
        else:
            rolling_vals[idx] = float(np.sum(vals))

    windows_out: list[dict[str, Any]] = []
    run_start: int | None = None

    def _emit_run(s_idx: int, e_idx: int) -> None:
        duration = e_idx - s_idx + 1
        if duration < min_consecutive:
            return
        run_regimes = [str(regimes[i]) for i in range(s_idx, e_idx + 1)]
        counts = Counter(run_regimes)
        first_seen: dict[str, int] = {}
        for pos, rname in enumerate(run_regimes):
            if rname not in first_seen:
                first_seen[rname] = pos
        dominant_regime = max(counts.keys(), key=lambda r: (counts[r], -first_seen[r]))

        run_rolling = [float(rolling_vals[i]) for i in range(s_idx, e_idx + 1) if rolling_vals[i] is not None]
        min_rolling_value = float(min(run_rolling))
        if is_ic_metric:
            window_excess_return = 0.0
        else:
            window_excess_return = float(
                sum(float(clean_series[i]) for i in range(s_idx, e_idx + 1) if clean_series[i] is not None)
            )
        windows_out.append(
            {
                "entity_id": str(entity_id),
                "metric_type": str(metric_type),
                "start_date": str(dates[s_idx]),
                "end_date": str(dates[e_idx]),
                "duration_sessions": int(duration),
                "dominant_regime": dominant_regime,
                "min_rolling_value": min_rolling_value,
                "window_excess_return": window_excess_return,
            }
        )

    for idx in range(window - 1, n):
        rv = rolling_vals[idx]
        if rv is not None and rv <= 0.0:
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None:
                _emit_run(run_start, idx - 1)
                run_start = None
    if run_start is not None:
        _emit_run(run_start, n - 1)

    json.dumps(windows_out, allow_nan=False)
    return windows_out
