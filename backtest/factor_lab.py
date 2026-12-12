"""Pure Python + NumPy Point-in-Time cross-sectional factor research lab.

Provides:
- Strict `< decision_session` rolling market Beta estimation (`estimate_rolling_market_beta`).
- Two-stage residual neutralization (`neutralize_factor_cross_section`) with pre-OLS
  winsorization, hard-exclusion + uniform missing-Beta filtering, small-sector merging
  into `"_OTHER_"`, `np.linalg.lstsq` residualization, linear Z-score, and fail-closed
  `<= 1e-6` orthogonality verification.
- 0-based trading-session `open(t+1) -> close(t+H)` forward return evaluation using
  `derive_adj_open`, `adj_close`, and `delist_return` settlement.
- Daily cross-sectional Pearson IC & average-rank Spearman RankIC, bounded-lag HAC
  (`compute_mean_hac_tstat`), and non-double-counted cross-family Bonferroni / BH-FDR.
- Jegadeesh-Titman `1/h` overlapping-tranche daily-return Quintile portfolios with
  small-universe auto-downgrade (`quantile_granularity`), rank autocorrelation half-life,
  top-quintile turnover, pairwise factor collinearity (`|corr| >= 0.7`), optional
  `covariate_store`-driven `ic_by_regime`, and `rolling_60d_decay_windows`.
"""
from __future__ import annotations

from datetime import date, datetime, time as dtime, timezone
import json
import math
from typing import Any, Iterable, Mapping, Sequence
import uuid
from zoneinfo import ZoneInfo

import numpy as np

from backtest.metrics import adjust_multiple_testing, compute_mean_hac_tstat
from backtest.regime_allocator import (
    RegimeAllocatorSpec,
    _average_ranks,
    classify_pit_regime,
    compute_canonical_sha256,
    compute_rolling_decay_windows,
    derive_adj_open,
    spearman_rank_ic,
)

_EPS: float = 1e-12
_SUPPORTED_NEUTRALIZATION_MODES: tuple[str, ...] = ("none", "sector", "beta", "sector_beta")
_SUPPORTED_PIT_MODES: tuple[str, ...] = ("live_pit", "replay_vintage_id", "replay")
_PIT_VERIFIED_SECTOR_VINTAGES: frozenset[str] = frozenset({"pit_versioned"})
_DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 10, 20)
_AUTOCORR_LAGS: tuple[int, ...] = (1, 5, 10, 20)
_MACRO_SERIES_IDS: tuple[str, ...] = (
    "VIX",
    "HYG_IEF_PRICE_RATIO",
    "HYG",
    "IEF",
    "UST_10Y_2Y",
    "UST_10Y",
    "UST_2Y",
)

_TZ_TAIPEI = ZoneInfo("Asia/Taipei")
_TZ_NY = ZoneInfo("America/New_York")
_TZ_TOKYO = ZoneInfo("Asia/Tokyo")
_MARKET_DECISION_TIMES: dict[str, tuple[ZoneInfo, int, int]] = {
    "TW": (_TZ_TAIPEI, 18, 0),
    "US": (_TZ_NY, 17, 0),
    "JP": (_TZ_TOKYO, 15, 30),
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


def _parse_aware_utc(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _market_decision_utc(session_d: date, market: str) -> datetime:
    mkt = str(market or "US").strip().upper()
    tz_info, hour, minute = _MARKET_DECISION_TIMES.get(mkt, (timezone.utc, 21, 0))
    return datetime.combine(session_d, dtime(hour, minute), tz_info).astimezone(timezone.utc)


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return None
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    denom = float(math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc))))
    if not math.isfinite(denom) or denom <= _EPS:
        return None
    corr = float(np.dot(xc, yc) / denom)
    if not math.isfinite(corr):
        return None
    return float(max(-1.0, min(1.0, corr)))


def _lookup_ticker_value(mapping: Mapping[str, Any] | None, ticker: str) -> Any:
    if not mapping:
        return None
    if ticker in mapping:
        return mapping[ticker]
    upper_tk = ticker.upper()
    if upper_tk in mapping:
        return mapping[upper_tk]
    return None


def _normalize_ticker_bars(
    bars: Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]],
) -> dict[date, Mapping[str, Any]]:
    out: dict[date, Mapping[str, Any]] = {}
    if isinstance(bars, Mapping):
        for raw_d, bar in bars.items():
            if not isinstance(bar, Mapping):
                continue
            d_val = _parse_date(bar.get("date", bar.get("observation_date", raw_d)), "bar.date")
            out[d_val] = bar
        return out
    for bar in bars:
        if not isinstance(bar, Mapping):
            continue
        raw_d = bar.get("date", bar.get("observation_date"))
        if raw_d is None:
            continue
        d_val = _parse_date(raw_d, "bar.date")
        out[d_val] = bar
    return out


def _iso_ts(value: Any) -> str | None:
    if value is None:
        return None
    dt = _parse_aware_utc(value)
    if dt is not None:
        return dt.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _extract_pit_beta_closes(
    bar_map: Mapping[date, Mapping[str, Any]],
    *,
    decision_d: date,
    decision_utc: datetime | None,
    pit_mode: str,
    allow_backfill_replay: bool = False,
) -> tuple[dict[date, float], dict[date, bool]]:
    closes: dict[date, float] = {}
    ing_ok: dict[date, bool] = {}
    for d_bar, bar in bar_map.items():
        if d_bar >= decision_d or bar.get("suspended"):
            continue
        bar_ing_clean = True
        if decision_utc is not None:
            avail_raw = bar.get("available_at")
            if avail_raw is not None:
                avail_utc = _parse_aware_utc(avail_raw)
                if avail_utc is None or avail_utc > decision_utc:
                    continue
            elif pit_mode == "live_pit":
                continue

            ing_raw = bar.get("ingested_at")
            if pit_mode == "live_pit":
                if ing_raw is None:
                    continue
                ing_utc = _parse_aware_utc(ing_raw)
                if ing_utc is None or ing_utc > decision_utc:
                    continue
            elif ing_raw is not None:
                ing_utc = _parse_aware_utc(ing_raw)
                if ing_utc is None:
                    continue
                if ing_utc > decision_utc:
                    if not allow_backfill_replay:
                        continue
                    bar_ing_clean = False
        ac = _finite_float(bar.get("adj_close"))
        if ac is not None and ac > 0.0:
            closes[d_bar] = ac
            ing_ok[d_bar] = bar_ing_clean
    return closes, ing_ok


def estimate_rolling_market_beta(
    ticker_bars: Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]],
    benchmark_bars: Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]],
    decision_session: date | datetime | str,
    window: int = 60,
    min_obs: int = 30,
    decision_at: datetime | None = None,
    pit_mode: str = "live_pit",
    lookahead_flag_out: list[bool] | None = None,
    allow_backfill_replay: bool = False,
) -> float | None:
    """Estimate OLS market Beta using strictly `< decision_session` adjusted close returns.

    When ``decision_at`` is provided, strictly filters both stock and benchmark bars by
    ``available_at <= decision_at`` and ``ingested_at <= decision_at`` (when ``ingested_at``
    is present, and requiring it in ``live_pit``). Rows with ``ingested_at > decision_at``
    are only retained when ``pit_mode != "live_pit"`` AND ``allow_backfill_replay=True``
    (appending ``False`` to ``lookahead_flag_out`` when consumed).

    Returns ``None`` if fewer than ``min_obs`` overlapping return observations exist
    or if benchmark return variance ``<= 1e-12``.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError("window must be an integer >= 2")
    if isinstance(min_obs, bool) or not isinstance(min_obs, int) or min_obs < 2:
        raise ValueError("min_obs must be an integer >= 2")
    if pit_mode not in _SUPPORTED_PIT_MODES:
        raise ValueError(f"unsupported pit_mode: {pit_mode!r}")

    decision_utc: datetime | None = None
    if decision_at is not None:
        decision_utc = _parse_aware_utc(decision_at)
        if decision_utc is None:
            raise ValueError("decision_at must be a timezone-aware datetime")

    decision_d = _parse_date(decision_session, "decision_session")
    tk_map = _normalize_ticker_bars(ticker_bars)
    bm_map = _normalize_ticker_bars(benchmark_bars)

    tk_closes, tk_ing_ok = _extract_pit_beta_closes(
        tk_map,
        decision_d=decision_d,
        decision_utc=decision_utc,
        pit_mode=pit_mode,
        allow_backfill_replay=allow_backfill_replay,
    )
    bm_closes, bm_ing_ok = _extract_pit_beta_closes(
        bm_map,
        decision_d=decision_d,
        decision_utc=decision_utc,
        pit_mode=pit_mode,
        allow_backfill_replay=allow_backfill_replay,
    )

    bm_dates = sorted(bm_closes.keys())
    if len(bm_dates) < 2:
        return None

    pair_records: list[tuple[date, date, float, float]] = []
    for idx in range(1, len(bm_dates)):
        d_prev = bm_dates[idx - 1]
        d_curr = bm_dates[idx]
        if d_prev not in tk_closes or d_curr not in tk_closes:
            continue
        r_i = (tk_closes[d_curr] / tk_closes[d_prev]) - 1.0
        r_m = (bm_closes[d_curr] / bm_closes[d_prev]) - 1.0
        if math.isfinite(r_i) and math.isfinite(r_m):
            pair_records.append((d_prev, d_curr, r_i, r_m))

    pair_records = pair_records[-window:]
    if len(pair_records) < min_obs:
        return None

    if (
        decision_utc is not None
        and pit_mode != "live_pit"
        and allow_backfill_replay
        and lookahead_flag_out is not None
    ):
        used_dates = {d for d_prev, d_curr, _, _ in pair_records for d in (d_prev, d_curr)}
        if any((not tk_ing_ok.get(d, True)) or (not bm_ing_ok.get(d, True)) for d in used_dates):
            lookahead_flag_out.append(False)

    ri_arr = np.array([p[2] for p in pair_records], dtype=np.float64)
    rm_arr = np.array([p[3] for p in pair_records], dtype=np.float64)

    var_m = float(np.var(rm_arr, ddof=1))
    if not math.isfinite(var_m) or var_m <= _EPS:
        return None

    ri_c = ri_arr - float(np.mean(ri_arr))
    rm_c = rm_arr - float(np.mean(rm_arr))
    sxx = float(np.dot(rm_c, rm_c))
    if not math.isfinite(sxx) or sxx <= _EPS:
        return None

    beta = float(np.dot(ri_c, rm_c) / sxx)
    return beta if math.isfinite(beta) else None


def neutralize_factor_cross_section(
    raw_scores: Mapping[str, float | None],
    *,
    mode: str = "none",
    sector_map: Mapping[str, str] | None = None,
    beta_map: Mapping[str, float | None] | None = None,
    excluded_tickers: Iterable[str] = (),
    min_sector_samples: int = 2,
    winsorize_limit: float = 3.0,
    ortho_tol: float = 1e-6,
) -> dict[str, Any]:
    """Neutralize a factor cross-section with Stage-1 filtering, pre-OLS winsorize, and fail-closed orthogonality check."""
    clean_mode = str(mode or "none").strip()
    if clean_mode not in _SUPPORTED_NEUTRALIZATION_MODES:
        raise ValueError(
            f"unsupported neutralization mode: {mode!r}; expected one of {_SUPPORTED_NEUTRALIZATION_MODES}"
        )
    if isinstance(min_sector_samples, bool) or not isinstance(min_sector_samples, int) or min_sector_samples < 1:
        raise ValueError("min_sector_samples must be an integer >= 1")
    win_lim = _finite_float(winsorize_limit)
    if win_lim is None or win_lim <= 0.0:
        raise ValueError("winsorize_limit must be finite and > 0.0")
    tol = _finite_float(ortho_tol)
    if tol is None or tol <= 0.0:
        raise ValueError("ortho_tol must be finite and > 0.0")

    excluded_norm: set[str] = set()
    for tk in excluded_tickers:
        s = str(tk or "").strip()
        if s:
            excluded_norm.add(s)
            excluded_norm.add(s.upper())

    need_beta = "beta" in clean_mode
    need_sector = "sector" in clean_mode

    n_input = len(raw_scores)
    excluded_hard_count = 0
    excluded_non_finite_count = 0
    excluded_missing_beta_count = 0

    valid_tickers: list[str] = []
    valid_raw_vals: list[float] = []
    valid_betas: list[float] = []
    raw_sectors: list[str] = []

    for tk_raw in sorted(raw_scores.keys(), key=lambda k: str(k)):
        tk = str(tk_raw).strip()
        if not tk:
            excluded_non_finite_count += 1
            continue
        if tk in excluded_norm or tk.upper() in excluded_norm:
            excluded_hard_count += 1
            continue
        score_val = _finite_float(raw_scores[tk_raw])
        if score_val is None:
            excluded_non_finite_count += 1
            continue
        if need_beta:
            beta_val = _finite_float(_lookup_ticker_value(beta_map, tk))
            if beta_val is None:
                excluded_missing_beta_count += 1
                continue
            valid_betas.append(beta_val)
        if need_sector:
            sec_raw = _lookup_ticker_value(sector_map, tk)
            sec_name = str(sec_raw).strip() if sec_raw is not None else ""
            raw_sectors.append(sec_name if sec_name else "_OTHER_")
        valid_tickers.append(tk)
        valid_raw_vals.append(score_val)

    n_valid = len(valid_tickers)
    base_diag: dict[str, Any] = {
        "mode": clean_mode,
        "n_input": n_input,
        "n_valid": n_valid,
        "excluded_hard_count": excluded_hard_count,
        "excluded_non_finite_count": excluded_non_finite_count,
        "excluded_missing_beta_count": excluded_missing_beta_count,
        "merged_sectors": {},
        "active_sectors": [],
        "max_sector_abs_corr": 0.0,
        "beta_abs_corr": None,
        "max_abs_corr": 0.0,
        "ortho_tol": tol,
        "matrix_rank": 0,
    }

    if n_valid < 2:
        res = {"status": "insufficient_samples", "scores": {}, **base_diag}
        json.dumps(res, allow_nan=False)
        return res

    y_raw = np.asarray(valid_raw_vals, dtype=np.float64)
    y_raw_std = float(np.std(y_raw, ddof=0))
    if not math.isfinite(y_raw_std) or y_raw_std <= _EPS:
        res = {"status": "degenerate_zero_variance", "scores": {}, **base_diag}
        json.dumps(res, allow_nan=False)
        return res

    # Pre-OLS cross-sectional standardization & winsorization
    y_win = np.clip((y_raw - float(np.mean(y_raw))) / y_raw_std, -win_lim, win_lim)
    y_win_std = float(np.std(y_win, ddof=0))
    if not math.isfinite(y_win_std) or y_win_std <= _EPS:
        res = {"status": "degenerate_zero_variance", "scores": {}, **base_diag}
        json.dumps(res, allow_nan=False)
        return res

    if clean_mode == "none":
        z_final = (y_win - float(np.mean(y_win))) / y_win_std
        scores_out = {tk: float(val) for tk, val in zip(valid_tickers, z_final)}
        res = {"status": "ok", "scores": scores_out, **base_diag}
        json.dumps(res, allow_nan=False)
        return res

    columns: list[np.ndarray] = [np.ones(n_valid, dtype=np.float64)]
    merged_sectors: list[str] = []
    unique_sectors: list[str] = []
    active_sectors: list[str] = []
    merged_counts: dict[str, int] = {}

    if need_sector:
        raw_counts: dict[str, int] = {}
        for sec in raw_sectors:
            raw_counts[sec] = raw_counts.get(sec, 0) + 1
        merged_sectors = [
            sec if raw_counts.get(sec, 0) >= min_sector_samples else "_OTHER_"
            for sec in raw_sectors
        ]
        for sec in merged_sectors:
            merged_counts[sec] = merged_counts.get(sec, 0) + 1
        unique_sectors = sorted(merged_counts.keys())
        if len(unique_sectors) >= 2:
            ref_sector = "_OTHER_" if "_OTHER_" in unique_sectors else unique_sectors[0]
            active_sectors = [sec for sec in unique_sectors if sec != ref_sector]
            for sec in active_sectors:
                columns.append(
                    np.array([1.0 if s == sec else 0.0 for s in merged_sectors], dtype=np.float64)
                )

    beta_vec: np.ndarray | None = None
    beta_has_variance = False
    if need_beta:
        beta_vec = np.asarray(valid_betas, dtype=np.float64)
        beta_std = float(np.std(beta_vec, ddof=0))
        if math.isfinite(beta_std) and beta_std > _EPS:
            beta_has_variance = True
            columns.append((beta_vec - float(np.mean(beta_vec))) / beta_std)

    design = np.column_stack(columns)
    base_diag["merged_sectors"] = merged_counts
    base_diag["active_sectors"] = active_sectors

    if n_valid <= design.shape[1]:
        res = {"status": "insufficient_samples", "scores": {}, **base_diag}
        json.dumps(res, allow_nan=False)
        return res

    coef, _, rank, _ = np.linalg.lstsq(design, y_win, rcond=1e-8)
    base_diag["matrix_rank"] = int(rank)
    resid = y_win - design @ coef
    resid_std = float(np.std(resid, ddof=0))
    if not math.isfinite(resid_std) or resid_std <= _EPS:
        res = {"status": "degenerate_zero_variance", "scores": {}, **base_diag}
        json.dumps(res, allow_nan=False)
        return res

    # Linear Z-score only (no post-OLS nonlinear clipping)
    z_final = (resid - float(np.mean(resid))) / resid_std

    max_sector_abs_corr = 0.0
    if need_sector and len(unique_sectors) >= 2:
        for sec in unique_sectors:
            ind = np.array([1.0 if s == sec else 0.0 for s in merged_sectors], dtype=np.float64)
            if float(np.std(ind, ddof=0)) <= _EPS:
                continue
            corr = _pearson_corr(z_final, ind)
            if corr is None or not math.isfinite(corr):
                res = {"status": "orthogonality_failed", "scores": {}, **base_diag}
                json.dumps(res, allow_nan=False)
                return res
            max_sector_abs_corr = max(max_sector_abs_corr, abs(corr))

    beta_abs_corr: float | None = None
    if need_beta and beta_vec is not None and beta_has_variance:
        b_corr = _pearson_corr(z_final, beta_vec)
        if b_corr is None or not math.isfinite(b_corr):
            res = {"status": "orthogonality_failed", "scores": {}, **base_diag}
            json.dumps(res, allow_nan=False)
            return res
        beta_abs_corr = abs(b_corr)

    max_abs_corr = max(max_sector_abs_corr, beta_abs_corr or 0.0)
    base_diag["max_sector_abs_corr"] = float(max_sector_abs_corr)
    base_diag["beta_abs_corr"] = float(beta_abs_corr) if beta_abs_corr is not None else None
    base_diag["max_abs_corr"] = float(max_abs_corr)

    if max_abs_corr > tol:
        res = {"status": "orthogonality_failed", "scores": {}, **base_diag}
        json.dumps(res, allow_nan=False)
        return res

    scores_out = {tk: float(val) for tk, val in zip(valid_tickers, z_final)}
    res = {"status": "ok", "scores": scores_out, **base_diag}
    json.dumps(res, allow_nan=False)
    return res


def _resolve_delistings(
    bar_lookup: Mapping[str, Mapping[date, Mapping[str, Any]]],
    explicit_delistings: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    resolved: dict[str, dict[str, Any]] = {}
    for tk, date_map in bar_lookup.items():
        for d_bar in sorted(date_map.keys()):
            bar = date_map[d_bar]
            dd_raw = bar.get("delisted_date")
            dr_val = _finite_float(bar.get("delist_return"))
            if dd_raw is not None and dr_val is not None:
                resolved[tk] = {
                    "delisted_date": _parse_date(dd_raw, "delisted_date"),
                    "delist_return": float(dr_val),
                    "from_explicit": False,
                }
    if explicit_delistings:
        for tk, info in explicit_delistings.items():
            if not isinstance(info, Mapping):
                continue
            clean_tk = str(tk or "").strip()
            if not clean_tk:
                continue
            dd_raw = info.get("delisted_date")
            dr_val = _finite_float(info.get("delist_return"))
            if dd_raw is not None and dr_val is not None:
                resolved[clean_tk] = {
                    "delisted_date": _parse_date(dd_raw, "delisted_date"),
                    "delist_return": float(dr_val),
                    "from_explicit": True,
                }
    return resolved


def _extract_prior_pvalues(
    prior_family_pvalues: Sequence[Any],
) -> list[float | None]:
    out: list[float | None] = []
    for item in prior_family_pvalues:
        if item is None:
            out.append(None)
        elif isinstance(item, str):
            decoded = json.loads(item)
            if isinstance(decoded, list):
                out.extend(_extract_prior_pvalues(decoded))
            elif isinstance(decoded, Mapping):
                out.append(_finite_float(decoded.get("p_value")))
            else:
                out.append(_finite_float(decoded))
        elif isinstance(item, Mapping):
            out.append(_finite_float(item.get("p_value")))
        elif isinstance(item, (list, tuple)):
            out.extend(_extract_prior_pvalues(item))
        else:
            val = _finite_float(item)
            if val is None and not isinstance(item, bool):
                raise ValueError(f"invalid prior family p-value entry: {item!r}")
            out.append(val)
    return out


def _compute_forward_return(
    tk: str,
    t_idx: int,
    horizon: int,
    sessions: Sequence[date],
    bar_lookup: Mapping[str, Mapping[date, Mapping[str, Any]]],
    delisting_map: Mapping[str, Mapping[str, Any]],
    decision_utc: datetime,
) -> tuple[float | None, bool, bool]:
    """Compute `open(t+1) -> close(t+H)` adjusted return with delisting settlement.

    Returns ``(forward_return, delisted_settled, lookahead_clean)``.
    """
    entry_idx = t_idx + 1
    exit_idx = t_idx + horizon
    if exit_idx >= len(sessions):
        return None, False, True

    d_entry = sessions[entry_idx]
    d_exit = sessions[exit_idx]
    tk_bars = bar_lookup.get(tk)
    if not tk_bars:
        return None, False, True

    delist_info = _lookup_ticker_value(delisting_map, tk)
    if delist_info is not None and delist_info["delisted_date"] <= d_entry:
        return None, False, True

    bar_entry = tk_bars.get(d_entry)
    if bar_entry is None or bar_entry.get("suspended"):
        return None, False, True

    adj_open_entry = derive_adj_open(bar_entry)
    if adj_open_entry is None or adj_open_entry <= 0.0:
        return None, False, True

    entry_raw_v = bar_entry.get("vintage_id")
    entry_vintage = str(entry_raw_v).strip() if entry_raw_v is not None else ""
    lookahead_clean = True

    if delist_info is not None and d_entry < delist_info["delisted_date"] <= d_exit:
        delist_d = delist_info["delisted_date"]
        last_adj: float | None = None
        last_bar: Mapping[str, Any] | None = None
        for d_cand in sorted((d for d in tk_bars if d_entry <= d < delist_d), reverse=True):
            b_cand = tk_bars[d_cand]
            if b_cand.get("suspended"):
                continue
            ac = _finite_float(b_cand.get("adj_close"))
            if ac is not None and ac > 0.0:
                last_adj = ac
                last_bar = b_cand
                break
        if last_adj is None or last_bar is None:
            return None, False, lookahead_clean
        last_raw_v = last_bar.get("vintage_id")
        last_vintage = str(last_raw_v).strip() if last_raw_v is not None else ""
        if entry_vintage != last_vintage:
            return None, False, lookahead_clean
        delist_mult = max(0.0, 1.0 + float(delist_info["delist_return"]))
        ret = (last_adj * delist_mult / adj_open_entry) - 1.0
        return (float(ret), True, lookahead_clean) if math.isfinite(ret) else (None, False, lookahead_clean)

    bar_exit = tk_bars.get(d_exit)
    if bar_exit is None or bar_exit.get("suspended"):
        return None, False, lookahead_clean

    exit_raw_v = bar_exit.get("vintage_id")
    exit_vintage = str(exit_raw_v).strip() if exit_raw_v is not None else ""
    if entry_vintage != exit_vintage:
        return None, False, lookahead_clean

    adj_close_exit = _finite_float(bar_exit.get("adj_close"))
    if adj_close_exit is None or adj_close_exit <= 0.0:
        return None, False, lookahead_clean

    ret = (adj_close_exit / adj_open_entry) - 1.0
    return (float(ret), False, lookahead_clean) if math.isfinite(ret) else (None, False, lookahead_clean)


def _compute_jt_quintile_and_turnover(
    *,
    factor_scores_by_idx: Mapping[int, Mapping[str, float]],
    sessions: Sequence[date],
    horizon: int,
    n_quantiles: int,
    bar_lookup: Mapping[str, Mapping[date, Mapping[str, Any]]],
    delisting_map: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Jegadeesh-Titman `1/h` overlapping-tranche Quintile portfolios & top-quintile turnover."""
    n_sess = len(sessions)
    scored_by_idx: dict[int, list[tuple[str, float]]] = {}
    cross_counts: list[int] = []

    for s_idx in range(n_sess - 1):
        scores = factor_scores_by_idx.get(s_idx)
        if not scores:
            continue
        valid_pairs: list[tuple[str, float]] = []
        for tk in sorted(scores.keys()):
            sc = _finite_float(scores[tk])
            if sc is not None:
                valid_pairs.append((tk, sc))
        if valid_pairs:
            arr_sc = np.array([p[1] for p in valid_pairs], dtype=np.float64)
            if float(np.std(arr_sc, ddof=0)) > _EPS:
                scored_by_idx[s_idx] = valid_pairs
                cross_counts.append(len(valid_pairs))

    if not cross_counts:
        q_res = {
            "status": "insufficient_samples",
            "requested_n_quantiles": n_quantiles,
            "n_quantiles": 0,
            "quantile_granularity": 0,
            "downgraded_sessions": 0,
            "quantiles": {},
            "long_short": None,
            "monotonicity_spearman": None,
            "is_strictly_monotonic": False,
        }
        t_res = {
            "mean_turnover": None,
            "n_transitions": 0,
            "quantile_granularity": 0,
        }
        return q_res, t_res

    median_n = float(np.median(np.asarray(cross_counts, dtype=np.float64)))
    if median_n < float(2 * n_quantiles):
        if median_n >= 4.0:
            q_eff = max(2, int(median_n) // 2)
        elif median_n >= 2.0:
            q_eff = 2
        else:
            q_eff = 0
    else:
        q_eff = n_quantiles

    if q_eff < 2:
        q_res = {
            "status": "insufficient_samples",
            "requested_n_quantiles": n_quantiles,
            "n_quantiles": 0,
            "quantile_granularity": 0,
            "downgraded_sessions": len(cross_counts),
            "quantiles": {},
            "long_short": None,
            "monotonicity_spearman": None,
            "is_strictly_monotonic": False,
        }
        t_res = {
            "mean_turnover": None,
            "n_transitions": 0,
            "quantile_granularity": 0,
        }
        return q_res, t_res

    downgraded_sessions = sum(1 for c in cross_counts if c < 2 * n_quantiles)

    # Tranche state: tranche_id -> list of per-bucket dicts {tk: wealth_weight}
    # and per-(s_idx, q_idx) anchored last_mark prices {tk: last_mark_adj_px}
    tranches: dict[int, list[dict[str, float]]] = {}
    tranche_last_marks: dict[int, list[dict[str, float]]] = {}
    tranche_last_vintages: dict[int, list[dict[str, str]]] = {}
    top_weights_seq: list[dict[str, float]] = []

    for s_idx in sorted(scored_by_idx.keys()):
        pairs = scored_by_idx[s_idx]
        m = len(pairs)
        if m < q_eff:
            continue
        scores_arr = np.asarray([p[1] for p in pairs], dtype=np.float64)
        ranks = _average_ranks(scores_arr)
        buckets: list[dict[str, float]] = [{} for _ in range(q_eff)]
        for (tk, _), rk in zip(pairs, ranks):
            b_idx = min(q_eff - 1, int(((rk - 1.0) / float(m)) * float(q_eff)))
            buckets[b_idx][tk] = 1.0
        if any(len(b) == 0 for b in buckets):
            continue
        for b in buckets:
            w0 = 1.0 / float(len(b))
            for tk in b:
                b[tk] = w0
        tranches[s_idx] = buckets
        tranche_last_marks[s_idx] = [{} for _ in range(q_eff)]
        tranche_last_vintages[s_idx] = [{} for _ in range(q_eff)]
        top_weights_seq.append(dict(buckets[-1]))

    turnover_vals: list[float] = []
    for idx in range(1, len(top_weights_seq)):
        w_prev = top_weights_seq[idx - 1]
        w_curr = top_weights_seq[idx]
        all_tks = set(w_prev.keys()) | set(w_curr.keys())
        to = 0.5 * sum(abs(w_curr.get(tk, 0.0) - w_prev.get(tk, 0.0)) for tk in all_tks)
        turnover_vals.append(float(to))

    if not tranches:
        q_res = {
            "status": "insufficient_samples",
            "requested_n_quantiles": n_quantiles,
            "n_quantiles": 0,
            "quantile_granularity": 0,
            "downgraded_sessions": downgraded_sessions,
            "quantiles": {},
            "long_short": None,
            "monotonicity_spearman": None,
            "is_strictly_monotonic": False,
        }
        t_res = {
            "mean_turnover": float(np.mean(turnover_vals)) if turnover_vals else None,
            "n_transitions": len(turnover_vals),
            "quantile_granularity": 0,
        }
        return q_res, t_res

    q_daily_returns: list[list[float]] = [[] for _ in range(q_eff)]
    ls_daily_returns: list[float] = []
    live_s_by_q: list[set[int]] = [set() for _ in range(q_eff)]
    tranche_slot_weights: list[dict[int, float]] = [{} for _ in range(q_eff)]

    for tau in range(1, n_sess):
        d_tau = sessions[tau]
        has_new_tranche = (tau - 1) in tranches

        day_bucket_rets: list[float] = [0.0] * q_eff
        for q_idx in range(q_eff):
            # Cap total active portfolio weight strictly at <= 1.0 when expired suspended
            # tranches still carry trapped weight forward.
            existing_committed = 0.0
            for s_idx in list(live_s_by_q[q_idx]):
                holdings = tranches[s_idx][q_idx]
                total_w = sum(holdings.values())
                if total_w <= _EPS:
                    live_s_by_q[q_idx].discard(s_idx)
                    tranche_slot_weights[q_idx].pop(s_idx, None)
                    continue
                sw = tranche_slot_weights[q_idx].get(s_idx, 0.0)
                if tau > (s_idx + horizon):
                    live_eq_w = sum(
                        w for tk, w in holdings.items() if tk != "__CASH__" and w > 0.0
                    )
                    existing_committed += sw * (live_eq_w / total_w)
                else:
                    existing_committed += sw

            if has_new_tranche:
                new_slot_w = min(1.0 / float(horizon), max(0.0, 1.0 - existing_committed))
                if new_slot_w > _EPS:
                    live_s_by_q[q_idx].add(tau - 1)
                    tranche_slot_weights[q_idx][tau - 1] = new_slot_w
                    existing_committed += new_slot_w

            if existing_committed > 1.0 + 1e-12:
                raise AssertionError(
                    f"active JT tranche weight exceeded 1.0: {existing_committed}"
                )

            tranche_sum = 0.0
            for s_idx in sorted(live_s_by_q[q_idx]):
                holdings = tranches[s_idx][q_idx]
                marks = tranche_last_marks[s_idx][q_idx]
                vintages = tranche_last_vintages[s_idx][q_idx]
                total_w = sum(holdings.values())
                if total_w <= _EPS:
                    live_s_by_q[q_idx].discard(s_idx)
                    tranche_slot_weights[q_idx].pop(s_idx, None)
                    continue
                slot_w = tranche_slot_weights[q_idx].get(s_idx, 0.0)
                is_entry_day = tau == (s_idx + 1)
                is_at_or_past_expiry = tau >= (s_idx + horizon)
                port_num = 0.0
                for tk, w in list(holdings.items()):
                    if tk == "__CASH__" or w <= 0.0:
                        continue
                    delist_info = _lookup_ticker_value(delisting_map, tk)
                    if is_entry_day:
                        b_tau = bar_lookup.get(tk, {}).get(d_tau)
                        if (
                            (delist_info is not None and delist_info["delisted_date"] <= d_tau)
                            or b_tau is None
                            or b_tau.get("suspended")
                        ):
                            ao = None
                        else:
                            ao = derive_adj_open(b_tau)
                        if ao is None or ao <= 0.0:
                            # Missing/suspended open on s+1: leave equal share in cash (0.0 return)
                            holdings[tk] = 0.0
                            holdings["__CASH__"] = holdings.get("__CASH__", 0.0) + w
                            continue
                        # Anchor last_mark immediately upon entry fill; never compare to pre-entry close
                        marks[tk] = ao
                        entry_v = str(b_tau.get("vintage_id") or "").strip() if b_tau is not None else ""
                        if entry_v:
                            vintages[tk] = entry_v
                        ac = _finite_float(b_tau.get("adj_close"))
                        if ac is not None and ac > 0.0:
                            r_tk = (ac / marks[tk]) - 1.0
                            marks[tk] = ac
                            new_w = max(0.0, w * (1.0 + r_tk))
                            port_num += w * r_tk
                            if is_at_or_past_expiry:
                                holdings[tk] = 0.0
                                holdings["__CASH__"] = holdings.get("__CASH__", 0.0) + new_w
                                marks.pop(tk, None)
                                vintages.pop(tk, None)
                            else:
                                holdings[tk] = new_w
                        # If close missing on s+1, keep holdings[tk]=w and marks[tk]=ao (0.0 return today)
                    else:
                        if (
                            delist_info is not None
                            and sessions[tau - 1] < delist_info["delisted_date"] <= d_tau
                        ):
                            r_tk = float(delist_info["delist_return"])
                            new_w = max(0.0, w * (1.0 + r_tk))
                            port_num += w * r_tk
                            holdings[tk] = 0.0
                            holdings["__CASH__"] = holdings.get("__CASH__", 0.0) + new_w
                            marks.pop(tk, None)
                            vintages.pop(tk, None)
                            continue
                        b_tau = bar_lookup.get(tk, {}).get(d_tau)
                        ac = (
                            _finite_float(b_tau.get("adj_close"))
                            if (b_tau is not None and not b_tau.get("suspended"))
                            else None
                        )
                        if ac is not None and ac > 0.0:
                            cur_v = str(b_tau.get("vintage_id") or "").strip() if b_tau is not None else ""
                            prev_v = vintages.get(tk, "")
                            if cur_v != prev_v:
                                # Incompatible tradable vintage basis: liquidate to cash at last valid mark (0.0 return)
                                # so holdings never remain frozen indefinitely beyond expiry.
                                holdings[tk] = 0.0
                                holdings["__CASH__"] = holdings.get("__CASH__", 0.0) + w
                                marks.pop(tk, None)
                                vintages.pop(tk, None)
                                continue
                            prev_mark = marks[tk]
                            r_tk = (ac / prev_mark) - 1.0
                            marks[tk] = ac
                            new_w = max(0.0, w * (1.0 + r_tk))
                            port_num += w * r_tk
                            if is_at_or_past_expiry:
                                holdings[tk] = 0.0
                                holdings["__CASH__"] = holdings.get("__CASH__", 0.0) + new_w
                                marks.pop(tk, None)
                                vintages.pop(tk, None)
                            else:
                                holdings[tk] = new_w
                        # Suspended or missing close: carry holding at 0.0 stale return until resumed/delisted
                tranche_sum += slot_w * (port_num / total_w)
                if is_at_or_past_expiry:
                    has_live_equity = any(
                        tk != "__CASH__" and val > _EPS for tk, val in holdings.items()
                    )
                    if not has_live_equity:
                        live_s_by_q[q_idx].discard(s_idx)
                        tranche_slot_weights[q_idx].pop(s_idx, None)

            mean_ret = float(tranche_sum)
            day_bucket_rets[q_idx] = mean_ret
            q_daily_returns[q_idx].append(mean_ret)

        ls_daily_returns.append(float(day_bucket_rets[-1] - day_bucket_rets[0]))

    def _summarize_ret_series(series: Sequence[float]) -> dict[str, Any]:
        n_d = len(series)
        if n_d == 0:
            return {
                "n_days": 0,
                "cumulative_return": None,
                "annualized_return": None,
                "mean_daily_return": None,
                "volatility_annualized": None,
                "sharpe": None,
            }
        arr = np.asarray(series, dtype=np.float64)
        growth = np.maximum(1.0 + arr, 0.0)
        end_w = float(np.prod(growth))
        cum_ret = end_w - 1.0
        ann_ret = float(end_w ** (252.0 / float(n_d)) - 1.0) if end_w > 0.0 else -1.0
        mean_d = float(np.mean(arr))
        if n_d >= 2:
            std_d = float(np.std(arr, ddof=1))
            vol_ann = float(std_d * math.sqrt(252.0))
            sharpe = float(mean_d / std_d * math.sqrt(252.0)) if std_d > _EPS else None
        else:
            vol_ann = None
            sharpe = None
        return {
            "n_days": n_d,
            "cumulative_return": float(cum_ret),
            "annualized_return": float(ann_ret),
            "mean_daily_return": float(mean_d),
            "volatility_annualized": vol_ann,
            "sharpe": sharpe,
        }

    quantiles_out: dict[str, Any] = {}
    q_means: list[float] = []
    for q_idx in range(q_eff):
        label = f"Q{q_idx + 1}"
        stats = _summarize_ret_series(q_daily_returns[q_idx])
        quantiles_out[label] = stats
        if stats["mean_daily_return"] is not None:
            q_means.append(float(stats["mean_daily_return"]))

    ls_stats = _summarize_ret_series(ls_daily_returns)
    if len(q_means) == q_eff and q_eff >= 3:
        mono_spearman = spearman_rank_ic([float(i + 1) for i in range(q_eff)], q_means)
    elif len(q_means) == 2:
        mono_spearman = 1.0 if q_means[1] > q_means[0] else (-1.0 if q_means[1] < q_means[0] else 0.0)
    else:
        mono_spearman = None
    is_strictly_mono = (
        len(q_means) == q_eff and all(q_means[i] < q_means[i + 1] for i in range(q_eff - 1))
    )

    q_res = {
        "status": "ok" if ls_stats["n_days"] > 0 else "insufficient_samples",
        "requested_n_quantiles": n_quantiles,
        "n_quantiles": q_eff,
        "quantile_granularity": q_eff,
        "downgraded_sessions": downgraded_sessions,
        "quantiles": quantiles_out,
        "long_short": ls_stats,
        "monotonicity_spearman": mono_spearman,
        "is_strictly_monotonic": bool(is_strictly_mono),
    }
    t_res = {
        "mean_turnover": float(np.mean(turnover_vals)) if turnover_vals else None,
        "n_transitions": len(turnover_vals),
        "quantile_granularity": q_eff,
    }
    return q_res, t_res


def _compute_rank_autocorrelation_decay(
    factor_scores_by_idx: Mapping[int, Mapping[str, float]],
    n_sessions: int,
    min_valid_tickers: int,
) -> dict[str, Any]:
    lag_means: dict[str, float | None] = {}
    valid_points: list[tuple[int, float]] = []

    for lag in _AUTOCORR_LAGS:
        corrs: list[float] = []
        for t_idx in range(0, n_sessions - lag):
            s0 = factor_scores_by_idx.get(t_idx)
            s1 = factor_scores_by_idx.get(t_idx + lag)
            if not s0 or not s1:
                continue
            common = sorted(s0.keys() & s1.keys())
            if len(common) < min_valid_tickers:
                continue
            ic = spearman_rank_ic([s0[k] for k in common], [s1[k] for k in common])
            if ic is not None and math.isfinite(ic):
                corrs.append(float(ic))
        if corrs:
            mean_c = float(np.mean(corrs))
            lag_means[str(lag)] = mean_c
            valid_points.append((lag, mean_c))
        else:
            lag_means[str(lag)] = None

    half_life: float | None = None
    half_life_status = "insufficient_data"
    if len(valid_points) >= 2:
        lags_arr = [p[0] for p in valid_points]
        vals_arr = [p[1] for p in valid_points]
        all_positive = all(v > _EPS for v in vals_arr)
        monotone_non_inc = all(vals_arr[i] >= vals_arr[i + 1] - _EPS for i in range(len(vals_arr) - 1))
        strictly_decayed = vals_arr[0] > vals_arr[-1] + _EPS
        if all_positive and monotone_non_inc and strictly_decayed:
            k_vec = np.asarray(lags_arr, dtype=np.float64)
            log_rho = np.log(np.asarray(vals_arr, dtype=np.float64))
            denom = float(np.dot(k_vec, k_vec))
            if denom > _EPS:
                lam = -float(np.dot(k_vec, log_rho) / denom)
                if math.isfinite(lam) and lam > _EPS:
                    half_life = float(math.log(2.0) / lam)
                    half_life_status = "ok"

    return {
        "lags": lag_means,
        "half_life_sessions": half_life,
        "half_life_status": half_life_status,
    }


def _compute_pairwise_correlation_matrix(
    factor_names: Sequence[str],
    neutralized_panel: Mapping[str, Mapping[int, Mapping[str, float]]],
    n_sessions: int,
    min_valid_tickers: int,
) -> dict[str, Any]:
    pearson_mat: dict[str, dict[str, float | None]] = {f: {} for f in factor_names}
    rank_mat: dict[str, dict[str, float | None]] = {f: {} for f in factor_names}
    redundant_pairs: list[dict[str, Any]] = []

    for i, fa in enumerate(factor_names):
        for j, fb in enumerate(factor_names):
            if j < i:
                pearson_mat[fa][fb] = pearson_mat[fb][fa]
                rank_mat[fa][fb] = rank_mat[fb][fa]
                continue
            if i == j:
                has_obs = any(
                    len(neutralized_panel.get(fa, {}).get(t, {})) >= min_valid_tickers
                    for t in range(n_sessions)
                )
                pearson_mat[fa][fb] = 1.0 if has_obs else None
                rank_mat[fa][fb] = 1.0 if has_obs else None
                continue

            p_corrs: list[float] = []
            r_corrs: list[float] = []
            for t_idx in range(n_sessions):
                sa = neutralized_panel.get(fa, {}).get(t_idx)
                sb = neutralized_panel.get(fb, {}).get(t_idx)
                if not sa or not sb:
                    continue
                common = sorted(sa.keys() & sb.keys())
                if len(common) < min_valid_tickers:
                    continue
                xa = np.asarray([sa[k] for k in common], dtype=np.float64)
                xb = np.asarray([sb[k] for k in common], dtype=np.float64)
                pc = _pearson_corr(xa, xb)
                if pc is not None:
                    p_corrs.append(pc)
                rc = spearman_rank_ic(xa.tolist(), xb.tolist())
                if rc is not None:
                    r_corrs.append(rc)

            p_mean = float(np.mean(p_corrs)) if p_corrs else None
            r_mean = float(np.mean(r_corrs)) if r_corrs else None
            pearson_mat[fa][fb] = p_mean
            rank_mat[fa][fb] = r_mean

            if p_mean is not None and abs(p_mean) >= 0.7:
                redundant_pairs.append(
                    {
                        "factor_a": fa,
                        "factor_b": fb,
                        "correlation": p_mean,
                        "abs_correlation": abs(p_mean),
                        "rank_correlation": r_mean,
                        "n_sessions": len(p_corrs),
                    }
                )

    return {
        "factors": list(factor_names),
        "matrix": pearson_mat,
        "rank_matrix": rank_mat,
        "redundant_pairs": redundant_pairs,
        "redundancy_threshold": 0.7,
        "n_redundant_pairs": len(redundant_pairs),
    }


def _resolve_macro_and_regimes(
    *,
    sessions: Sequence[date],
    market: str,
    pit_mode: str,
    covariate_store: Any | None,
    macro_observations: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    benchmark_bars: Sequence[Mapping[str, Any]] | None,
    benchmark_bars_by_decision_date: Mapping[date, Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]]] | None = None,
    allocator_spec: RegimeAllocatorSpec | None,
) -> tuple[str, list[str | None], bool, dict[str, Any]]:
    n_sess = len(sessions)
    has_any_bm = bool(benchmark_bars) or (
        benchmark_bars_by_decision_date is not None
        and any(bool(benchmark_bars_by_decision_date.get(d_t)) for d_t in sessions)
    )
    if n_sess == 0 or not has_any_bm:
        return "unavailable", [None] * n_sess, True, {"status": "unavailable"}

    if macro_observations is not None:
        resolved_macro = macro_observations
    elif covariate_store is not None:
        cov_mode = "live_pit" if pit_mode == "live_pit" else "replay"
        max_decision_utc = _market_decision_utc(sessions[-1], market)
        resolved_macro = covariate_store.get_observations_batch(
            _MACRO_SERIES_IDS,
            as_of=max_decision_utc,
            include_revisions=True,
            mode=cov_mode,
        )
    else:
        return "unavailable", [None] * n_sess, True, {"status": "unavailable"}

    has_macro_rows = any(bool(resolved_macro.get(sid)) for sid in _MACRO_SERIES_IDS)
    if not has_macro_rows:
        return "unavailable", [None] * n_sess, True, {"status": "unavailable"}

    regime_pit_mode = "live_pit" if pit_mode == "live_pit" else "replay_vintage_id"
    regimes_out: list[str | None] = []
    no_lookahead_verified = True
    counts: dict[str, int] = {}

    for d_t in sessions:
        decision_dt = _market_decision_utc(d_t, market)
        day_bm_raw = (
            benchmark_bars_by_decision_date.get(d_t, ())
            if benchmark_bars_by_decision_date is not None
            else benchmark_bars
        )
        day_bm_seq: Sequence[Mapping[str, Any]] = (
            list(day_bm_raw.values())
            if isinstance(day_bm_raw, Mapping)
            else (day_bm_raw or ())
        )
        reg_info = classify_pit_regime(
            decision_at=decision_dt,
            market=market,
            macro_observations=resolved_macro,
            benchmark_bars=day_bm_seq,
            spec=allocator_spec,
            pit_mode=regime_pit_mode,
        )
        rid = str(reg_info["regime_id"])
        regimes_out.append(rid)
        counts[rid] = counts.get(rid, 0) + 1
        if not bool(reg_info["no_lookahead_verified"]):
            no_lookahead_verified = False

    macro_obs_digest: list[tuple[Any, ...]] = []
    for sid in sorted(resolved_macro.keys()):
        for obs in resolved_macro.get(sid, ()):
            is_map = isinstance(obs, Mapping)
            obs_d_raw = obs.get("observation_date") if is_map else getattr(obs, "observation_date", None)
            obs_d_iso = (
                _parse_date(obs_d_raw, "macro.observation_date").isoformat()
                if obs_d_raw is not None
                else None
            )
            val_raw = obs.get("value") if is_map else getattr(obs, "value", None)
            avail_raw = obs.get("available_at") if is_map else getattr(obs, "available_at", None)
            ing_raw = obs.get("ingested_at") if is_map else getattr(obs, "ingested_at", None)
            rev_raw = obs.get("revision") if is_map else getattr(obs, "revision", "")
            src_raw = obs.get("source") if is_map else getattr(obs, "source", "")
            macro_obs_digest.append(
                (
                    str(sid),
                    obs_d_iso,
                    _finite_float(val_raw),
                    _iso_ts(avail_raw),
                    _iso_ts(ing_raw),
                    str(rev_raw or ""),
                    str(src_raw or ""),
                )
            )
    macro_obs_digest.sort(
        key=lambda x: (x[0], str(x[1] or ""), str(x[3] or ""), str(x[4] or ""), x[5], x[6])
    )

    digest_info = {
        "status": "ok",
        "regime_pit_mode": regime_pit_mode,
        "regime_counts": counts,
        "macro_series_counts": {sid: len(resolved_macro.get(sid, ())) for sid in _MACRO_SERIES_IDS},
        "macro_observations": macro_obs_digest,
    }
    return "ok", regimes_out, no_lookahead_verified, digest_info


def _snapshot_bar_fields(b: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        _finite_float(b.get("raw_open")),
        _finite_float(b.get("raw_close")),
        _finite_float(b.get("adj_open")),
        _finite_float(b.get("adj_close")),
        bool(b.get("suspended", False)),
        _finite_float(b.get("delist_return")),
        _iso_ts(b.get("available_at")),
        _iso_ts(b.get("ingested_at")),
    )


def _compute_factor_lab_snapshot_sha256(
    *,
    sessions: Sequence[date],
    factor_names: Sequence[str],
    factor_panel: Mapping[str, Mapping[date | datetime | str, Mapping[str, float | None]]],
    bar_lookup: Mapping[str, Mapping[date, Mapping[str, Any]]],
    benchmark_bars: Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]] | None,
    delisting_map: Mapping[str, Mapping[str, Any]],
    macro_digest: Mapping[str, Any],
    sector_map: Mapping[str, str] | None,
    excluded_by_idx: Mapping[int, set[str]],
    decision_bar_lookup: Mapping[date, Mapping[str, Mapping[date, Mapping[str, Any]]]] | None = None,
    decision_bm_lookup: Mapping[date, Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]]] | None = None,
    sector_by_date_lookup: Mapping[date, Mapping[str, str]] | None = None,
) -> str:
    """Compute canonical SHA-256 over all actual PIT input values consumed by Factor Lab."""
    session_set = set(sessions)
    max_session = sessions[-1]

    factor_panel_values: list[tuple[str, str, str, str]] = []
    for f_name in factor_names:
        raw_by_session = factor_panel.get(f_name) or {}
        for raw_d, tk_scores in raw_by_session.items():
            d_val = _parse_date(raw_d, "factor_session")
            if d_val not in session_set:
                continue
            d_iso = d_val.isoformat()
            for tk_raw, sc_raw in tk_scores.items():
                tk = str(tk_raw).strip()
                sc = _finite_float(sc_raw)
                if tk and sc is not None:
                    factor_panel_values.append((d_iso, f_name, tk, repr(float(sc))))
    factor_panel_values.sort(key=lambda x: (x[0], x[1], x[2]))

    bar_values: list[tuple[Any, ...]] = []
    for tk in sorted(bar_lookup.keys()):
        for d_bar in sorted(bar_lookup[tk].keys()):
            if d_bar > max_session:
                continue
            bar_values.append((d_bar.isoformat(), tk, *_snapshot_bar_fields(bar_lookup[tk][d_bar])))
    bar_values.sort(key=lambda x: (x[0], x[1]))

    benchmark_values: list[tuple[Any, ...]] = []
    if benchmark_bars:
        bm_map = _normalize_ticker_bars(benchmark_bars)
        for d_bar in sorted(bm_map.keys()):
            if d_bar > max_session:
                continue
            benchmark_values.append((d_bar.isoformat(), *_snapshot_bar_fields(bm_map[d_bar])))

    sector_map_contents: dict[str, str] | None = (
        {
            str(k).strip(): str(v).strip()
            for k, v in sorted(sector_map.items(), key=lambda kv: str(kv[0]).strip())
        }
        if sector_map is not None
        else None
    )

    payload: dict[str, Any] = {
        "sessions": [d.isoformat() for d in sessions],
        "factor_panel": factor_panel_values,
        "bars": bar_values,
        "benchmark_bars": benchmark_values,
        "delistings": {
            tk: {
                "delisted_date": delisting_map[tk]["delisted_date"].isoformat(),
                "delist_return": delisting_map[tk]["delist_return"],
            }
            for tk in sorted(delisting_map.keys())
        },
        "macro_digest": macro_digest,
        "sector_map": sector_map_contents,
        "excluded_tickers": {
            sessions[t_idx].isoformat(): sorted(excluded_by_idx[t_idx])
            for t_idx in sorted(excluded_by_idx.keys())
        },
    }
    if decision_bar_lookup is not None:
        payload["bars_by_decision_date"] = {
            d_dec.isoformat(): sorted(
                [
                    (d_bar.isoformat(), tk, *_snapshot_bar_fields(tk_map[tk][d_bar]))
                    for tk in sorted(tk_map.keys())
                    for d_bar in sorted(tk_map[tk].keys())
                    if d_bar <= d_dec
                ],
                key=lambda x: (x[0], x[1]),
            )
            for d_dec, tk_map in sorted(decision_bar_lookup.items())
            if d_dec in session_set
        }
    if decision_bm_lookup is not None:
        bm_by_dec: dict[str, list[tuple[Any, ...]]] = {}
        for d_dec, bm_seq in sorted(decision_bm_lookup.items()):
            if d_dec not in session_set:
                continue
            bm_map_d = _normalize_ticker_bars(bm_seq) if bm_seq else {}
            bm_by_dec[d_dec.isoformat()] = [
                (d_bar.isoformat(), *_snapshot_bar_fields(bm_map_d[d_bar]))
                for d_bar in sorted(bm_map_d.keys())
                if d_bar <= d_dec
            ]
        payload["benchmark_bars_by_decision_date"] = bm_by_dec
    if sector_by_date_lookup is not None:
        payload["sector_map_by_date"] = {
            d_dec.isoformat(): (
                {
                    str(k).strip(): str(v).strip()
                    for k, v in sorted(s_map.items(), key=lambda kv: str(kv[0]).strip())
                }
                if s_map is not None
                else None
            )
            for d_dec, s_map in sorted(sector_by_date_lookup.items())
            if d_dec in session_set
        }
    return compute_canonical_sha256(payload)


def evaluate_factor_panel(
    factor_panel: Mapping[str, Mapping[date | datetime | str, Mapping[str, float | None]]],
    bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]]],
    *,
    horizons: Sequence[int] = _DEFAULT_HORIZONS,
    trading_sessions: Sequence[date | datetime | str] | None = None,
    n_quantiles: int = 5,
    min_valid_tickers: int = 5,
    research_family_id: str = "default",
    prior_family_pvalues: Sequence[Any] = (),
    family_correction_version: int = 1,
    market: str = "US",
    start_date: date | datetime | str | None = None,
    end_date: date | datetime | str | None = None,
    neutralization_mode: str = "none",
    sector_map: Mapping[str, str] | None = None,
    sector_map_by_date: Mapping[date | datetime | str, Mapping[str, str]] | None = None,
    sector_classification_vintage: str | None = None,
    benchmark_bars: Sequence[Mapping[str, Any]] | None = None,
    bars_by_decision_date: Mapping[date | datetime | str, Mapping[str, Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]]]] | None = None,
    benchmark_bars_by_decision_date: Mapping[date | datetime | str, Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]]] | None = None,
    excluded_tickers_by_session: Mapping[date | datetime | str, Iterable[str]] | None = None,
    beta_window: int = 60,
    beta_min_obs: int = 30,
    covariate_store: Any | None = None,
    macro_observations: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    pit_mode: str = "live_pit",
    allocator_spec: RegimeAllocatorSpec | None = None,
    delistings: Mapping[str, Mapping[str, Any]] | None = None,
    no_survivorship_bias: bool = False,
    no_lookahead_verified: bool | None = None,
    factor_panel_pit_verified: bool = False,
    allow_backfill_replay: bool = False,
    source_tiers: Mapping[str, Any] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate a multi-factor cross-sectional panel with strict PIT & statistical guards."""
    if not factor_panel:
        raise ValueError("factor_panel must not be empty")
    if isinstance(n_quantiles, bool) or not isinstance(n_quantiles, int) or n_quantiles < 2:
        raise ValueError("n_quantiles must be an integer >= 2")
    if isinstance(min_valid_tickers, bool) or not isinstance(min_valid_tickers, int) or min_valid_tickers < 3:
        raise ValueError("min_valid_tickers must be an integer >= 3")
    if neutralization_mode not in _SUPPORTED_NEUTRALIZATION_MODES:
        raise ValueError(f"unsupported neutralization_mode: {neutralization_mode!r}")
    if pit_mode not in _SUPPORTED_PIT_MODES:
        raise ValueError(f"unsupported pit_mode: {pit_mode!r}")

    clean_horizons: list[int] = []
    for h in horizons:
        if isinstance(h, bool) or not isinstance(h, int) or h < 1:
            raise ValueError(f"horizon must be an integer >= 1, got {h!r}")
        if h not in clean_horizons:
            clean_horizons.append(h)
    if not clean_horizons:
        raise ValueError("horizons must not be empty")

    factor_names = sorted(str(f).strip() for f in factor_panel.keys() if str(f).strip())
    if not factor_names:
        raise ValueError("factor_panel must contain at least one valid factor name")

    bar_lookup: dict[str, dict[date, Mapping[str, Any]]] = {
        str(tk).strip(): _normalize_ticker_bars(bars)
        for tk, bars in bars_by_ticker.items()
        if str(tk).strip()
    }
    delisting_map = _resolve_delistings(bar_lookup, delistings)
    has_delisting_data = len(delisting_map) > 0

    if trading_sessions is not None:
        sessions = sorted({_parse_date(d, "trading_session") for d in trading_sessions})
    else:
        all_bar_dates: set[date] = set()
        for date_map in bar_lookup.values():
            all_bar_dates.update(date_map.keys())
        sessions = sorted(all_bar_dates)

    if start_date is not None:
        sd = _parse_date(start_date, "start_date")
        sessions = [d for d in sessions if d >= sd]
    if end_date is not None:
        ed = _parse_date(end_date, "end_date")
        sessions = [d for d in sessions if d <= ed]

    if len(sessions) < 2:
        raise ValueError("at least 2 trading sessions are required for forward return evaluation")

    session_to_idx: dict[date, int] = {d: idx for idx, d in enumerate(sessions)}
    n_sess = len(sessions)

    # Normalize excluded tickers per session
    excluded_by_idx: dict[int, set[str]] = {}
    if excluded_tickers_by_session:
        for raw_d, ex_list in excluded_tickers_by_session.items():
            d_val = _parse_date(raw_d, "excluded_session")
            if d_val in session_to_idx:
                excluded_by_idx[session_to_idx[d_val]] = {
                    str(tk).strip() for tk in ex_list if str(tk).strip()
                }

    decision_bar_lookup: dict[date, dict[str, dict[date, Mapping[str, Any]]]] | None = None
    if bars_by_decision_date is not None:
        decision_bar_lookup = {}
        for raw_d, tk_map_raw in bars_by_decision_date.items():
            d_val = _parse_date(raw_d, "bars_by_decision_date.date")
            decision_bar_lookup[d_val] = {
                str(tk).strip(): _normalize_ticker_bars(bars)
                for tk, bars in tk_map_raw.items()
                if str(tk).strip()
            }

    decision_bm_lookup: dict[date, Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]]] | None = None
    if benchmark_bars_by_decision_date is not None:
        decision_bm_lookup = {}
        for raw_d, bm_bars_raw in benchmark_bars_by_decision_date.items():
            d_val = _parse_date(raw_d, "benchmark_bars_by_decision_date.date")
            decision_bm_lookup[d_val] = bm_bars_raw

    sector_by_date_lookup: dict[date, Mapping[str, str]] | None = None
    if sector_map_by_date is not None:
        sector_by_date_lookup = {}
        for raw_d, s_map in sector_map_by_date.items():
            d_val = _parse_date(raw_d, "sector_map_by_date.date")
            sector_by_date_lookup[d_val] = s_map

    # Normalize & neutralize factor panel across sessions
    neutralized_panel: dict[str, dict[int, dict[str, float]]] = {f: {} for f in factor_names}
    neutralization_diag: dict[str, Any] = {
        "mode": neutralization_mode,
        "sessions_ok": 0,
        "sessions_failed": 0,
        "failure_reasons": {},
        "max_abs_corr_observed": 0.0,
    }

    beta_cache: dict[tuple[str, date], float | None] = {}
    beta_lookahead_ok = True
    eval_dates: set[date] = set()

    for f_name in factor_names:
        raw_by_session = factor_panel[f_name]
        parsed_by_idx: dict[int, Mapping[str, float | None]] = {}
        for raw_d, tk_scores in raw_by_session.items():
            d_val = _parse_date(raw_d, "factor_session")
            if d_val in session_to_idx:
                parsed_by_idx[session_to_idx[d_val]] = tk_scores
                eval_dates.add(d_val)

        for t_idx in sorted(parsed_by_idx.keys()):
            d_t = sessions[t_idx]
            raw_scores = parsed_by_idx[t_idx]
            ex_tks = excluded_by_idx.get(t_idx, set())

            if neutralization_mode == "none" and not ex_tks:
                clean_day: dict[str, float] = {}
                for tk_raw, sc_raw in raw_scores.items():
                    tk = str(tk_raw).strip()
                    sc = _finite_float(sc_raw)
                    if tk and sc is not None:
                        clean_day[tk] = sc
                if clean_day:
                    neutralized_panel[f_name][t_idx] = clean_day
                continue

            day_betas: dict[str, float | None] | None = None
            if "beta" in neutralization_mode:
                day_betas = {}
                day_bm_bars = (
                    decision_bm_lookup.get(d_t)
                    if decision_bm_lookup is not None
                    else benchmark_bars
                )
                day_bar_map = (
                    decision_bar_lookup.get(d_t, {})
                    if decision_bar_lookup is not None
                    else bar_lookup
                )
                if day_bm_bars:
                    decision_dt_t = _market_decision_utc(d_t, market)
                    for tk_raw in raw_scores.keys():
                        tk = str(tk_raw).strip()
                        if not tk:
                            continue
                        cache_key = (tk, d_t)
                        if cache_key not in beta_cache:
                            tk_bars = day_bar_map.get(tk) or day_bar_map.get(tk.upper(), {})
                            beta_flags: list[bool] = []
                            beta_cache[cache_key] = (
                                estimate_rolling_market_beta(
                                    tk_bars,
                                    day_bm_bars,
                                    d_t,
                                    window=beta_window,
                                    min_obs=beta_min_obs,
                                    decision_at=decision_dt_t,
                                    pit_mode=pit_mode,
                                    lookahead_flag_out=beta_flags,
                                    allow_backfill_replay=allow_backfill_replay,
                                )
                                if tk_bars
                                else None
                            )
                            if False in beta_flags:
                                beta_lookahead_ok = False
                        day_betas[tk] = beta_cache[cache_key]

            day_sector_map = (
                sector_by_date_lookup.get(d_t)
                if sector_by_date_lookup is not None
                else sector_map
            )
            n_res = neutralize_factor_cross_section(
                raw_scores,
                mode=neutralization_mode,
                sector_map=day_sector_map,
                beta_map=day_betas,
                excluded_tickers=ex_tks,
            )
            if n_res["status"] == "ok":
                neutralized_panel[f_name][t_idx] = n_res["scores"]
                neutralization_diag["sessions_ok"] += 1
                neutralization_diag["max_abs_corr_observed"] = max(
                    float(neutralization_diag["max_abs_corr_observed"]),
                    float(n_res["max_abs_corr"]),
                )
            else:
                neutralization_diag["sessions_failed"] += 1
                reason = str(n_res["status"])
                neutralization_diag["failure_reasons"][reason] = (
                    neutralization_diag["failure_reasons"].get(reason, 0) + 1
                )

    # Resolve macro regime diagnostics & PIT propagation
    regime_diag_status, session_regimes, macro_lookahead_ok, macro_digest = _resolve_macro_and_regimes(
        sessions=sessions,
        market=market,
        pit_mode=pit_mode,
        covariate_store=covariate_store,
        macro_observations=macro_observations,
        benchmark_bars=benchmark_bars,
        benchmark_bars_by_decision_date=decision_bm_lookup,
        allocator_spec=allocator_spec,
    )

    resolved_sector_vintage = (
        str(sector_classification_vintage).strip()
        if sector_classification_vintage is not None and str(sector_classification_vintage).strip()
        else (
            "current_static_snapshot"
            if ("sector" in neutralization_mode or sector_map is not None or sector_by_date_lookup is not None)
            else "not_applicable"
        )
    )

    lookahead_ok = True if no_lookahead_verified is None else bool(no_lookahead_verified)
    if not bool(factor_panel_pit_verified):
        lookahead_ok = False
    if not macro_lookahead_ok:
        lookahead_ok = False
    if not beta_lookahead_ok:
        lookahead_ok = False
    def _bars_have_mixed_vintages(bar_dicts: Iterable[Mapping[str, Any]]) -> bool:
        seen_v: set[str] = set()
        has_unlabeled = False
        for row in bar_dicts:
            if not isinstance(row, Mapping):
                continue
            v_str = str(row.get("vintage_id") or "").strip()
            if v_str:
                seen_v.add(v_str)
            else:
                has_unlabeled = True
            if len(seen_v) > 1 or (seen_v and has_unlabeled):
                return True
        return False

    # Check vintage consistency of settlement bars, shared benchmark_bars, and per-decision snapshots
    if any(_bars_have_mixed_vintages(dmap.values()) for dmap in bar_lookup.values()):
        lookahead_ok = False
    shared_bm_norm = _normalize_ticker_bars(benchmark_bars) if benchmark_bars else None
    if shared_bm_norm is not None and _bars_have_mixed_vintages(shared_bm_norm.values()):
        lookahead_ok = False
    if decision_bar_lookup is not None:
        for d_snap in decision_bar_lookup.values():
            if d_snap is not None and _bars_have_mixed_vintages(
                row for dmap in d_snap.values() for row in dmap.values()
            ):
                lookahead_ok = False
                break
    if decision_bm_lookup is not None:
        for bm_snap in decision_bm_lookup.values():
            if bm_snap is not None:
                bm_norm = _normalize_ticker_bars(bm_snap)
                if _bars_have_mixed_vintages(bm_norm.values()):
                    lookahead_ok = False
                    break
    # Cross-check effective stock bars vs effective benchmark bars across all evaluated & snapshot dates
    cross_check_dates: set[date] = set(eval_dates)
    if decision_bar_lookup is not None:
        cross_check_dates.update(decision_bar_lookup.keys())
    if decision_bm_lookup is not None:
        cross_check_dates.update(decision_bm_lookup.keys())
    for d_val in cross_check_dates:
        eff_stock = (
            decision_bar_lookup.get(d_val)
            if decision_bar_lookup is not None
            else bar_lookup
        )
        eff_bm_raw = (
            decision_bm_lookup.get(d_val)
            if decision_bm_lookup is not None
            else benchmark_bars
        )
        if eff_stock is not None and eff_bm_raw is not None:
            eff_bm_norm = (
                shared_bm_norm
                if (decision_bm_lookup is None and shared_bm_norm is not None)
                else _normalize_ticker_bars(eff_bm_raw)
            )
            if eff_bm_norm:
                combined_rows = [
                    row for dmap in eff_stock.values() for row in dmap.values()
                ] + list(eff_bm_norm.values())
                if _bars_have_mixed_vintages(combined_rows):
                    lookahead_ok = False
                    break

    def _snapshot_has_bars(d_snap: Mapping[str, Mapping[date, Mapping[str, Any]]] | None) -> bool:
        return bool(d_snap) and any(bool(dmap) for dmap in d_snap.values())

    if pit_mode == "live_pit" and len(eval_dates) > 1:
        if decision_bar_lookup is None or not all(
            (d in decision_bar_lookup and _snapshot_has_bars(decision_bar_lookup[d]))
            for d in eval_dates
        ):
            lookahead_ok = False
        benchmark_used = (
            bool(benchmark_bars)
            or ("beta" in neutralization_mode)
            or (regime_diag_status == "ok")
        )
        if benchmark_used and (
            decision_bm_lookup is None
            or not all(
                (
                    d in decision_bm_lookup
                    and decision_bm_lookup[d] is not None
                    and bool(_normalize_ticker_bars(decision_bm_lookup[d]))
                )
                for d in eval_dates
            )
        ):
            lookahead_ok = False
    if "sector" in neutralization_mode:
        sector_by_date_covers_all = (
            sector_by_date_lookup is not None
            and all(
                (d in sector_by_date_lookup and sector_by_date_lookup[d] is not None)
                for d in eval_dates
            )
        )
        if resolved_sector_vintage not in _PIT_VERIFIED_SECTOR_VINTAGES:
            lookahead_ok = False
        elif len(eval_dates) > 1 and not sector_by_date_covers_all:
            lookahead_ok = False
    elif resolved_sector_vintage == "current_static_snapshot" and sector_classification_vintage == "current_static_snapshot":
        lookahead_ok = False
    if source_tiers:
        for tier_val in source_tiers.values():
            tier_text = str(tier_val).lower()
            if any(flag in tier_text for flag in ("static", "backfill", "non_pit", "survivorship")):
                lookahead_ok = False

    # Evaluate each (factor, horizon)
    trials_summary: dict[str, Any] = {}
    ic_series_out: dict[str, list[dict[str, Any]]] = {}
    quantile_stats_out: dict[str, Any] = {}
    top_quintile_turnover_out: dict[str, Any] = {}
    rolling_60d_decay_out: dict[str, list[dict[str, Any]]] = {}
    ic_by_regime_out: dict[str, dict[str, Any]] = {}
    run_pvalues: list[dict[str, Any]] = []
    trial_keys_order: list[str] = []

    for f_name in factor_names:
        f_scores_by_idx = neutralized_panel[f_name]
        for horizon in clean_horizons:
            trial_key = f"{f_name}|h={horizon}"
            trial_keys_order.append(trial_key)

            daily_rank_ics_aligned: list[float | None] = [None] * n_sess
            daily_pearson_ics_aligned: list[float | None] = [None] * n_sess
            daily_n_tickers: list[int] = [0] * n_sess

            total_scored_obs = 0
            dropped_obs = 0
            delisted_settled_count = 0

            for t_idx in range(0, n_sess - horizon):
                scores_t = f_scores_by_idx.get(t_idx)
                if not scores_t:
                    continue
                d_t = sessions[t_idx]
                decision_utc = _market_decision_utc(d_t, market)

                xs: list[float] = []
                ys: list[float] = []
                for tk in sorted(scores_t.keys()):
                    sc = _finite_float(scores_t[tk])
                    if sc is None:
                        continue
                    total_scored_obs += 1
                    fwd_ret, was_delisted, bar_clean = _compute_forward_return(
                        tk,
                        t_idx,
                        horizon,
                        sessions,
                        bar_lookup,
                        delisting_map,
                        decision_utc,
                    )
                    if not bar_clean:
                        lookahead_ok = False
                    if fwd_ret is None:
                        dropped_obs += 1
                        continue
                    if was_delisted:
                        delisted_settled_count += 1
                    xs.append(sc)
                    ys.append(fwd_ret)

                daily_n_tickers[t_idx] = len(xs)
                if len(xs) < min_valid_tickers:
                    continue

                rank_ic = spearman_rank_ic(xs, ys)
                pearson_ic = _pearson_corr(
                    np.asarray(xs, dtype=np.float64),
                    np.asarray(ys, dtype=np.float64),
                )
                daily_rank_ics_aligned[t_idx] = rank_ic
                daily_pearson_ics_aligned[t_idx] = pearson_ic

            forward_drop_rate = (
                float(dropped_obs / total_scored_obs) if total_scored_obs > 0 else 0.0
            )
            valid_rank_ic_pairs = [
                (t_idx, v)
                for t_idx, v in enumerate(daily_rank_ics_aligned)
                if v is not None
            ]
            valid_rank_ics = [v for _, v in valid_rank_ic_pairs]
            valid_rank_ic_indices = [t_idx for t_idx, _ in valid_rank_ic_pairs]
            valid_pearson_ics = [v for v in daily_pearson_ics_aligned if v is not None]
            n_ic = len(valid_rank_ics)

            mean_rank_ic = float(np.mean(valid_rank_ics)) if n_ic > 0 else None
            std_rank_ic = (
                float(np.std(valid_rank_ics, ddof=1))
                if n_ic >= 2
                else (0.0 if n_ic == 1 else None)
            )
            ic_ir = (
                float(mean_rank_ic / std_rank_ic)
                if (mean_rank_ic is not None and std_rank_ic is not None and n_ic >= 2 and std_rank_ic > _EPS)
                else None
            )

            n_pic = len(valid_pearson_ics)
            mean_pearson_ic = float(np.mean(valid_pearson_ics)) if n_pic > 0 else None
            std_pearson_ic = (
                float(np.std(valid_pearson_ics, ddof=1))
                if n_pic >= 2
                else (0.0 if n_pic == 1 else None)
            )
            pearson_ic_ir = (
                float(mean_pearson_ic / std_pearson_ic)
                if (mean_pearson_ic is not None and std_pearson_ic is not None and n_pic >= 2 and std_pearson_ic > _EPS)
                else None
            )

            nw_lag = int(4.0 * (n_ic / 100.0) ** (2.0 / 9.0)) if n_ic > 0 else 0
            max_lag = max(horizon - 1, nw_lag)
            hac_res = compute_mean_hac_tstat(
                valid_rank_ics,
                max_lag=max_lag,
                session_indices=valid_rank_ic_indices,
            )

            run_pvalues.append(
                {
                    "trial_key": trial_key,
                    "factor": f_name,
                    "horizon": horizon,
                    "p_value": hac_res["p_value"],
                    "t_stat": hac_res["t_stat"],
                    "status": hac_res["status"],
                }
            )

            # Rolling 60-day RankIC & decay windows
            rolling_60d_series: list[float | None] = [None] * n_sess
            for idx in range(59, n_sess):
                win = daily_rank_ics_aligned[idx - 59 : idx + 1]
                if all(v is not None for v in win):
                    rolling_60d_series[idx] = float(np.mean([float(v) for v in win if v is not None]))

            aligned_dates = [d.isoformat() for d in sessions]
            aligned_regimes = [
                reg if reg is not None else "unavailable" for reg in session_regimes
            ]
            decay_windows = compute_rolling_decay_windows(
                series=daily_rank_ics_aligned,
                dates=aligned_dates,
                regimes=aligned_regimes,
                entity_id=trial_key,
                metric_type="rolling_60d_rank_ic",
                window=60,
                min_consecutive=20,
            )
            rolling_60d_decay_out[trial_key] = decay_windows

            ic_series_out[trial_key] = [
                {
                    "date": sessions[idx].isoformat(),
                    "rank_ic": daily_rank_ics_aligned[idx],
                    "pearson_ic": daily_pearson_ics_aligned[idx],
                    "rolling_60d_rank_ic": rolling_60d_series[idx],
                    "n_tickers": daily_n_tickers[idx],
                    "regime": session_regimes[idx],
                }
                for idx in range(n_sess - horizon)
            ]

            # Regime-conditioned IC breakdown
            if regime_diag_status == "ok":
                by_reg: dict[str, list[float]] = {}
                for idx in range(n_sess - horizon):
                    ric = daily_rank_ics_aligned[idx]
                    rid = session_regimes[idx]
                    if ric is not None and rid is not None:
                        by_reg.setdefault(rid, []).append(ric)
                reg_summary: dict[str, Any] = {}
                for rid in sorted(by_reg.keys()):
                    vals = by_reg[rid]
                    n_reg = len(vals)
                    eff_obs = round(float(n_reg) / float(horizon), 2)
                    small_overlap = bool(horizon > 1 and eff_obs < 10.0)
                    r_mean = float(np.mean(vals)) if n_reg >= max(10, horizon) else None
                    r_std = float(np.std(vals, ddof=1)) if n_reg >= 2 else None
                    if (
                        r_mean is not None
                        and n_reg >= 20
                        and r_std is not None
                        and r_std > _EPS
                    ):
                        r_ir: float | None = float(r_mean / r_std)
                        r_status = "ok"
                    elif n_reg < max(10, horizon) or n_reg < 20:
                        r_ir = None
                        r_status = "insufficient_samples"
                    else:
                        r_ir = None
                        r_status = "degenerate_zero_variance"
                    reg_summary[rid] = {
                        "n_obs": n_reg,
                        "horizon": horizon,
                        "effective_independent_obs": eff_obs,
                        "overlapping_small_sample": small_overlap,
                        "mean_rank_ic": r_mean,
                        "std_rank_ic": r_std,
                        "ic_ir": r_ir,
                        "status": r_status,
                    }
                ic_by_regime_out[trial_key] = reg_summary

            # Jegadeesh-Titman 1/h overlapping Quintile & turnover
            q_stats, to_stats = _compute_jt_quintile_and_turnover(
                factor_scores_by_idx=f_scores_by_idx,
                sessions=sessions,
                horizon=horizon,
                n_quantiles=n_quantiles,
                bar_lookup=bar_lookup,
                delisting_map=delisting_map,
            )
            quantile_stats_out[trial_key] = q_stats
            top_quintile_turnover_out[trial_key] = to_stats

            trials_summary[trial_key] = {
                "factor": f_name,
                "horizon": horizon,
                "n_ic_obs": n_ic,
                "mean_rank_ic": mean_rank_ic,
                "std_rank_ic": std_rank_ic,
                "ic_ir": ic_ir,
                "mean_pearson_ic": mean_pearson_ic,
                "std_pearson_ic": std_pearson_ic,
                "pearson_ic_ir": pearson_ic_ir,
                "total_scored_obs": total_scored_obs,
                "dropped_obs": dropped_obs,
                "forward_drop_rate": forward_drop_rate,
                "delisted_settled_count": delisted_settled_count,
                "hac": hac_res,
                "raw_p_value": hac_res["p_value"],
                "is_statistically_significant_hac": bool(hac_res["is_statistically_significant"]),
            }

    # Family multiplicity control (no double counting)
    prior_pvals = _extract_prior_pvalues(prior_family_pvalues)
    current_pvals = [entry["p_value"] for entry in run_pvalues]
    within_adj = adjust_multiple_testing(current_pvals)
    family_adj = adjust_multiple_testing([*prior_pvals, *current_pvals])
    offset = len(prior_pvals)

    for idx, trial_key in enumerate(trial_keys_order):
        bonf_local = within_adj["bonferroni_p_values"][idx]
        fdr_local = within_adj["bh_fdr_p_values"][idx]
        bonf_fam = family_adj["bonferroni_p_values"][offset + idx]
        fdr_fam = family_adj["bh_fdr_p_values"][offset + idx]
        trials_summary[trial_key].update(
            {
                "bonferroni_p_value": bonf_local,
                "bh_fdr_p_value": fdr_local,
                "family_bonferroni_p_value": bonf_fam,
                "family_bh_fdr_p_value": fdr_fam,
                "is_statistically_significant_fdr": bool(fdr_fam is not None and fdr_fam < 0.05),
            }
        )

    rank_autocorr_out: dict[str, Any] = {
        f_name: _compute_rank_autocorrelation_decay(
            neutralized_panel[f_name],
            n_sess,
            min_valid_tickers,
        )
        for f_name in factor_names
    }
    correlation_matrix_out = _compute_pairwise_correlation_matrix(
        factor_names,
        neutralized_panel,
        n_sess,
        min_valid_tickers,
    )

    eff_no_survivorship_bias = bool(no_survivorship_bias) and has_delisting_data
    resolved_source_tiers = (
        dict(source_tiers)
        if source_tiers is not None
        else {
            "bars": "pit_verified" if lookahead_ok else "exploratory_replay",
            "sector": resolved_sector_vintage,
            "macro": "pit_verified" if (regime_diag_status == "ok" and macro_lookahead_ok) else regime_diag_status,
            "delistings": "included" if has_delisting_data else "unavailable",
        }
    )

    report_tier = (
        "pit_verified_exploratory"
        if (eff_no_survivorship_bias and lookahead_ok)
        else "exploratory_survivorship_biased_replay"
    )

    config_payload = {
        "market": str(market or "US").strip().upper(),
        "research_family_id": str(research_family_id or "default").strip(),
        "factors": factor_names,
        "horizons": clean_horizons,
        "n_quantiles": n_quantiles,
        "min_valid_tickers": min_valid_tickers,
        "neutralization_mode": neutralization_mode,
        "sector_classification_vintage": resolved_sector_vintage,
        "pit_mode": pit_mode,
        "beta_window": beta_window,
        "beta_min_obs": beta_min_obs,
        "start_date": sessions[0].isoformat(),
        "end_date": sessions[-1].isoformat(),
    }
    config_sha256 = compute_canonical_sha256(config_payload)

    data_snapshot_sha256 = _compute_factor_lab_snapshot_sha256(
        sessions=sessions,
        factor_names=factor_names,
        factor_panel=factor_panel,
        bar_lookup=bar_lookup,
        benchmark_bars=benchmark_bars,
        delisting_map=delisting_map,
        macro_digest=macro_digest,
        sector_map=sector_map,
        excluded_by_idx=excluded_by_idx,
        decision_bar_lookup=decision_bar_lookup,
        decision_bm_lookup=decision_bm_lookup,
        sector_by_date_lookup=sector_by_date_lookup,
    )

    summary_out: dict[str, Any] = {
        "status": "ok" if any(t["n_ic_obs"] > 0 for t in trials_summary.values()) else "insufficient_samples",
        "regime_diagnostics_status": regime_diag_status,
        "trials": trials_summary,
        "ic_by_regime": ic_by_regime_out if regime_diag_status == "ok" else {},
        "neutralization_diagnostics": neutralization_diag,
        "has_delisting_data": has_delisting_data,
        "family_valid_trials": family_adj["valid_family_size"],
    }
    decay_stats_out: dict[str, Any] = {
        "rank_autocorrelation": rank_autocorr_out,
        "top_quintile_turnover": top_quintile_turnover_out,
        "rolling_60d_decay_windows": rolling_60d_decay_out,
    }

    report: dict[str, Any] = {
        "run_id": str(run_id or f"flab_{uuid.uuid4().hex[:16]}"),
        "research_family_id": str(research_family_id or "default").strip(),
        "family_correction_version": int(family_correction_version),
        "market": str(market or "US").strip().upper(),
        "start_date": sessions[0].isoformat(),
        "end_date": sessions[-1].isoformat(),
        "config_sha256": config_sha256,
        "data_snapshot_sha256": data_snapshot_sha256,
        "report_tier": report_tier,
        "no_survivorship_bias": eff_no_survivorship_bias,
        "no_lookahead_verified": bool(lookahead_ok),
        "no_oos_parameter_selection": False,
        "neutralization_mode": neutralization_mode,
        "sector_classification_vintage": resolved_sector_vintage,
        "source_tiers": resolved_source_tiers,
        "trials_tested": len(run_pvalues),
        "family_trials_tested": int(family_adj["trials_total"]),
        "run_pvalues": run_pvalues,
        "factors": factor_names,
        "horizons": clean_horizons,
        "summary": summary_out,
        "ic_series": ic_series_out,
        "quantile_stats": quantile_stats_out,
        "decay_stats": decay_stats_out,
        "correlation_matrix": correlation_matrix_out,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    json.dumps(report, allow_nan=False)
    return report


def run_factor_lab(
    factor_panel: Mapping[str, Mapping[date | datetime | str, Mapping[str, float | None]]],
    bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]]],
    *,
    factor_panel_pit_verified: bool = False,
    bars_by_decision_date: Mapping[date | datetime | str, Mapping[str, Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]]]] | None = None,
    benchmark_bars_by_decision_date: Mapping[date | datetime | str, Sequence[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]]] | None = None,
    sector_map_by_date: Mapping[date | datetime | str, Mapping[str, str]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the complete Factor Lab diagnostic pipeline and return a strictly-finite DDL-ready report."""
    return evaluate_factor_panel(
        factor_panel=factor_panel,
        bars_by_ticker=bars_by_ticker,
        factor_panel_pit_verified=factor_panel_pit_verified,
        bars_by_decision_date=bars_by_decision_date,
        benchmark_bars_by_decision_date=benchmark_bars_by_decision_date,
        sector_map_by_date=sector_map_by_date,
        **kwargs,
    )
