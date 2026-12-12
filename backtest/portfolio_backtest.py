"""Daily multi-asset portfolio backtest engine with anti-cheating guards and statistical proofs.

Supports:
- Dual-track PIT bar replay (`raw_*` execution & ledger valuation + `adj_*` factors/ATR/benchmark)
- Single-counted corporate actions (cash dividends & stock splits) and delisting settlement
- Shared deterministic rebalance core (`backtest/rebalance_core.py`)
- Four-pillar statistical proofs (`backtest/metrics.py`) + strict JSON DuckDB persistence
- Purged + Embargoed Walk-Forward (`test >= 30`, `purge >= max(horizon, max_holding_days)`)
- Parameter stability grid with Bonferroni & BH-FDR multiple-testing corrections
- Multi-capital capacity sweep with dual-ratio constraints and cash idle tracking
- Fair Strategy vs Foundation Model arena comparison with cutoff contamination segmentation
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time as dtime, timedelta, timezone
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Callable, Mapping, Sequence
import uuid
from zoneinfo import ZoneInfo

import duckdb
import numpy as np

from backtest.exit_rules import scale_risk_state_for_split
from backtest.metrics import (
    adjust_multiple_testing,
    compute_capm_hac,
    compute_four_pillar_metrics,
    rf_annual_percent_to_daily_decimal,
)
from backtest.rebalance_core import (
    default_cost_schedule,
    execute_planned_rebalance,
    plan_rebalance_session,
)
from backtest.regime_allocator import (
    RegimeAllocatorSpec,
    compute_regime_performance_breakdown,
    compute_rolling_decay_windows,
    derive_adj_open,
    spearman_rank_ic,
)
from backtest.signal_engine import (
    StrategySpec,
    canonical_json,
    compute_canonical_sha256,
    generate_signals,
    is_pretraining_contaminated,
    market_decision_timestamp,
)
from backtest.simulation import CostSchedule, validate_portfolio_walk_forward_params, walk_forward_windows
from core.market_calendar import MarketCalendar
from data.covariate_store import CovariateStore
from data.duckdb_manager import DuckDBManager
from data.forecast_store import ForecastStore

TZ_TAIPEI = ZoneInfo("Asia/Taipei")
TZ_NY = ZoneInfo("America/New_York")

_MARKET_OPEN_HOUR: dict[str, tuple[ZoneInfo, int, int]] = {
    "TW": (TZ_TAIPEI, 9, 0),
    "US": (TZ_NY, 9, 30),
}

_RF_SERIES_ALIASES: dict[str, tuple[str, ...]] = {
    "EFFR": ("EFFR", "DFF"),
    "DFF": ("EFFR", "DFF"),
    "FRED_DFF_PIT": ("EFFR", "DFF"),
    "FRED_EFFR_PIT": ("EFFR", "DFF"),
    "UST_2Y": ("UST_2Y", "DGS2"),
    "DGS2": ("UST_2Y", "DGS2"),
    "FRED_UST_2Y_PIT": ("UST_2Y", "DGS2"),
}


def _parse_date(value: date | datetime | str, name: str = "date") -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        txt = value.strip()
        if txt:
            return date.fromisoformat(txt[:10])
    raise ValueError(f"invalid {name}: {value!r}")


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _strict_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _get_code_version() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        ver = out.decode("utf-8", errors="ignore").strip()
        return ver or "unknown"
    except Exception:
        return "unknown"


def market_open_timestamp(session_date: date | datetime | str, market: str) -> datetime:
    """Return timezone-aware market open timestamp for `market` on `session_date`."""
    mkt = MarketCalendar.resolve_market(market)
    if mkt not in _MARKET_OPEN_HOUR:
        raise ValueError(f"unsupported market for open timestamp: {market!r}")
    sess_d = _parse_date(session_date, "session_date")
    tz, hour, minute = _MARKET_OPEN_HOUR[mkt]
    return datetime.combine(sess_d, dtime(hour, minute), tz)


def _resolve_db_path(db_path: str | Path | None) -> str:
    if db_path is not None:
        return str(db_path)
    from core.config import config

    return str(config.db.DUCKDB_PATH)


def _validate_run_id(run_id: str | None, prefix: str) -> str:
    if run_id is not None:
        clean = str(run_id).strip()
        if not clean:
            raise ValueError("run_id must not be empty")
        return clean
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _parse_aware_utc(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt.astimezone(timezone.utc)


def _enrich_pre_decision_bars(
    bars: Sequence[Mapping[str, Any]],
    decision_session: date,
    decision_utc: datetime,
    *,
    pit_mode: str = "replay_vintage_id",
    stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Filter bars strictly pre-decision (fail-closed PIT) and attach cumulative split factors."""
    if decision_utc.tzinfo is None or decision_utc.utcoffset() is None:
        raise ValueError("decision_utc must be timezone-aware")
    dec_utc = decision_utc.astimezone(timezone.utc)

    filtered: list[dict[str, Any]] = []
    for bar in bars:
        raw_d = bar.get("date")
        if raw_d is None:
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        try:
            bar_d = _parse_date(raw_d, "bar.date")
        except ValueError:
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue
        if bar_d >= decision_session:
            continue

        if stats is not None:
            stats["pit_checked_count"] = stats.get("pit_checked_count", 0) + 1

        avail_utc = _parse_aware_utc(bar.get("available_at"))
        if avail_utc is None or avail_utc > dec_utc:
            if stats is not None:
                stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
            continue

        ingest_raw = bar.get("ingested_at")
        if pit_mode == "live_pit":
            ingest_utc = _parse_aware_utc(ingest_raw)
            if ingest_utc is None or ingest_utc > dec_utc:
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue
        elif ingest_raw is not None:
            if _parse_aware_utc(ingest_raw) is None:
                if stats is not None:
                    stats["pit_rejected_count"] = stats.get("pit_rejected_count", 0) + 1
                continue

        if stats is not None:
            stats["pit_passed_count"] = stats.get("pit_passed_count", 0) + 1

        item = dict(bar)
        item["date"] = bar_d
        if item.get("open_volume") is None and item.get("open_volume_shares") is not None:
            item["open_volume"] = item["open_volume_shares"]
        if item.get("volume") is None and item.get("volume_shares") is not None:
            item["volume"] = item["volume_shares"]
        filtered.append(item)

    filtered.sort(key=lambda b: b["date"])
    running = 1.0
    for idx in range(len(filtered) - 1, -1, -1):
        filtered[idx]["cumulative_split_factor"] = running
        sr = _finite_float(filtered[idx].get("split_ratio"))
        if sr is not None and sr > 0.0:
            running *= sr
    return filtered


def _load_risk_free_series(
    spec: StrategySpec,
    sessions: Sequence[date],
    covariate_store: CovariateStore | None,
) -> tuple[list[float], str, dict[str, int]]:
    """Resolve daily decimal risk-free rate series aligned to `sessions` via per-session PIT queries."""
    n = len(sessions)
    if n == 0:
        return [], "zero", {"rf_fallback_count": 0, "rf_pit_rejected_count": 0}

    raw_src = str(spec.risk_free_source or "zero").strip()
    upper_src = raw_src.upper()
    fallback_daily = rf_annual_percent_to_daily_decimal(spec.risk_free_constant_annual_pct)

    if upper_src == "ZERO" and spec.risk_free_constant_annual_pct == 0.0:
        return [0.0] * n, "zero", {"rf_fallback_count": 0, "rf_pit_rejected_count": 0}

    if upper_src in ("ZERO", "CONSTANT") or upper_src.startswith("CONSTANT_"):
        basis = (
            raw_src
            if upper_src.startswith("CONSTANT_")
            else f"constant_{spec.currency.lower()}_{spec.risk_free_constant_annual_pct / 100.0:.4f}"
        )
        return [fallback_daily] * n, basis, {"rf_fallback_count": 0, "rf_pit_rejected_count": 0}

    fallback_basis = (
        f"constant_{spec.currency.lower()}_{spec.risk_free_constant_annual_pct / 100.0:.4f}"
        if spec.risk_free_constant_annual_pct != 0.0
        else "zero"
    )
    if covariate_store is None:
        return [fallback_daily] * n, fallback_basis, {"rf_fallback_count": n, "rf_pit_rejected_count": 0}

    sub_mode = "live_pit" if spec.pit_mode == "live_pit" else "replay"
    candidates = _RF_SERIES_ALIASES.get(upper_src, (raw_src,))

    rf_out: list[float] = []
    rf_fallback_count = 0
    rf_pit_rejected_count = 0
    used_series_id: str | None = None

    for sess_d in sessions:
        sess_decision_utc = market_decision_timestamp(sess_d, spec.market).astimezone(timezone.utc)
        latest_obs = None
        latest_key: tuple[date, datetime, datetime] | None = None
        for sid in candidates:
            try:
                fetched = covariate_store.get_observations(sid, as_of=sess_decision_utc, mode=sub_mode)
            except duckdb.CatalogException:
                fetched = []
            if not fetched:
                continue
            for obs in fetched:
                if obs.observation_date > sess_d or obs.value is None:
                    continue
                val_f = _finite_float(obs.value)
                if val_f is None:
                    continue
                avail_utc = _parse_aware_utc(obs.available_at)
                if avail_utc is None or avail_utc > sess_decision_utc:
                    rf_pit_rejected_count += 1
                    continue
                if obs.published_at is not None:
                    pub_utc = _parse_aware_utc(obs.published_at)
                    if pub_utc is None or pub_utc > sess_decision_utc:
                        rf_pit_rejected_count += 1
                        continue
                ing_utc = _parse_aware_utc(obs.ingested_at)
                if sub_mode == "live_pit":
                    if ing_utc is None or ing_utc > sess_decision_utc:
                        rf_pit_rejected_count += 1
                        continue
                elif obs.ingested_at is not None and ing_utc is None:
                    rf_pit_rejected_count += 1
                    continue
                obs_key = (
                    obs.observation_date,
                    avail_utc,
                    ing_utc or datetime.min.replace(tzinfo=timezone.utc),
                )
                if latest_key is None or obs_key > latest_key:
                    latest_key = obs_key
                    latest_obs = obs
            if latest_obs is not None:
                used_series_id = sid
                break

        if latest_obs is not None:
            rf_out.append(rf_annual_percent_to_daily_decimal(float(latest_obs.value)))
        else:
            rf_out.append(fallback_daily)
            rf_fallback_count += 1

    if used_series_id is None:
        return rf_out, fallback_basis, {
            "rf_fallback_count": rf_fallback_count,
            "rf_pit_rejected_count": rf_pit_rejected_count,
        }

    basis_map = {
        "EFFR": "fred_dff_pit",
        "DFF": "fred_dff_pit",
        "UST_2Y": "fred_ust_2y_pit",
        "DGS2": "fred_ust_2y_pit",
    }
    basis = basis_map.get(used_series_id.upper(), f"covariate_{used_series_id.lower()}_pit")
    return rf_out, basis, {
        "rf_fallback_count": rf_fallback_count,
        "rf_pit_rejected_count": rf_pit_rejected_count,
    }


def _is_explicit_delisting_pit_visible(
    dl_entry: Mapping[str, Any],
    decision_utc: datetime,
    pit_mode: str,
) -> bool:
    """Return True if a delisting record is visible at `decision_utc` for universe filtering."""
    if not dl_entry.get("from_explicit"):
        return True
    avail_raw = dl_entry.get("available_at")
    if avail_raw is None:
        return True
    avail_utc = _parse_aware_utc(avail_raw)
    if avail_utc is None or avail_utc > decision_utc:
        return False
    ing_raw = dl_entry.get("ingested_at")
    if pit_mode == "live_pit":
        ing_utc = _parse_aware_utc(ing_raw)
        if ing_utc is None or ing_utc > decision_utc:
            return False
    elif ing_raw is not None and _parse_aware_utc(ing_raw) is None:
        return False
    return True


def _resolve_delistings(
    bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]],
    explicit_delistings: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    resolved: dict[str, dict[str, Any]] = {}
    for tk, bars in bars_by_ticker.items():
        for bar in bars:
            dd = bar.get("delisted_date")
            dr = _finite_float(bar.get("delist_return"))
            if dd is not None and dr is not None:
                resolved[tk] = {
                    "delisted_date": _parse_date(dd, "delisted_date"),
                    "delist_return": dr,
                    "from_explicit": False,
                }
    if explicit_delistings:
        for tk, info in explicit_delistings.items():
            clean_tk = str(tk).strip().upper()
            dd = info.get("delisted_date")
            dr = _finite_float(info.get("delist_return"))
            if dd is not None and dr is not None:
                resolved[clean_tk] = {
                    "delisted_date": _parse_date(dd, "delisted_date"),
                    "delist_return": dr,
                    "from_explicit": True,
                    "available_at": info.get("available_at"),
                    "ingested_at": info.get("ingested_at"),
                }
    return resolved


def _persist_backtest_run(
    db_mgr: DuckDBManager,
    *,
    run_row: Mapping[str, Any],
    segments: Sequence[Mapping[str, Any]],
) -> None:
    """Persist run and segments to DuckDB under write lock with strict JSON validation."""
    config_json = _strict_json(run_row["config"])
    summary_json = _strict_json(run_row["summary"])
    equity_json = _strict_json(run_row["equity_curve"])
    trades_json = _strict_json(run_row["trades"])
    regime_history_json = (
        _strict_json(run_row["regime_history"])
        if run_row.get("regime_history") is not None
        else None
    )
    sleeve_weights_history_json = (
        _strict_json(run_row["sleeve_weights_history"])
        if run_row.get("sleeve_weights_history") is not None
        else None
    )
    sleeve_attribution_json = (
        _strict_json(run_row["sleeve_attribution"])
        if run_row.get("sleeve_attribution") is not None
        else None
    )

    validated_segments = [
        (
            run_row["run_id"],
            seg["segment_name"],
            seg.get("start_date"),
            seg.get("end_date"),
            bool(seg["pretraining_contaminated"]),
            _finite_float(seg.get("signal_coverage_ratio")),
            _strict_json(seg["summary"]),
            run_row["created_at"],
        )
        for seg in segments
    ]

    if hasattr(db_mgr, "_init_schema"):
        db_mgr._init_schema()

    with db_mgr._write_lock(), db_mgr._get_connection(read_only=False) as con:
        con.execute("BEGIN TRANSACTION")
        try:
            con.execute("DELETE FROM backtest_run_segments WHERE run_id = ?", [run_row["run_id"]])
            con.execute("DELETE FROM backtest_runs WHERE run_id = ?", [run_row["run_id"]])
            con.execute(
                """
                INSERT INTO backtest_runs (
                    run_id, parent_run_id, sweep_id, fold_id, trial_id,
                    market, currency, strategy_name, run_type, report_tier,
                    status, vintage_id, data_snapshot_sha256, code_version, cost_schedule_version,
                    no_pretraining_contamination, no_oos_parameter_selection, no_survivorship_bias, no_lookahead_verified,
                    trials_tested, capacity_basis, risk_free_basis, config_sha256,
                    config_json, summary_json, equity_curve_json, trades_json,
                    regime_history_json, sleeve_weights_history_json, sleeve_attribution_json,
                    created_at
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?
                )
                """,
                [
                    run_row["run_id"],
                    run_row.get("parent_run_id"),
                    run_row.get("sweep_id"),
                    run_row.get("fold_id"),
                    run_row.get("trial_id"),
                    run_row["market"],
                    run_row["currency"],
                    run_row["strategy_name"],
                    run_row["run_type"],
                    run_row["report_tier"],
                    run_row["status"],
                    run_row.get("vintage_id"),
                    run_row["data_snapshot_sha256"],
                    run_row["code_version"],
                    run_row["cost_schedule_version"],
                    bool(run_row["no_pretraining_contamination"]),
                    bool(run_row["no_oos_parameter_selection"]),
                    bool(run_row["no_survivorship_bias"]),
                    bool(run_row["no_lookahead_verified"]),
                    int(run_row["trials_tested"]),
                    run_row.get("capacity_basis"),
                    run_row.get("risk_free_basis"),
                    run_row["config_sha256"],
                    config_json,
                    summary_json,
                    equity_json,
                    trades_json,
                    regime_history_json,
                    sleeve_weights_history_json,
                    sleeve_attribution_json,
                    run_row["created_at"],
                ],
            )
            for seg_params in validated_segments:
                con.execute(
                    """
                    INSERT INTO backtest_run_segments (
                        run_id, segment_name, start_date, end_date,
                        pretraining_contaminated, signal_coverage_ratio, summary_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    list(seg_params),
                )
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise


def _needs_forecast_store(spec: StrategySpec) -> bool:
    if spec.signal_source == "foundation_model":
        return True
    if spec.signal_source == "multi_sleeve" and spec.sleeves:
        return any(s.sleeve_type == "foundation_model" for s in spec.sleeves)
    return False


def _table_exists(con: Any, table_name: str) -> bool:
    try:
        row = con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'main' AND table_name = ?",
            [table_name],
        ).fetchone()
        return bool(row and row[0] > 0)
    except Exception:
        return False


def _table_columns(con: Any, table_name: str) -> set[str]:
    try:
        rows = con.execute(f"PRAGMA table_info('{table_name}')").fetchall()
        return {str(r[1]).lower() for r in rows}
    except Exception:
        return set()


def _parse_inst_date_val(raw: Any) -> date | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    s = str(raw).strip()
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


def _compute_data_snapshot_sha256(
    *,
    spec: StrategySpec,
    tickers: Sequence[str],
    start_d: date,
    end_d: date,
    resolved_vintage: str | None,
    vintages_seen: Sequence[str],
    bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]],
    all_query_tickers: Sequence[str],
    covariate_store: CovariateStore | None = None,
    forecast_store: ForecastStore | None = None,
    delistings: Mapping[str, Mapping[str, Any]] | None = None,
    sector_map: Mapping[str, str] | None = None,
    db_mgr: DuckDBManager | None = None,
) -> str:
    """Compute deterministic SHA-256 over all PIT inputs consumed by the run."""
    end_decision_utc = market_decision_timestamp(end_d, spec.market).astimezone(timezone.utc)
    digest_items = [
        (
            b["ticker"],
            b["date"].isoformat(),
            b.get("vintage_id"),
            _finite_float(b.get("raw_open")),
            derive_adj_open(b),
            _finite_float(b.get("raw_high")),
            _finite_float(b.get("raw_low")),
            _finite_float(b.get("raw_close")),
            _finite_float(b.get("adj_close")),
            b.get("volume_shares"),
            b.get("open_volume_shares"),
            _finite_float(b.get("split_ratio")),
            _finite_float(b.get("cash_dividend")),
            bool(b.get("suspended", False)),
            _parse_aware_utc(b.get("available_at"))
            or (str(b.get("available_at")) if b.get("available_at") is not None else None),
            _parse_aware_utc(b.get("ingested_at"))
            or (str(b.get("ingested_at")) if b.get("ingested_at") is not None else None),
            _finite_float(b.get("delist_return")),
            b["delisted_date"].isoformat() if isinstance(b.get("delisted_date"), date) else b.get("delisted_date"),
        )
        for tk in sorted(all_query_tickers)
        for b in sorted(bars_by_ticker.get(tk, ()), key=lambda x: x["date"])
    ]

    explicit_delist_digest: list[tuple[str, str | None, float | None]] = []
    if delistings:
        for tk in sorted(delistings.keys()):
            info = delistings[tk]
            dd = info.get("delisted_date")
            dd_iso = _parse_date(dd, "delisted_date").isoformat() if dd is not None else None
            explicit_delist_digest.append((str(tk).strip().upper(), dd_iso, _finite_float(info.get("delist_return"))))

    macro_digest_items: list[tuple[Any, ...]] = []
    if covariate_store is not None and (
        spec.signal_source == "multi_sleeve"
        or spec.use_macro_regime_gate
        or str(spec.risk_free_source or "zero").strip().upper() not in ("ZERO", "CONSTANT")
    ):
        series_ids = [
            "VIX",
            "HYG_IEF_PRICE_RATIO",
            "HYG",
            "IEF",
            "UST_10Y_2Y",
            "UST_10Y",
            "UST_2Y",
            "EFFR",
            "DFF",
            "DGS2",
        ]
        rf_src = str(spec.risk_free_source or "").strip()
        if rf_src and rf_src.upper() not in ("ZERO", "CONSTANT"):
            for alias in _RF_SERIES_ALIASES.get(rf_src.upper(), (rf_src,)):
                if alias not in series_ids:
                    series_ids.append(alias)
        cov_mode = "live_pit" if spec.pit_mode == "live_pit" else "replay"
        try:
            obs_map = covariate_store.get_observations_batch(
                series_ids,
                as_of=end_decision_utc,
                include_revisions=True,
                mode=cov_mode,
            )
        except duckdb.CatalogException:
            obs_map = {}
        for sid in sorted(obs_map.keys()):
            for obs in obs_map[sid]:
                obs_d = obs.observation_date.isoformat() if isinstance(obs.observation_date, date) else str(obs.observation_date)
                macro_digest_items.append(
                    (
                        str(obs.series_id),
                        obs_d,
                        _finite_float(obs.value),
                        _parse_aware_utc(obs.available_at),
                        _parse_aware_utc(obs.ingested_at),
                        str(obs.revision or ""),
                        str(obs.source or ""),
                    )
                )
        macro_digest_items.sort(key=lambda x: (x[0], x[1], str(x[3] or ""), str(x[4] or ""), x[5], x[6]))

    forecast_digest_items: list[tuple[Any, ...]] = []
    if forecast_store is not None and _needs_forecast_store(spec):
        ticker_set = {str(t).strip().upper() for t in tickers if str(t).strip()}
        try:
            fc_rows = forecast_store.query_records(
                as_of=end_decision_utc.isoformat(),
                strict_tz=True,
                market=spec.market,
            )
        except duckdb.CatalogException:
            fc_rows = []
        for entry in fc_rows:
            f = entry.get("forecast")
            if not isinstance(f, Mapping):
                continue
            tk = str(f.get("ticker") or "").strip().upper()
            if ticker_set and tk not in ticker_set:
                continue
            fid = str(entry.get("forecast_id") or f.get("forecast_id") or "")
            forecast_digest_items.append(
                (
                    fid,
                    tk,
                    str(f.get("model_name") or f.get("model") or ""),
                    str(f.get("model_revision") or ""),
                    int(f.get("horizon", 0) or 0),
                    str(f.get("target_date") or ""),
                    str(f.get("issued_at") or ""),
                    _finite_float(f.get("predicted_price", f.get("prediction"))),
                    _finite_float(f.get("current_price", f.get("price_basis_value"))),
                    _parse_aware_utc(entry.get("created_at")),
                )
            )
        forecast_digest_items.sort(key=lambda x: (x[1], x[5], x[0]))

    need_inst = spec.market == "TW" and (
        (spec.signal_source == "factor_composite" and spec.inst_weight > 0.0)
        or (
            spec.signal_source == "multi_sleeve"
            and any(s.sleeve_type == "institutional_flow" for s in (spec.sleeves or ()))
        )
    )
    need_fundamentals = (
        spec.signal_source == "factor_composite"
        and spec.use_sec_mops_fundamentals
        and spec.fundamental_weight > 0.0
    ) or (
        spec.signal_source == "multi_sleeve"
        and any(s.sleeve_type == "fundamental_pit" for s in (spec.sleeves or ()))
    )
    need_black_swans = bool(spec.use_black_swan_filter)

    inst_digest_items: list[tuple[Any, ...]] = []
    fundamental_digest_items: list[tuple[Any, ...]] = []
    black_swan_digest_items: list[tuple[Any, ...]] = []
    clean_digest_tickers = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    if (
        (need_inst or need_fundamentals or need_black_swans)
        and clean_digest_tickers
        and db_mgr is not None
        and getattr(db_mgr, "enabled", True)
        and hasattr(db_mgr, "_get_connection")
    ):
        try:
            with db_mgr._get_connection(read_only=True) as con:
                tk_ph = ",".join("?" for _ in clean_digest_tickers)
                if need_inst and _table_exists(con, "tw_institutional_daily"):
                    cols = _table_columns(con, "tw_institutional_daily")
                    avail_col = "available_at" if "available_at" in cols else "NULL AS available_at"
                    ingest_col = "ingested_at" if "ingested_at" in cols else "NULL AS ingested_at"
                    raw_codes = sorted({tk.split(".")[0] for tk in clean_digest_tickers})
                    rc_ph = ",".join("?" for _ in raw_codes)
                    inst_rows = con.execute(
                        f"""
                        SELECT date, ticker, raw_code, total_net, created_at, {avail_col}, {ingest_col}
                        FROM tw_institutional_daily
                        WHERE UPPER(ticker) IN ({tk_ph}) OR UPPER(raw_code) IN ({rc_ph})
                        """,
                        [*clean_digest_tickers, *raw_codes],
                    ).fetchall()
                    for r_date, r_tk, r_code, r_net, r_created, r_avail, r_ingest in inst_rows:
                        inst_d = _parse_inst_date_val(r_date)
                        if inst_d is None or inst_d > end_d:
                            continue
                        avail_utc = _parse_aware_utc(r_avail) if r_avail is not None else None
                        if r_avail is not None and (avail_utc is None or avail_utc > end_decision_utc):
                            continue
                        ingest_utc = _parse_aware_utc(r_ingest) if r_ingest is not None else None
                        if r_ingest is not None and ingest_utc is None:
                            continue
                        created_utc = _parse_aware_utc(r_created) if r_created is not None else None
                        if spec.pit_mode == "live_pit":
                            eff_ing = ingest_utc or created_utc
                            if eff_ing is None or eff_ing > end_decision_utc:
                                continue
                        inst_digest_items.append(
                            (
                                inst_d.isoformat(),
                                str(r_tk or "").strip().upper(),
                                str(r_code or "").strip().upper(),
                                _finite_float(r_net),
                                avail_utc or (str(r_avail) if r_avail is not None else None),
                                ingest_utc or (str(r_ingest) if r_ingest is not None else None),
                                created_utc or (str(r_created) if r_created is not None else None),
                            )
                        )
                    inst_digest_items.sort(
                        key=lambda x: (x[0], x[1], x[2], str(x[4] or ""), str(x[5] or ""), str(x[6] or ""))
                    )

                if need_fundamentals:
                    if spec.market == "US" and _table_exists(con, "sec_edgar_pit_facts"):
                        f_where = [f"UPPER(ticker) IN ({tk_ph})", "available_at <= ?"]
                        f_params: list[Any] = [*clean_digest_tickers, end_decision_utc]
                        if spec.pit_mode == "live_pit":
                            f_where.append("ingested_at <= ?")
                            f_params.append(end_decision_utc)
                        f_rows = con.execute(
                            f"""
                            SELECT ticker, cik, concept, fiscal_period, form, unit, value,
                                   filed_date, available_at, ingested_at, accession_no
                            FROM sec_edgar_pit_facts
                            WHERE {' AND '.join(f_where)}
                            ORDER BY ticker, concept, fiscal_period, unit, accession_no
                            """,
                            f_params,
                        ).fetchall()
                        for r in f_rows:
                            fundamental_digest_items.append(
                                (
                                    str(r[0]).strip().upper(),
                                    str(r[1]),
                                    str(r[2]),
                                    str(r[3]),
                                    str(r[4]),
                                    str(r[5]),
                                    _finite_float(r[6]),
                                    r[7].isoformat() if isinstance(r[7], date) else str(r[7]),
                                    _parse_aware_utc(r[8]) or str(r[8]),
                                    _parse_aware_utc(r[9]) or str(r[9]),
                                    str(r[10]),
                                )
                            )
                    elif spec.market != "US" and _table_exists(con, "mops_pit_revenue"):
                        f_where = [f"UPPER(ticker) IN ({tk_ph})", "available_at <= ?"]
                        f_params = [*clean_digest_tickers, end_decision_utc]
                        if spec.pit_mode == "live_pit":
                            f_where.append("ingested_at <= ?")
                            f_params.append(end_decision_utc)
                        f_rows = con.execute(
                            f"""
                            SELECT ticker, revenue_ym, revenue, yoy_pct, published_date,
                                   available_at, ingested_at, revision_seq
                            FROM mops_pit_revenue
                            WHERE {' AND '.join(f_where)}
                            ORDER BY ticker, revenue_ym, revision_seq
                            """,
                            f_params,
                        ).fetchall()
                        for r in f_rows:
                            fundamental_digest_items.append(
                                (
                                    str(r[0]).strip().upper(),
                                    str(r[1]),
                                    _finite_float(r[2]),
                                    _finite_float(r[3]),
                                    r[4].isoformat() if isinstance(r[4], date) else str(r[4]),
                                    _parse_aware_utc(r[5]) or str(r[5]),
                                    _parse_aware_utc(r[6]) or str(r[6]),
                                    int(r[7]),
                                )
                            )

                if need_black_swans:
                    bs_start_utc = market_decision_timestamp(
                        start_d - timedelta(days=spec.black_swan_lookback_days + 30),
                        spec.market,
                    ).astimezone(timezone.utc)
                    if spec.market == "US" and _table_exists(con, "sec_edgar_pit_events"):
                        b_where = [
                            f"UPPER(ticker) IN ({tk_ph})",
                            "available_at <= ?",
                            "available_at >= ?",
                        ]
                        b_params: list[Any] = [*clean_digest_tickers, end_decision_utc, bs_start_utc]
                        if spec.pit_mode == "live_pit":
                            b_where.append("ingested_at <= ?")
                            b_params.append(end_decision_utc)
                        b_rows = con.execute(
                            f"""
                            SELECT ticker, cik, accession_no, form, item_code,
                                   acceptance_ts_utc, available_at, ingested_at, is_black_swan
                            FROM sec_edgar_pit_events
                            WHERE {' AND '.join(b_where)}
                            ORDER BY ticker, accession_no, item_code
                            """,
                            b_params,
                        ).fetchall()
                        for r in b_rows:
                            black_swan_digest_items.append(
                                (
                                    str(r[0]).strip().upper(),
                                    str(r[1]),
                                    str(r[2]),
                                    str(r[3]),
                                    str(r[4]),
                                    _parse_aware_utc(r[5]) or str(r[5]),
                                    _parse_aware_utc(r[6]) or str(r[6]),
                                    _parse_aware_utc(r[7]) or str(r[7]),
                                    bool(r[8]),
                                )
                            )
                    elif spec.market != "US" and _table_exists(con, "mops_pit_events"):
                        b_where = [
                            f"UPPER(ticker) IN ({tk_ph})",
                            "available_at <= ?",
                            "available_at >= ?",
                        ]
                        b_params = [*clean_digest_tickers, end_decision_utc, bs_start_utc]
                        if spec.pit_mode == "live_pit":
                            b_where.append("ingested_at <= ?")
                            b_params.append(end_decision_utc)
                        b_rows = con.execute(
                            f"""
                            SELECT ticker, event_id, revision_seq, clause_code, headline,
                                   available_at, ingested_at, is_black_swan
                            FROM mops_pit_events
                            WHERE {' AND '.join(b_where)}
                            ORDER BY ticker, event_id, revision_seq
                            """,
                            b_params,
                        ).fetchall()
                        for r in b_rows:
                            black_swan_digest_items.append(
                                (
                                    str(r[0]).strip().upper(),
                                    str(r[1]),
                                    int(r[2]),
                                    str(r[3]),
                                    str(r[4]),
                                    _parse_aware_utc(r[5]) or str(r[5]),
                                    _parse_aware_utc(r[6]) or str(r[6]),
                                    bool(r[7]),
                                )
                            )
        except Exception:
            pass

    payload: dict[str, Any] = {
        "market": spec.market,
        "currency": spec.currency,
        "pit_mode": spec.pit_mode,
        "vintage_id": resolved_vintage,
        "vintages_seen": sorted(vintages_seen),
        "tickers": list(tickers),
        "benchmark_ticker": spec.benchmark_ticker,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "bar_count": len(digest_items),
        "digest": digest_items,
    }
    if explicit_delist_digest:
        payload["explicit_delistings"] = explicit_delist_digest
    if macro_digest_items:
        payload["macro_observations"] = macro_digest_items
    if forecast_digest_items:
        payload["forecast_records"] = forecast_digest_items
    if inst_digest_items:
        payload["institutional_flow"] = inst_digest_items
    if fundamental_digest_items:
        payload["fundamentals"] = fundamental_digest_items
    if black_swan_digest_items:
        payload["black_swan_events"] = black_swan_digest_items
    if sector_map is not None:
        payload["sector_map_sha256"] = compute_canonical_sha256(sector_map)
    if spec.signal_source == "multi_sleeve":
        payload["multi_sleeve_manifest"] = {
            "sleeves": [s.to_dict() for s in (spec.sleeves or ())],
            "regime_allocator": spec.regime_allocator.to_dict() if spec.regime_allocator is not None else None,
        }
    return compute_canonical_sha256(payload)


def _load_market_data_bundle(
    spec: StrategySpec,
    tickers: Sequence[str],
    start_d: date,
    end_d: date,
    db_mgr: DuckDBManager,
    extra_lookback_days: int = 0,
    *,
    covariate_store: CovariateStore | None = None,
    forecast_store: ForecastStore | None = None,
    sector_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load dual-track bars once for single runs, walk-forward folds, or sweeps."""
    sleeve_max_lb = 0
    if spec.sleeves:
        for sl in spec.sleeves:
            params = sl.params or {}
            for k in ("momentum_lookback_days", "lookback_days", "ma_trend_window", "ma_window", "vol_window", "window"):
                v = params.get(k)
                if isinstance(v, int) and not isinstance(v, bool):
                    sleeve_max_lb = max(sleeve_max_lb, v)
    bm_win = spec.regime_allocator.benchmark_ma_window if spec.regime_allocator is not None else 0
    need_beta_lookback = ("beta" in spec.neutralization_mode) or any(
        "beta" in s.neutralization_mode for s in (spec.sleeves or ())
    )
    lookback_bars = max(
        spec.cov_lookback_days,
        spec.momentum_lookback_days,
        spec.ma_trend_window,
        spec.vol_window,
        spec.atr_window,
        sleeve_max_lb,
        bm_win,
        62 if need_beta_lookback else 20,
        20,
    )
    query_start_d = start_d - timedelta(days=lookback_bars * 3 + 45 + extra_lookback_days)
    all_query_tickers = list(dict.fromkeys([*tickers, spec.benchmark_ticker]))
    end_decision_utc = market_decision_timestamp(end_d, spec.market).astimezone(timezone.utc)

    # Lock a single consistent vintage_id BEFORE querying backtest_daily_bars
    if spec.pit_mode == "replay_vintage_id":
        locked_vintage = str(spec.vintage_id).strip() if spec.vintage_id is not None else ""
        if not locked_vintage:
            raise ValueError("explicit vintage_id is required in replay_vintage_id mode")
    else:
        if spec.vintage_id is not None and str(spec.vintage_id).strip():
            locked_vintage = str(spec.vintage_id).strip()
        elif hasattr(db_mgr, "resolve_visible_vintage"):
            try:
                locked_vintage = db_mgr.resolve_visible_vintage(
                    spec.market, end_decision_utc, mode="live_pit"
                )
            except duckdb.CatalogException:
                locked_vintage = None
        else:
            locked_vintage = None

    if spec.pit_mode == "live_pit" and not locked_vintage:
        raw_rows = []
    else:
        raw_rows = db_mgr.query_backtest_daily_bars(
            market=spec.market,
            tickers=all_query_tickers,
            start_date=query_start_d,
            end_date=end_d,
            decision_at=end_decision_utc,
            mode=spec.pit_mode,
            vintage_id=locked_vintage,
        )

    bars_by_ticker: dict[str, list[dict[str, Any]]] = {tk: [] for tk in all_query_tickers}
    vintages_seen: set[str] = set()
    for row in raw_rows:
        if str(row.get("market") or "").upper() != spec.market:
            raise ValueError(f"cross-market bar detected: {row.get('market')} != {spec.market}")
        if str(row.get("currency") or "").upper() != spec.currency:
            raise ValueError(f"cross-currency bar detected: {row.get('currency')} != {spec.currency}")
        tk = str(row["ticker"]).upper()
        bars_by_ticker.setdefault(tk, []).append(row)
        if row.get("vintage_id"):
            vintages_seen.add(str(row["vintage_id"]))

    if len(vintages_seen) > 1:
        raise ValueError(f"mixed vintages detected in backtest bundle: {sorted(vintages_seen)}")
    if locked_vintage and vintages_seen and vintages_seen != {locked_vintage}:
        raise ValueError(f"vintage mismatch in backtest bundle: expected {locked_vintage!r}, got {sorted(vintages_seen)}")

    universe_window_dates: set[date] = set()
    for tk in tickers:
        for b in bars_by_ticker.get(tk, ()):
            if start_d <= b["date"] <= end_d:
                universe_window_dates.add(b["date"])

    if universe_window_dates:
        min_d = min(universe_window_dates)
        max_d = max(universe_window_dates)
        cal_days: set[date] = set()
        cur = min_d
        while cur <= max_d:
            if MarketCalendar.is_trading_day(cur, market_or_ticker=spec.market):
                cal_days.add(cur)
            cur += timedelta(days=1)
        sessions = sorted(universe_window_dates | cal_days)
    else:
        sessions = []

    resolved_vintage = locked_vintage or (sorted(vintages_seen)[-1] if len(vintages_seen) == 1 else None)
    data_snapshot_sha256 = _compute_data_snapshot_sha256(
        spec=spec,
        tickers=tickers,
        start_d=start_d,
        end_d=end_d,
        resolved_vintage=resolved_vintage,
        vintages_seen=sorted(vintages_seen),
        bars_by_ticker=bars_by_ticker,
        all_query_tickers=all_query_tickers,
        covariate_store=covariate_store,
        forecast_store=forecast_store,
        sector_map=sector_map,
        db_mgr=db_mgr,
    )

    return {
        "bars_by_ticker": bars_by_ticker,
        "sessions": sessions,
        "vintages_seen": sorted(vintages_seen),
        "resolved_vintage": resolved_vintage,
        "data_snapshot_sha256": data_snapshot_sha256,
    }


def _compute_metrics_with_aligned_benchmark(
    *,
    portfolio_returns: Sequence[float],
    session_dates: Sequence[date],
    bench_returns: Sequence[float | None] | None,
    risk_free_returns: Sequence[float],
    risk_free_basis: str,
    max_holding_days: int,
) -> dict[str, Any]:
    if bench_returns is None or not portfolio_returns:
        return compute_four_pillar_metrics(
            portfolio_returns,
            session_dates=session_dates,
            benchmark_returns=None,
            risk_free_returns=risk_free_returns,
            risk_free_basis=risk_free_basis,
            max_holding_days=max_holding_days,
        )

    aligned_idx = [
        i for i, r in enumerate(bench_returns)
        if r is not None and math.isfinite(float(r))
    ]
    if len(aligned_idx) == len(portfolio_returns):
        return compute_four_pillar_metrics(
            portfolio_returns,
            session_dates=session_dates,
            benchmark_returns=[float(r) for r in bench_returns],  # type: ignore[arg-type]
            risk_free_returns=risk_free_returns,
            risk_free_basis=risk_free_basis,
            max_holding_days=max_holding_days,
        )

    metrics = compute_four_pillar_metrics(
        portfolio_returns,
        session_dates=session_dates,
        benchmark_returns=None,
        risk_free_returns=risk_free_returns,
        risk_free_basis=risk_free_basis,
        max_holding_days=max_holding_days,
    )
    if len(aligned_idx) >= 30:
        capm = compute_capm_hac(
            portfolio_returns=[portfolio_returns[i] for i in aligned_idx],
            benchmark_returns=[float(bench_returns[i]) for i in aligned_idx],  # type: ignore[arg-type]
            risk_free_returns=[risk_free_returns[i] for i in aligned_idx],
            max_holding_days=max_holding_days,
            risk_free_basis=risk_free_basis,
        )
        metrics.update(
            {
                "benchmark_status": capm["status"],
                "capm_status": capm["status"],
                "benchmark_unavailable": capm["status"] != "ok",
                "benchmark_return": capm["benchmark_return"],
                "excess_return": capm["excess_return"],
                "capm_alpha_daily": capm["capm_alpha_daily"],
                "capm_alpha_annualized": capm["capm_alpha_annualized"],
                "capm_alpha_compounded": capm["capm_alpha_compounded"],
                "beta": capm["beta"],
                "alpha_se_hac": capm["alpha_se_hac"],
                "alpha_t_stat_hac": capm["alpha_t_stat_hac"],
                "alpha_p_value_hac": capm["alpha_p_value_hac"],
                "hac_lags_used": capm["hac_lags_used"],
                "information_ratio": capm["information_ratio"],
            }
        )
    return metrics


def _is_split_already_backward_adjusted(
    prev_bar: Mapping[str, Any] | None,
    cur_bar: Mapping[str, Any] | None,
    split_ratio: float,
) -> bool:
    if not prev_bar or not cur_bar:
        return False
    cur_raw = _finite_float(cur_bar.get("raw_close"))
    prev_raw = _finite_float(prev_bar.get("raw_close"))
    cur_adj = _finite_float(cur_bar.get("adj_close"))
    prev_adj = _finite_float(prev_bar.get("adj_close"))
    c_div = _finite_float(cur_bar.get("cash_dividend")) or 0.0
    if (
        cur_raw is None or cur_raw <= 0.0
        or prev_raw is None or prev_raw <= 0.0
        or cur_adj is None or cur_adj <= 0.0
        or prev_adj is None or prev_adj <= 0.0
    ):
        return False
    implied_total_ret = ((cur_raw + c_div) * split_ratio) / prev_raw
    adj_ret = cur_adj / prev_adj
    return abs(adj_ret - implied_total_ret) <= abs(adj_ret * split_ratio - implied_total_ret)


def _build_segments_for_run(
    *,
    spec: StrategySpec,
    sessions: Sequence[date],
    signal_dates: Sequence[date],
    portfolio_returns: Sequence[float],
    benchmark_returns: Sequence[float | None] | None,
    risk_free_returns: Sequence[float],
    risk_free_basis: str,
    signal_coverages: Sequence[float],
    session_contaminated_flags: Sequence[bool] | None = None,
) -> list[dict[str, Any]]:
    if not sessions:
        return []

    if spec.signal_source == "multi_sleeve":
        flags = list(session_contaminated_flags) if session_contaminated_flags is not None else [False] * len(sessions)
        pre_idx = [idx for idx, flag in enumerate(flags) if flag]
        post_idx = [idx for idx, flag in enumerate(flags) if not flag]
        if not pre_idx:
            metrics = _compute_metrics_with_aligned_benchmark(
                portfolio_returns=portfolio_returns,
                session_dates=sessions,
                bench_returns=benchmark_returns,
                risk_free_returns=risk_free_returns,
                risk_free_basis=risk_free_basis,
                max_holding_days=max(1, spec.max_holding_days),
            )
            cov_avg = float(sum(signal_coverages) / len(signal_coverages)) if signal_coverages else 0.0
            return [
                {
                    "segment_name": "full_sample",
                    "start_date": sessions[0].isoformat(),
                    "end_date": sessions[-1].isoformat(),
                    "pretraining_contaminated": False,
                    "signal_coverage_ratio": cov_avg,
                    "summary": {**metrics, "signal_coverage_ratio": cov_avg},
                }
            ]
    elif spec.signal_source != "foundation_model":
        metrics = _compute_metrics_with_aligned_benchmark(
            portfolio_returns=portfolio_returns,
            session_dates=sessions,
            bench_returns=benchmark_returns,
            risk_free_returns=risk_free_returns,
            risk_free_basis=risk_free_basis,
            max_holding_days=max(1, spec.max_holding_days),
        )
        cov_avg = float(sum(signal_coverages) / len(signal_coverages)) if signal_coverages else 0.0
        return [
            {
                "segment_name": "full_sample",
                "start_date": sessions[0].isoformat(),
                "end_date": sessions[-1].isoformat(),
                "pretraining_contaminated": False,
                "signal_coverage_ratio": cov_avg,
                "summary": {**metrics, "signal_coverage_ratio": cov_avg},
            }
        ]
    else:
        pre_idx = []
        post_idx = []
        for idx, sig_d in enumerate(signal_dates):
            if is_pretraining_contaminated(sig_d, spec.model_weight_cutoff_date):
                pre_idx.append(idx)
            else:
                post_idx.append(idx)

    segments: list[dict[str, Any]] = []
    for seg_name, indices, contaminated in (
        ("pre_cutoff_contaminated", pre_idx, True),
        ("post_cutoff_clean", post_idx, False),
    ):
        if not indices:
            continue
        seg_dates = [sessions[i] for i in indices]
        seg_p = [portfolio_returns[i] for i in indices]
        seg_rf = [risk_free_returns[i] for i in indices]
        seg_b = [benchmark_returns[i] for i in indices] if benchmark_returns is not None else None
        seg_covs = [signal_coverages[i] for i in indices if i < len(signal_coverages)]
        seg_cov = float(sum(seg_covs) / len(seg_covs)) if seg_covs else 0.0

        seg_metrics = _compute_metrics_with_aligned_benchmark(
            portfolio_returns=seg_p,
            session_dates=seg_dates,
            bench_returns=seg_b,
            risk_free_returns=seg_rf,
            risk_free_basis=risk_free_basis,
            max_holding_days=max(1, spec.max_holding_days),
        )
        segments.append(
            {
                "segment_name": seg_name,
                "start_date": seg_dates[0].isoformat(),
                "end_date": seg_dates[-1].isoformat(),
                "pretraining_contaminated": contaminated,
                "signal_coverage_ratio": seg_cov,
                "summary": {**seg_metrics, "signal_coverage_ratio": seg_cov},
            }
        )
    return segments


def _settle_historical_sleeve_signals(
    *,
    spec: StrategySpec,
    t_idx: int,
    session_t: date,
    decision_utc: datetime,
    eval_dates: Sequence[date],
    past_sleeve_signals: Mapping[tuple[str, int], Mapping[str, Any]],
    settled_keys: set[tuple[str, int]],
    settled_sleeve_ic_history: dict[str, list[tuple[int, float, bool]]],
    settled_ic_by_session_and_sleeve: dict[int, dict[str, float | None]],
    pre_bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]],
    raw_pre_map: Mapping[str, Sequence[Mapping[str, Any]]],
    bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]],
    delisting_map: Mapping[str, Mapping[str, Any]],
    db_mgr: DuckDBManager,
    session_vintage: str | None,
) -> bool:
    """Evaluate settled historical sleeve signals (`s + H <= t`) strictly PIT-as-of `decision_utc`."""
    due_keys = sorted(
        (
            (s_idx, sid)
            for (sid, s_idx), entry in past_sleeve_signals.items()
            if (sid, s_idx) not in settled_keys and s_idx + int(entry["eval_horizon"]) <= t_idx
        ),
        key=lambda item: (item[0], item[1]),
    )
    if not due_keys:
        return True

    settlement_lookahead_verified = True

    tk_map_cache: dict[str, dict[date, dict[str, Any]]] = {}

    def _get_tk_bar_map(tk: str) -> dict[date, dict[str, Any]]:
        cached = tk_map_cache.get(tk)
        if cached is not None:
            return cached
        if tk in pre_bars_by_ticker:
            bars = pre_bars_by_ticker[tk]
        elif spec.pit_mode == "live_pit":
            if session_vintage:
                raw_rows = db_mgr.query_backtest_daily_bars(
                    market=spec.market,
                    tickers=[tk],
                    start_date=eval_dates[0] - timedelta(days=365),
                    end_date=eval_dates[t_idx],
                    decision_at=decision_utc,
                    mode="live_pit",
                    vintage_id=session_vintage,
                )
            else:
                raw_rows = []
            bars = _enrich_pre_decision_bars(
                raw_rows,
                session_t,
                decision_utc,
                pit_mode=spec.pit_mode,
                stats=None,
            )
        else:
            src_bars = raw_pre_map.get(tk) if tk in raw_pre_map else bars_by_ticker.get(tk, ())
            bars = _enrich_pre_decision_bars(
                src_bars,
                session_t,
                decision_utc,
                pit_mode=spec.pit_mode,
                stats=None,
            )
        tk_map = {b["date"]: b for b in bars}
        tk_map_cache[tk] = tk_map
        return tk_map

    def _get_pit_delisting_info(tk: str, tk_map: Mapping[date, Mapping[str, Any]]) -> dict[str, Any] | None:
        cutoff_d = eval_dates[t_idx]
        bar_delist: dict[str, Any] | None = None
        for d_bar in sorted(tk_map.keys()):
            b = tk_map[d_bar]
            dd_raw = b.get("delisted_date")
            dr_val = _finite_float(b.get("delist_return"))
            if dd_raw is None or dr_val is None:
                continue
            dd_d = _parse_date(dd_raw, "delisted_date")
            if dd_d > cutoff_d:
                continue
            avail_utc = _parse_aware_utc(b.get("available_at"))
            if avail_utc is None or avail_utc > decision_utc:
                continue
            if spec.pit_mode == "live_pit":
                ing_utc = _parse_aware_utc(b.get("ingested_at"))
                if ing_utc is None or ing_utc > decision_utc:
                    continue
            elif b.get("ingested_at") is not None and _parse_aware_utc(b.get("ingested_at")) is None:
                continue
            bar_delist = {
                "delisted_date": dd_d,
                "delist_return": float(dr_val),
                "ingested_at": b.get("ingested_at"),
            }
        if bar_delist is not None:
            return bar_delist

        explicit_info = delisting_map.get(tk)
        if explicit_info is not None and explicit_info.get("from_explicit"):
            dd_d = explicit_info["delisted_date"]
            if dd_d <= cutoff_d:
                avail_utc = _parse_aware_utc(explicit_info.get("available_at"))
                if avail_utc is None or avail_utc > decision_utc:
                    return None
                ing_raw = explicit_info.get("ingested_at")
                if spec.pit_mode == "live_pit":
                    ing_utc = _parse_aware_utc(ing_raw)
                    if ing_utc is None or ing_utc > decision_utc:
                        return None
                elif ing_raw is not None and _parse_aware_utc(ing_raw) is None:
                    return None
                return explicit_info
        return None

    rolling_window = (
        int(spec.regime_allocator.rolling_window_sessions)
        if spec.regime_allocator is not None
        else RegimeAllocatorSpec().rolling_window_sessions
    )

    for s_idx, sid in due_keys:
        entry = past_sleeve_signals[(sid, s_idx)]
        h = int(entry["eval_horizon"])
        d_s = eval_dates[s_idx]
        d_entry = eval_dates[s_idx + 1]
        d_exit = eval_dates[s_idx + h]
        scores_s: Mapping[str, float] = entry["scores"]
        was_contaminated = bool(entry["is_contaminated"])
        outside_rolling_window = (s_idx + h) <= (t_idx - rolling_window)

        xs: list[float] = []
        ys: list[float] = []
        missing_entry_or_exit = False
        any_exit_bar_visible = False
        for tk in sorted(scores_s.keys()):
            sc = _finite_float(scores_s[tk])
            if sc is None:
                continue
            tk_map = _get_tk_bar_map(tk)
            delist_info = _get_pit_delisting_info(tk, tk_map)
            is_delist_in_window = (
                delist_info is not None and d_s < delist_info["delisted_date"] <= d_exit
            )
            if is_delist_in_window and delist_info is not None:
                ing_dl = _parse_aware_utc(delist_info.get("ingested_at"))
                if ing_dl is not None and ing_dl > decision_utc:
                    settlement_lookahead_verified = False
            bar_exit = tk_map.get(d_exit)
            if bar_exit is not None or is_delist_in_window:
                any_exit_bar_visible = True

            bar_entry = tk_map.get(d_entry)
            if bar_entry is None:
                if not (is_delist_in_window and delist_info["delisted_date"] <= d_entry):
                    missing_entry_or_exit = True
                continue
            ing_entry = _parse_aware_utc(bar_entry.get("ingested_at"))
            if ing_entry is not None and ing_entry > decision_utc:
                settlement_lookahead_verified = False
            if bar_entry.get("suspended"):
                continue
            adj_open_entry = derive_adj_open(bar_entry)
            if adj_open_entry is None or adj_open_entry <= 0.0:
                continue

            if is_delist_in_window and delist_info is not None:
                delist_d = delist_info["delisted_date"]
                if delist_d <= d_entry:
                    continue
                last_adj: float | None = None
                last_cand_bar: Mapping[str, Any] | None = None
                for d_cand in sorted((d for d in tk_map if d_entry <= d < delist_d), reverse=True):
                    b_cand = tk_map[d_cand]
                    if b_cand.get("suspended"):
                        continue
                    ac = _finite_float(b_cand.get("adj_close"))
                    if ac is not None and ac > 0.0:
                        last_adj = ac
                        last_cand_bar = b_cand
                        break
                if last_adj is None or last_cand_bar is None:
                    missing_entry_or_exit = True
                    continue
                ing_cand = _parse_aware_utc(last_cand_bar.get("ingested_at"))
                if ing_cand is not None and ing_cand > decision_utc:
                    settlement_lookahead_verified = False
                ret = (last_adj * (1.0 + float(delist_info["delist_return"])) / adj_open_entry) - 1.0
            else:
                if bar_exit is None:
                    missing_entry_or_exit = True
                    continue
                ing_exit = _parse_aware_utc(bar_exit.get("ingested_at"))
                if ing_exit is not None and ing_exit > decision_utc:
                    settlement_lookahead_verified = False
                if bar_exit.get("suspended"):
                    continue
                adj_close_exit = _finite_float(bar_exit.get("adj_close"))
                if adj_close_exit is None or adj_close_exit <= 0.0:
                    continue
                ret = (adj_close_exit / adj_open_entry) - 1.0

            if math.isfinite(ret):
                xs.append(sc)
                ys.append(float(ret))

        ic_val = spearman_rank_ic(xs, ys)
        if ic_val is not None:
            if (not missing_entry_or_exit) or outside_rolling_window:
                settled_keys.add((sid, s_idx))
            settled_ic_by_session_and_sleeve.setdefault(s_idx, {})[sid] = ic_val
            hist_list = settled_sleeve_ic_history.setdefault(sid, [])
            new_rec = (s_idx, float(ic_val), was_contaminated)
            for idx_hist, rec in enumerate(hist_list):
                if rec[0] == s_idx:
                    hist_list[idx_hist] = new_rec
                    break
            else:
                hist_list.append(new_rec)
        elif (not missing_entry_or_exit and (any_exit_bar_visible or not scores_s)) or outside_rolling_window:
            settled_keys.add((sid, s_idx))
            settled_ic_by_session_and_sleeve.setdefault(s_idx, {})[sid] = None
            hist_list = settled_sleeve_ic_history.get(sid)
            if hist_list:
                settled_sleeve_ic_history[sid] = [rec for rec in hist_list if rec[0] != s_idx]

    return settlement_lookahead_verified


def _compute_sleeve_attribution(
    *,
    spec: StrategySpec,
    sleeve_ids: Sequence[str],
    raw_sessions: Sequence[date],
    pre_window_dates: Sequence[date],
    metric_indices: Sequence[int],
    metric_sessions: Sequence[date],
    metric_returns: Sequence[float],
    metric_rf: Sequence[float],
    metric_bench: Sequence[float | None],
    metric_sig_dates: Sequence[date],
    eval_date_to_idx: Mapping[date, int],
    settled_ic_by_session_and_sleeve: Mapping[int, Mapping[str, float | None]],
    decision_made_for_exec: Sequence[bool],
    decision_regime_for_exec: Sequence[str],
    decision_weights_for_exec: Sequence[Mapping[str, float]],
    decision_sleeve_scores_for_exec: Sequence[Mapping[str, Mapping[str, float]]],
    decision_black_swans_for_exec: Sequence[set[str]],
    bar_lookup: Mapping[str, Mapping[date, Mapping[str, Any]]],
    delisting_map: Mapping[str, Mapping[str, Any]],
    initial_cash: float,
    equity_curve: Sequence[Mapping[str, Any]],
    net_return: float | None,
    total_commission: float,
    total_tax: float,
    total_slippage_cost: float,
    total_traded_notional: float,
    ticker_realized_pnl: Mapping[str, float],
    ticker_dividends: Mapping[str, float],
    positions: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Build multi-sleeve Gross/Cost/PnL attribution, regime breakdown, and rolling decay windows."""
    total_cost = float(total_commission + total_tax + total_slippage_cost)
    cost_drag = float(total_cost / initial_cash)
    net_ret_val = float(net_return) if net_return is not None and math.isfinite(float(net_return)) else 0.0
    gross_return = float(net_ret_val + cost_drag)
    avg_eq = float(np.mean([float(pt["equity"]) for pt in equity_curve])) if equity_curve else float(initial_cash)
    turnover = float((0.5 * total_traded_notional) / avg_eq) if avg_eq > 0.0 else 0.0

    all_pnl_tickers = sorted(
        set(ticker_realized_pnl.keys()) | set(ticker_dividends.keys()) | set(positions.keys())
    )
    ticker_entries: list[dict[str, Any]] = []
    for tk in all_pnl_tickers:
        pos = positions.get(tk)
        unrealized = (
            float(pos.get("quantity") or 0.0) * float(pos.get("last_price") or 0.0)
            - float(pos.get("total_cost") or 0.0)
            if pos is not None
            else 0.0
        )
        pnl = float(ticker_realized_pnl.get(tk, 0.0) + ticker_dividends.get(tk, 0.0) + unrealized)
        ticker_entries.append(
            {
                "ticker": tk,
                "pnl": pnl,
                "return_contribution": float(pnl / initial_cash),
            }
        )
    top_5 = sorted(ticker_entries, key=lambda r: (-r["pnl"], r["ticker"]))[:5]
    bottom_5 = sorted(ticker_entries, key=lambda r: (r["pnl"], r["ticker"]))[:5]

    sleeve_proxy_returns: dict[str, list[float]] = {sid: [] for sid in sleeve_ids}
    prev_sleeve_top_tks: dict[str, set[str]] = {sid: set() for sid in sleeve_ids}
    for idx, session_t in enumerate(raw_sessions):
        prev_s: date | None = (
            raw_sessions[idx - 1]
            if idx > 0
            else (pre_window_dates[-1] if pre_window_dates else None)
        )
        for sid in sleeve_ids:
            if not decision_made_for_exec[idx]:
                sleeve_proxy_returns[sid].append(0.0)
                continue
            prior_top = prev_sleeve_top_tks[sid]
            scores_map = decision_sleeve_scores_for_exec[idx].get(sid, {})
            bs_set = decision_black_swans_for_exec[idx]
            eligible_tks = [
                tk for tk in scores_map if not spec.use_black_swan_filter or tk not in bs_set
            ]
            top_tks = (
                sorted(eligible_tks, key=lambda tk: (-float(scores_map[tk]), tk))[: spec.top_k]
                if scores_map
                else []
            )
            top_tks_set = set(top_tks)
            valid_rets: list[float] = []
            for tk in sorted(prior_top):
                if tk in top_tks_set:
                    continue
                delist_info = delisting_map.get(tk)
                if delist_info is not None and delist_info["delisted_date"] == session_t:
                    valid_rets.append(float(delist_info["delist_return"]))
            for tk in top_tks:
                delist_info = delisting_map.get(tk)
                if delist_info is not None and delist_info["delisted_date"] == session_t:
                    if tk in prior_top:
                        valid_rets.append(float(delist_info["delist_return"]))
                    continue
                b_t = bar_lookup.get(tk, {}).get(session_t)
                if b_t is None or b_t.get("suspended"):
                    continue
                ac_t = _finite_float(b_t.get("adj_close"))
                if ac_t is None or ac_t <= 0.0:
                    continue
                if tk in prior_top:
                    if prev_s is None:
                        continue
                    b_prev = bar_lookup.get(tk, {}).get(prev_s)
                    if b_prev is None or b_prev.get("suspended"):
                        continue
                    ac_prev = _finite_float(b_prev.get("adj_close"))
                    if ac_prev is not None and ac_prev > 0.0:
                        valid_rets.append(float((ac_t / ac_prev) - 1.0))
                else:
                    ao_t = derive_adj_open(b_t)
                    if ao_t is not None and ao_t > 0.0:
                        valid_rets.append(float((ac_t / ao_t) - 1.0))
            prev_sleeve_top_tks[sid] = {
                tk
                for tk in top_tks
                if not (delisting_map.get(tk) is not None and delisting_map[tk]["delisted_date"] <= session_t)
            }
            sleeve_proxy_returns[sid].append(float(np.mean(valid_rets)) if valid_rets else 0.0)

    sleeve_contributions: dict[str, float] = {}
    for sid in sleeve_ids:
        if metric_indices:
            comp = 1.0
            for i in metric_indices:
                w_i = float(decision_weights_for_exec[i].get(sid, 0.0))
                r_i = float(sleeve_proxy_returns[sid][i])
                comp *= 1.0 + w_i * r_i
            sleeve_contributions[sid] = float(comp - 1.0)
        else:
            sleeve_contributions[sid] = 0.0

    interaction_and_cost_residual = float(net_ret_val - sum(sleeve_contributions.values()))

    metric_regimes = [decision_regime_for_exec[i] for i in metric_indices]
    metric_dates_str = [d.isoformat() for d in metric_sessions]
    all_bm_finite = bool(metric_bench) and all(
        r is not None and math.isfinite(float(r)) for r in metric_bench
    )
    bm_arg = [float(r) for r in metric_bench] if all_bm_finite else None
    portfolio_active_mask = [decision_made_for_exec[i] for i in metric_indices]

    portfolio_by_regime = compute_regime_performance_breakdown(
        metric_returns,
        metric_regimes,
        rf_returns=metric_rf,
        benchmark_returns=bm_arg,
        dates=metric_dates_str,
        active_mask=portfolio_active_mask,
    )
    sleeves_by_regime: dict[str, Any] = {}
    for sid in sleeve_ids:
        s_rets = [sleeve_proxy_returns[sid][i] for i in metric_indices]
        s_mask = [
            decision_made_for_exec[i] and (float(decision_weights_for_exec[i].get(sid, 0.0)) > 1e-12)
            for i in metric_indices
        ]
        sleeves_by_regime[sid] = compute_regime_performance_breakdown(
            s_rets,
            metric_regimes,
            rf_returns=metric_rf,
            benchmark_returns=bm_arg,
            dates=metric_dates_str,
            active_mask=s_mask,
        )

    bm_excess_series: list[float | None] = [
        (metric_returns[k] - float(metric_bench[k]))
        if (metric_bench[k] is not None and math.isfinite(float(metric_bench[k])))
        else None
        for k in range(len(metric_indices))
    ]
    rolling_decay_windows = compute_rolling_decay_windows(
        bm_excess_series,
        metric_dates_str,
        metric_regimes,
        entity_id="portfolio",
        metric_type="rolling_60d_benchmark_excess_return",
        window=60,
        min_consecutive=20,
    )
    for sid in sleeve_ids:
        ic_series: list[float | None] = [
            settled_ic_by_session_and_sleeve.get(eval_date_to_idx[metric_sig_dates[k]], {}).get(sid)
            if metric_sig_dates[k] in eval_date_to_idx
            else None
            for k in range(len(metric_indices))
        ]
        rolling_decay_windows.extend(
            compute_rolling_decay_windows(
                ic_series,
                metric_dates_str,
                metric_regimes,
                entity_id=sid,
                metric_type="rolling_60d_rank_ic",
                window=60,
                min_consecutive=20,
            )
        )

    out = {
        "gross_return": gross_return,
        "cost_drag": cost_drag,
        "net_return": net_ret_val,
        "turnover": turnover,
        "cost_breakdown": {
            "commission": float(total_commission),
            "tax": float(total_tax),
            "slippage_cost": float(total_slippage_cost),
            "total_cost": total_cost,
        },
        "top_bottom_tickers": {
            "top_5": top_5,
            "bottom_5": bottom_5,
        },
        "sleeve_contributions": sleeve_contributions,
        "interaction_and_cost_residual": interaction_and_cost_residual,
        "by_regime": {
            "portfolio": portfolio_by_regime,
            "sleeves": sleeves_by_regime,
        },
        "rolling_decay_windows": rolling_decay_windows,
    }
    json.dumps(out, allow_nan=False)
    return out


def _execute_backtest_window(
    spec: StrategySpec,
    *,
    tickers: Sequence[str],
    start_d: date,
    end_d: date,
    initial_cash: float,
    db_mgr: DuckDBManager,
    covariate_store: CovariateStore | None,
    forecast_store: ForecastStore | None,
    data_bundle: Mapping[str, Any] | None = None,
    allowed_sessions: set[date] | None = None,
    masked_sessions: set[date] | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    cost_schedule: CostSchedule | None = None,
    delistings: Mapping[str, Mapping[str, Any]] | None = None,
    no_survivorship_bias: bool = False,
    no_oos_parameter_selection: bool = True,
    universe_snapshot_date: date | str | None = None,
    persist: bool = True,
    run_id: str | None = None,
    parent_run_id: str | None = None,
    sweep_id: str | None = None,
    fold_id: str | None = None,
    trial_id: str | None = None,
    trials_tested: int = 1,
    run_type: str = "single",
    code_version: str | None = None,
) -> dict[str, Any]:
    clean_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    if not clean_tickers:
        raise ValueError("tickers must not be empty")
    if not math.isfinite(float(initial_cash)) or float(initial_cash) <= 0.0:
        raise ValueError("initial_cash must be finite and > 0")
    if start_d > end_d:
        raise ValueError("start_date must be <= end_date")

    bundle = data_bundle or _load_market_data_bundle(
        spec,
        clean_tickers,
        start_d,
        end_d,
        db_mgr,
        covariate_store=covariate_store,
        forecast_store=forecast_store,
        sector_map=sector_map,
    )
    bars_by_ticker: dict[str, list[dict[str, Any]]] = bundle["bars_by_ticker"]
    masked_set: set[date] = set(masked_sessions or ())
    raw_sessions: list[date] = [
        d for d in bundle["sessions"]
        if start_d <= d <= end_d and (allowed_sessions is None or d in allowed_sessions)
    ]

    all_query_tickers = list(dict.fromkeys([*clean_tickers, spec.benchmark_ticker]))
    run_data_snapshot_sha256 = (
        bundle["data_snapshot_sha256"]
        if (data_bundle is None and not delistings)
        else _compute_data_snapshot_sha256(
            spec=spec,
            tickers=clean_tickers,
            start_d=start_d,
            end_d=end_d,
            resolved_vintage=bundle["resolved_vintage"],
            vintages_seen=bundle["vintages_seen"],
            bars_by_ticker=bars_by_ticker,
            all_query_tickers=all_query_tickers,
            covariate_store=covariate_store,
            forecast_store=forecast_store,
            delistings=delistings,
            sector_map=sector_map,
            db_mgr=db_mgr,
        )
    )

    costs = cost_schedule or default_cost_schedule(spec.market, spec.cost_schedule_version)
    delisting_map = _resolve_delistings(bars_by_ticker, delistings)
    resolved_run_id = _validate_run_id(run_id, "bt")
    resolved_code_version = code_version or _get_code_version()
    rf_series, risk_free_basis, rf_meta = _load_risk_free_series(spec, raw_sessions, covariate_store)

    if not raw_sessions:
        empty_summary = compute_four_pillar_metrics([], risk_free_basis=risk_free_basis)
        empty_summary.update(
            {
                "start_date": start_d.isoformat(),
                "end_date": end_d.isoformat(),
                "initial_cash": float(initial_cash),
                "ending_equity": float(initial_cash),
                "solver_status_counts": {},
                "order_constrained_ratio": 0.0,
                "notional_constrained_ratio": 0.0,
                "filled_avg_slippage_bps": None,
                "avg_cash_weight": 1.0,
                "signal_coverage_ratio": 0.0,
                "benchmark_coverage_ratio": 0.0,
                "disclosures": {
                    "survivorship_bias_disclosed": not bool(no_survivorship_bias),
                    "universe_snapshot_date": (
                        _parse_date(universe_snapshot_date).isoformat()
                        if universe_snapshot_date is not None
                        else end_d.isoformat()
                    ),
                    "price_basis": "dual_track_raw_exec_adj_signal",
                    "benchmark_price_basis": (
                        "price_return_index" if spec.benchmark_ticker == "^TWII" else "total_return_index"
                    ),
                    "benchmark_coverage_ratio": 0.0,
                    "risk_free_basis": risk_free_basis,
                    "rf_fallback_count": int(rf_meta["rf_fallback_count"]),
                    "capacity_basis": spec.capacity_mode,
                    "adv_participation_rate": spec.adv_participation_rate,
                    "missing_price_sessions": [],
                    "stale_sessions_count": 0,
                    "stale_sessions_ratio": 0.0,
                    "delistings_settled": [],
                    "pit_verification": {
                        "no_lookahead_verified": False,
                        "pit_mode": spec.pit_mode,
                        "locked_vintage_id": bundle["resolved_vintage"],
                        "bar_pit_sessions_checked": 0,
                        "bar_pit_rows_passed": 0,
                        "bar_pit_rejected_count": 0,
                        "signal_pit_rejected_count": 0,
                        "rf_pit_rejected_count": int(rf_meta["rf_pit_rejected_count"]),
                        "total_pit_rejected_count": int(rf_meta["rf_pit_rejected_count"]),
                    },
                },
            }
        )
        run_row = {
            "run_id": resolved_run_id,
            "parent_run_id": parent_run_id,
            "sweep_id": sweep_id,
            "fold_id": fold_id,
            "trial_id": trial_id,
            "market": spec.market,
            "currency": spec.currency,
            "strategy_name": spec.strategy_name,
            "run_type": run_type,
            "report_tier": "pit_delisting_complete_replay" if no_survivorship_bias else "exploratory_survivorship_biased_replay",
            "status": "insufficient_samples",
            "vintage_id": bundle["resolved_vintage"],
            "data_snapshot_sha256": run_data_snapshot_sha256,
            "code_version": resolved_code_version,
            "cost_schedule_version": costs.version,
            "no_pretraining_contamination": spec.signal_source != "foundation_model",
            "no_oos_parameter_selection": bool(no_oos_parameter_selection),
            "no_survivorship_bias": bool(no_survivorship_bias),
            "no_lookahead_verified": False,
            "trials_tested": int(trials_tested),
            "capacity_basis": spec.capacity_mode,
            "risk_free_basis": risk_free_basis,
            "config_sha256": spec.config_sha256,
            "config": spec.to_dict(),
            "summary": empty_summary,
            "equity_curve": [],
            "trades": [],
            "regime_history": [] if spec.signal_source == "multi_sleeve" else None,
            "sleeve_weights_history": [] if spec.signal_source == "multi_sleeve" else None,
            "sleeve_attribution": None,
            "created_at": datetime.now(timezone.utc),
        }
        if persist:
            _persist_backtest_run(db_mgr, run_row=run_row, segments=[])
        return {
            **run_row,
            "anti_cheating_flags": {
                "no_pretraining_contamination": spec.signal_source != "foundation_model",
                "no_oos_parameter_selection": bool(no_oos_parameter_selection),
                "no_survivorship_bias": bool(no_survivorship_bias),
                "no_lookahead_verified": False,
            },
            "segments": [],
        }

    # Index bars by (ticker, date) for O(1) session lookup
    bar_lookup: dict[str, dict[date, dict[str, Any]]] = {
        tk: {b["date"]: b for b in bars}
        for tk, bars in bars_by_ticker.items()
    }
    sorted_bar_dates_by_ticker: dict[str, list[date]] = {
        tk: sorted(date_map.keys())
        for tk, date_map in bar_lookup.items()
    }
    pre_window_dates = sorted(
        {
            b["date"]
            for tk in clean_tickers
            for b in bars_by_ticker.get(tk, ())
            if b["date"] < raw_sessions[0]
        }
    )

    cash = float(initial_cash)
    positions: dict[str, dict[str, Any]] = {}
    position_risk_states: dict[str, dict[str, Any]] = {}
    account_risk_state: dict[str, Any] = {
        "peak_equity": float(initial_cash),
        "kill_switch_active": False,
    }
    historical_peak_equity = float(initial_cash)
    suspended_sessions_by_ticker: dict[str, list[date]] = {}
    position_entry_dates: dict[str, date] = {}
    pending_corp_actions: dict[str, dict[date, dict[str, Any]]] = {}
    applied_corp_action_dates: dict[str, set[date]] = {}

    equity_curve: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    delistings_settled: list[dict[str, Any]] = []
    missing_price_sessions: list[dict[str, Any]] = []
    portfolio_returns: list[float] = []
    cash_weights: list[float] = []
    signal_coverages: list[float] = []
    signal_dates_used: list[date] = []
    solver_status_counts: dict[str, int] = {}

    pit_stats: dict[str, int] = {"pit_rejected_count": 0, "pit_checked_count": 0, "pit_passed_count": 0}
    signal_pit_rejected_count = 0
    pit_bar_sessions_checked = 0
    live_mixed_vintage_detected = False

    total_attempted_orders = 0
    constrained_orders = 0
    total_attempted_notional = 0.0
    total_unfilled_notional = 0.0
    filled_notional_sum = 0.0
    filled_slippage_weighted_sum = 0.0

    # Benchmark series alignment
    bench_bars = bar_lookup.get(spec.benchmark_ticker, {})
    bench_pre_dates = sorted(d for d in bench_bars if d < raw_sessions[0])
    prev_bench_adj = _finite_float(bench_bars[bench_pre_dates[-1]].get("adj_close")) if bench_pre_dates else None
    prev_bench_was_valid = prev_bench_adj is not None and prev_bench_adj > 0.0
    bench_returns: list[float | None] = []
    bench_nav_running = float(initial_cash)
    valid_bench_price_count = 0

    prev_equity = float(initial_cash)
    prev_valid_raw_close: dict[str, float] = {}
    for tk in clean_tickers:
        for b in bars_by_ticker.get(tk, ()):
            if b["date"] < raw_sessions[0]:
                rc = _finite_float(b.get("raw_close"))
                if rc is not None and rc > 0.0:
                    prev_valid_raw_close[tk] = rc

    all_signal_sessions_clean = True
    all_signal_lookahead_verified = True
    decision_sessions_with_signals = 0
    last_rebalance_idx = -spec.rebalance_every_n_days

    is_multi_sleeve = spec.signal_source == "multi_sleeve"
    sleeve_ids: list[str] = [s.sleeve_id for s in (spec.sleeves or ())] if is_multi_sleeve else []
    sleeve_horizon_map: dict[str, int] = (
        {s.sleeve_id: int(s.eval_horizon) for s in (spec.sleeves or ())}
        if is_multi_sleeve
        else {}
    )
    eval_dates: list[date] = (
        ([pre_window_dates[-1]] + list(raw_sessions))
        if pre_window_dates
        else list(raw_sessions)
    )
    eval_date_to_idx: dict[date, int] = {d: i for i, d in enumerate(eval_dates)}
    past_sleeve_signals: dict[tuple[str, int], dict[str, Any]] = {}
    settled_sleeve_keys: set[tuple[str, int]] = set()
    settled_sleeve_ic_history: dict[str, list[tuple[int, float, bool]]] = {
        sid: [] for sid in sleeve_ids
    }
    settled_ic_by_session_and_sleeve: dict[int, dict[str, float | None]] = {}
    prev_sleeve_weights: dict[str, float] | None = None
    regime_history: list[dict[str, Any]] = []
    sleeve_weights_history: list[dict[str, Any]] = []

    n_sessions = len(raw_sessions)
    decision_made_for_exec: list[bool] = [False] * n_sessions
    decision_regime_for_exec: list[str] = ["insufficient_macro_data"] * n_sessions
    decision_weights_for_exec: list[dict[str, float]] = [{} for _ in range(n_sessions)]
    decision_sleeve_scores_for_exec: list[dict[str, dict[str, float]]] = [{} for _ in range(n_sessions)]
    decision_black_swans_for_exec: list[set[str]] = [set() for _ in range(n_sessions)]
    session_contaminated_for_exec: list[bool] = [False] * n_sessions
    contaminated_held_tickers: set[str] = set()

    total_commission = 0.0
    total_tax = 0.0
    total_slippage_cost = 0.0
    total_traded_notional = 0.0
    ticker_realized_pnl: dict[str, float] = {}
    ticker_dividends: dict[str, float] = {}

    for idx, session_t in enumerate(raw_sessions):
        prev_session: date | None = raw_sessions[idx - 1] if idx > 0 else (pre_window_dates[-1] if pre_window_dates else None)
        session_iso = session_t.isoformat()
        is_masked = session_t in masked_set
        is_sess_contaminated = False
        held_contaminated_entering = bool(contaminated_held_tickers & set(positions.keys()))

        # 1. Decision & Planning strictly <= decision_at(prev_session)
        plan: dict[str, Any] | None = None
        pre_bars_by_ticker: dict[str, list[dict[str, Any]]] = {}
        if is_masked:
            signal_dates_used.append(session_t)
            signal_coverages.append(0.0)
        elif prev_session is not None:
            decision_dt = market_decision_timestamp(prev_session, spec.market)
            decision_utc = decision_dt.astimezone(timezone.utc)
            sig_date = prev_session
            signal_dates_used.append(sig_date)
            if spec.signal_source == "foundation_model" and is_pretraining_contaminated(sig_date, spec.model_weight_cutoff_date):
                all_signal_sessions_clean = False

            # Active universe excludes already-delisted tickers (respecting PIT visibility for explicit delistings)
            tradable_tickers = [
                tk for tk in clean_tickers
                if tk not in delisting_map
                or session_t < delisting_map[tk]["delisted_date"]
                or not _is_explicit_delisting_pit_visible(delisting_map[tk], decision_utc, spec.pit_mode)
            ]

            session_vintage: str | None = None
            if spec.pit_mode == "live_pit":
                session_vintage = (
                    str(spec.vintage_id).strip()
                    if (spec.vintage_id is not None and str(spec.vintage_id).strip())
                    else (
                        db_mgr.resolve_visible_vintage(spec.market, decision_utc, mode="live_pit")
                        if hasattr(db_mgr, "resolve_visible_vintage")
                        else None
                    )
                )
                if session_vintage:
                    live_rows = db_mgr.query_backtest_daily_bars(
                        market=spec.market,
                        tickers=tradable_tickers,
                        start_date=prev_session - timedelta(days=365),
                        end_date=prev_session,
                        decision_at=decision_utc,
                        mode="live_pit",
                        vintage_id=session_vintage,
                    )
                else:
                    live_rows = []
                live_vintages = {str(r["vintage_id"]) for r in live_rows if r.get("vintage_id")}
                if len(live_vintages) > 1 or (session_vintage and live_vintages and live_vintages != {session_vintage}):
                    live_mixed_vintage_detected = True
                    pit_stats["pit_rejected_count"] += len(live_rows)
                raw_pre_map: dict[str, list[dict[str, Any]]] = {tk: [] for tk in tradable_tickers}
                for r in live_rows:
                    raw_pre_map.setdefault(str(r["ticker"]).upper(), []).append(r)
            else:
                raw_pre_map = bars_by_ticker

            pre_bars_by_ticker = {
                tk: _enrich_pre_decision_bars(
                    raw_pre_map.get(tk, ()),
                    session_t,
                    decision_utc,
                    pit_mode=spec.pit_mode,
                    stats=pit_stats,
                )
                for tk in set(tradable_tickers) | set(positions.keys())
            }
            pit_bar_sessions_checked += 1

            if tradable_tickers:
                bm_pre_bars: list[dict[str, Any]] | None = None
                if spec.benchmark_ticker:
                    if spec.pit_mode != "live_pit" and spec.benchmark_ticker in bars_by_ticker:
                        bm_pre_bars = _enrich_pre_decision_bars(
                            bars_by_ticker[spec.benchmark_ticker],
                            session_t,
                            decision_utc,
                            pit_mode=spec.pit_mode,
                            stats=None,
                        )
                    elif spec.pit_mode == "live_pit" and session_vintage:
                        bm_live_rows = db_mgr.query_backtest_daily_bars(
                            market=spec.market,
                            tickers=[spec.benchmark_ticker],
                            start_date=prev_session - timedelta(days=365),
                            end_date=prev_session,
                            decision_at=decision_utc,
                            mode="live_pit",
                            vintage_id=session_vintage,
                        )
                        bm_pre_bars = _enrich_pre_decision_bars(
                            bm_live_rows,
                            session_t,
                            decision_utc,
                            pit_mode=spec.pit_mode,
                            stats=None,
                        )

                sig_kwargs: dict[str, Any] = {
                    "decision_at": decision_dt,
                    "db_manager": db_mgr,
                    "covariate_store": covariate_store,
                    "sector_map": sector_map,
                    "sector_classification_vintage": sector_classification_vintage,
                }
                if bm_pre_bars is not None:
                    sig_kwargs["benchmark_bars"] = bm_pre_bars
                if spec.signal_source == "foundation_model":
                    sig_kwargs["forecast_store"] = forecast_store
                    if spec.neutralization_mode != "none":
                        sig_kwargs["bars_by_ticker"] = pre_bars_by_ticker
                elif is_multi_sleeve:
                    t_idx = eval_date_to_idx[sig_date]
                    settlement_lookahead_verified = _settle_historical_sleeve_signals(
                        spec=spec,
                        t_idx=t_idx,
                        session_t=session_t,
                        decision_utc=decision_utc,
                        eval_dates=eval_dates,
                        past_sleeve_signals=past_sleeve_signals,
                        settled_keys=settled_sleeve_keys,
                        settled_sleeve_ic_history=settled_sleeve_ic_history,
                        settled_ic_by_session_and_sleeve=settled_ic_by_session_and_sleeve,
                        pre_bars_by_ticker=pre_bars_by_ticker,
                        raw_pre_map=raw_pre_map,
                        bars_by_ticker=bars_by_ticker,
                        delisting_map=delisting_map,
                        db_mgr=db_mgr,
                        session_vintage=session_vintage,
                    )
                    if not settlement_lookahead_verified:
                        all_signal_lookahead_verified = False
                    sig_kwargs["bars_by_ticker"] = pre_bars_by_ticker
                    sig_kwargs["forecast_store"] = forecast_store
                    sig_kwargs["session_index"] = t_idx
                    sig_kwargs["settled_sleeve_ic_history"] = settled_sleeve_ic_history
                    sig_kwargs["prev_sleeve_weights"] = prev_sleeve_weights
                else:
                    sig_kwargs["bars_by_ticker"] = pre_bars_by_ticker

                signals_by_ticker, black_swan_tickers, macro_exposure, sig_meta = generate_signals(
                    spec,
                    sig_date,
                    tradable_tickers,
                    **sig_kwargs,
                )
                decision_sessions_with_signals += 1
                signal_pit_rejected_count += int(sig_meta.get("pit_rejected_count") or 0)
                signal_coverages.append(float(sig_meta.get("signal_coverage_ratio") or 0.0))
                if not bool(sig_meta.get("no_lookahead_verified", True)):
                    all_signal_lookahead_verified = False

                if is_multi_sleeve:
                    t_idx = eval_date_to_idx[sig_date]
                    regime_info = sig_meta["regime_info"]
                    alloc_result = sig_meta["allocator_result"]
                    sleeve_results_meta = sig_meta["sleeve_results"]
                    prev_sleeve_weights = dict(alloc_result["weights"])
                    regime_history.append(
                        {
                            "date": sig_date.isoformat(),
                            "regime_id": str(regime_info["regime_id"]),
                            "exposure_cap": float(regime_info["exposure_cap"]),
                            "no_lookahead_verified": bool(regime_info["no_lookahead_verified"]),
                        }
                    )
                    sleeve_weights_history.append(
                        {
                            "date": sig_date.isoformat(),
                            "weights": {k: float(v) for k, v in alloc_result["weights"].items()},
                            "effective_max_total_weight": float(alloc_result["effective_max_total_weight"]),
                            "allocator_mode_active": str(alloc_result["allocator_mode_active"]),
                        }
                    )
                    for sid, s_res in sleeve_results_meta.items():
                        past_sleeve_signals[(sid, t_idx)] = {
                            "scores": dict(s_res["scores"]),
                            "is_contaminated": bool(s_res["is_contaminated"]),
                            "eval_horizon": sleeve_horizon_map[sid],
                            "sig_date": sig_date,
                        }
                    decision_made_for_exec[idx] = True
                    decision_regime_for_exec[idx] = str(regime_info["regime_id"])
                    decision_weights_for_exec[idx] = {k: float(v) for k, v in alloc_result["weights"].items()}
                    decision_sleeve_scores_for_exec[idx] = {
                        sid: dict(s_res["scores"]) for sid, s_res in sleeve_results_meta.items()
                    }
                    decision_black_swans_for_exec[idx] = set(black_swan_tickers)
                    is_sess_contaminated = not bool(sig_meta.get("no_pretraining_contamination", True))
                    if is_sess_contaminated or held_contaminated_entering:
                        session_contaminated_for_exec[idx] = True
                        all_signal_sessions_clean = False
            else:
                signals_by_ticker, black_swan_tickers, macro_exposure = {}, set(), 1.0
                signal_coverages.append(0.0)

            is_rebalance_day = (idx - last_rebalance_idx) >= spec.rebalance_every_n_days
            if is_rebalance_day:
                last_rebalance_idx = idx

            # Carry suspended session history into position risk states for idempotent holding_sessions
            pos_risk_input = {}
            for tk in positions:
                st = dict(position_risk_states.get(tk) or {})
                if tk in suspended_sessions_by_ticker:
                    st["suspended_sessions"] = list(suspended_sessions_by_ticker[tk])
                pos_risk_input[tk] = st

            plan = plan_rebalance_session(
                account_id=resolved_run_id,
                spec=spec,
                decision_session=session_t,
                decision_at=decision_dt,
                cash=cash,
                held_positions=positions,
                position_risk_states=pos_risk_input,
                account_risk_state=account_risk_state,
                signals_by_ticker=signals_by_ticker,
                black_swan_tickers=black_swan_tickers,
                macro_exposure=macro_exposure,
                pre_bars_by_ticker=pre_bars_by_ticker,
                trading_sessions=raw_sessions[: idx + 1],
                sector_map=sector_map,
                cost_schedule=costs,
                is_rebalance_day=is_rebalance_day,
                historical_peak_equity=historical_peak_equity,
            )
            s_status = str(plan.get("solver_status") or "unknown")
            solver_status_counts[s_status] = solver_status_counts.get(s_status, 0) + 1
            account_risk_state = dict(plan["kill_switch"])
        else:
            signal_dates_used.append(session_t)
            if spec.signal_source == "foundation_model" and is_pretraining_contaminated(session_t, spec.model_weight_cutoff_date):
                all_signal_sessions_clean = False
            signal_coverages.append(0.0)

        if is_multi_sleeve and (is_sess_contaminated or held_contaminated_entering):
            session_contaminated_for_exec[idx] = True
            all_signal_sessions_clean = False

        # 2. At open of t: Apply corporate actions (split BEFORE dividend, queuing when missing/suspended)
        #    & prepare delisting settlements (cash credited AFTER open execution!).
        pending_delisting_cash = 0.0
        for tk in sorted(list(positions.keys())):
            pos = positions[tk]
            qty = float(pos.get("quantity") or 0.0)
            if qty <= 0.0:
                continue

            # Delisting settlement on or after delisted_date (proceeds settled AFTER open execution)
            delist_info = delisting_map.get(tk)
            if delist_info is not None and session_t >= delist_info["delisted_date"]:
                last_raw = (
                    prev_valid_raw_close.get(tk)
                    or _finite_float(pos.get("last_price"))
                    or (float(pos.get("total_cost") or 0.0) / qty if qty > 0 else 0.0)
                )
                delist_ret = float(delist_info["delist_return"])
                settle_px = max(0.0, float(last_raw) * (1.0 + delist_ret))
                proceeds = qty * settle_px
                pending_delisting_cash += proceeds
                realized = proceeds - float(pos.get("total_cost") or 0.0)
                ticker_realized_pnl[tk] = ticker_realized_pnl.get(tk, 0.0) + realized
                delist_record = {
                    "order_id": f"delist_{resolved_run_id}_{tk}_{session_iso}",
                    "ticker": tk,
                    "side": "sell",
                    "decision_session": session_iso,
                    "session": session_iso,
                    "requested_quantity": qty,
                    "filled_quantity": qty,
                    "cancelled_quantity": 0,
                    "fill_price": settle_px,
                    "gross_value": proceeds,
                    "commission": 0.0,
                    "tax": 0.0,
                    "slippage_bps": 0.0,
                    "net_cash_change": proceeds,
                    "realized_pnl": realized,
                    "status": "delisted_settled",
                    "reason": "delisting_settlement",
                    "capacity_basis": spec.capacity_mode,
                }
                trades.append(delist_record)
                delistings_settled.append(
                    {
                        "ticker": tk,
                        "delisted_date": delist_info["delisted_date"].isoformat(),
                        "last_raw_close": float(last_raw),
                        "delist_return": delist_ret,
                        "settlement_price": settle_px,
                        "quantity": qty,
                        "proceeds": proceeds,
                    }
                )
                del positions[tk]
                contaminated_held_tickers.discard(tk)
                position_risk_states.pop(tk, None)
                pending_corp_actions.pop(tk, None)
                continue

            # Queue any unapplied corporate action bars <= session_t after entry date
            entry_d = position_entry_dates.get(tk, session_t)
            applied_set = applied_corp_action_dates.setdefault(tk, set())
            tk_pending = pending_corp_actions.setdefault(tk, {})
            for d_cand in sorted_bar_dates_by_ticker.get(tk, ()):
                if d_cand <= entry_d or d_cand > session_t:
                    continue
                if d_cand in applied_set or d_cand in tk_pending:
                    continue
                b_cand = bar_lookup[tk][d_cand]
                sr_cand = _finite_float(b_cand.get("split_ratio"))
                cd_cand = _finite_float(b_cand.get("cash_dividend"))
                if (sr_cand is not None and sr_cand > 0.0 and abs(sr_cand - 1.0) > 1e-9) or (
                    cd_cand is not None and cd_cand > 0.0
                ):
                    tk_pending[d_cand] = b_cand

            bar_t = bar_lookup.get(tk, {}).get(session_t)
            if bar_t is None or bar_t.get("suspended"):
                # Missing or suspended bar_t: keep pending corporate actions queued until next active bar
                continue

            for ca_d in sorted(list(tk_pending.keys())):
                if ca_d > session_t:
                    continue
                ca_bar = tk_pending.pop(ca_d)
                applied_set.add(ca_d)

                # 2a. Apply stock split FIRST
                split_ratio = _finite_float(ca_bar.get("split_ratio"))
                if split_ratio is not None and split_ratio > 0.0 and abs(split_ratio - 1.0) > 1e-9:
                    qty = qty * split_ratio
                    pos["quantity"] = qty
                    if pos.get("last_price") is not None:
                        pos["last_price"] = float(pos["last_price"]) / split_ratio

                    st = position_risk_states.get(tk)
                    if st is not None:
                        pre_ca_dates = [d for d in sorted_bar_dates_by_ticker.get(tk, ()) if d < ca_d]
                        prev_ca_bar = bar_lookup[tk][pre_ca_dates[-1]] if pre_ca_dates else None
                        if _is_split_already_backward_adjusted(prev_ca_bar, ca_bar, split_ratio):
                            if st.get("entry_price") is not None:
                                st["entry_price"] = float(st["entry_price"]) / split_ratio
                        else:
                            position_risk_states[tk] = scale_risk_state_for_split(st, split_ratio)

                    # Keep pre-planned sell orders aligned with post-split share count
                    if plan is not None:
                        for item in plan["planned_orders"]:
                            ord_obj = item["order"]
                            if ord_obj["ticker"] == tk and ord_obj["side"] == "sell":
                                scaled_qty = int(round(float(ord_obj["quantity"]) * split_ratio))
                                held_after = int(round(pos["quantity"]))
                                adj_qty = min(scaled_qty, held_after)
                                if adj_qty > 0:
                                    ord_obj["quantity"] = adj_qty
                                    if split_ratio > 0.0 and ord_obj.get("price") is not None:
                                        ord_obj["price"] = float(ord_obj["price"]) / split_ratio
                                    if adj_qty % costs.lot_size != 0:
                                        ord_obj["lot_size"] = 1
                                        ord_obj["odd_lot_exempt"] = True
                                    item["risk_decision"]["allowed_quantity"] = adj_qty
                                    if "requested_quantity" in item["risk_decision"]:
                                        item["risk_decision"]["requested_quantity"] = adj_qty

                # 2b. Apply cash dividend SECOND (using post-split share count)
                cash_div = _finite_float(ca_bar.get("cash_dividend"))
                if cash_div is not None and cash_div > 0.0:
                    div_cash = qty * cash_div
                    cash += div_cash
                    ticker_dividends[tk] = ticker_dividends.get(tk, 0.0) + div_cash

        # 3. Execute planned rebalance orders at open of session t
        if not is_masked and plan is not None and plan["planned_orders"]:
            # Filter out orders for tickers delisted on or before session_t
            filtered_planned = []
            for item in plan["planned_orders"]:
                tk = item["order"]["ticker"]
                if tk in delisting_map and session_t >= delisting_map[tk]["delisted_date"]:
                    continue
                filtered_planned.append(item)
            plan["planned_orders"] = filtered_planned

            open_ts = market_open_timestamp(session_t, spec.market).astimezone(timezone.utc)
            exec_bars: dict[str, dict[str, Any]] = {}
            for item in plan["planned_orders"]:
                tk = item["order"]["ticker"]
                b = bar_lookup.get(tk, {}).get(session_t)
                if b is not None:
                    exec_bar = dict(b)
                    exec_bar.setdefault("open", exec_bar.get("raw_open"))
                    exec_bar.setdefault("open_at", open_ts)
                    exec_bars[tk] = exec_bar

            exec_res = execute_planned_rebalance(
                plan=plan,
                spec=spec,
                execution_bars_by_ticker=exec_bars,
                historical_bars_by_ticker=pre_bars_by_ticker,
                starting_cash=cash,
                costs=costs,
            )
            cash = max(0.0, float(exec_res["ending_cash_estimated"]))

            # Update held positions & risk states from fills
            updated_states = dict(exec_res.get("updated_position_risk_states") or {})
            for ex in exec_res["executions"]:
                order = ex["order"]
                risk_dec = ex["risk_decision"]
                fill = ex["fill"]
                tk = order["ticker"]
                side = order["side"]
                filled_qty = float(fill.get("filled_quantity") or 0.0)
                orig_req = int(risk_dec.get("requested_quantity") or order.get("quantity") or 0)
                ref_px = float(fill.get("fill_price") or 0.0) if filled_qty > 0 else float(order.get("price") or 0.0)

                total_attempted_orders += 1
                total_attempted_notional += orig_req * ref_px
                if filled_qty < orig_req or fill.get("status") in ("rejected", "partially_filled", "cancelled"):
                    constrained_orders += 1
                    total_unfilled_notional += max(0.0, orig_req - filled_qty) * ref_px

                if filled_qty > 0.0:
                    fill_px = float(fill["fill_price"])
                    gross = float(fill.get("gross_value") or (filled_qty * fill_px))
                    comm = float(fill.get("commission") or 0.0)
                    tax = float(fill.get("tax") or 0.0)
                    slip = float(fill.get("slippage_bps") or 0.0)
                    filled_notional_sum += gross
                    filled_slippage_weighted_sum += gross * slip
                    total_commission += comm
                    total_tax += tax
                    total_traded_notional += gross
                    slip_dec = slip / 10000.0
                    if side == "buy":
                        ref_px_no_slip = fill_px / (1.0 + slip_dec) if (1.0 + slip_dec) > 0.0 else fill_px
                    else:
                        ref_px_no_slip = fill_px / (1.0 - slip_dec) if (1.0 - slip_dec) > 0.0 else fill_px
                    total_slippage_cost += abs(fill_px - ref_px_no_slip) * filled_qty

                    if side == "buy":
                        if is_multi_sleeve and is_sess_contaminated:
                            contaminated_held_tickers.add(tk)
                        if tk not in positions or float(positions[tk].get("quantity") or 0.0) <= 0.0:
                            positions[tk] = {
                                "quantity": filled_qty,
                                "total_cost": gross + comm + tax,
                                "realized_pnl": 0.0,
                                "last_price": fill_px,
                                "entry_session": session_iso,
                            }
                            position_entry_dates[tk] = session_t
                            applied_corp_action_dates.setdefault(tk, set()).add(session_t)
                            updated_states[tk] = {
                                "entry_session": session_iso,
                                "entry_price": fill_px,
                                "peak_adj_close": None,
                                "atr_value": None,
                                "pending_mandatory_exit": False,
                                "pending_exit_reason": None,
                            }
                        else:
                            positions[tk]["quantity"] = float(positions[tk]["quantity"]) + filled_qty
                            positions[tk]["total_cost"] = float(positions[tk]["total_cost"]) + gross + comm + tax
                            positions[tk]["last_price"] = fill_px
                    else:
                        pos = positions.get(tk)
                        if pos is not None and float(pos.get("quantity") or 0.0) > 0.0:
                            held = float(pos["quantity"])
                            sold = min(filled_qty, held)
                            cost_sold = float(pos["total_cost"]) * (sold / held)
                            realized_delta = gross - comm - tax - cost_sold
                            ticker_realized_pnl[tk] = ticker_realized_pnl.get(tk, 0.0) + realized_delta
                            pos["realized_pnl"] = float(pos.get("realized_pnl") or 0.0) + realized_delta
                            pos["quantity"] = max(0.0, held - sold)
                            pos["total_cost"] = max(0.0, float(pos["total_cost"]) - cost_sold)
                            pos["last_price"] = fill_px
                            if pos["quantity"] <= 1e-9:
                                del positions[tk]
                                contaminated_held_tickers.discard(tk)
                                updated_states.pop(tk, None)
                                position_entry_dates.pop(tk, None)
                                pending_corp_actions.pop(tk, None)

                trades.append(
                    {
                        "order_id": order["order_id"],
                        "signal_id": order.get("signal_id"),
                        "ticker": tk,
                        "side": side,
                        "decision_session": order.get("decision_session"),
                        "session": session_iso,
                        "requested_quantity": orig_req,
                        "order_quantity": int(order.get("quantity") or 0),
                        "filled_quantity": int(filled_qty),
                        "cancelled_quantity": int(fill.get("cancelled_quantity") or 0),
                        "fill_price": float(fill.get("fill_price") or 0.0),
                        "gross_value": float(fill.get("gross_value") or 0.0),
                        "commission": float(fill.get("commission") or 0.0),
                        "tax": float(fill.get("tax") or 0.0),
                        "slippage_bps": float(fill.get("slippage_bps") or 0.0),
                        "net_cash_change": float(fill.get("net_cash_change") or 0.0),
                        "status": fill.get("status"),
                        "reason": fill.get("reason") or order.get("exit_reason"),
                        "odd_lot_exempt": bool(order.get("odd_lot_exempt", False)),
                        "capacity_basis": fill.get("capacity_basis") or spec.capacity_mode,
                    }
                )

            position_risk_states = {
                tk: updated_states[tk]
                for tk in positions
                if tk in updated_states
            }

        # Credit delisting settlement cash AFTER open execution so it cannot fund same-day buys
        if pending_delisting_cash > 0.0:
            cash += pending_delisting_cash

        # 4. Mark-to-market end-of-session NAV using unadjusted raw_close (or last valid price when stale)
        pos_value = 0.0
        missing_t: list[str] = []
        for tk in sorted(positions.keys()):
            pos = positions[tk]
            qty = float(pos.get("quantity") or 0.0)
            if qty <= 0.0:
                continue
            bar_t = bar_lookup.get(tk, {}).get(session_t)
            raw_c = _finite_float(bar_t.get("raw_close")) if (bar_t is not None and not bar_t.get("suspended")) else None
            if raw_c is not None and raw_c > 0.0:
                pos["last_price"] = raw_c
                prev_valid_raw_close[tk] = raw_c
                pos_value += qty * raw_c
            else:
                missing_t.append(tk)
                suspended_sessions_by_ticker.setdefault(tk, []).append(session_t)
                last_valid_px = _finite_float(pos.get("last_price"))
                if last_valid_px is None or last_valid_px <= 0.0:
                    last_valid_px = prev_valid_raw_close.get(tk)
                if last_valid_px is None or last_valid_px <= 0.0:
                    raise ValueError(f"no last valid market price available for stale position {tk} on {session_iso}")
                pos_value += qty * float(last_valid_px)

        # Also track last valid raw_close for non-held universe tickers (for delisting lookup)
        for tk in clean_tickers:
            b_tk = bar_lookup.get(tk, {}).get(session_t)
            if b_tk is not None and not b_tk.get("suspended"):
                rc = _finite_float(b_tk.get("raw_close"))
                if rc is not None and rc > 0.0:
                    prev_valid_raw_close[tk] = rc

        stale_t = bool(missing_t)
        if stale_t:
            missing_price_sessions.append({"session": session_iso, "tickers": missing_t})

        equity_t = cash + pos_value
        if not stale_t:
            historical_peak_equity = max(historical_peak_equity, equity_t)
            account_risk_state["peak_equity"] = max(
                float(account_risk_state.get("peak_equity") or initial_cash),
                equity_t,
            )

        r_p = (equity_t - prev_equity) / prev_equity if prev_equity > 0.0 else 0.0
        portfolio_returns.append(float(r_p))
        prev_equity = equity_t
        cash_weights.append(float(cash / equity_t) if equity_t > 0.0 else 1.0)

        # Align benchmark total return (adj_close) without spanning missing-day gaps
        b_bar = bench_bars.get(session_t)
        b_adj = _finite_float(b_bar.get("adj_close")) if (b_bar is not None and not b_bar.get("suspended")) else None
        if b_adj is not None and b_adj > 0.0:
            valid_bench_price_count += 1
            if prev_bench_was_valid and prev_bench_adj is not None and prev_bench_adj > 0.0:
                b_ret = (b_adj / prev_bench_adj) - 1.0
            elif idx == 0 and not pre_window_dates:
                b_ret = 0.0
            else:
                b_ret = None
            prev_bench_adj = b_adj
            prev_bench_was_valid = True
        else:
            b_ret = None
            prev_bench_adj = None
            prev_bench_was_valid = False

        bench_returns.append(b_ret)
        if b_ret is not None:
            bench_nav_running *= (1.0 + b_ret)

        equity_curve.append(
            {
                "date": session_iso,
                "session": session_iso,
                "equity": float(equity_t),
                "strategy_nav": float(equity_t),
                "cash": float(cash),
                "positions_value": float(pos_value),
                "cash_weight": float(cash_weights[-1]),
                "daily_return": float(r_p),
                "benchmark_nav": float(bench_nav_running) if b_ret is not None else None,
                "benchmark_symbol": spec.benchmark_ticker,
                "stale": stale_t,
                "missing_prices": missing_t,
                "masked": is_masked,
            }
        )

    metric_indices = [i for i, d in enumerate(raw_sessions) if d not in masked_set]
    metric_sessions = [raw_sessions[i] for i in metric_indices]
    metric_returns = [portfolio_returns[i] for i in metric_indices]
    metric_rf = [rf_series[i] for i in metric_indices]
    metric_bench = [bench_returns[i] for i in metric_indices]
    metric_sig_dates = [signal_dates_used[i] for i in metric_indices]
    metric_sig_covs = [signal_coverages[i] for i in metric_indices]

    four_pillars = _compute_metrics_with_aligned_benchmark(
        portfolio_returns=metric_returns,
        session_dates=metric_sessions,
        bench_returns=metric_bench,
        risk_free_returns=metric_rf,
        risk_free_basis=risk_free_basis,
        max_holding_days=max(1, spec.max_holding_days),
    )

    benchmark_coverage_ratio = (
        float(valid_bench_price_count / len(raw_sessions)) if raw_sessions else 0.0
    )
    aligned_bench_count = sum(
        1 for r in metric_bench if r is not None and math.isfinite(float(r))
    )

    non_stale_indices = [i for i in metric_indices if not equity_curve[i]["stale"]]
    stale_sessions_count = len(missing_price_sessions)
    stale_sessions_ratio = float(stale_sessions_count / len(raw_sessions)) if raw_sessions else 0.0
    non_stale_total_return = None
    if non_stale_indices:
        comp = 1.0
        for i in non_stale_indices:
            comp *= max(0.0, 1.0 + portfolio_returns[i])
        non_stale_total_return = float(comp - 1.0)
    non_stale_sharpe = None
    if len(non_stale_indices) >= 30:
        ns_excess = np.array([portfolio_returns[i] - rf_series[i] for i in non_stale_indices], dtype=np.float64)
        ns_std = float(np.std(ns_excess, ddof=1))
        non_stale_sharpe = float(np.mean(ns_excess) / ns_std * math.sqrt(252.0)) if ns_std > 1e-12 else 0.0

    order_constrained_ratio = (
        float(constrained_orders / total_attempted_orders) if total_attempted_orders > 0 else 0.0
    )
    notional_constrained_ratio = (
        float(total_unfilled_notional / total_attempted_notional) if total_attempted_notional > 0.0 else 0.0
    )
    filled_avg_slippage_bps = (
        float(filled_slippage_weighted_sum / filled_notional_sum) if filled_notional_sum > 0.0 else None
    )
    avg_cash_weight = float(sum(cash_weights) / len(cash_weights)) if cash_weights else 1.0
    avg_signal_coverage = float(sum(metric_sig_covs) / len(metric_sig_covs)) if metric_sig_covs else 0.0

    if spec.signal_source == "foundation_model":
        no_pretraining_contamination = bool(
            spec.model_weight_cutoff_date is not None and all_signal_sessions_clean
        )
    elif is_multi_sleeve:
        no_pretraining_contamination = bool(all_signal_sessions_clean)
    else:
        no_pretraining_contamination = True

    uses_sector_neutralization = (
        "sector" in spec.neutralization_mode
        or (
            is_multi_sleeve
            and any("sector" in str(s.neutralization_mode or "") for s in (spec.sleeves or ()))
        )
    )
    if uses_sector_neutralization and decision_sessions_with_signals > 1:
        # _execute_backtest_window accepts only a single static flat sector_map (no per-date PIT sector map).
        all_signal_lookahead_verified = False

    total_pit_rejected = (
        int(pit_stats["pit_rejected_count"])
        + int(signal_pit_rejected_count)
        + int(rf_meta["rf_pit_rejected_count"])
    )
    no_lookahead_verified = bool(
        len(raw_sessions) > 0
        and pit_bar_sessions_checked > 0
        and total_pit_rejected == 0
        and len(bundle["vintages_seen"]) <= 1
        and not live_mixed_vintage_detected
        and (spec.pit_mode != "replay_vintage_id" or bool(bundle["resolved_vintage"]))
        and all_signal_lookahead_verified
    )

    no_surv = bool(no_survivorship_bias)
    report_tier = (
        "pit_delisting_complete_replay"
        if no_surv
        else "exploratory_survivorship_biased_replay"
    )
    snap_date = (
        _parse_date(universe_snapshot_date, "universe_snapshot_date").isoformat()
        if universe_snapshot_date is not None
        else end_d.isoformat()
    )

    metric_contaminated_flags = [session_contaminated_for_exec[i] for i in metric_indices]
    segments = _build_segments_for_run(
        spec=spec,
        sessions=metric_sessions,
        signal_dates=metric_sig_dates,
        portfolio_returns=metric_returns,
        benchmark_returns=metric_bench,
        risk_free_returns=metric_rf,
        risk_free_basis=risk_free_basis,
        signal_coverages=metric_sig_covs,
        session_contaminated_flags=metric_contaminated_flags,
    )

    sleeve_attribution: dict[str, Any] | None = None
    if is_multi_sleeve:
        sleeve_attribution = _compute_sleeve_attribution(
            spec=spec,
            sleeve_ids=sleeve_ids,
            raw_sessions=raw_sessions,
            pre_window_dates=pre_window_dates,
            metric_indices=metric_indices,
            metric_sessions=metric_sessions,
            metric_returns=metric_returns,
            metric_rf=metric_rf,
            metric_bench=metric_bench,
            metric_sig_dates=metric_sig_dates,
            eval_date_to_idx=eval_date_to_idx,
            settled_ic_by_session_and_sleeve=settled_ic_by_session_and_sleeve,
            decision_made_for_exec=decision_made_for_exec,
            decision_regime_for_exec=decision_regime_for_exec,
            decision_weights_for_exec=decision_weights_for_exec,
            decision_sleeve_scores_for_exec=decision_sleeve_scores_for_exec,
            decision_black_swans_for_exec=decision_black_swans_for_exec,
            bar_lookup=bar_lookup,
            delisting_map=delisting_map,
            initial_cash=float(initial_cash),
            equity_curve=equity_curve,
            net_return=four_pillars.get("total_return"),
            total_commission=total_commission,
            total_tax=total_tax,
            total_slippage_cost=total_slippage_cost,
            total_traded_notional=total_traded_notional,
            ticker_realized_pnl=ticker_realized_pnl,
            ticker_dividends=ticker_dividends,
            positions=positions,
        )

    summary = {
        **four_pillars,
        "start_date": raw_sessions[0].isoformat(),
        "end_date": raw_sessions[-1].isoformat(),
        "initial_cash": float(initial_cash),
        "ending_equity": float(prev_equity),
        "net_return": four_pillars.get("total_return"),
        "benchmark_symbol": spec.benchmark_ticker,
        "benchmark_coverage_ratio": benchmark_coverage_ratio,
        "benchmark_aligned_sessions_count": aligned_bench_count,
        "solver_status": solver_status_counts,
        "solver_status_counts": solver_status_counts,
        "total_attempted_orders": total_attempted_orders,
        "constrained_orders": constrained_orders,
        "order_constrained_ratio": order_constrained_ratio,
        "notional_constrained_ratio": notional_constrained_ratio,
        "filled_avg_slippage_bps": filled_avg_slippage_bps,
        "avg_cash_weight": avg_cash_weight,
        "signal_coverage_ratio": avg_signal_coverage,
        "trials_tested": int(trials_tested),
        "capacity_basis": spec.capacity_mode,
        "disclosures": {
            "survivorship_bias_disclosed": not no_surv,
            "universe_snapshot_date": snap_date,
            "price_basis": "dual_track_raw_exec_adj_signal",
            "benchmark_price_basis": (
                "price_return_index" if spec.benchmark_ticker == "^TWII" else "total_return_index"
            ),
            "benchmark_coverage_ratio": benchmark_coverage_ratio,
            "benchmark_aligned_sessions_count": aligned_bench_count,
            "risk_free_basis": risk_free_basis,
            "rf_fallback_count": int(rf_meta["rf_fallback_count"]),
            "capacity_basis": spec.capacity_mode,
            "adv_participation_rate": spec.adv_participation_rate,
            "missing_price_sessions": missing_price_sessions,
            "stale_sessions_count": stale_sessions_count,
            "stale_sessions_ratio": stale_sessions_ratio,
            "stale_metrics_impact": {
                "stale_valuation_policy": "last_valid_price_carry_forward",
                "stale_sessions_count": stale_sessions_count,
                "stale_sessions_ratio": stale_sessions_ratio,
                "non_stale_sample_count": len(non_stale_indices),
                "non_stale_total_return": non_stale_total_return,
                "non_stale_sharpe_annualized": non_stale_sharpe,
            },
            "delistings_settled": delistings_settled,
            "pit_verification": {
                "no_lookahead_verified": no_lookahead_verified,
                "pit_mode": spec.pit_mode,
                "locked_vintage_id": bundle["resolved_vintage"],
                "bar_pit_sessions_checked": pit_bar_sessions_checked,
                "bar_pit_rows_passed": int(pit_stats["pit_passed_count"]),
                "bar_pit_rejected_count": int(pit_stats["pit_rejected_count"]),
                "signal_pit_rejected_count": int(signal_pit_rejected_count),
                "rf_pit_rejected_count": int(rf_meta["rf_pit_rejected_count"]),
                "total_pit_rejected_count": total_pit_rejected,
            },
        },
    }

    run_row = {
        "run_id": resolved_run_id,
        "parent_run_id": parent_run_id,
        "sweep_id": sweep_id,
        "fold_id": fold_id,
        "trial_id": trial_id,
        "market": spec.market,
        "currency": spec.currency,
        "strategy_name": spec.strategy_name,
        "run_type": run_type,
        "report_tier": report_tier,
        "status": "completed" if four_pillars.get("status") != "invalid_non_finite_input" else "failed",
        "vintage_id": bundle["resolved_vintage"],
        "data_snapshot_sha256": run_data_snapshot_sha256,
        "code_version": resolved_code_version,
        "cost_schedule_version": costs.version,
        "no_pretraining_contamination": bool(no_pretraining_contamination),
        "no_oos_parameter_selection": bool(no_oos_parameter_selection),
        "no_survivorship_bias": no_surv,
        "no_lookahead_verified": bool(no_lookahead_verified),
        "trials_tested": int(trials_tested),
        "capacity_basis": spec.capacity_mode,
        "risk_free_basis": risk_free_basis,
        "config_sha256": spec.config_sha256,
        "config": spec.to_dict(),
        "summary": summary,
        "equity_curve": equity_curve,
        "trades": trades,
        "regime_history": regime_history if is_multi_sleeve else None,
        "sleeve_weights_history": sleeve_weights_history if is_multi_sleeve else None,
        "sleeve_attribution": sleeve_attribution,
        "created_at": datetime.now(timezone.utc),
    }

    if persist:
        _persist_backtest_run(db_mgr, run_row=run_row, segments=segments)

    return {
        **run_row,
        "anti_cheating_flags": {
            "no_pretraining_contamination": bool(no_pretraining_contamination),
            "no_oos_parameter_selection": bool(no_oos_parameter_selection),
            "no_survivorship_bias": no_surv,
            "no_lookahead_verified": bool(no_lookahead_verified),
        },
        "segments": segments,
    }


def run_portfolio_backtest(
    spec: StrategySpec,
    *,
    tickers: Sequence[str],
    start_date: date | str,
    end_date: date | str,
    initial_cash: float = 1_000_000.0,
    db_path: str | Path | None = None,
    persist: bool = True,
    parent_run_id: str | None = None,
    sweep_id: str | None = None,
    fold_id: str | None = None,
    trial_id: str | None = None,
    trials_tested: int = 1,
    no_oos_parameter_selection: bool = True,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    cost_schedule: CostSchedule | None = None,
    delistings: Mapping[str, Mapping[str, Any]] | None = None,
    no_survivorship_bias: bool = False,
    universe_snapshot_date: date | str | None = None,
    run_id: str | None = None,
    run_type: str = "single",
    code_version: str | None = None,
    db_manager: DuckDBManager | None = None,
    covariate_store: CovariateStore | None = None,
    forecast_store: ForecastStore | None = None,
) -> dict[str, Any]:
    """Run a single deterministic PIT portfolio backtest and optionally persist to DuckDB."""
    resolved_db = _resolve_db_path(db_path if db_path is not None else getattr(db_manager, "db_path", None))
    db_mgr = db_manager or DuckDBManager(db_path=resolved_db, init_schema=bool(persist))
    cov_store = covariate_store
    if cov_store is None and Path(resolved_db).exists():
        cov_store = CovariateStore(resolved_db)
    f_store = forecast_store
    if f_store is None and _needs_forecast_store(spec) and Path(resolved_db).exists():
        f_store = ForecastStore(resolved_db, read_only=True)

    return _execute_backtest_window(
        spec,
        tickers=tickers,
        start_d=_parse_date(start_date, "start_date"),
        end_d=_parse_date(end_date, "end_date"),
        initial_cash=initial_cash,
        db_mgr=db_mgr,
        covariate_store=cov_store,
        forecast_store=f_store,
        sector_map=sector_map,
        sector_classification_vintage=sector_classification_vintage,
        cost_schedule=cost_schedule,
        delistings=delistings,
        no_survivorship_bias=no_survivorship_bias,
        no_oos_parameter_selection=no_oos_parameter_selection,
        universe_snapshot_date=universe_snapshot_date,
        persist=persist,
        run_id=run_id,
        parent_run_id=parent_run_id,
        sweep_id=sweep_id,
        fold_id=fold_id,
        trial_id=trial_id,
        trials_tested=trials_tested,
        run_type=run_type,
        code_version=code_version,
    )


def _metric_distribution(values: Sequence[float | None]) -> dict[str, Any]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return {"count": 0, "median": None, "iqr": None, "q25": None, "q75": None, "min": None, "max": None}
    arr = np.array(finite, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "count": len(finite),
        "median": float(med),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _selection_score(summary: Mapping[str, Any], metric_name: str) -> tuple[float, float]:
    primary = _finite_float(summary.get(metric_name))
    secondary = _finite_float(summary.get("total_return"))
    return (
        primary if primary is not None else float("-inf"),
        secondary if secondary is not None else float("-inf"),
    )


def run_walk_forward_backtest(
    base_spec: StrategySpec,
    param_grid: Sequence[Mapping[str, Any]],
    *,
    tickers: Sequence[str],
    start_date: date | str,
    end_date: date | str,
    calibration_sessions: int = 120,
    test_sessions: int = 60,
    purge_sessions: int | None = None,
    embargo_sessions: int = 5,
    initial_cash: float = 1_000_000.0,
    selection_metric: str = "sharpe_annualized",
    db_path: str | Path | None = None,
    persist: bool = True,
    sweep_id: str | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    cost_schedule: CostSchedule | None = None,
    delistings: Mapping[str, Mapping[str, Any]] | None = None,
    no_survivorship_bias: bool = False,
    universe_snapshot_date: date | str | None = None,
    run_id: str | None = None,
    db_manager: DuckDBManager | None = None,
    covariate_store: CovariateStore | None = None,
    forecast_store: ForecastStore | None = None,
) -> dict[str, Any]:
    """Run Purged + Embargoed Walk-Forward backtest with strict fold isolation.

    Never concatenates discontinuous OOS fold equity curves into a single MDD.
    """
    if not param_grid:
        raise ValueError("param_grid must contain at least one candidate parameter dict")

    clean_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    start_d = _parse_date(start_date, "start_date")
    end_d = _parse_date(end_date, "end_date")
    candidates = [replace(base_spec, **dict(p)) for p in param_grid]
    horizon = max(c.forecast_horizon for c in candidates)
    max_hold = max(c.max_holding_days for c in candidates)
    eff_purge = max(horizon, max_hold) if purge_sessions is None else int(purge_sessions)

    validate_portfolio_walk_forward_params(
        test=test_sessions,
        horizon=horizon,
        max_holding_days=max_hold,
        purge_sessions=eff_purge,
    )

    resolved_db = _resolve_db_path(db_path if db_path is not None else getattr(db_manager, "db_path", None))
    db_mgr = db_manager or DuckDBManager(db_path=resolved_db, init_schema=bool(persist))
    cov_store = covariate_store or (CovariateStore(resolved_db) if Path(resolved_db).exists() else None)
    f_store = forecast_store or (
        ForecastStore(resolved_db, read_only=True)
        if _needs_forecast_store(base_spec) and Path(resolved_db).exists()
        else None
    )

    max_cov = max(c.cov_lookback_days for c in candidates)
    max_mom = max(c.momentum_lookback_days for c in candidates)
    bundle = _load_market_data_bundle(
        base_spec,
        clean_tickers,
        start_d,
        end_d,
        db_mgr,
        extra_lookback_days=max(max_cov, max_mom) * 3,
        covariate_store=cov_store,
        forecast_store=f_store,
        sector_map=sector_map,
    )
    session_strs = [d.isoformat() for d in bundle["sessions"]]
    folds = walk_forward_windows(
        session_strs,
        calibration=calibration_sessions,
        test=test_sessions,
        horizon=horizon,
        purge_sessions=eff_purge,
        embargo_sessions=embargo_sessions,
    )

    parent_id = _validate_run_id(run_id, "wf")
    resolved_sweep_id = sweep_id or f"wf_sweep_{parent_id}"
    resolved_code_version = _get_code_version()
    costs = cost_schedule or default_cost_schedule(base_spec.market, base_spec.cost_schedule_version)
    n_trials = len(candidates)

    fold_reports: list[dict[str, Any]] = []
    oos_hac_pvals: list[float | None] = []
    oos_rad_pvals: list[float | None] = []
    oos_sharpes: list[float | None] = []
    oos_alphas: list[float | None] = []
    oos_returns: list[float | None] = []
    oos_mdds: list[float | None] = []

    for f_idx, fold in enumerate(folds):
        fold_id = f"fold_{f_idx}"
        train_dates = [_parse_date(s, "train") for s in fold["train"]]
        test_dates = [_parse_date(s, "test") for s in fold["test"]]
        train_set = set(train_dates)
        test_set = set(test_dates)

        # In-sample candidate evaluation on full session grid masking prior embargoed indices
        train_span_sessions = [d for d in bundle["sessions"] if train_dates[0] <= d <= train_dates[-1]]
        masked_is_sessions = {d for d in train_span_sessions if d not in train_set}

        best_idx = 0
        best_score: tuple[float, float] | None = None
        is_leaderboard: list[dict[str, Any]] = []
        is_hac_pvals: list[float | None] = []
        is_rad_pvals: list[float | None] = []
        is_lookahead_flags: list[bool] = []

        for t_idx, cand in enumerate(candidates):
            is_res = _execute_backtest_window(
                cand,
                tickers=clean_tickers,
                start_d=train_dates[0],
                end_d=train_dates[-1],
                initial_cash=initial_cash,
                db_mgr=db_mgr,
                covariate_store=cov_store,
                forecast_store=f_store,
                data_bundle=bundle,
                allowed_sessions=None,
                masked_sessions=masked_is_sessions,
                sector_map=sector_map,
                sector_classification_vintage=sector_classification_vintage,
                cost_schedule=costs,
                delistings=delistings,
                no_survivorship_bias=no_survivorship_bias,
                no_oos_parameter_selection=False,
                universe_snapshot_date=universe_snapshot_date,
                persist=False,
                code_version=resolved_code_version,
            )
            is_sum = is_res["summary"]
            is_hac_pvals.append(is_sum.get("alpha_p_value_hac"))
            is_rad_pvals.append(is_sum.get("p_value_return_one_sided_rademacher"))
            is_lookahead_flags.append(bool(is_res["anti_cheating_flags"]["no_lookahead_verified"]))
            score = _selection_score(is_sum, selection_metric)
            is_leaderboard.append(
                {
                    "trial_index": t_idx,
                    "config_sha256": cand.config_sha256,
                    "is_metric": is_sum.get(selection_metric),
                    "is_total_return": is_sum.get("total_return"),
                    "is_sharpe": is_sum.get("sharpe_annualized"),
                    "alpha_p_value_hac": is_sum.get("alpha_p_value_hac"),
                    "p_value_return_one_sided_rademacher": is_sum.get("p_value_return_one_sided_rademacher"),
                }
            )
            if best_score is None or score > best_score:
                best_score = score
                best_idx = t_idx

        is_hac_adj = adjust_multiple_testing(is_hac_pvals)
        is_rad_adj = adjust_multiple_testing(is_rad_pvals)
        for t_idx, entry in enumerate(is_leaderboard):
            entry["alpha_p_value_hac_bonferroni"] = is_hac_adj["bonferroni_p_values"][t_idx]
            entry["alpha_p_value_hac_bh_fdr"] = is_hac_adj["bh_fdr_p_values"][t_idx]
            entry["p_value_return_bonferroni"] = is_rad_adj["bonferroni_p_values"][t_idx]
            entry["p_value_return_bh_fdr"] = is_rad_adj["bh_fdr_p_values"][t_idx]

        chosen_spec = candidates[best_idx]
        # OOS fold starts with fresh `initial_cash` and ZERO initial holdings
        oos_res = _execute_backtest_window(
            chosen_spec,
            tickers=clean_tickers,
            start_d=test_dates[0],
            end_d=test_dates[-1],
            initial_cash=initial_cash,
            db_mgr=db_mgr,
            covariate_store=cov_store,
            forecast_store=f_store,
            data_bundle=bundle,
            allowed_sessions=test_set,
            sector_map=sector_map,
            sector_classification_vintage=sector_classification_vintage,
            cost_schedule=costs,
            delistings=delistings,
            no_survivorship_bias=no_survivorship_bias,
            no_oos_parameter_selection=True,
            universe_snapshot_date=universe_snapshot_date,
            persist=persist,
            run_id=f"{parent_id}_{fold_id}",
            parent_run_id=parent_id,
            sweep_id=resolved_sweep_id,
            fold_id=fold_id,
            trial_id=f"trial_{best_idx}",
            trials_tested=n_trials,
            run_type="walk_forward_fold",
            code_version=resolved_code_version,
        )

        oos_sum = oos_res["summary"]
        oos_hac_pvals.append(oos_sum.get("alpha_p_value_hac"))
        oos_rad_pvals.append(oos_sum.get("p_value_return_one_sided_rademacher"))
        oos_sharpes.append(oos_sum.get("sharpe_annualized"))
        oos_alphas.append(oos_sum.get("capm_alpha_annualized"))
        oos_returns.append(oos_sum.get("total_return"))
        oos_mdds.append(oos_sum.get("max_drawdown"))

        fold_reports.append(
            {
                "fold_id": fold_id,
                "run_id": oos_res["run_id"],
                "train": fold["train"],
                "train_masked_embargo": [d.isoformat() for d in sorted(masked_is_sessions)],
                "purged": fold["purged"],
                "test": fold["test"],
                "embargo": fold["embargo"],
                "selected_trial_index": best_idx,
                "selected_params": dict(param_grid[best_idx]),
                "selected_config_sha256": chosen_spec.config_sha256,
                "selection_metric": selection_metric,
                "is_leaderboard": is_leaderboard,
                "is_multiple_testing": {
                    "trials_tested": n_trials,
                    "hac_alpha_family": is_hac_adj,
                    "rademacher_family": is_rad_adj,
                },
                "is_no_lookahead_verified": all(is_lookahead_flags) if is_lookahead_flags else False,
                "oos_summary": oos_sum,
                "oos_anti_cheating_flags": oos_res["anti_cheating_flags"],
            }
        )

    is_hac_primary = (
        fold_reports[-1]["is_multiple_testing"]["hac_alpha_family"]
        if fold_reports
        else adjust_multiple_testing([])
    )
    is_rad_primary = (
        fold_reports[-1]["is_multiple_testing"]["rademacher_family"]
        if fold_reports
        else adjust_multiple_testing([])
    )
    multiple_testing = {
        "sweep_id": resolved_sweep_id,
        "trials_tested": n_trials,
        "total_is_evaluations": len(fold_reports) * n_trials,
        "folds_count": len(fold_reports),
        "correction_scope": "in_sample_candidate_family_per_fold",
        "hac_alpha_family": {
            **is_hac_primary,
            "by_fold": [
                {"fold_id": fr["fold_id"], **fr["is_multiple_testing"]["hac_alpha_family"]}
                for fr in fold_reports
            ],
        },
        "rademacher_family": {
            **is_rad_primary,
            "by_fold": [
                {"fold_id": fr["fold_id"], **fr["is_multiple_testing"]["rademacher_family"]}
                for fr in fold_reports
            ],
        },
        "oos_selected_folds_hac_alpha_family": adjust_multiple_testing(oos_hac_pvals),
        "oos_selected_folds_rademacher_family": adjust_multiple_testing(oos_rad_pvals),
    }

    # Note: Discontinuous OOS folds are NEVER concatenated into one fake equity curve or MDD!
    summary = {
        "status": "completed" if fold_reports else "insufficient_samples",
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "calibration_sessions": calibration_sessions,
        "test_sessions": test_sessions,
        "purge_sessions": eff_purge,
        "embargo_sessions": embargo_sessions,
        "selection_metric": selection_metric,
        "folds_count": len(fold_reports),
        "trials_tested": n_trials,
        "concatenated_equity_curve_prohibited": True,
        "oos_distributions": {
            "total_return": _metric_distribution(oos_returns),
            "sharpe_annualized": _metric_distribution(oos_sharpes),
            "capm_alpha_annualized": _metric_distribution(oos_alphas),
            "max_drawdown": _metric_distribution(oos_mdds),
        },
        "multiple_testing": multiple_testing,
        "folds": [
            {
                "fold_id": fr["fold_id"],
                "run_id": fr["run_id"],
                "test_start": fr["test"][0],
                "test_end": fr["test"][-1],
                "selected_trial_index": fr["selected_trial_index"],
                "selected_config_sha256": fr["selected_config_sha256"],
                "total_return": fr["oos_summary"].get("total_return"),
                "sharpe_annualized": fr["oos_summary"].get("sharpe_annualized"),
                "capm_alpha_annualized": fr["oos_summary"].get("capm_alpha_annualized"),
                "max_drawdown": fr["oos_summary"].get("max_drawdown"),
            }
            for fr in fold_reports
        ],
    }

    rf_basis = fold_reports[0]["oos_summary"]["disclosures"]["risk_free_basis"] if fold_reports else base_spec.risk_free_source
    parent_row = {
        "run_id": parent_id,
        "parent_run_id": None,
        "sweep_id": resolved_sweep_id,
        "fold_id": None,
        "trial_id": None,
        "market": base_spec.market,
        "currency": base_spec.currency,
        "strategy_name": base_spec.strategy_name,
        "run_type": "walk_forward",
        "report_tier": "pit_delisting_complete_replay" if no_survivorship_bias else "exploratory_survivorship_biased_replay",
        "status": summary["status"],
        "vintage_id": bundle["resolved_vintage"],
        "data_snapshot_sha256": bundle["data_snapshot_sha256"],
        "code_version": resolved_code_version,
        "cost_schedule_version": costs.version,
        "no_pretraining_contamination": (
            all(fr["oos_anti_cheating_flags"]["no_pretraining_contamination"] for fr in fold_reports)
            if fold_reports
            else base_spec.signal_source != "foundation_model"
        ),
        "no_oos_parameter_selection": True,
        "no_survivorship_bias": bool(no_survivorship_bias),
        "no_lookahead_verified": bool(
            fold_reports
            and all(
                fr["oos_anti_cheating_flags"]["no_lookahead_verified"]
                and fr["is_no_lookahead_verified"]
                for fr in fold_reports
            )
        ),
        "trials_tested": n_trials,
        "capacity_basis": base_spec.capacity_mode,
        "risk_free_basis": rf_basis,
        "config_sha256": base_spec.config_sha256,
        "config": {"base_spec": base_spec.to_dict(), "param_grid": [dict(p) for p in param_grid]},
        "summary": summary,
        "equity_curve": [],
        "trades": [],
        "created_at": datetime.now(timezone.utc),
    }

    if persist:
        _persist_backtest_run(db_mgr, run_row=parent_row, segments=[])

    return {
        **parent_row,
        "folds": fold_reports,
        "multiple_testing": multiple_testing,
    }


def run_parameter_stability_grid(
    base_spec: StrategySpec,
    param_grid: Sequence[Mapping[str, Any]],
    *,
    tickers: Sequence[str],
    start_date: date | str,
    end_date: date | str,
    initial_cash: float = 1_000_000.0,
    db_path: str | Path | None = None,
    persist: bool = True,
    sweep_id: str | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    cost_schedule: CostSchedule | None = None,
    delistings: Mapping[str, Mapping[str, Any]] | None = None,
    no_survivorship_bias: bool = False,
    universe_snapshot_date: date | str | None = None,
    run_id: str | None = None,
    db_manager: DuckDBManager | None = None,
    covariate_store: CovariateStore | None = None,
    forecast_store: ForecastStore | None = None,
) -> dict[str, Any]:
    """Evaluate parameter grid under shared `sweep_id` with Bonferroni & BH-FDR corrections."""
    if not param_grid:
        raise ValueError("param_grid must contain at least one candidate")

    clean_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    start_d = _parse_date(start_date, "start_date")
    end_d = _parse_date(end_date, "end_date")
    candidates = [replace(base_spec, **dict(p)) for p in param_grid]

    resolved_db = _resolve_db_path(db_path if db_path is not None else getattr(db_manager, "db_path", None))
    db_mgr = db_manager or DuckDBManager(db_path=resolved_db, init_schema=bool(persist))
    cov_store = covariate_store or (CovariateStore(resolved_db) if Path(resolved_db).exists() else None)
    f_store = forecast_store or (
        ForecastStore(resolved_db, read_only=True)
        if _needs_forecast_store(base_spec) and Path(resolved_db).exists()
        else None
    )

    extra_lb = max(max(c.cov_lookback_days, c.momentum_lookback_days) for c in candidates) * 3
    bundle = _load_market_data_bundle(
        base_spec,
        clean_tickers,
        start_d,
        end_d,
        db_mgr,
        extra_lookback_days=extra_lb,
        covariate_store=cov_store,
        forecast_store=f_store,
        sector_map=sector_map,
    )
    parent_id = _validate_run_id(run_id, "grid")
    resolved_sweep_id = sweep_id or f"sweep_{parent_id}"
    resolved_code_version = _get_code_version()
    costs = cost_schedule or default_cost_schedule(base_spec.market, base_spec.cost_schedule_version)
    n_trials = len(candidates)

    trial_results: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        res = _execute_backtest_window(
            cand,
            tickers=clean_tickers,
            start_d=start_d,
            end_d=end_d,
            initial_cash=initial_cash,
            db_mgr=db_mgr,
            covariate_store=cov_store,
            forecast_store=f_store,
            data_bundle=bundle,
            sector_map=sector_map,
            sector_classification_vintage=sector_classification_vintage,
            cost_schedule=costs,
            delistings=delistings,
            no_survivorship_bias=no_survivorship_bias,
            no_oos_parameter_selection=True,
            universe_snapshot_date=universe_snapshot_date,
            persist=persist,
            run_id=f"{parent_id}_t{idx}",
            parent_run_id=parent_id,
            sweep_id=resolved_sweep_id,
            trial_id=f"trial_{idx}",
            trials_tested=n_trials,
            run_type="grid_trial",
            code_version=resolved_code_version,
        )
        trial_results.append(res)

    hac_raw = [r["summary"].get("alpha_p_value_hac") for r in trial_results]
    rad_raw = [r["summary"].get("p_value_return_one_sided_rademacher") for r in trial_results]
    hac_adj = adjust_multiple_testing(hac_raw)
    rad_adj = adjust_multiple_testing(rad_raw)

    distributions = {
        "total_return": _metric_distribution([r["summary"].get("total_return") for r in trial_results]),
        "sharpe_annualized": _metric_distribution([r["summary"].get("sharpe_annualized") for r in trial_results]),
        "capm_alpha_annualized": _metric_distribution([r["summary"].get("capm_alpha_annualized") for r in trial_results]),
        "max_drawdown": _metric_distribution([r["summary"].get("max_drawdown") for r in trial_results]),
        "information_ratio": _metric_distribution([r["summary"].get("information_ratio") for r in trial_results]),
    }

    trials_table = []
    for idx, r in enumerate(trial_results):
        s = r["summary"]
        trials_table.append(
            {
                "trial_id": f"trial_{idx}",
                "run_id": r["run_id"],
                "params": dict(param_grid[idx]),
                "config_sha256": r["config_sha256"],
                "total_return": s.get("total_return"),
                "sharpe_annualized": s.get("sharpe_annualized"),
                "capm_alpha_annualized": s.get("capm_alpha_annualized"),
                "max_drawdown": s.get("max_drawdown"),
                "alpha_p_value_hac": hac_raw[idx],
                "alpha_p_value_hac_bonferroni": hac_adj["bonferroni_p_values"][idx],
                "alpha_p_value_hac_bh_fdr": hac_adj["bh_fdr_p_values"][idx],
                "p_value_return_one_sided_rademacher": rad_raw[idx],
                "p_value_return_bonferroni": rad_adj["bonferroni_p_values"][idx],
                "p_value_return_bh_fdr": rad_adj["bh_fdr_p_values"][idx],
            }
        )

    multiple_testing = {
        "sweep_id": resolved_sweep_id,
        "trials_tested": n_trials,
        "hac_alpha_family": hac_adj,
        "rademacher_family": rad_adj,
    }
    first_sum = trial_results[0]["summary"]
    summary = {
        **first_sum,
        "sweep_id": resolved_sweep_id,
        "trials_tested": n_trials,
        "distributions": distributions,
        "multiple_testing": multiple_testing,
        "trials": trials_table,
    }

    parent_row = {
        "run_id": parent_id,
        "parent_run_id": None,
        "sweep_id": resolved_sweep_id,
        "fold_id": None,
        "trial_id": None,
        "market": base_spec.market,
        "currency": base_spec.currency,
        "strategy_name": base_spec.strategy_name,
        "run_type": "grid_sweep",
        "report_tier": "pit_delisting_complete_replay" if no_survivorship_bias else "exploratory_survivorship_biased_replay",
        "status": "completed",
        "vintage_id": bundle["resolved_vintage"],
        "data_snapshot_sha256": bundle["data_snapshot_sha256"],
        "code_version": resolved_code_version,
        "cost_schedule_version": costs.version,
        "no_pretraining_contamination": all(r["anti_cheating_flags"]["no_pretraining_contamination"] for r in trial_results),
        "no_oos_parameter_selection": True,
        "no_survivorship_bias": bool(no_survivorship_bias),
        "no_lookahead_verified": bool(trial_results and all(r["anti_cheating_flags"]["no_lookahead_verified"] for r in trial_results)),
        "trials_tested": n_trials,
        "capacity_basis": base_spec.capacity_mode,
        "risk_free_basis": trial_results[0]["risk_free_basis"],
        "config_sha256": base_spec.config_sha256,
        "config": {"base_spec": base_spec.to_dict(), "param_grid": [dict(p) for p in param_grid]},
        "summary": summary,
        "equity_curve": trial_results[0]["equity_curve"],
        "trades": [],
        "created_at": datetime.now(timezone.utc),
    }
    if persist:
        _persist_backtest_run(db_mgr, run_row=parent_row, segments=[])

    return {
        **parent_row,
        "sweep_id": resolved_sweep_id,
        "trials_tested": n_trials,
        "distributions": distributions,
        "multiple_testing": multiple_testing,
        "trials": trials_table,
    }


def run_capacity_sweep(
    spec: StrategySpec,
    capitals: Sequence[float] = (1_000_000.0, 10_000_000.0, 50_000_000.0, 100_000_000.0),
    *,
    tickers: Sequence[str],
    start_date: date | str,
    end_date: date | str,
    db_path: str | Path | None = None,
    persist: bool = True,
    sweep_id: str | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    cost_schedule: CostSchedule | None = None,
    delistings: Mapping[str, Mapping[str, Any]] | None = None,
    no_survivorship_bias: bool = False,
    universe_snapshot_date: date | str | None = None,
    run_id: str | None = None,
    db_manager: DuckDBManager | None = None,
    covariate_store: CovariateStore | None = None,
    forecast_store: ForecastStore | None = None,
) -> dict[str, Any]:
    """Run identical strategy across capital scales to quantify capacity & slippage impact."""
    cap_list = [float(c) for c in capitals]
    if not cap_list or any(not math.isfinite(c) or c <= 0.0 for c in cap_list):
        raise ValueError("capitals must be a non-empty sequence of positive finite numbers")

    clean_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    start_d = _parse_date(start_date, "start_date")
    end_d = _parse_date(end_date, "end_date")
    resolved_db = _resolve_db_path(db_path if db_path is not None else getattr(db_manager, "db_path", None))
    db_mgr = db_manager or DuckDBManager(db_path=resolved_db, init_schema=bool(persist))
    cov_store = covariate_store or (CovariateStore(resolved_db) if Path(resolved_db).exists() else None)
    f_store = forecast_store or (
        ForecastStore(resolved_db, read_only=True)
        if _needs_forecast_store(spec) and Path(resolved_db).exists()
        else None
    )

    bundle = _load_market_data_bundle(
        spec,
        clean_tickers,
        start_d,
        end_d,
        db_mgr,
        covariate_store=cov_store,
        forecast_store=f_store,
        sector_map=sector_map,
    )
    parent_id = _validate_run_id(run_id, "cap")
    resolved_sweep_id = sweep_id or f"cap_sweep_{parent_id}"
    resolved_code_version = _get_code_version()
    costs = cost_schedule or default_cost_schedule(spec.market, spec.cost_schedule_version)

    curve: list[dict[str, Any]] = []
    child_runs: list[dict[str, Any]] = []
    for idx, cap in enumerate(cap_list):
        res = _execute_backtest_window(
            spec,
            tickers=clean_tickers,
            start_d=start_d,
            end_d=end_d,
            initial_cash=cap,
            db_mgr=db_mgr,
            covariate_store=cov_store,
            forecast_store=f_store,
            data_bundle=bundle,
            sector_map=sector_map,
            sector_classification_vintage=sector_classification_vintage,
            cost_schedule=costs,
            delistings=delistings,
            no_survivorship_bias=no_survivorship_bias,
            no_oos_parameter_selection=True,
            universe_snapshot_date=universe_snapshot_date,
            persist=persist,
            run_id=f"{parent_id}_c{idx}",
            parent_run_id=parent_id,
            sweep_id=resolved_sweep_id,
            trial_id=f"cap_{int(round(cap))}",
            trials_tested=len(cap_list),
            run_type="capacity_trial",
            code_version=resolved_code_version,
        )
        s = res["summary"]
        child_runs.append(res)
        curve.append(
            {
                "run_id": res["run_id"],
                "initial_cash": float(cap),
                "net_return": s.get("total_return"),
                "capm_alpha_annualized": s.get("capm_alpha_annualized"),
                "sharpe_annualized": s.get("sharpe_annualized"),
                "max_drawdown": s.get("max_drawdown"),
                "avg_cash_weight": s.get("avg_cash_weight"),
                "order_constrained_ratio": s.get("order_constrained_ratio"),
                "notional_constrained_ratio": s.get("notional_constrained_ratio"),
                "filled_avg_slippage_bps": s.get("filled_avg_slippage_bps"),
            }
        )

    base_res = child_runs[0]
    summary = {
        **base_res["summary"],
        "capacity_sweep": curve,
    }
    parent_row = {
        "run_id": parent_id,
        "parent_run_id": None,
        "sweep_id": resolved_sweep_id,
        "fold_id": None,
        "trial_id": None,
        "market": spec.market,
        "currency": spec.currency,
        "strategy_name": spec.strategy_name,
        "run_type": "capacity_sweep",
        "report_tier": base_res["report_tier"],
        "status": "completed",
        "vintage_id": bundle["resolved_vintage"],
        "data_snapshot_sha256": bundle["data_snapshot_sha256"],
        "code_version": resolved_code_version,
        "cost_schedule_version": costs.version,
        "no_pretraining_contamination": base_res["anti_cheating_flags"]["no_pretraining_contamination"],
        "no_oos_parameter_selection": True,
        "no_survivorship_bias": bool(no_survivorship_bias),
        "no_lookahead_verified": bool(child_runs and all(r["anti_cheating_flags"]["no_lookahead_verified"] for r in child_runs)),
        "trials_tested": len(cap_list),
        "capacity_basis": spec.capacity_mode,
        "risk_free_basis": base_res["risk_free_basis"],
        "config_sha256": spec.config_sha256,
        "config": {"spec": spec.to_dict(), "capitals": cap_list},
        "summary": summary,
        "equity_curve": base_res["equity_curve"],
        "trades": [],
        "created_at": datetime.now(timezone.utc),
    }
    if persist:
        _persist_backtest_run(db_mgr, run_row=parent_row, segments=[])

    return {
        **parent_row,
        "capacity_sweep": curve,
        "runs": child_runs,
    }


def run_arena_comparison(
    specs: Sequence[StrategySpec],
    *,
    tickers: Sequence[str],
    start_date: date | str,
    end_date: date | str,
    initial_cash: float = 1_000_000.0,
    db_path: str | Path | None = None,
    persist: bool = True,
    sweep_id: str | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    cost_schedule: CostSchedule | None = None,
    delistings: Mapping[str, Mapping[str, Any]] | None = None,
    no_survivorship_bias: bool = False,
    universe_snapshot_date: date | str | None = None,
    run_id: str | None = None,
    db_manager: DuckDBManager | None = None,
    covariate_store: CovariateStore | None = None,
    forecast_store: ForecastStore | None = None,
) -> dict[str, Any]:
    """Compare factor and foundation-model strategies on a common window.

    Separates `pre_cutoff_contaminated` and `post_cutoff_clean` segments and bars
    contaminated segments from ever ranking as #1 clean OOS winner.
    """
    if not specs:
        raise ValueError("specs must contain at least one StrategySpec")

    markets = {s.market for s in specs}
    currencies = {s.currency for s in specs}
    if len(markets) != 1 or len(currencies) != 1:
        raise ValueError("arena comparison requires all StrategySpecs to share a single market and currency")

    base_spec = specs[0]
    clean_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    start_d = _parse_date(start_date, "start_date")
    end_d = _parse_date(end_date, "end_date")
    resolved_db = _resolve_db_path(db_path if db_path is not None else getattr(db_manager, "db_path", None))
    db_mgr = db_manager or DuckDBManager(db_path=resolved_db, init_schema=bool(persist))
    cov_store = covariate_store or (CovariateStore(resolved_db) if Path(resolved_db).exists() else None)
    f_store = forecast_store or (ForecastStore(resolved_db, read_only=True) if Path(resolved_db).exists() else None)

    extra_lb = max(max(s.cov_lookback_days, s.momentum_lookback_days) for s in specs) * 3
    bundle = _load_market_data_bundle(
        base_spec,
        clean_tickers,
        start_d,
        end_d,
        db_mgr,
        extra_lookback_days=extra_lb,
        covariate_store=cov_store,
        forecast_store=f_store,
        sector_map=sector_map,
    )
    common_sessions = bundle["sessions"]
    common_start = common_sessions[0].isoformat() if common_sessions else start_d.isoformat()
    common_end = common_sessions[-1].isoformat() if common_sessions else end_d.isoformat()

    parent_id = _validate_run_id(run_id, "arena")
    resolved_sweep_id = sweep_id or f"arena_{parent_id}"
    resolved_code_version = _get_code_version()
    costs = cost_schedule or default_cost_schedule(base_spec.market, base_spec.cost_schedule_version)

    contender_runs: list[dict[str, Any]] = []
    arena_rows: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs):
        res = _execute_backtest_window(
            spec,
            tickers=clean_tickers,
            start_d=start_d,
            end_d=end_d,
            initial_cash=initial_cash,
            db_mgr=db_mgr,
            covariate_store=cov_store,
            forecast_store=f_store,
            data_bundle=bundle,
            sector_map=sector_map,
            sector_classification_vintage=sector_classification_vintage,
            cost_schedule=costs,
            delistings=delistings,
            no_survivorship_bias=no_survivorship_bias,
            no_oos_parameter_selection=True,
            universe_snapshot_date=universe_snapshot_date,
            persist=persist,
            run_id=f"{parent_id}_c{idx}",
            parent_run_id=parent_id,
            sweep_id=resolved_sweep_id,
            trial_id=f"contender_{idx}",
            trials_tested=len(specs),
            run_type="arena_contender",
            code_version=resolved_code_version,
        )
        contender_runs.append(res)
        flags = res["anti_cheating_flags"]

        for seg in res["segments"]:
            seg_sum = seg["summary"]
            contaminated = bool(seg["pretraining_contaminated"])
            eligible = (not contaminated) and bool(flags["no_oos_parameter_selection"]) and bool(flags["no_lookahead_verified"])
            arena_rows.append(
                {
                    "run_id": res["run_id"],
                    "strategy_name": spec.strategy_name,
                    "signal_source": spec.signal_source,
                    "model_name": spec.model_name,
                    "config_sha256": spec.config_sha256,
                    "segment_name": seg["segment_name"],
                    "start_date": seg["start_date"],
                    "end_date": seg["end_date"],
                    "common_window_start": common_start,
                    "common_window_end": common_end,
                    "pretraining_contaminated": contaminated,
                    "clean_oos_winner_eligible": eligible,
                    "signal_coverage_ratio": seg["signal_coverage_ratio"],
                    "overall_signal_coverage_ratio": res["summary"].get("signal_coverage_ratio"),
                    "total_return": seg_sum.get("total_return"),
                    "capm_alpha_annualized": seg_sum.get("capm_alpha_annualized"),
                    "sharpe_annualized": seg_sum.get("sharpe_annualized"),
                    "max_drawdown": seg_sum.get("max_drawdown"),
                    "alpha_p_value_hac": seg_sum.get("alpha_p_value_hac"),
                    "anti_cheating_flags": flags,
                    "report_tier": res["report_tier"],
                }
            )

    eligible_clean = [row for row in arena_rows if row["clean_oos_winner_eligible"]]
    clean_oos_ranking = sorted(
        eligible_clean,
        key=lambda r: (
            _selection_score(
                {
                    "sharpe_annualized": r.get("sharpe_annualized"),
                    "total_return": r.get("total_return"),
                },
                "sharpe_annualized",
            ),
            r["strategy_name"],
        ),
        reverse=True,
    )
    clean_oos_winner = clean_oos_ranking[0] if clean_oos_ranking else None

    first_res = contender_runs[0]
    summary = {
        **first_res["summary"],
        "common_window_start": common_start,
        "common_window_end": common_end,
        "arena_comparison": arena_rows,
        "clean_oos_ranking": clean_oos_ranking,
        "clean_oos_winner": clean_oos_winner,
        "contenders_count": len(specs),
    }

    parent_row = {
        "run_id": parent_id,
        "parent_run_id": None,
        "sweep_id": resolved_sweep_id,
        "fold_id": None,
        "trial_id": None,
        "market": base_spec.market,
        "currency": base_spec.currency,
        "strategy_name": "arena_comparison",
        "run_type": "arena_compare",
        "report_tier": first_res["report_tier"],
        "status": "completed",
        "vintage_id": bundle["resolved_vintage"],
        "data_snapshot_sha256": bundle["data_snapshot_sha256"],
        "code_version": resolved_code_version,
        "cost_schedule_version": costs.version,
        "no_pretraining_contamination": all(r["anti_cheating_flags"]["no_pretraining_contamination"] for r in contender_runs),
        "no_oos_parameter_selection": True,
        "no_survivorship_bias": bool(no_survivorship_bias),
        "no_lookahead_verified": bool(contender_runs and all(r["anti_cheating_flags"]["no_lookahead_verified"] for r in contender_runs)),
        "trials_tested": len(specs),
        "capacity_basis": base_spec.capacity_mode,
        "risk_free_basis": first_res["risk_free_basis"],
        "config_sha256": compute_canonical_sha256([s.to_dict() for s in specs]),
        "config": {"specs": [s.to_dict() for s in specs]},
        "summary": summary,
        "equity_curve": first_res["equity_curve"],
        "trades": [],
        "created_at": datetime.now(timezone.utc),
    }
    if persist:
        _persist_backtest_run(db_mgr, run_row=parent_row, segments=[])

    return {
        **parent_row,
        "common_window_start": common_start,
        "common_window_end": common_end,
        "arena_comparison": arena_rows,
        "clean_oos_ranking": clean_oos_ranking,
        "clean_oos_winner": clean_oos_winner,
        "contenders": contender_runs,
    }
