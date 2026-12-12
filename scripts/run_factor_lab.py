#!/usr/bin/env python3
"""Offline Point-in-Time (PIT) Factor Research Lab CLI."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import duckdb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from backtest.factor_lab import run_factor_lab
from backtest.regime_allocator import AlphaSleeveSpec, RegimeAllocatorSpec
from backtest.signal_engine import (
    StrategySpec,
    generate_multi_sleeve_signals,
    market_decision_timestamp,
)
from core.market_calendar import MarketCalendar
from data.covariate_store import CovariateStore
from data.duckdb_manager import DuckDBManager

_SUPPORTED_FACTORS: tuple[str, ...] = (
    "momentum",
    "ma_pullback",
    "low_vol",
    "institutional_flow",
    "fundamental_pit",
)
_MACRO_SERIES_IDS: tuple[str, ...] = (
    "VIX",
    "HYG_IEF_PRICE_RATIO",
    "HYG",
    "IEF",
    "UST_10Y_2Y",
    "UST_10Y",
    "UST_2Y",
)


def _parse_tickers(raw: Sequence[str] | None) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for token in raw:
        for part in str(token).split(","):
            tk = part.strip().upper()
            if tk and tk not in seen:
                seen.add(tk)
                out.append(tk)
    return out


def _parse_factors(raw: str | None) -> list[str]:
    if not raw or not str(raw).strip():
        raise ValueError("--factors must not be empty")
    out: list[str] = []
    seen: set[str] = set()
    for part in str(raw).split(","):
        fname = part.strip()
        if not fname:
            continue
        if fname not in _SUPPORTED_FACTORS:
            raise ValueError(
                f"unsupported factor {fname!r}; expected one of {_SUPPORTED_FACTORS}"
            )
        if fname not in seen:
            seen.add(fname)
            out.append(fname)
    if not out:
        raise ValueError("--factors must resolve to at least one factor")
    return out


def _parse_horizons(raw: str | None) -> list[int]:
    if not raw or not str(raw).strip():
        return [1, 5, 10, 20]
    out: list[int] = []
    for part in str(raw).split(","):
        s = part.strip()
        if not s:
            continue
        val = int(s)
        if val < 1:
            raise ValueError(f"horizon must be >= 1, got {val}")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError("--horizons must resolve to at least one integer >= 1")
    return out


def _load_json_arg(raw: str) -> Any:
    text = str(raw).strip()
    if text.startswith("@"):
        return json.loads(Path(text[1:]).read_text(encoding="utf-8"))
    return json.loads(text)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _load_covariate_store_if_populated(
    db_mgr: DuckDBManager,
    end_decision_utc: datetime,
    pit_mode: str,
) -> tuple[CovariateStore | None, dict[str, list[dict[str, Any]]] | None]:
    db_path = getattr(db_mgr, "db_path", None)
    if not db_path or db_path == ":memory:" or not os.path.exists(db_path):
        return None, None
    try:
        with db_mgr._get_connection(read_only=True) as con:
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            if "covariate_observations" not in tables:
                return None, None
            row = con.execute("SELECT COUNT(*) FROM covariate_observations").fetchone()
            if not row or int(row[0]) <= 0:
                return None, None
    except Exception:
        return None, None

    cov_store = CovariateStore(db_path)
    cov_mode = "live_pit" if pit_mode == "live_pit" else "replay"
    macro_obs = cov_store.get_observations_batch(
        _MACRO_SERIES_IDS,
        as_of=end_decision_utc,
        include_revisions=True,
        mode=cov_mode,
    )
    return cov_store, macro_obs


def _load_prior_family_state(
    db_mgr: DuckDBManager,
    research_family_id: str,
) -> tuple[list[dict[str, Any]], int]:
    try:
        prior_runs = db_mgr.get_family_run_pvalues(research_family_id)
    except duckdb.CatalogException:
        return [], 1

    prior_pvalues: list[dict[str, Any]] = []
    max_version = 0
    for row in prior_runs:
        ver = int(row.get("family_correction_version") or 0)
        if ver > max_version:
            max_version = ver
        run_pvals = row.get("run_pvalues")
        if isinstance(run_pvals, list):
            for entry in run_pvals:
                if isinstance(entry, Mapping):
                    prior_pvalues.append(dict(entry))
                else:
                    prior_pvalues.append({"p_value": entry})

    next_version = max_version + 1 if prior_runs else 1
    return prior_pvalues, next_version


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run offline PIT cross-sectional Factor Research Lab diagnostics."
    )
    p.add_argument("--market", choices=("TW", "US"), default="TW")
    p.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    p.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    p.add_argument(
        "--tickers",
        nargs="+",
        required=True,
        help="Comma- or space-separated ticker list",
    )
    p.add_argument(
        "--benchmark",
        default="",
        help="Benchmark ticker (default: 0050.TW for TW, SPY for US)",
    )
    p.add_argument(
        "--factors",
        default="momentum,ma_pullback,low_vol",
        help=(
            "Comma-separated factors "
            "(e.g. momentum,ma_pullback,low_vol,institutional_flow,fundamental_pit)"
        ),
    )
    p.add_argument(
        "--horizons",
        default="1,5,10,20",
        help="Comma-separated forward horizons in trading sessions (default: 1,5,10,20)",
    )
    p.add_argument(
        "--neutralization",
        choices=("none", "sector", "beta", "sector_beta"),
        default="none",
    )
    p.add_argument(
        "--research-family-id",
        default="default",
        help="Research family ID for cumulative non-double-counted BH-FDR / Bonferroni",
    )
    p.add_argument(
        "--pit-mode",
        choices=("replay_vintage_id", "live_pit"),
        default="replay_vintage_id",
    )
    p.add_argument("--vintage-id", default=None, help="Explicit PIT vintage_id")
    p.add_argument("--db-path", default=None, help="DuckDB file path")
    p.add_argument(
        "--no-persist",
        action="store_true",
        help="Do not persist factor_research_runs row to DuckDB",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Optional output file path to write strict JSON report",
    )
    p.add_argument(
        "--sector-map-json",
        default=None,
        help="Optional JSON dict (or @path/to/sector_map.json) mapping ticker -> sector",
    )
    p.add_argument(
        "--sector-vintage",
        default=None,
        help="Sector classification vintage label (default: current_static_snapshot when sector used)",
    )
    p.add_argument("--n-quantiles", type=int, default=5)
    p.add_argument("--min-valid-tickers", type=int, default=5)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    mkt = str(args.market).strip().upper()
    tickers = _parse_tickers(args.tickers)
    if not tickers:
        parser.error("--tickers must resolve to at least one ticker")

    start_d = date.fromisoformat(str(args.start).strip()[:10])
    end_d = date.fromisoformat(str(args.end).strip()[:10])
    if start_d > end_d:
        raise ValueError(f"start ({start_d}) must be <= end ({end_d})")

    benchmark = (
        args.benchmark.strip().upper()
        if args.benchmark and args.benchmark.strip()
        else ("0050.TW" if mkt == "TW" else "SPY")
    )
    factors = _parse_factors(args.factors)
    horizons = _parse_horizons(args.horizons)
    research_family_id = str(args.research_family_id or "default").strip() or "default"
    persist = not bool(args.no_persist)

    sector_map: dict[str, str] | None = None
    if args.sector_map_json is not None:
        raw_smap = _load_json_arg(args.sector_map_json)
        if not isinstance(raw_smap, Mapping):
            raise ValueError("--sector-map-json must decode to a JSON object")
        sector_map = {str(k).strip().upper(): str(v).strip() for k, v in raw_smap.items() if str(k).strip()}

    db_mgr = DuckDBManager(db_path=args.db_path, init_schema=persist)
    end_decision_utc = market_decision_timestamp(end_d, mkt).astimezone(timezone.utc)

    eval_sessions: list[date] = []
    cur_d = start_d
    while cur_d <= end_d:
        if MarketCalendar.is_trading_day(cur_d, market_or_ticker=mkt):
            eval_sessions.append(cur_d)
        cur_d += timedelta(days=1)
    if len(eval_sessions) < 2:
        raise ValueError(
            "at least 2 MarketCalendar trading sessions are required within [start, end]"
        )

    query_start_d = start_d - timedelta(days=240)
    all_query_tickers = list(dict.fromkeys([*tickers, benchmark]))
    explicit_vintage = str(args.vintage_id).strip() if args.vintage_id is not None else ""

    if args.pit_mode == "replay_vintage_id":
        if not explicit_vintage:
            raise ValueError("explicit --vintage-id is required in replay_vintage_id mode")
        locked_vintage: str | None = explicit_vintage
        raw_rows = db_mgr.query_backtest_daily_bars(
            market=mkt,
            tickers=all_query_tickers,
            start_date=query_start_d,
            end_date=end_d,
            decision_at=end_decision_utc,
            mode=args.pit_mode,
            vintage_id=locked_vintage,
        )
        all_bars_by_ticker: dict[str, list[dict[str, Any]]] = {tk: [] for tk in all_query_tickers}
        for row in raw_rows:
            tk = str(row["ticker"]).upper()
            all_bars_by_ticker.setdefault(tk, []).append(row)
        bars_by_ticker: dict[str, list[dict[str, Any]]] = {
            tk: all_bars_by_ticker.get(tk, []) for tk in tickers
        }
        benchmark_bars = all_bars_by_ticker.get(benchmark, [])
    else:
        locked_vintage = explicit_vintage or None
        all_bars_by_ticker = {tk: [] for tk in all_query_tickers}
        bars_by_ticker = {tk: [] for tk in tickers}
        benchmark_bars = []

    cov_store, resolved_macro_obs = _load_covariate_store_if_populated(
        db_mgr, end_decision_utc, args.pit_mode
    )

    n_factors = len(factors)
    sleeves = tuple(
        AlphaSleeveSpec(
            sleeve_id=f_name,
            sleeve_type=f_name,
            base_weight=1.0 / float(n_factors),
            min_weight=0.0,
            max_weight=1.0,
        )
        for f_name in factors
    )
    spec = StrategySpec(
        strategy_name=f"factor_lab_{research_family_id}",
        market=mkt,
        currency="TWD" if mkt == "TW" else "USD",
        signal_source="multi_sleeve",
        benchmark_ticker=benchmark,
        cost_schedule_version="tw-stock-v1" if mkt == "TW" else "us-equity-v1",
        min_valid_tickers=args.min_valid_tickers,
        pit_mode=args.pit_mode,
        vintage_id=locked_vintage,
        sleeves=sleeves,
        regime_allocator=RegimeAllocatorSpec(
            mode="static",
            min_sleeve_weight=0.0,
            max_sleeve_weight=1.0,
        ),
    )

    factor_panel: dict[str, dict[date, dict[str, float]]] = {f_name: {} for f_name in factors}
    excluded_tickers_by_session: dict[date, list[str]] = {}
    signal_lookahead_ok = True
    has_any_panel_entry = False
    last_session_vintage: str | None = None
    bars_by_decision_date: dict[date, dict[str, list[dict[str, Any]]]] | None = (
        {} if args.pit_mode == "live_pit" else None
    )
    benchmark_bars_by_decision_date: dict[date, list[dict[str, Any]]] | None = (
        {} if args.pit_mode == "live_pit" else None
    )

    for session_d in eval_sessions:
        session_decision_utc = market_decision_timestamp(session_d, mkt).astimezone(timezone.utc)
        if args.pit_mode == "live_pit":
            if explicit_vintage:
                session_vintage: str | None = explicit_vintage
            elif hasattr(db_mgr, "resolve_visible_vintage"):
                try:
                    session_vintage = db_mgr.resolve_visible_vintage(
                        mkt, session_decision_utc, mode="live_pit"
                    )
                except duckdb.CatalogException:
                    session_vintage = None
            else:
                session_vintage = None

            if session_vintage:
                last_session_vintage = session_vintage
                session_rows = db_mgr.query_backtest_daily_bars(
                    market=mkt,
                    tickers=all_query_tickers,
                    start_date=query_start_d,
                    end_date=session_d,
                    decision_at=session_decision_utc,
                    mode="live_pit",
                    vintage_id=session_vintage,
                )
            else:
                session_rows = []

            session_all_bars: dict[str, list[dict[str, Any]]] = {tk: [] for tk in all_query_tickers}
            for row in session_rows:
                tk = str(row["ticker"]).upper()
                session_all_bars.setdefault(tk, []).append(row)
            session_bars = {tk: list(session_all_bars.get(tk, ())) for tk in tickers}
            session_bm_bars = list(session_all_bars.get(benchmark, ()))
            assert bars_by_decision_date is not None
            assert benchmark_bars_by_decision_date is not None
            bars_by_decision_date[session_d] = session_bars
            benchmark_bars_by_decision_date[session_d] = session_bm_bars
            session_spec = replace(spec, vintage_id=session_vintage) if spec.vintage_id != session_vintage else spec
            session_macro_obs = (
                cov_store.get_observations_batch(
                    _MACRO_SERIES_IDS,
                    as_of=session_decision_utc,
                    include_revisions=True,
                    mode="live_pit",
                )
                if cov_store is not None
                else resolved_macro_obs
            )
        else:
            session_all_bars = all_bars_by_ticker
            session_bm_bars = benchmark_bars
            session_spec = spec
            session_macro_obs = resolved_macro_obs

        _, black_swan_set, _, sig_meta = generate_multi_sleeve_signals(
            session_spec,
            session_d,
            tickers,
            decision_at=session_decision_utc,
            db_manager=db_mgr,
            covariate_store=cov_store,
            bars_by_ticker=session_all_bars,
            benchmark_bars=session_bm_bars if session_bm_bars else None,
            macro_observations=session_macro_obs,
            macro_exposure_override=1.0,
        )
        if black_swan_set:
            excluded_tickers_by_session[session_d] = sorted(black_swan_set)

        meta_lookahead_ok = sig_meta.get("no_lookahead_verified") is True
        sleeve_results = sig_meta.get("sleeve_results") or {}
        for f_name in factors:
            s_res = sleeve_results.get(f_name) or {}
            scores = s_res.get("scores") or {}
            if scores:
                has_any_panel_entry = True
                if (not meta_lookahead_ok) or (s_res.get("no_lookahead_verified") is not True):
                    signal_lookahead_ok = False
                factor_panel[f_name][session_d] = dict(scores)

    if args.pit_mode == "live_pit":
        if explicit_vintage:
            settlement_vintage: str | None = explicit_vintage
        elif hasattr(db_mgr, "resolve_visible_vintage"):
            try:
                settlement_vintage = db_mgr.resolve_visible_vintage(
                    mkt, end_decision_utc, mode="live_pit"
                )
            except duckdb.CatalogException:
                settlement_vintage = None
        else:
            settlement_vintage = None
        if not settlement_vintage:
            settlement_vintage = last_session_vintage

        settlement_all_bars: dict[str, list[dict[str, Any]]] = {tk: [] for tk in all_query_tickers}
        if settlement_vintage:
            settlement_rows = db_mgr.query_backtest_daily_bars(
                market=mkt,
                tickers=all_query_tickers,
                start_date=query_start_d,
                end_date=end_d,
                decision_at=end_decision_utc,
                mode="live_pit",
                vintage_id=settlement_vintage,
            )
            for row in settlement_rows:
                tk = str(row["ticker"]).upper()
                settlement_all_bars.setdefault(tk, []).append(row)
        bars_by_ticker = {
            tk: settlement_all_bars.get(tk, []) for tk in tickers
        }
        benchmark_bars = settlement_all_bars.get(benchmark, [])

    panel_pit_verified = bool(has_any_panel_entry and signal_lookahead_ok)

    prior_pvalues, next_family_version = _load_prior_family_state(db_mgr, research_family_id)

    report = run_factor_lab(
        factor_panel=factor_panel,
        bars_by_ticker=bars_by_ticker,
        horizons=horizons,
        trading_sessions=eval_sessions,
        n_quantiles=args.n_quantiles,
        min_valid_tickers=args.min_valid_tickers,
        research_family_id=research_family_id,
        prior_family_pvalues=prior_pvalues,
        family_correction_version=next_family_version,
        market=mkt,
        start_date=start_d,
        end_date=end_d,
        neutralization_mode=args.neutralization,
        sector_map=sector_map,
        sector_classification_vintage=args.sector_vintage,
        benchmark_bars=benchmark_bars if benchmark_bars else None,
        bars_by_decision_date=bars_by_decision_date,
        benchmark_bars_by_decision_date=benchmark_bars_by_decision_date,
        excluded_tickers_by_session=excluded_tickers_by_session or None,
        covariate_store=cov_store,
        pit_mode=args.pit_mode,
        factor_panel_pit_verified=panel_pit_verified,
    )

    if persist:
        report = db_mgr.save_factor_research_run_with_family_fdr(report)

    payload = json.dumps(report, indent=2, default=_json_default, allow_nan=False)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")

    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
