#!/usr/bin/env python3
"""CLI entrypoint for Daily Portfolio Backtest, Walk-Forward, Grid Sweep, Capacity Sweep & Arena."""
from __future__ import annotations

import argparse
from datetime import date, datetime
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from backtest.portfolio_backtest import (
    run_arena_comparison,
    run_capacity_sweep,
    run_parameter_stability_grid,
    run_portfolio_backtest,
    run_walk_forward_backtest,
)
from backtest.regime_allocator import AlphaSleeveSpec, RegimeAllocatorSpec
from backtest.signal_engine import StrategySpec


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


def _parse_capitals(raw: str | None) -> tuple[float, ...]:
    if not raw or not raw.strip():
        return (1_000_000.0, 10_000_000.0, 50_000_000.0, 100_000_000.0)
    vals = []
    for part in raw.split(","):
        s = part.strip()
        if s:
            vals.append(float(s))
    if not vals:
        raise ValueError("capitals list must not be empty")
    return tuple(vals)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _load_json_arg(raw: str) -> Any:
    text = str(raw).strip()
    if text.startswith("@"):
        return json.loads(Path(text[1:]).read_text(encoding="utf-8"))
    return json.loads(text)


def _build_base_spec(args: argparse.Namespace) -> StrategySpec:
    mkt = str(args.market).strip().upper()
    if mkt not in ("TW", "US"):
        raise ValueError(f"unsupported market: {args.market!r}")
    ccy = "TWD" if mkt == "TW" else "USD"
    cost_ver = "tw-stock-v1" if mkt == "TW" else "us-equity-v1"
    benchmark = args.benchmark.strip().upper() if args.benchmark else ("0050.TW" if mkt == "TW" else "SPY")

    signal_source = args.signal_source
    sleeves: tuple[AlphaSleeveSpec, ...] | None = None
    regime_allocator: RegimeAllocatorSpec | None = None

    if getattr(args, "sleeves_json", None) is not None:
        raw_sleeves = _load_json_arg(args.sleeves_json)
        if not isinstance(raw_sleeves, list):
            raise ValueError("--sleeves-json must decode to a JSON list of AlphaSleeveSpec objects")
        sleeves = tuple(AlphaSleeveSpec.from_dict(item) for item in raw_sleeves)
        signal_source = "multi_sleeve"

    if getattr(args, "regime_config_json", None) is not None:
        raw_regime = _load_json_arg(args.regime_config_json)
        if not isinstance(raw_regime, dict):
            raise ValueError("--regime-config-json must decode to a JSON object for RegimeAllocatorSpec")
        regime_allocator = RegimeAllocatorSpec.from_dict(raw_regime)
        signal_source = "multi_sleeve"

    return StrategySpec(
        strategy_name=args.strategy_name,
        market=mkt,
        currency=ccy,
        signal_source=signal_source,
        benchmark_ticker=benchmark,
        cost_schedule_version=cost_ver,
        top_k=args.top_k,
        max_holding_days=args.max_holding_days,
        rebalance_every_n_days=args.rebalance_every,
        capacity_mode=args.capacity_mode,
        adv_participation_rate=args.adv_participation_rate,
        pit_mode=args.pit_mode,
        vintage_id=args.vintage_id,
        model_name=args.model_name,
        model_weight_cutoff_date=args.model_cutoff,
        risk_free_source=args.risk_free_source,
        risk_free_constant_annual_pct=args.risk_free_pct,
        sleeves=sleeves,
        regime_allocator=regime_allocator,
    )


def _default_param_grid(base_spec: StrategySpec) -> list[dict[str, Any]]:
    return [
        {"top_k": max(2, base_spec.top_k - 2), "rebalance_every_n_days": base_spec.rebalance_every_n_days},
        {"top_k": base_spec.top_k, "rebalance_every_n_days": base_spec.rebalance_every_n_days},
        {"top_k": base_spec.top_k + 2, "rebalance_every_n_days": max(1, base_spec.rebalance_every_n_days + 2)},
    ]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run PIT-verified portfolio backtest / walk-forward / sweeps.")
    p.add_argument(
        "--mode",
        choices=("single", "walk_forward", "grid_sweep", "capacity_sweep", "arena_compare"),
        default="single",
    )
    p.add_argument("--market", choices=("TW", "US"), default="TW")
    p.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    p.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    p.add_argument("--cash", type=float, default=1_000_000.0, help="Initial cash")
    p.add_argument("--benchmark", default="", help="Benchmark ticker (default: 0050.TW for TW, SPY for US)")
    p.add_argument(
        "--capacity-mode",
        choices=("strict_open_volume", "adv_proxy"),
        default="strict_open_volume",
    )
    p.add_argument("--adv-participation-rate", type=float, default=0.0005)
    p.add_argument("--db-path", default=None, help="DuckDB file path")
    p.add_argument("--tickers", nargs="+", required=True, help="Comma- or space-separated ticker list")
    p.add_argument("--vintage-id", default=None)
    p.add_argument("--pit-mode", choices=("replay_vintage_id", "live_pit"), default="replay_vintage_id")
    p.add_argument("--strategy-name", default="factor_composite_v1")
    p.add_argument(
        "--signal-source",
        choices=("factor_composite", "foundation_model", "multi_sleeve"),
        default="factor_composite",
    )
    p.add_argument(
        "--sleeves-json",
        default=None,
        help="JSON list (or @path/to/sleeves.json) of AlphaSleeveSpec dicts; forces signal_source='multi_sleeve'",
    )
    p.add_argument(
        "--regime-config-json",
        default=None,
        help="JSON object (or @path/to/regime.json) for RegimeAllocatorSpec; forces signal_source='multi_sleeve'",
    )
    p.add_argument("--model-name", default=None)
    p.add_argument("--model-cutoff", default=None)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--max-holding-days", type=int, default=10)
    p.add_argument("--rebalance-every", type=int, default=5)
    p.add_argument("--risk-free-source", default="zero")
    p.add_argument("--risk-free-pct", type=float, default=0.0)
    p.add_argument("--capitals", default=None, help="Comma-separated capitals for capacity_sweep")
    p.add_argument("--calibration-sessions", type=int, default=120)
    p.add_argument("--test-sessions", type=int, default=60)
    p.add_argument("--purge-sessions", type=int, default=None)
    p.add_argument("--embargo-sessions", type=int, default=5)
    p.add_argument("--param-grid-json", default=None, help="JSON list of param override dicts")
    p.add_argument("--arena-specs-json", default=None, help="JSON list of StrategySpec override dicts")
    p.add_argument("--no-persist", action="store_true", help="Do not write results to DuckDB")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tickers = _parse_tickers(args.tickers)
    if not tickers:
        parser.error("--tickers must resolve to at least one ticker")

    base_spec = _build_base_spec(args)
    persist = not bool(args.no_persist)

    if args.mode == "single":
        res = run_portfolio_backtest(
            base_spec,
            tickers=tickers,
            start_date=args.start,
            end_date=args.end,
            initial_cash=args.cash,
            db_path=args.db_path,
            persist=persist,
        )
        out = {
            "mode": "single",
            "run_id": res["run_id"],
            "market": res["market"],
            "currency": res["currency"],
            "strategy_name": res["strategy_name"],
            "report_tier": res["report_tier"],
            "status": res["status"],
            "config_sha256": res["config_sha256"],
            "data_snapshot_sha256": res["data_snapshot_sha256"],
            "anti_cheating_flags": res["anti_cheating_flags"],
            "summary": res["summary"],
            "segments": res["segments"],
        }
        if res.get("regime_history") is not None:
            out["regime_history"] = res["regime_history"]
        if res.get("sleeve_weights_history") is not None:
            out["sleeve_weights_history"] = res["sleeve_weights_history"]
        if res.get("sleeve_attribution") is not None:
            out["sleeve_attribution"] = res["sleeve_attribution"]
    elif args.mode == "walk_forward":
        grid = json.loads(args.param_grid_json) if args.param_grid_json else _default_param_grid(base_spec)
        res = run_walk_forward_backtest(
            base_spec,
            grid,
            tickers=tickers,
            start_date=args.start,
            end_date=args.end,
            calibration_sessions=args.calibration_sessions,
            test_sessions=args.test_sessions,
            purge_sessions=args.purge_sessions,
            embargo_sessions=args.embargo_sessions,
            initial_cash=args.cash,
            db_path=args.db_path,
            persist=persist,
        )
        out = {
            "mode": "walk_forward",
            "run_id": res["run_id"],
            "sweep_id": res["sweep_id"],
            "market": res["market"],
            "currency": res["currency"],
            "report_tier": res["report_tier"],
            "status": res["status"],
            "summary": res["summary"],
            "multiple_testing": res["multiple_testing"],
            "folds": res["folds"],
        }
    elif args.mode == "grid_sweep":
        grid = json.loads(args.param_grid_json) if args.param_grid_json else _default_param_grid(base_spec)
        res = run_parameter_stability_grid(
            base_spec,
            grid,
            tickers=tickers,
            start_date=args.start,
            end_date=args.end,
            initial_cash=args.cash,
            db_path=args.db_path,
            persist=persist,
        )
        out = {
            "mode": "grid_sweep",
            "run_id": res["run_id"],
            "sweep_id": res["sweep_id"],
            "trials_tested": res["trials_tested"],
            "distributions": res["distributions"],
            "multiple_testing": res["multiple_testing"],
            "trials": res["trials"],
        }
    elif args.mode == "capacity_sweep":
        capitals = _parse_capitals(args.capitals)
        res = run_capacity_sweep(
            base_spec,
            capitals=capitals,
            tickers=tickers,
            start_date=args.start,
            end_date=args.end,
            db_path=args.db_path,
            persist=persist,
        )
        out = {
            "mode": "capacity_sweep",
            "run_id": res["run_id"],
            "sweep_id": res["sweep_id"],
            "market": res["market"],
            "currency": res["currency"],
            "capacity_sweep": res["capacity_sweep"],
        }
    else:  # arena_compare
        if args.arena_specs_json:
            raw_specs = json.loads(args.arena_specs_json)
            from dataclasses import replace

            specs = [replace(base_spec, **item) for item in raw_specs]
        else:
            from dataclasses import replace

            specs = [
                base_spec,
                replace(
                    base_spec,
                    strategy_name="foundation_moirai_arena",
                    signal_source="foundation_model",
                    model_name=args.model_name or "moirai",
                    model_weight_cutoff_date=args.model_cutoff,
                ),
            ]
        res = run_arena_comparison(
            specs,
            tickers=tickers,
            start_date=args.start,
            end_date=args.end,
            initial_cash=args.cash,
            db_path=args.db_path,
            persist=persist,
        )
        out = {
            "mode": "arena_compare",
            "run_id": res["run_id"],
            "sweep_id": res["sweep_id"],
            "common_window_start": res["common_window_start"],
            "common_window_end": res["common_window_end"],
            "arena_comparison": res["arena_comparison"],
            "clean_oos_ranking": res["clean_oos_ranking"],
            "clean_oos_winner": res["clean_oos_winner"],
        }

    print(json.dumps(out, indent=2, default=_json_default, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
