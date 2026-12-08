#!/usr/bin/env python3
"""
scripts/run_paper_rebalance.py - Daily Paper Rebalance & Strategy Binding CLI

Binds a frozen StrategySpec to an isolated paper account (optional `--bind-spec`)
and executes one crash-recovery idempotent daily paper rebalance session sharing the
same signal, exit, ADMM, lot-sizing, and execution contract as historical backtesting.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from backtest.paper_rebalancer import bind_strategy_account, run_paper_rebalance
from backtest.signal_engine import StrategySpec
from core.config import config


def _parse_tickers(raw: Sequence[str] | None) -> list[str] | None:
    if not raw:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for token in raw:
        for part in str(token).split(","):
            tk = part.strip().upper()
            if tk and tk not in seen:
                seen.add(tk)
                out.append(tk)
    return out or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bind a frozen StrategySpec and/or run a crash-recovery idempotent daily paper rebalance."
    )
    parser.add_argument(
        "--db-path",
        default=config.db.DUCKDB_PATH,
        help="Path to DuckDB database file (default: configured DUCKDB_PATH).",
    )
    parser.add_argument(
        "--account-id",
        required=True,
        help="Isolated paper account identifier.",
    )
    parser.add_argument(
        "--bind-spec",
        default=None,
        help="Optional path to StrategySpec JSON file to atomically bind to account_id.",
    )
    parser.add_argument(
        "--initial-cash",
        type=float,
        default=None,
        help="Initial cash for binding a new paper account (required with --bind-spec).",
    )
    parser.add_argument(
        "--source-run-id",
        default=None,
        help="Optional backtest source_run_id recorded on paper_account_bindings.",
    )
    parser.add_argument(
        "--decision-session",
        default=None,
        help="Decision session date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--execution-session",
        default=None,
        help="Optional execution session date (YYYY-MM-DD; defaults to next market trading day).",
    )
    parser.add_argument(
        "--tickers",
        nargs="*",
        default=None,
        help="Optional universe tickers (space- or comma-separated).",
    )
    parser.add_argument(
        "--manual-reset-kill-switch",
        action="store_true",
        help="Manually reset an active portfolio kill-switch for this session.",
    )
    parser.add_argument(
        "--reset-by",
        default=None,
        help="Operator identifier required when --manual-reset-kill-switch is set.",
    )
    parser.add_argument(
        "--reset-reason",
        default=None,
        help="Audit reason required when --manual-reset-kill-switch is set.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    binding_result: dict[str, Any] | None = None
    if args.bind_spec:
        with open(args.bind_spec, "r", encoding="utf-8") as fh:
            spec_payload = json.load(fh)
        if not isinstance(spec_payload, dict):
            raise ValueError("--bind-spec JSON must be an object")
        spec = StrategySpec(**spec_payload)
        if args.initial_cash is None:
            raise ValueError("--initial-cash is required when --bind-spec is provided")
        binding_result = bind_strategy_account(
            args.db_path,
            account_id=args.account_id,
            spec=spec,
            initial_cash=float(args.initial_cash),
            source_run_id=args.source_run_id,
        )

    if args.decision_session is None:
        if binding_result is None:
            parser.error("--decision-session is required unless only --bind-spec is given")
        print(json.dumps({"binding": binding_result}, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    if args.manual_reset_kill_switch:
        if not (args.reset_by and str(args.reset_by).strip()) or not (
            args.reset_reason and str(args.reset_reason).strip()
        ):
            parser.error("--reset-by and --reset-reason are required when --manual-reset-kill-switch is set")

    rebalance_result = run_paper_rebalance(
        args.db_path,
        account_id=args.account_id,
        decision_session=args.decision_session,
        execution_session=args.execution_session,
        tickers=_parse_tickers(args.tickers),
        manual_kill_switch_reset=bool(args.manual_reset_kill_switch),
        manual_reset_by=str(args.reset_by).strip() if args.reset_by else None,
        manual_reset_reason=str(args.reset_reason).strip() if args.reset_reason else None,
    )
    output: dict[str, Any] = {"rebalance": rebalance_result}
    if binding_result is not None:
        output["binding"] = binding_result
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
