"""Crash-recovery idempotent daily paper rebalancer sharing the backtest execution core.

Coordinates:
1. Tamper-evident StrategySpec binding (`paper_account_bindings`, verified via canonical SHA-256).
2. Strict PIT data loading (`<= decision_at`) and signal generation (`backtest/signal_engine.py`).
3. Authoritative single-name exits, kill-switch, ADMM optimization, lot sizing, and open execution
   (`backtest/rebalance_core.py`).
4. Immutable intent persistence (`paper_rebalance_intents`) BEFORE committing orders/fills to
   `PaperLedger`, enabling exact crash-recovery idempotency across partial fills and risk updates.
5. Idempotent persistence of `paper_position_risk_state` and `paper_account_risk_state`, where
   `holding_sessions` is always derived from `entry_session` and the market trading calendar.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time as dtime, timedelta, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import duckdb

from backtest.exit_rules import (
    compute_holding_sessions,
    compute_wilder_atr,
    scale_risk_state_for_split,
)
from backtest.paper import PaperLedger
from backtest.rebalance_core import (
    default_cost_schedule,
    execute_planned_rebalance,
    plan_rebalance_session,
)
from backtest.regime_allocator import derive_adj_open, spearman_rank_ic
from backtest.signal_engine import (
    StrategySpec,
    compute_canonical_sha256,
    generate_signals,
    market_decision_timestamp,
)
from backtest.simulation import CostSchedule
from core.duckdb_lock import duckdb_write_lock
from core.market_calendar import MarketCalendar
from data.covariate_store import CovariateStore
from data.duckdb_manager import DuckDBManager

_LOCK = threading.RLock()

TZ_TAIPEI = ZoneInfo("Asia/Taipei")
TZ_NY = ZoneInfo("America/New_York")

_MARKET_OPEN_TIME: dict[str, tuple[ZoneInfo, int, int]] = {
    "TW": (TZ_TAIPEI, 9, 0),
    "US": (TZ_NY, 9, 30),
}


def _normalize_strict(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        obj = obj.item()
        if isinstance(obj, (bool, int)):
            return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float is not allowed in strict JSON: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, datetime):
        if obj.tzinfo is None or obj.utcoffset() is None:
            raise ValueError("naive datetime is not allowed in strict JSON")
        return obj.astimezone(timezone.utc).isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Mapping):
        return {
            (k.isoformat() if isinstance(k, (date, datetime)) else str(k)): _normalize_strict(v)
            for k, v in obj.items()
        }
    if isinstance(obj, (set, frozenset)):
        return sorted(_normalize_strict(item) for item in obj)
    if isinstance(obj, (list, tuple)):
        return [_normalize_strict(item) for item in obj]
    raise TypeError(f"unsupported type for strict JSON: {type(obj).__name__}")


def _strict_json(value: Any) -> str:
    """Serialize `value` using strict JSON (`allow_nan=False`) preserving exact float precision."""
    return json.dumps(_normalize_strict(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _parse_date(value: date | datetime | str, name: str = "date") -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text:
            return date.fromisoformat(text[:10])
    raise ValueError(f"invalid {name}: {value!r}")


def _finite_pos(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
        return num if math.isfinite(num) and num > 0.0 else None
    except (TypeError, ValueError):
        return None


def _finite_num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _to_iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _market_open_timestamp(session_date: date, market: str) -> datetime:
    mkt = MarketCalendar.resolve_market(market)
    if mkt not in _MARKET_OPEN_TIME:
        raise ValueError(f"unsupported market for open timestamp: {market!r}")
    tz, hour, minute = _MARKET_OPEN_TIME[mkt]
    return datetime.combine(session_date, dtime(hour, minute), tz).astimezone(timezone.utc)


def _build_trading_sessions(market: str, start_d: date, end_d: date) -> list[date]:
    sessions: list[date] = []
    cur = start_d
    while cur <= end_d:
        if MarketCalendar.is_trading_day(cur, market_or_ticker=market):
            sessions.append(cur)
        cur += timedelta(days=1)
    return sessions


def _ensure_paper_rebalancer_tables(db_path: str | Path) -> None:
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, duckdb_write_lock(path_str), duckdb.connect(path_str, read_only=False) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS paper_account_bindings (
                account_id VARCHAR PRIMARY KEY,
                market VARCHAR NOT NULL,
                currency VARCHAR NOT NULL,
                strategy_name VARCHAR NOT NULL,
                config_sha256 VARCHAR NOT NULL,
                source_run_id VARCHAR,
                frozen_config_json VARCHAR NOT NULL,
                bound_at TIMESTAMPTZ NOT NULL,
                rebalance_anchor_session DATE,
                pending_ca_json VARCHAR
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS paper_position_risk_state (
                account_id VARCHAR NOT NULL,
                ticker VARCHAR NOT NULL,
                entry_session DATE NOT NULL,
                peak_adj_close DOUBLE NOT NULL,
                atr_value DOUBLE,
                pending_mandatory_exit BOOLEAN NOT NULL DEFAULT FALSE,
                updated_at TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (account_id, ticker)
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS paper_account_risk_state (
                account_id VARCHAR PRIMARY KEY,
                peak_equity DOUBLE NOT NULL,
                kill_switch_active BOOLEAN NOT NULL DEFAULT FALSE,
                trigger_reason VARCHAR,
                triggered_at TIMESTAMPTZ,
                cooldown_until_session DATE,
                manual_reset_by VARCHAR,
                manual_reset_at TIMESTAMPTZ,
                updated_at TIMESTAMPTZ NOT NULL
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS paper_rebalance_intents (
                intent_id VARCHAR PRIMARY KEY,
                account_id VARCHAR NOT NULL,
                decision_session DATE NOT NULL,
                config_sha256 VARCHAR NOT NULL,
                vintage_id VARCHAR,
                cost_schedule_version VARCHAR NOT NULL,
                planned_executions_json VARCHAR NOT NULL,
                planned_executions_sha256 VARCHAR,
                status VARCHAR NOT NULL,
                created_at TIMESTAMPTZ NOT NULL,
                completed_at TIMESTAMPTZ,
                UNIQUE (account_id, decision_session)
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS paper_sleeve_signal_history (
                account_id VARCHAR NOT NULL,
                decision_session DATE NOT NULL,
                sleeve_id VARCHAR NOT NULL,
                sleeve_type VARCHAR NOT NULL,
                config_sha256 VARCHAR NOT NULL,
                scores_json VARCHAR NOT NULL,
                is_contaminated BOOLEAN NOT NULL DEFAULT FALSE,
                recorded_at TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (account_id, decision_session, sleeve_id)
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS paper_allocator_state (
                account_id VARCHAR PRIMARY KEY,
                config_sha256 VARCHAR NOT NULL,
                prev_sleeve_weights_json VARCHAR NOT NULL,
                current_sleeve_weights_json VARCHAR NOT NULL,
                last_decision_session DATE NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL
            )
        """)
        con.execute(
            "ALTER TABLE paper_rebalance_intents ADD COLUMN IF NOT EXISTS planned_executions_sha256 VARCHAR;"
        )
        con.execute(
            "ALTER TABLE paper_account_bindings ADD COLUMN IF NOT EXISTS rebalance_anchor_session DATE;"
        )
        con.execute(
            "ALTER TABLE paper_account_bindings ADD COLUMN IF NOT EXISTS pending_ca_json VARCHAR;"
        )


def _deterministic_intent_id(account_id: str, decision_iso: str, config_sha256: str) -> str:
    raw = f"intent|{account_id}|{decision_iso}|{config_sha256}"
    return "intent_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def bind_strategy_account(
    db_path: str | Path,
    *,
    account_id: str,
    spec: StrategySpec,
    initial_cash: float,
    source_run_id: str | None = None,
) -> dict[str, Any]:
    """Atomically create a PaperLedger account (if new) and bind an immutable StrategySpec snapshot."""
    clean_id = str(account_id or "").strip()
    if not clean_id:
        raise ValueError("account_id must not be empty")
    if not isinstance(spec, StrategySpec):
        if isinstance(spec, Mapping):
            spec = StrategySpec.from_dict(spec)
        else:
            raise TypeError("spec must be a StrategySpec")

    init_cash = _finite_num(initial_cash)
    if init_cash is None or init_cash < 0.0:
        raise ValueError("invalid initial cash")

    config_sha256 = spec.config_sha256
    frozen_config_json = spec.to_canonical_json()
    clean_source_run = str(source_run_id).strip() if source_run_id else None

    PaperLedger(db_path, read_only=False)
    _ensure_paper_rebalancer_tables(db_path)

    now_utc = datetime.now(timezone.utc)
    path_str = str(db_path)
    with _LOCK, duckdb_write_lock(path_str), duckdb.connect(path_str, read_only=False) as con:
        con.execute("BEGIN TRANSACTION")
        try:
            acc_row = con.execute(
                "SELECT market, currency, initial_cash FROM paper_accounts WHERE account_id = ?",
                [clean_id],
            ).fetchone()
            if acc_row is not None:
                if (acc_row[0], acc_row[1], float(acc_row[2])) != (spec.market, spec.currency, float(init_cash)):
                    raise ValueError("account identity already exists with different setup")

            bind_row = con.execute(
                """
                SELECT market, currency, strategy_name, config_sha256, source_run_id, frozen_config_json, bound_at
                FROM paper_account_bindings
                WHERE account_id = ?
                """,
                [clean_id],
            ).fetchone()
            if bind_row is not None:
                existing_tuple = (
                    bind_row[0],
                    bind_row[1],
                    bind_row[2],
                    bind_row[3],
                    bind_row[4],
                    bind_row[5],
                )
                incoming_tuple = (
                    spec.market,
                    spec.currency,
                    spec.strategy_name,
                    config_sha256,
                    clean_source_run,
                    frozen_config_json,
                )
                if existing_tuple != incoming_tuple:
                    raise ValueError(
                        f"account_id {clean_id!r} is already bound to an immutable different strategy config"
                    )
                bound_at_val = _to_iso(bind_row[6])
                if acc_row is None:
                    con.execute(
                        "INSERT INTO paper_accounts VALUES (?, ?, ?, ?, ?, ?)",
                        [clean_id, spec.market, spec.currency, float(init_cash), float(init_cash), now_utc],
                    )
                con.execute("COMMIT")
                return {
                    "account_id": clean_id,
                    "market": spec.market,
                    "currency": spec.currency,
                    "strategy_name": spec.strategy_name,
                    "config_sha256": config_sha256,
                    "source_run_id": clean_source_run,
                    "initial_cash": float(init_cash),
                    "bound_at": bound_at_val,
                }

            if acc_row is None:
                con.execute(
                    "INSERT INTO paper_accounts VALUES (?, ?, ?, ?, ?, ?)",
                    [clean_id, spec.market, spec.currency, float(init_cash), float(init_cash), now_utc],
                )
            con.execute(
                """
                INSERT INTO paper_account_bindings (
                    account_id, market, currency, strategy_name,
                    config_sha256, source_run_id, frozen_config_json, bound_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    clean_id,
                    spec.market,
                    spec.currency,
                    spec.strategy_name,
                    config_sha256,
                    clean_source_run,
                    frozen_config_json,
                    now_utc,
                ],
            )
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

    return {
        "account_id": clean_id,
        "market": spec.market,
        "currency": spec.currency,
        "strategy_name": spec.strategy_name,
        "config_sha256": config_sha256,
        "source_run_id": clean_source_run,
        "initial_cash": float(init_cash),
        "bound_at": now_utc.isoformat(),
    }


def load_verified_binding(
    db_path: str | Path,
    account_id: str,
    *,
    read_only: bool = True,
) -> tuple[StrategySpec, dict[str, Any]]:
    """Load bound StrategySpec and fail closed if frozen_config_json fails canonical SHA-256 verification."""
    clean_id = str(account_id or "").strip()
    if not clean_id:
        raise ValueError("account_id must not be empty")

    path_str = str(db_path)
    if path_str != ":memory:" and not Path(path_str).exists():
        raise ValueError(f"paper database does not exist: {path_str}")

    try:
        with _LOCK, duckdb.connect(path_str, read_only=read_only) as con:
            row = con.execute(
                """
                SELECT market, currency, strategy_name, config_sha256,
                       source_run_id, frozen_config_json, bound_at
                FROM paper_account_bindings
                WHERE account_id = ?
                """,
                [clean_id],
            ).fetchone()
    except duckdb.CatalogException as exc:
        raise ValueError(f"paper_account_bindings not initialized for account_id={clean_id!r}") from exc

    if row is None:
        raise ValueError(f"paper account binding not found for account_id={clean_id!r}")

    market, currency, strategy_name, stored_sha, source_run_id, frozen_json, bound_at = row
    if not isinstance(frozen_json, str) or not isinstance(stored_sha, str) or not stored_sha.strip():
        raise ValueError("tampered frozen_config_json: config_sha256 mismatch")

    try:
        parsed_obj = json.loads(frozen_json)
        recomputed_sha = compute_canonical_sha256(parsed_obj)
    except (TypeError, ValueError) as exc:
        raise ValueError("tampered frozen_config_json: config_sha256 mismatch") from exc

    if not hmac.compare_digest(recomputed_sha, stored_sha.strip().lower()):
        raise ValueError("tampered frozen_config_json: config_sha256 mismatch")

    if not isinstance(parsed_obj, Mapping):
        raise ValueError("tampered frozen_config_json: config_sha256 mismatch")

    try:
        spec = StrategySpec.from_dict(parsed_obj)
    except (TypeError, ValueError) as exc:
        raise ValueError("tampered frozen_config_json: config_sha256 mismatch") from exc

    if (
        not hmac.compare_digest(spec.config_sha256, stored_sha.strip().lower())
        or spec.market != market
        or spec.currency != currency
        or spec.strategy_name != strategy_name
    ):
        raise ValueError("tampered frozen_config_json: config_sha256 mismatch")

    binding = {
        "account_id": clean_id,
        "market": market,
        "currency": currency,
        "strategy_name": strategy_name,
        "config_sha256": stored_sha.strip().lower(),
        "source_run_id": source_run_id,
        "frozen_config_json": frozen_json,
        "bound_at": _to_iso(bound_at),
    }
    return spec, binding


def _normalize_bar_fields(bar: Mapping[str, Any], market: str, *, include_open_at: bool = False) -> dict[str, Any]:
    out = dict(bar)
    if out.get("open_volume") is None and out.get("open_volume_shares") is not None:
        out["open_volume"] = out["open_volume_shares"]
    if out.get("volume") is None and out.get("volume_shares") is not None:
        out["volume"] = out["volume_shares"]
    if out.get("close") is None and out.get("raw_close") is not None:
        out["close"] = out["raw_close"]
    if out.get("open") is None and out.get("raw_open") is not None:
        out["open"] = out["raw_open"]
    if include_open_at and out.get("open_at") is None and out.get("date") is not None:
        bar_d = _parse_date(out["date"], "bar.date")
        out["open_at"] = _market_open_timestamp(bar_d, market)
    return out


def _extract_adj_close(bar: Mapping[str, Any] | None) -> float | None:
    if not bar:
        return None
    adj = _finite_pos(bar.get("adj_close"))
    if adj is not None:
        return adj
    rc = _finite_pos(bar.get("raw_close"))
    af = _finite_pos(bar.get("adj_factor"))
    if rc is not None and af is not None:
        return rc * af
    return None


def _enrich_cumulative_split_factors(bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bars.sort(key=lambda b: _parse_date(b["date"], "bar.date"))
    running = 1.0
    for idx in range(len(bars) - 1, -1, -1):
        bars[idx]["cumulative_split_factor"] = running
        sr = _finite_pos(bars[idx].get("split_ratio"))
        if sr is not None:
            running *= sr
    return bars


def _is_split_already_backward_adjusted(
    prev_bar: Mapping[str, Any] | None,
    exec_bar: Mapping[str, Any] | None,
    split_ratio: float,
) -> bool:
    if not prev_bar or not exec_bar:
        return False
    cur_raw = _finite_pos(exec_bar.get("raw_close"))
    prev_raw = _finite_pos(prev_bar.get("raw_close"))
    cur_adj = _extract_adj_close(exec_bar)
    prev_adj = _extract_adj_close(prev_bar)
    c_div = _finite_num(exec_bar.get("cash_dividend")) or 0.0
    if cur_raw is None or prev_raw is None or cur_adj is None or prev_adj is None:
        return False
    implied_total_ret = ((cur_raw + c_div) * split_ratio) / prev_raw
    adj_ret = cur_adj / prev_adj
    return abs(adj_ret - implied_total_ret) <= abs(adj_ret * split_ratio - implied_total_ret)


def _table_exists(db_path: str | Path, table_name: str) -> bool:
    path_str = str(db_path)
    if path_str != ":memory:" and not Path(path_str).exists():
        return False
    try:
        with _LOCK, duckdb.connect(path_str, read_only=True) as con:
            row = con.execute(
                "SELECT 1 FROM information_schema.tables WHERE table_name = ? LIMIT 1",
                [table_name],
            ).fetchone()
            return row is not None
    except duckdb.CatalogException:
        return False


def _discover_market_tickers(
    db_path: str | Path,
    market: str,
    decision_d: date,
    decision_utc: datetime,
    pit_mode: str,
    vintage_id: str | None,
) -> list[str]:
    if pit_mode == "replay_vintage_id" and not (vintage_id and str(vintage_id).strip()):
        raise ValueError("explicit vintage_id is required in replay_vintage_id mode")
    path_str = str(db_path)
    if path_str != ":memory:" and not Path(path_str).exists():
        return []
    with _LOCK, duckdb.connect(path_str, read_only=True) as con:
        exists = con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = 'backtest_daily_bars' LIMIT 1"
        ).fetchone()
        if not exists:
            return []
        where = ["market = ?", "date <= ?", "available_at <= ?"]
        params: list[Any] = [market, decision_d, decision_utc]
        if pit_mode == "live_pit":
            where.append("ingested_at <= ?")
            params.append(decision_utc)
        if vintage_id:
            where.append("vintage_id = ?")
            params.append(str(vintage_id).strip())
        rows = con.execute(
            f"SELECT DISTINCT ticker FROM backtest_daily_bars WHERE {' AND '.join(where)} ORDER BY ticker",
            params,
        ).fetchall()
        return [str(r[0]).strip().upper() for r in rows if r and r[0]]


def _load_persisted_risk_states(
    db_path: str | Path,
    account_id: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    pos_states: dict[str, dict[str, Any]] = {}
    acct_state: dict[str, Any] | None = None
    with _LOCK, duckdb.connect(str(db_path), read_only=True) as con:
        pos_rows = con.execute(
            """
            SELECT ticker, entry_session, peak_adj_close, atr_value, pending_mandatory_exit
            FROM paper_position_risk_state
            WHERE account_id = ?
            ORDER BY ticker
            """,
            [account_id],
        ).fetchall()
        for r in pos_rows:
            pos_states[str(r[0])] = {
                "entry_session": _to_iso(r[1]),
                "peak_adj_close": float(r[2]),
                "atr_value": float(r[3]) if r[3] is not None else None,
                "pending_mandatory_exit": bool(r[4]),
            }

        acc_row = con.execute(
            """
            SELECT peak_equity, kill_switch_active, trigger_reason, triggered_at,
                   cooldown_until_session, manual_reset_by, manual_reset_at
            FROM paper_account_risk_state
            WHERE account_id = ?
            """,
            [account_id],
        ).fetchone()
        if acc_row is not None:
            acct_state = {
                "peak_equity": float(acc_row[0]),
                "kill_switch_active": bool(acc_row[1]),
                "trigger_reason": acc_row[2],
                "triggered_at": _to_iso(acc_row[3]),
                "cooldown_until_session": _to_iso(acc_row[4]),
                "manual_reset_by": acc_row[5],
                "manual_reset_at": _to_iso(acc_row[6]),
            }
    return pos_states, acct_state


def _historical_peak_from_ledger(
    ledger: PaperLedger,
    account_id: str,
    account_info: Mapping[str, Any],
    acct_risk_state: Mapping[str, Any] | None,
) -> float:
    snapshots = ledger.get_equity(account_id)
    reset_at_raw = (acct_risk_state or {}).get("manual_reset_at")
    reset_dt: datetime | None = None
    if reset_at_raw:
        try:
            reset_dt = datetime.fromisoformat(str(reset_at_raw).replace("Z", "+00:00"))
            if reset_dt.tzinfo is None:
                reset_dt = reset_dt.replace(tzinfo=timezone.utc)
            reset_dt = reset_dt.astimezone(timezone.utc)
        except ValueError:
            reset_dt = None

    candidates: list[float] = []
    if reset_dt is None:
        candidates.append(float(account_info.get("initial_cash") or 0.0))
        for snap in snapshots:
            if not snap.get("stale") and snap.get("equity") is not None:
                candidates.append(float(snap["equity"]))
            if snap.get("peak_equity") is not None:
                candidates.append(float(snap["peak_equity"]))
    else:
        prior_peak = _finite_num((acct_risk_state or {}).get("peak_equity"))
        if prior_peak is not None:
            candidates.append(prior_peak)
        for snap in snapshots:
            as_of_raw = snap.get("as_of")
            if not as_of_raw:
                continue
            try:
                snap_dt = datetime.fromisoformat(str(as_of_raw).replace("Z", "+00:00"))
                if snap_dt.tzinfo is None:
                    snap_dt = snap_dt.replace(tzinfo=timezone.utc)
                snap_dt = snap_dt.astimezone(timezone.utc)
            except ValueError:
                continue
            if snap_dt >= reset_dt and not snap.get("stale") and snap.get("equity") is not None:
                candidates.append(float(snap["equity"]))
    return max(candidates) if candidates else float(account_info.get("initial_cash") or 0.0)


def _resolve_rebalance_anchor_and_flag(
    db_path: str | Path,
    account_id: str,
    spec: StrategySpec,
    decision_d: date,
    explicit_flag: bool | None,
) -> tuple[date, bool]:
    with _LOCK, duckdb.connect(str(db_path), read_only=True) as con:
        bind_row = con.execute(
            "SELECT rebalance_anchor_session FROM paper_account_bindings WHERE account_id = ?",
            [account_id],
        ).fetchone()
        anchor_raw = bind_row[0] if bind_row else None
        if anchor_raw is None:
            intent_row = con.execute(
                "SELECT MIN(decision_session) FROM paper_rebalance_intents WHERE account_id = ?",
                [account_id],
            ).fetchone()
            anchor_raw = intent_row[0] if intent_row else None

    anchor_d = _parse_date(anchor_raw, "rebalance_anchor_session") if anchor_raw is not None else decision_d
    if explicit_flag is not None:
        return anchor_d, bool(explicit_flag)
    if spec.rebalance_every_n_days <= 1:
        return anchor_d, True
    if decision_d == anchor_d:
        return anchor_d, True
    if decision_d < anchor_d:
        return anchor_d, False
    elapsed = compute_holding_sessions(
        anchor_d,
        decision_d,
        trading_sessions=_build_trading_sessions(spec.market, anchor_d, decision_d),
    )
    return anchor_d, (elapsed % spec.rebalance_every_n_days) == 0


def _build_final_position_risk_states(
    *,
    held_positions: Mapping[str, Mapping[str, Any]],
    executions: Sequence[Mapping[str, Any]],
    updated_pos_states: Mapping[str, Mapping[str, Any]],
    pre_bars_by_ticker: Mapping[str, Sequence[Mapping[str, Any]]],
    execution_bars_by_ticker: Mapping[str, Mapping[str, Any]],
    exec_d: date,
    spec: StrategySpec,
) -> dict[str, dict[str, Any]]:
    """Compute frozen post-execution EOD position risk states (strictly deterministic)."""
    exec_iso = exec_d.isoformat()
    qty_after: dict[str, float] = {
        tk: float(pos.get("quantity") or 0.0)
        for tk, pos in held_positions.items()
        if float(pos.get("quantity") or 0.0) > 0.0
    }
    fill_prices: dict[str, float] = {}
    for ex in executions:
        order = ex["order"]
        fill = ex["fill"]
        tk = str(order["ticker"])
        fq = float(fill.get("filled_quantity") or 0.0)
        if fq <= 0.0:
            continue
        if order["side"] == "buy":
            qty_after[tk] = qty_after.get(tk, 0.0) + fq
            fp = _finite_pos(fill.get("fill_price"))
            if fp is not None:
                fill_prices[tk] = fp
        else:
            qty_after[tk] = max(0.0, qty_after.get(tk, 0.0) - fq)

    final_states: dict[str, dict[str, Any]] = {}
    for tk in sorted(qty_after):
        if qty_after[tk] <= 0.0:
            continue
        exec_bar = execution_bars_by_ticker.get(tk)
        pre_bars = list(pre_bars_by_ticker.get(tk, ()))
        bars_through_exec = pre_bars + ([exec_bar] if exec_bar is not None else [])
        exec_split = _finite_pos((exec_bar or {}).get("split_ratio"))
        if exec_split is not None and abs(exec_split - 1.0) > 1e-9 and pre_bars:
            prev_bar = pre_bars[-1]
            if not _is_split_already_backward_adjusted(prev_bar, exec_bar, exec_split):
                adjusted_pre = []
                for pb in pre_bars:
                    copy_pb = dict(pb)
                    if _finite_pos(copy_pb.get("adj_close")) is not None:
                        copy_pb["adj_close"] = float(copy_pb["adj_close"]) / exec_split
                    if _finite_pos(copy_pb.get("adj_factor")) is not None:
                        copy_pb["adj_factor"] = float(copy_pb["adj_factor"]) / exec_split
                    adjusted_pre.append(copy_pb)
                bars_through_exec = adjusted_pre + ([exec_bar] if exec_bar is not None else [])
        atr_eod = compute_wilder_atr(
            bars_through_exec,
            window=spec.atr_window,
            decision_session=exec_d + timedelta(days=1),
        )
        exec_adj = _extract_adj_close(exec_bar)

        if tk in updated_pos_states:
            st = dict(updated_pos_states[tk])
            entry_session = str(st.get("entry_session") or exec_iso)
            prior_peak = _finite_pos(st.get("peak_adj_close"))
            if exec_adj is not None:
                peak_adj = exec_adj if prior_peak is None else max(prior_peak, exec_adj)
            else:
                peak_adj = prior_peak
            atr_val = atr_eod if atr_eod is not None else _finite_pos(st.get("atr_value"))
            pending_exit = bool(st.get("pending_mandatory_exit", False))
        else:
            entry_session = exec_iso
            prev_adj = _extract_adj_close(pre_bars[-1]) if pre_bars else None
            exec_af = _finite_pos((exec_bar or {}).get("adj_factor"))
            fill_adj = (
                fill_prices[tk] * exec_af
                if tk in fill_prices and exec_af is not None
                else None
            )
            peak_adj = exec_adj or prev_adj or fill_adj
            if peak_adj is None:
                pos_info = held_positions.get(tk) or {}
                qty = float(pos_info.get("quantity") or 0.0)
                if qty > 0.0 and pos_info.get("total_cost") and exec_af is not None:
                    peak_adj = _finite_pos((float(pos_info["total_cost"]) / qty) * exec_af)
            atr_val = atr_eod if atr_eod is not None else compute_wilder_atr(
                pre_bars,
                window=spec.atr_window,
                decision_session=exec_d,
            )
            pending_exit = False

        if peak_adj is None:
            raise ValueError(f"cannot determine finite positive peak_adj_close for held ticker {tk}")

        final_states[tk] = {
            "entry_session": entry_session,
            "peak_adj_close": float(peak_adj),
            "atr_value": float(atr_val) if atr_val is not None else None,
            "pending_mandatory_exit": pending_exit,
        }
    return final_states


def _load_pending_ca_queue(db_path: str | Path, account_id: str) -> dict[str, list[dict[str, Any]]]:
    """Load pending corporate action queue for suspended/missing bars (read-only)."""
    if not _table_exists(db_path, "paper_account_bindings"):
        return {}
    path_str = str(db_path)
    with _LOCK, duckdb.connect(path_str, read_only=True) as con:
        try:
            row = con.execute(
                "SELECT pending_ca_json FROM paper_account_bindings WHERE account_id = ?",
                [account_id],
            ).fetchone()
        except duckdb.CatalogException:
            return {}
    if not row or not row[0]:
        return {}
    try:
        parsed = json.loads(str(row[0]))
        if isinstance(parsed, dict):
            return {str(k): list(v) for k, v in parsed.items() if isinstance(v, list)}
    except json.JSONDecodeError:
        return {}
    return {}


def _load_multi_sleeve_state(
    db_path: str | Path,
    account_id: str,
    config_sha256: str,
    decision_d: date,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Load `paper_allocator_state` and prior `paper_sleeve_signal_history` rows for `account_id`."""
    alloc_state: dict[str, Any] | None = None
    history_rows: list[dict[str, Any]] = []
    with _LOCK, duckdb.connect(str(db_path), read_only=True) as con:
        alloc_row = con.execute(
            """
            SELECT config_sha256, prev_sleeve_weights_json,
                   current_sleeve_weights_json, last_decision_session
            FROM paper_allocator_state
            WHERE account_id = ?
            """,
            [account_id],
        ).fetchone()
        if alloc_row is not None:
            row_sha, prev_json, curr_json, last_sess_raw = alloc_row
            if not hmac.compare_digest(str(row_sha or "").strip().lower(), config_sha256.lower()):
                raise ValueError("tampered or mismatched paper_allocator_state config_sha256")
            prev_parsed = json.loads(prev_json) if prev_json else {}
            curr_parsed = json.loads(curr_json) if curr_json else {}
            if not isinstance(prev_parsed, Mapping) or not isinstance(curr_parsed, Mapping):
                raise ValueError("invalid JSON in paper_allocator_state weights")
            alloc_state = {
                "config_sha256": str(row_sha).strip().lower(),
                "prev_weights": {str(k): float(v) for k, v in prev_parsed.items()},
                "current_weights": {str(k): float(v) for k, v in curr_parsed.items()},
                "last_decision_session": _parse_date(last_sess_raw, "last_decision_session"),
            }

        sig_rows = con.execute(
            """
            SELECT decision_session, sleeve_id, sleeve_type, scores_json, is_contaminated
            FROM paper_sleeve_signal_history
            WHERE account_id = ? AND config_sha256 = ? AND decision_session < ?
            ORDER BY decision_session ASC, sleeve_id ASC
            """,
            [account_id, config_sha256, decision_d],
        ).fetchall()
        for r in sig_rows:
            parsed_scores = json.loads(r[3]) if r[3] else {}
            if not isinstance(parsed_scores, Mapping):
                continue
            history_rows.append(
                {
                    "decision_session": _parse_date(r[0], "decision_session"),
                    "sleeve_id": str(r[1]),
                    "sleeve_type": str(r[2]),
                    "scores": {str(k).upper(): float(v) for k, v in parsed_scores.items()},
                    "is_contaminated": bool(r[4]),
                }
            )
    return alloc_state, history_rows


def _compute_settled_sleeve_ic_history(
    *,
    db_mgr: DuckDBManager,
    spec: StrategySpec,
    history_rows: Sequence[Mapping[str, Any]],
    all_session_dates: Sequence[date],
    session_index_map: Mapping[date, int],
    current_session_index: int,
    decision_d: date,
    decision_utc: datetime,
    resolved_vintage_id: str | None,
) -> dict[str, list[tuple[int, float, bool]]]:
    """Compute settled Spearman RankIC tuples `(s, ic, is_contaminated)` under `spec.pit_mode`."""
    if not spec.sleeves:
        return {}
    sleeve_by_id = {s.sleeve_id: s for s in spec.sleeves}
    settled_ic: dict[str, list[tuple[int, float, bool]]] = {s.sleeve_id: [] for s in spec.sleeves}

    settled_candidates: list[tuple[int, date, date, date, str, Mapping[str, float], bool]] = []
    needed_tickers: set[str] = set()
    min_bar_date: date | None = None

    for row in history_rows:
        sid = str(row["sleeve_id"])
        sleeve = sleeve_by_id.get(sid)
        if sleeve is None:
            continue
        sig_d = row["decision_session"]
        s_idx = session_index_map.get(sig_d)
        if s_idx is None:
            continue
        if s_idx + sleeve.eval_horizon > current_session_index:
            continue
        entry_d = all_session_dates[s_idx + 1]
        exit_d = all_session_dates[s_idx + sleeve.eval_horizon]
        scores_map = row.get("scores") or {}
        if not scores_map:
            continue
        settled_candidates.append(
            (s_idx, sig_d, entry_d, exit_d, sid, scores_map, bool(row.get("is_contaminated", False)))
        )
        needed_tickers.update(str(tk).upper() for tk in scores_map.keys())
        if min_bar_date is None or sig_d < min_bar_date:
            min_bar_date = sig_d

    if not settled_candidates or not needed_tickers or min_bar_date is None:
        return settled_ic

    spec_vintage = str(spec.vintage_id).strip() if spec.vintage_id is not None and str(spec.vintage_id).strip() else None
    effective_vintage_id = (
        (spec_vintage or resolved_vintage_id)
        if spec.pit_mode == "replay_vintage_id"
        else (resolved_vintage_id or spec_vintage)
    )
    if not effective_vintage_id:
        return settled_ic

    try:
        bar_rows = db_mgr.query_backtest_daily_bars(
            market=spec.market,
            tickers=sorted(needed_tickers),
            start_date=min_bar_date,
            end_date=decision_d,
            decision_at=decision_utc,
            mode=spec.pit_mode,
            vintage_id=effective_vintage_id,
        )
    except duckdb.CatalogException:
        bar_rows = []

    if not bar_rows:
        return settled_ic

    bars_by_tk_date: dict[tuple[str, date], Mapping[str, Any]] = {}
    bars_by_tk: dict[str, list[tuple[date, Mapping[str, Any]]]] = {}
    delist_by_tk: dict[str, tuple[date, float]] = {}
    for b in bar_rows:
        tk = str(b["ticker"]).upper()
        bd = _parse_date(b["date"], "bar.date")
        bars_by_tk_date[(tk, bd)] = b
        bars_by_tk.setdefault(tk, []).append((bd, b))
        dd_raw = b.get("delisted_date")
        dr_val = _finite_num(b.get("delist_return"))
        if dd_raw is not None and dr_val is not None:
            dd_d = _parse_date(dd_raw, "delisted_date")
            delist_by_tk[tk] = (dd_d, float(dr_val))

    for tk in bars_by_tk:
        bars_by_tk[tk].sort(key=lambda item: item[0])

    for s_idx, sig_d, entry_d, exit_d, sid, scores_map, was_contam in settled_candidates:
        x_scores: list[float] = []
        y_rets: list[float] = []
        for tk, raw_sc in sorted(scores_map.items()):
            sc = _finite_num(raw_sc)
            if sc is None:
                continue
            dl = delist_by_tk.get(tk)
            ret_val: float | None = None
            if dl is not None and dl[0] <= entry_d:
                continue
            if dl is not None and entry_d < dl[0] <= exit_d:
                dl_date, dl_ret = dl
                bar_entry = bars_by_tk_date.get((tk, entry_d))
                if bar_entry is None or bar_entry.get("suspended"):
                    continue
                adj_open_entry = derive_adj_open(bar_entry)
                if adj_open_entry is None or adj_open_entry <= 0.0:
                    continue
                last_adj_close: float | None = None
                for bd, b in reversed(bars_by_tk.get(tk, ())):
                    if entry_d <= bd < dl_date and not b.get("suspended"):
                        ac = _finite_pos(b.get("adj_close"))
                        if ac is not None:
                            last_adj_close = ac
                            break
                if last_adj_close is None or last_adj_close <= 0.0:
                    continue
                ret_val = (last_adj_close * (1.0 + dl_ret)) / adj_open_entry - 1.0
            else:
                bar_entry = bars_by_tk_date.get((tk, entry_d))
                bar_exit = bars_by_tk_date.get((tk, exit_d))
                if bar_entry is None or bar_exit is None:
                    continue
                if bar_entry.get("suspended") or bar_exit.get("suspended"):
                    continue
                adj_open_entry = derive_adj_open(bar_entry)
                adj_close_exit = _finite_pos(bar_exit.get("adj_close"))
                if adj_open_entry is None or adj_close_exit is None:
                    continue
                ret_val = (adj_close_exit / adj_open_entry) - 1.0

            if ret_val is not None and math.isfinite(ret_val):
                x_scores.append(float(sc))
                y_rets.append(float(ret_val))

        ic_val = spearman_rank_ic(x_scores, y_rets)
        if ic_val is not None:
            settled_ic[sid].append((s_idx, float(ic_val), was_contam))

    return settled_ic


def _sync_risk_states(
    db_path: str | Path,
    account_id: str,
    final_pos_states: Mapping[str, Mapping[str, Any]],
    ks_state: Mapping[str, Any],
    synced_peak_equity: float,
    pending_ca_by_ticker: Mapping[str, list[dict[str, Any]]] | None = None,
    multi_sleeve_state: Mapping[str, Any] | None = None,
) -> None:
    """Idempotently replace position risk rows and upsert account risk state."""
    now_utc = datetime.now(timezone.utc)
    path_str = str(db_path)
    with _LOCK, duckdb_write_lock(path_str), duckdb.connect(path_str, read_only=False) as con:
        con.execute("BEGIN TRANSACTION")
        try:
            existing_tickers = {
                str(r[0])
                for r in con.execute(
                    "SELECT ticker FROM paper_position_risk_state WHERE account_id = ?",
                    [account_id],
                ).fetchall()
            }
            for stale_tk in sorted(existing_tickers - set(final_pos_states.keys())):
                con.execute(
                    "DELETE FROM paper_position_risk_state WHERE account_id = ? AND ticker = ?",
                    [account_id, stale_tk],
                )
            for tk in sorted(final_pos_states):
                st = final_pos_states[tk]
                con.execute(
                    """
                    INSERT INTO paper_position_risk_state (
                        account_id, ticker, entry_session, peak_adj_close,
                        atr_value, pending_mandatory_exit, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (account_id, ticker) DO UPDATE SET
                        entry_session = excluded.entry_session,
                        peak_adj_close = excluded.peak_adj_close,
                        atr_value = excluded.atr_value,
                        pending_mandatory_exit = excluded.pending_mandatory_exit,
                        updated_at = excluded.updated_at
                    """,
                    [
                        account_id,
                        tk,
                        _parse_date(st["entry_session"], "entry_session"),
                        float(st["peak_adj_close"]),
                        float(st["atr_value"]) if st.get("atr_value") is not None else None,
                        bool(st.get("pending_mandatory_exit", False)),
                        now_utc,
                    ],
                )

            cooldown_raw = ks_state.get("cooldown_until_session")
            cooldown_d = _parse_date(cooldown_raw, "cooldown_until_session") if cooldown_raw else None
            con.execute(
                """
                INSERT INTO paper_account_risk_state (
                    account_id, peak_equity, kill_switch_active, trigger_reason,
                    triggered_at, cooldown_until_session, manual_reset_by,
                    manual_reset_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (account_id) DO UPDATE SET
                    peak_equity = excluded.peak_equity,
                    kill_switch_active = excluded.kill_switch_active,
                    trigger_reason = excluded.trigger_reason,
                    triggered_at = excluded.triggered_at,
                    cooldown_until_session = excluded.cooldown_until_session,
                    manual_reset_by = excluded.manual_reset_by,
                    manual_reset_at = excluded.manual_reset_at,
                    updated_at = excluded.updated_at
                """,
                [
                    account_id,
                    float(synced_peak_equity),
                    bool(ks_state.get("kill_switch_active", False)),
                    ks_state.get("trigger_reason"),
                    ks_state.get("triggered_at"),
                    cooldown_d,
                    ks_state.get("manual_reset_by"),
                    ks_state.get("manual_reset_at"),
                    now_utc,
                ],
            )
            if pending_ca_by_ticker is not None:
                clean_pending = {
                    str(tk): list(items)
                    for tk, items in pending_ca_by_ticker.items()
                    if items
                }
                con.execute(
                    "UPDATE paper_account_bindings SET pending_ca_json = ? WHERE account_id = ?",
                    [_strict_json(clean_pending), account_id],
                )
            if multi_sleeve_state is not None:
                ms_decision_d = _parse_date(multi_sleeve_state["decision_session"], "decision_session")
                ms_sha = str(multi_sleeve_state["config_sha256"])
                sleeve_results = multi_sleeve_state.get("sleeve_results") or {}
                for _sid, sres in sorted(sleeve_results.items()):
                    con.execute(
                        """
                        INSERT INTO paper_sleeve_signal_history (
                            account_id, decision_session, sleeve_id, sleeve_type,
                            config_sha256, scores_json, is_contaminated, recorded_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (account_id, decision_session, sleeve_id) DO NOTHING
                        """,
                        [
                            account_id,
                            ms_decision_d,
                            str(sres["sleeve_id"]),
                            str(sres["sleeve_type"]),
                            ms_sha,
                            _strict_json(sres.get("scores") or {}),
                            bool(sres.get("is_contaminated", False)),
                            now_utc,
                        ],
                    )
                prev_w_json = _strict_json(multi_sleeve_state.get("prev_sleeve_weights") or {})
                curr_w_json = _strict_json(multi_sleeve_state.get("current_sleeve_weights") or {})
                con.execute(
                    """
                    INSERT INTO paper_allocator_state (
                        account_id, config_sha256, prev_sleeve_weights_json,
                        current_sleeve_weights_json, last_decision_session, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT (account_id) DO UPDATE SET
                        config_sha256 = excluded.config_sha256,
                        prev_sleeve_weights_json = excluded.prev_sleeve_weights_json,
                        current_sleeve_weights_json = excluded.current_sleeve_weights_json,
                        last_decision_session = excluded.last_decision_session,
                        updated_at = excluded.updated_at
                    WHERE paper_allocator_state.last_decision_session <= excluded.last_decision_session
                    """,
                    [
                        account_id,
                        ms_sha,
                        prev_w_json,
                        curr_w_json,
                        ms_decision_d,
                        now_utc,
                    ],
                )
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise


def _committed_order_ids(db_path: str | Path, account_id: str) -> set[str]:
    with _LOCK, duckdb.connect(str(db_path), read_only=True) as con:
        rows = con.execute(
            """
            SELECT o.order_id
            FROM paper_orders o
            LEFT JOIN paper_fills f ON o.order_id = f.order_id
            WHERE o.account_id = ?
            """,
            [account_id],
        ).fetchall()
    return {str(r[0]) for r in rows}


def run_paper_rebalance(
    db_path: str | Path,
    *,
    account_id: str,
    decision_session: date | datetime | str,
    execution_session: date | datetime | str | None = None,
    tickers: Sequence[str] | None = None,
    sector_map: Mapping[str, str] | None = None,
    sector_classification_vintage: str = "current_static_snapshot",
    cost_schedule: CostSchedule | None = None,
    manual_kill_switch_reset: bool = False,
    manual_reset_by: str | None = None,
    manual_reset_reason: str | None = None,
    is_rebalance_day: bool | None = None,
    crash_after_order_index: int | None = None,
    crash_before_risk_state: bool = False,
) -> dict[str, Any]:
    """Execute one crash-recovery idempotent daily paper rebalance session."""
    # 1. Fail-closed verification of frozen strategy binding BEFORE any writes
    spec, binding = load_verified_binding(db_path, account_id, read_only=True)
    clean_id = binding["account_id"]

    decision_d = _parse_date(decision_session, "decision_session")
    decision_iso = decision_d.isoformat()
    decision_at = market_decision_timestamp(decision_d, spec.market)
    decision_utc = decision_at.astimezone(timezone.utc)
    decision_utc_iso = decision_utc.isoformat()
    costs = cost_schedule or default_cost_schedule(spec.market, spec.cost_schedule_version)

    ledger = PaperLedger(db_path, read_only=False)
    _ensure_paper_rebalancer_tables(db_path)

    account_info = ledger.get_account(clean_id)
    if account_info is None:
        raise ValueError(f"paper account {clean_id!r} missing from paper_accounts")

    # 2. Check existing intent for (account_id, decision_session)
    path_str = str(db_path)
    with _LOCK, duckdb.connect(path_str, read_only=True) as con:
        intent_row = con.execute(
            """
            SELECT intent_id, config_sha256, vintage_id, cost_schedule_version,
                   planned_executions_json, planned_executions_sha256, status
            FROM paper_rebalance_intents
            WHERE account_id = ? AND decision_session = ?
            """,
            [clean_id, decision_d],
        ).fetchone()

    if intent_row is not None:
        (
            intent_id,
            intent_sha,
            intent_vintage,
            intent_cost_ver,
            planned_json_str,
            intent_plan_sha,
            _intent_status,
        ) = intent_row
        expected_intent_id = _deterministic_intent_id(clean_id, decision_iso, spec.config_sha256)
        if intent_id != expected_intent_id:
            raise ValueError("tampered or mismatched paper_rebalance_intents intent_id")
        if not hmac.compare_digest(str(intent_sha or "").lower(), spec.config_sha256):
            raise ValueError("tampered or mismatched paper_rebalance_intents config_sha256")
        if str(intent_cost_ver or "") != costs.version:
            raise ValueError("mismatched paper_rebalance_intents cost_schedule_version")
        if spec.vintage_id and str(intent_vintage or "") != str(spec.vintage_id).strip():
            raise ValueError("mismatched paper_rebalance_intents vintage_id")
        if (
            not isinstance(planned_json_str, str)
            or not isinstance(intent_plan_sha, str)
            or not intent_plan_sha.strip()
        ):
            raise ValueError("tampered or missing paper_rebalance_intents planned_executions_sha256")
        recomputed_plan_sha = hashlib.sha256(planned_json_str.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(recomputed_plan_sha, intent_plan_sha.strip().lower()):
            raise ValueError("tampered or mismatched paper_rebalance_intents planned_executions_sha256")

        planned = json.loads(planned_json_str)
        if (
            planned.get("intent_id") != intent_id
            or planned.get("config_sha256") != spec.config_sha256
            or planned.get("cost_schedule_version") != costs.version
            or planned.get("vintage_id") != intent_vintage
            or planned.get("decision_session") != decision_iso
        ):
            raise ValueError("tampered or mismatched paper_rebalance_intents payload metadata")

        exec_iso = str(planned["execution_session"])
        exec_d = _parse_date(exec_iso, "execution_session")
        if execution_session is not None and _parse_date(execution_session, "execution_session") != exec_d:
            raise ValueError(
                f"execution_session {execution_session!r} conflicts with frozen intent {exec_iso!r}"
            )
    else:
        with _LOCK, duckdb.connect(path_str, read_only=True) as con:
            unfinished_row = con.execute(
                """
                SELECT decision_session, status
                FROM paper_rebalance_intents
                WHERE account_id = ?
                  AND decision_session < ?
                  AND LOWER(COALESCE(status, '')) NOT IN ('completed', 'synced', 'no_orders', 'filled', 'executed')
                ORDER BY decision_session ASC
                LIMIT 1
                """,
                [clean_id, decision_d],
            ).fetchone()
        if unfinished_row is not None:
            earlier_d = _parse_date(unfinished_row[0], "decision_session").isoformat()
            raise RuntimeError(
                f"cannot plan session {decision_iso} for account {clean_id!r}: "
                f"earlier unfinished intent for {earlier_d} (status={unfinished_row[1]!r}) must be recovered first"
            )

        exec_d = (
            _parse_date(execution_session, "execution_session")
            if execution_session is not None
            else MarketCalendar.get_next_trading_day(decision_d, market_or_ticker=spec.market)
        )
        if exec_d <= decision_d:
            raise ValueError("execution_session must be strictly after decision_session")
        exec_iso = exec_d.isoformat()

        # Lock a single consistent vintage_id BEFORE universe discovery & bar queries
        db_mgr = DuckDBManager(db_path=path_str, init_schema=False)
        if spec.pit_mode == "replay_vintage_id":
            resolved_vintage_id = str(spec.vintage_id).strip() if spec.vintage_id is not None else ""
            if not resolved_vintage_id:
                raise ValueError("explicit vintage_id is required in replay_vintage_id mode")
        else:
            if spec.vintage_id is not None and str(spec.vintage_id).strip():
                resolved_vintage_id = str(spec.vintage_id).strip()
            else:
                try:
                    resolved_vintage_id = db_mgr.resolve_visible_vintage(
                        spec.market, decision_utc, mode="live_pit"
                    )
                except duckdb.CatalogException:
                    resolved_vintage_id = None

        held_positions: dict[str, dict[str, Any]] = {
            str(tk).upper(): dict(pos)
            for tk, pos in (account_info.get("positions") or {}).items()
            if float(pos.get("quantity") or 0.0) > 0.0
        }

        if tickers is not None:
            requested_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
        else:
            requested_tickers = _discover_market_tickers(
                db_path, spec.market, decision_d, decision_utc,
                spec.pit_mode, resolved_vintage_id,
            )
        universe_tickers = list(dict.fromkeys([*requested_tickers, *sorted(held_positions.keys())]))
        if not universe_tickers:
            raise ValueError("no universe tickers or held positions available for rebalance")

        sleeve_windows: list[int] = []
        if spec.sleeves:
            for slv in spec.sleeves:
                p = slv.params or {}
                for key in (
                    "momentum_lookback_days",
                    "lookback_days",
                    "window",
                    "ma_trend_window",
                    "ma_window",
                    "vol_window",
                    "inst_window",
                ):
                    val = p.get(key)
                    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                        sleeve_windows.append(val)
        if spec.regime_allocator is not None:
            sleeve_windows.append(spec.regime_allocator.benchmark_ma_window)

        need_beta_lookback = ("beta" in spec.neutralization_mode) or any(
            "beta" in s.neutralization_mode for s in (spec.sleeves or ())
        )
        lookback_days = (
            max(
                spec.cov_lookback_days,
                spec.momentum_lookback_days,
                spec.ma_trend_window,
                spec.vol_window,
                spec.atr_window,
                62 if need_beta_lookback else 20,
                20,
                *sleeve_windows,
            )
            * 3
            + 45
        )
        start_d = decision_d - timedelta(days=lookback_days)

        if spec.pit_mode == "live_pit" and not resolved_vintage_id:
            raw_pre_rows = []
        else:
            try:
                raw_pre_rows = db_mgr.query_backtest_daily_bars(
                    market=spec.market,
                    tickers=universe_tickers,
                    start_date=start_d,
                    end_date=decision_d,
                    decision_at=decision_utc,
                    mode=spec.pit_mode,
                    vintage_id=resolved_vintage_id,
                )
            except duckdb.CatalogException:
                raw_pre_rows = []

        pre_vintages = {str(r["vintage_id"]) for r in raw_pre_rows if r.get("vintage_id")}
        if len(pre_vintages) > 1 or (
            resolved_vintage_id and pre_vintages and pre_vintages != {resolved_vintage_id}
        ):
            raise ValueError(
                f"inconsistent vintages in pre-decision bars: expected {resolved_vintage_id!r}, got {sorted(pre_vintages)}"
            )

        pre_bars_by_ticker: dict[str, list[dict[str, Any]]] = {tk: [] for tk in universe_tickers}
        for row in raw_pre_rows:
            tk = str(row["ticker"]).upper()
            pre_bars_by_ticker.setdefault(tk, []).append(_normalize_bar_fields(row, spec.market))
        for tk in pre_bars_by_ticker:
            _enrich_cumulative_split_factors(pre_bars_by_ticker[tk])

        pre_benchmark_bars: list[dict[str, Any]] = []
        if spec.benchmark_ticker:
            if spec.benchmark_ticker in pre_bars_by_ticker and pre_bars_by_ticker[spec.benchmark_ticker]:
                pre_benchmark_bars = list(pre_bars_by_ticker[spec.benchmark_ticker])
            elif not (spec.pit_mode == "live_pit" and not resolved_vintage_id):
                try:
                    raw_bm_rows = db_mgr.query_backtest_daily_bars(
                        market=spec.market,
                        tickers=[spec.benchmark_ticker],
                        start_date=start_d,
                        end_date=decision_d,
                        decision_at=decision_utc,
                        mode=spec.pit_mode,
                        vintage_id=resolved_vintage_id,
                    )
                except duckdb.CatalogException:
                    raw_bm_rows = []
                bm_vintages = {str(r["vintage_id"]) for r in raw_bm_rows if r.get("vintage_id")}
                if len(bm_vintages) > 1 or (
                    resolved_vintage_id and bm_vintages and bm_vintages != {resolved_vintage_id}
                ):
                    raise ValueError(
                        f"inconsistent vintages in pre-decision benchmark bars: expected {resolved_vintage_id!r}, got {sorted(bm_vintages)}"
                    )
                pre_benchmark_bars = [_normalize_bar_fields(r, spec.market) for r in raw_bm_rows]

        anchor_d, rebal_flag = _resolve_rebalance_anchor_and_flag(
            db_path, clean_id, spec, decision_d, is_rebalance_day
        )

        need_cov_store = (
            spec.use_macro_regime_gate or spec.signal_source == "multi_sleeve"
        ) and _table_exists(db_path, "covariate_observations")
        cov_store = CovariateStore(path_str) if need_cov_store else None
        sig_spec = (
            replace(spec, vintage_id=resolved_vintage_id)
            if (resolved_vintage_id and spec.vintage_id != resolved_vintage_id)
            else spec
        )
        sig_kwargs: dict[str, Any] = {
            "decision_at": decision_at,
            "db_manager": db_mgr,
            "covariate_store": cov_store,
            "sector_map": sector_map,
            "sector_classification_vintage": sector_classification_vintage,
            "benchmark_bars": pre_benchmark_bars,
        }
        multi_sleeve_prev_weights: dict[str, float] | None = None
        if spec.signal_source == "factor_composite":
            sig_kwargs["bars_by_ticker"] = pre_bars_by_ticker
        elif spec.signal_source == "multi_sleeve":
            alloc_state, history_rows = _load_multi_sleeve_state(
                db_path, clean_id, spec.config_sha256, decision_d
            )
            history_dates = [r["decision_session"] for r in history_rows]
            origin_d = min([anchor_d, decision_d, *history_dates])
            cal_days = _build_trading_sessions(spec.market, origin_d, decision_d)
            all_session_dates = sorted(set(cal_days) | set(history_dates) | {decision_d})
            session_index_map = {d: i for i, d in enumerate(all_session_dates)}
            current_session_index = session_index_map[decision_d]

            if alloc_state is not None:
                last_d = alloc_state["last_decision_session"]
                if last_d == decision_d:
                    multi_sleeve_prev_weights = alloc_state["prev_weights"] or None
                elif last_d < decision_d:
                    multi_sleeve_prev_weights = alloc_state["current_weights"] or None
                else:
                    raise ValueError(
                        f"paper_allocator_state last_decision_session ({last_d.isoformat()}) "
                        f"is after decision_session ({decision_iso})"
                    )

            settled_sleeve_ic_history = _compute_settled_sleeve_ic_history(
                db_mgr=db_mgr,
                spec=spec,
                history_rows=history_rows,
                all_session_dates=all_session_dates,
                session_index_map=session_index_map,
                current_session_index=current_session_index,
                decision_d=decision_d,
                decision_utc=decision_utc,
                resolved_vintage_id=resolved_vintage_id,
            )
            sig_kwargs["bars_by_ticker"] = pre_bars_by_ticker
            sig_kwargs["db_path"] = path_str
            sig_kwargs["session_index"] = current_session_index
            sig_kwargs["settled_sleeve_ic_history"] = settled_sleeve_ic_history
            sig_kwargs["prev_sleeve_weights"] = multi_sleeve_prev_weights
        else:
            sig_kwargs["db_path"] = path_str
            if spec.neutralization_mode != "none":
                sig_kwargs["bars_by_ticker"] = pre_bars_by_ticker
        signals_by_ticker, black_swan_tickers, macro_exposure, signal_meta = generate_signals(
            sig_spec,
            decision_d,
            universe_tickers,
            **sig_kwargs,
        )

        pos_risk_states, acct_risk_state = _load_persisted_risk_states(db_path, clean_id)
        hist_peak = _historical_peak_from_ledger(ledger, clean_id, account_info, acct_risk_state)

        min_entry_d = decision_d
        for st in pos_risk_states.values():
            if st.get("entry_session"):
                ed = _parse_date(st["entry_session"], "entry_session")
                if ed < min_entry_d:
                    min_entry_d = ed
        calendar_start = min(start_d, min_entry_d)
        calendar_end = exec_d + timedelta(days=max(spec.kill_switch_cooldown_sessions * 3 + 15, 30))
        trading_sessions = _build_trading_sessions(spec.market, calendar_start, calendar_end)

        # Pass `exec_d` to plan_rebalance_session so pre-decision bars `<= decision_d` (`< exec_d`)
        # are all included for prev_raw_closes, Wilder ATR, peak_adj_close, ADV, and holding_sessions.
        plan = plan_rebalance_session(
            account_id=clean_id,
            spec=spec,
            decision_session=exec_d,
            decision_at=decision_at,
            cash=float(account_info["cash"]),
            held_positions=held_positions,
            position_risk_states=pos_risk_states,
            account_risk_state=acct_risk_state,
            signals_by_ticker=signals_by_ticker,
            black_swan_tickers=black_swan_tickers,
            macro_exposure=macro_exposure,
            pre_bars_by_ticker=pre_bars_by_ticker,
            trading_sessions=trading_sessions,
            sector_map=sector_map,
            cost_schedule=costs,
            is_rebalance_day=rebal_flag,
            historical_peak_equity=hist_peak,
            manual_kill_switch_reset=manual_kill_switch_reset,
        )
        if manual_kill_switch_reset:
            if manual_reset_by:
                plan["kill_switch"]["manual_reset_by"] = manual_reset_by
            if manual_reset_reason:
                plan["kill_switch"]["manual_reset_reason"] = manual_reset_reason
        for item in plan["planned_orders"]:
            item["order"]["decision_session"] = decision_iso

        valuation_as_of_dt = market_decision_timestamp(exec_d, spec.market).astimezone(timezone.utc)
        valuation_as_of_iso = valuation_as_of_dt.isoformat()
        if spec.pit_mode == "live_pit" and not resolved_vintage_id:
            raw_exec_rows = []
        else:
            try:
                raw_exec_rows = db_mgr.query_backtest_daily_bars(
                    market=spec.market,
                    tickers=universe_tickers,
                    start_date=exec_d,
                    end_date=exec_d,
                    decision_at=valuation_as_of_dt,
                    mode=spec.pit_mode,
                    vintage_id=resolved_vintage_id,
                )
            except duckdb.CatalogException:
                raw_exec_rows = []

        exec_vintages = {str(r["vintage_id"]) for r in raw_exec_rows if r.get("vintage_id")}
        if len(exec_vintages) > 1 or (
            resolved_vintage_id and exec_vintages and exec_vintages != {resolved_vintage_id}
        ):
            raise ValueError(
                f"inconsistent vintages in execution bars: expected {resolved_vintage_id!r}, got {sorted(exec_vintages)}"
            )

        execution_bars_by_ticker: dict[str, dict[str, Any]] = {}
        for row in raw_exec_rows:
            tk = str(row["ticker"]).upper()
            norm_bar = _normalize_bar_fields(row, spec.market, include_open_at=True)
            norm_bar["cumulative_split_factor"] = 1.0
            execution_bars_by_ticker[tk] = norm_bar

        active_order_tickers = [
            item["order"]["ticker"]
            for item in plan["planned_orders"]
            if not item.get("pre_rejected")
        ]
        if not execution_bars_by_ticker:
            raise ValueError(
                f"execution bars unavailable for execution_session={exec_iso}; aborting without persisting intent"
            )
        if active_order_tickers and all(
            _finite_pos((execution_bars_by_ticker.get(tk) or {}).get("raw_open")) is None
            and not (execution_bars_by_ticker.get(tk) or {}).get("suspended")
            for tk in active_order_tickers
        ):
            raise ValueError(
                f"execution open prices unavailable for planned orders on {exec_iso}; aborting without persisting intent"
            )

        # Prepare corporate actions on exec_d for held positions (split BEFORE dividend),
        # queuing events encountered while suspended/missing until next active bar,
        # and reconcile planned sell quantities & risk states BEFORE freezing intent.
        pending_ca_by_ticker = _load_pending_ca_queue(db_path, clean_id)
        corporate_actions: list[dict[str, Any]] = []
        post_ca_cash = float(account_info["cash"])
        post_ca_positions: dict[str, dict[str, Any]] = {
            tk: dict(pos) for tk, pos in held_positions.items()
        }
        updated_states_pre_exec = {
            k: dict(v) for k, v in (plan["exit_eval"].get("updated_states") or {}).items()
        }

        for tk in sorted(post_ca_positions):
            pos = post_ca_positions[tk]
            qty = float(pos.get("quantity") or 0.0)
            if qty <= 0.0:
                pending_ca_by_ticker.pop(tk, None)
                continue
            exec_bar = execution_bars_by_ticker.get(tk)
            if exec_bar is None or exec_bar.get("suspended"):
                if exec_bar is not None:
                    susp_split = _finite_pos(exec_bar.get("split_ratio")) or 1.0
                    susp_div = _finite_num(exec_bar.get("cash_dividend")) or 0.0
                    if abs(susp_split - 1.0) > 1e-9 or susp_div > 0.0:
                        q_list = list(pending_ca_by_ticker.get(tk) or [])
                        if not any(str(q.get("session")) == exec_iso for q in q_list):
                            q_list.append(
                                {
                                    "session": exec_iso,
                                    "split_ratio": float(susp_split),
                                    "cash_dividend": float(susp_div),
                                }
                            )
                            pending_ca_by_ticker[tk] = q_list
                continue

            actions_to_apply = list(pending_ca_by_ticker.pop(tk, []))
            cur_split = _finite_pos(exec_bar.get("split_ratio")) or 1.0
            cur_div = _finite_num(exec_bar.get("cash_dividend")) or 0.0
            if (abs(cur_split - 1.0) > 1e-9 or cur_div > 0.0) and not any(
                str(a.get("session")) == exec_iso for a in actions_to_apply
            ):
                actions_to_apply.append(
                    {
                        "session": exec_iso,
                        "split_ratio": float(cur_split),
                        "cash_dividend": float(cur_div),
                    }
                )
            actions_to_apply.sort(key=lambda a: str(a.get("session") or ""))

            for ca_item in actions_to_apply:
                ca_sess = str(ca_item.get("session") or exec_iso)
                # 1. Split FIRST
                split_ratio = _finite_pos(ca_item.get("split_ratio"))
                if split_ratio is not None and abs(split_ratio - 1.0) > 1e-9:
                    split_event_id = "ev_" + hashlib.sha256(
                        f"split|{clean_id}|{ca_sess}|{tk}|{split_ratio:.10g}".encode("utf-8")
                    ).hexdigest()[:24]
                    corporate_actions.append(
                        {
                            "ticker": tk,
                            "event": {
                                "event_id": split_event_id,
                                "source": "backtest_daily_bars",
                                "type": "split",
                                "ratio": float(split_ratio),
                                "session": ca_sess,
                            },
                        }
                    )
                    qty = qty * split_ratio
                    pos["quantity"] = qty
                    if pos.get("last_price") is not None:
                        pos["last_price"] = float(pos["last_price"]) / split_ratio

                    if tk in updated_states_pre_exec:
                        tk_pre_bars = pre_bars_by_ticker.get(tk) or []
                        prev_bar = tk_pre_bars[-1] if tk_pre_bars else None
                        if _is_split_already_backward_adjusted(prev_bar, exec_bar, split_ratio):
                            if updated_states_pre_exec[tk].get("entry_price") is not None:
                                updated_states_pre_exec[tk]["entry_price"] = (
                                    float(updated_states_pre_exec[tk]["entry_price"]) / split_ratio
                                )
                        else:
                            updated_states_pre_exec[tk] = scale_risk_state_for_split(
                                updated_states_pre_exec[tk], split_ratio
                            )

                    for item in plan["planned_orders"]:
                        ord_obj = item["order"]
                        if ord_obj["ticker"] == tk and ord_obj["side"] == "sell":
                            scaled_qty = int(round(float(ord_obj["quantity"]) * split_ratio))
                            held_after = int(round(qty))
                            adj_qty = min(scaled_qty, held_after)
                            if adj_qty > 0:
                                ord_obj["quantity"] = adj_qty
                                if adj_qty % costs.lot_size != 0:
                                    ord_obj["lot_size"] = 1
                                    ord_obj["odd_lot_exempt"] = True
                                item["risk_decision"]["allowed_quantity"] = adj_qty
                                if "requested_quantity" in item["risk_decision"]:
                                    item["risk_decision"]["requested_quantity"] = adj_qty

                # 2. Cash dividend SECOND (on post-split share count)
                cash_div = _finite_num(ca_item.get("cash_dividend"))
                if cash_div is not None and cash_div > 0.0:
                    div_event_id = "ev_" + hashlib.sha256(
                        f"div|{clean_id}|{ca_sess}|{tk}|{cash_div:.10g}".encode("utf-8")
                    ).hexdigest()[:24]
                    corporate_actions.append(
                        {
                            "ticker": tk,
                            "event": {
                                "event_id": div_event_id,
                                "source": "backtest_daily_bars",
                                "type": "dividend",
                                "amount_per_share": float(cash_div),
                                "session": ca_sess,
                            },
                        }
                    )
                    post_ca_cash += qty * float(cash_div)

        needed_tickers = sorted(
            set(post_ca_positions.keys())
            | {item["order"]["ticker"] for item in plan["planned_orders"]}
        )
        frozen_historical_bars = {
            tk: list(pre_bars_by_ticker.get(tk, ()))
            for tk in needed_tickers
        }
        frozen_exec_bars = {
            tk: dict(execution_bars_by_ticker[tk])
            for tk in sorted(execution_bars_by_ticker)
            if tk in set(needed_tickers)
        }

        multi_sleeve_state_payload = (
            {
                "decision_session": decision_iso,
                "config_sha256": spec.config_sha256,
                "prev_sleeve_weights": dict(multi_sleeve_prev_weights or {}),
                "current_sleeve_weights": dict(signal_meta.get("sleeve_weights") or {}),
                "sleeve_results": signal_meta.get("sleeve_results") or {},
            }
            if spec.signal_source == "multi_sleeve"
            else None
        )

        sector_map_sha256 = (
            compute_canonical_sha256(sector_map) if sector_map is not None else None
        )
        intent_id = _deterministic_intent_id(clean_id, decision_iso, spec.config_sha256)
        planned = {
            "intent_id": intent_id,
            "account_id": clean_id,
            "decision_session": decision_iso,
            "decision_at": decision_utc_iso,
            "execution_session": exec_iso,
            "rebalance_anchor_session": anchor_d.isoformat(),
            "config_sha256": spec.config_sha256,
            "vintage_id": resolved_vintage_id,
            "cost_schedule_version": costs.version,
            "sector_map_sha256": sector_map_sha256,
            "valuation_as_of": valuation_as_of_iso,
            "equity_pre_decision": float(plan["equity_pre_decision"]),
            "cash_pre_decision": float(plan["cash_pre_decision"]),
            "effective_max_total_weight": (
                float(plan["effective_max_total_weight"])
                if plan.get("effective_max_total_weight") is not None
                else float(spec.max_total_weight)
            ),
            "current_invested_weight": float(plan.get("current_invested_weight") or 0.0),
            "unorderable_sell_weight": float(plan.get("unorderable_sell_weight") or 0.0),
            "unmet_cap_reduction_weight": float(plan.get("unmet_cap_reduction_weight") or 0.0),
            "unliquidated_halted_weight_plan": float(plan.get("unliquidated_halted_weight") or 0.0),
            "post_corp_action_cash": float(post_ca_cash),
            "post_corp_action_held_positions": post_ca_positions,
            "solver_status": plan["solver_status"],
            "forced_zero_tickers": list(plan["forced_zero_tickers"]),
            "target_weights": dict(plan["target_weights"]),
            "signal_metadata": signal_meta,
            "multi_sleeve_state": multi_sleeve_state_payload,
            "corporate_actions": corporate_actions,
            "pending_ca_by_ticker": pending_ca_by_ticker,
            "planned_orders": plan["planned_orders"],
            "exit_eval_updated_states": updated_states_pre_exec,
            "execution_bars_by_ticker": frozen_exec_bars,
            "historical_bars_by_ticker": frozen_historical_bars,
            "kill_switch": plan["kill_switch"],
        }
        planned_json_str = _strict_json(planned)
        planned_sha256 = hashlib.sha256(planned_json_str.encode("utf-8")).hexdigest()
        now_utc = datetime.now(timezone.utc)

        # Persist immutable intent FIRST before any fill computation or PaperLedger mutations
        with _LOCK, duckdb_write_lock(path_str), duckdb.connect(path_str, read_only=False) as con:
            con.execute("BEGIN TRANSACTION")
            try:
                con.execute(
                    """
                    INSERT INTO paper_rebalance_intents (
                        intent_id, account_id, decision_session, config_sha256,
                        vintage_id, cost_schedule_version, planned_executions_json,
                        planned_executions_sha256, status, created_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    [
                        intent_id,
                        clean_id,
                        decision_d,
                        spec.config_sha256,
                        resolved_vintage_id,
                        costs.version,
                        planned_json_str,
                        planned_sha256,
                        "planned",
                        now_utc,
                    ],
                )
                con.execute(
                    """
                    UPDATE paper_account_bindings
                    SET rebalance_anchor_session = COALESCE(rebalance_anchor_session, ?)
                    WHERE account_id = ?
                    """,
                    [anchor_d, clean_id],
                )
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
        planned = json.loads(planned_json_str)

    # 3. Apply frozen corporate actions (idempotent by event_id), compute fills deterministically
    # from the frozen intent, and commit executions idempotently.
    for ca in planned.get("corporate_actions", []):
        ledger.apply_corporate_action(clean_id, str(ca["ticker"]), ca["event"])

    frozen_plan_for_exec = {
        "planned_orders": planned.get("planned_orders", []),
        "exit_eval": {"updated_states": planned.get("exit_eval_updated_states") or {}},
        "kill_switch": planned["kill_switch"],
        "equity_pre_decision": planned.get("equity_pre_decision"),
        "cash_pre_decision": planned.get("cash_pre_decision"),
        "effective_max_total_weight": planned.get("effective_max_total_weight"),
        "current_invested_weight": planned.get("current_invested_weight"),
        "unorderable_sell_weight": planned.get("unorderable_sell_weight", 0.0),
        "unmet_cap_reduction_weight": planned.get("unmet_cap_reduction_weight", 0.0),
    }
    exec_bars_frozen = planned.get("execution_bars_by_ticker") or {}
    hist_bars_frozen = planned.get("historical_bars_by_ticker") or {}
    exec_result = execute_planned_rebalance(
        plan=frozen_plan_for_exec,
        spec=spec,
        execution_bars_by_ticker=exec_bars_frozen,
        historical_bars_by_ticker=hist_bars_frozen,
        starting_cash=float(planned["post_corp_action_cash"]),
        costs=costs,
    )
    executions = exec_result["executions"]

    final_pos_risk_states = _build_final_position_risk_states(
        held_positions=planned.get("post_corp_action_held_positions") or {},
        executions=executions,
        updated_pos_states=exec_result["updated_position_risk_states"],
        pre_bars_by_ticker=hist_bars_frozen,
        execution_bars_by_ticker=exec_bars_frozen,
        exec_d=exec_d,
        spec=spec,
    )

    valuation_prices: dict[str, float] = {}
    for tk in sorted(final_pos_risk_states):
        exec_bar = exec_bars_frozen.get(tk)
        raw_c = _finite_pos((exec_bar or {}).get("raw_close"))
        if raw_c is not None:
            valuation_prices[tk] = float(raw_c)

    already_committed = _committed_order_ids(db_path, clean_id)
    committed_now = 0
    skipped_existing = 0

    if crash_after_order_index is not None and crash_after_order_index <= 0:
        raise RuntimeError(f"injected crash after order index {crash_after_order_index}")

    for idx, ex in enumerate(executions, start=1):
        order = ex["order"]
        fill = ex["fill"]
        risk_dec = ex["risk_decision"]
        if order["order_id"] in already_committed:
            skipped_existing += 1
        else:
            ledger.record_execution(order, fill, risk_decision=risk_dec)
            committed_now += 1
        if crash_after_order_index is not None and idx == crash_after_order_index:
            raise RuntimeError(f"injected crash after order index {crash_after_order_index}")

    if crash_before_risk_state:
        raise RuntimeError("injected crash before risk-state update")

    # 4. Mark-to-market at execution_session close (idempotent)
    valuation_as_of = str(planned["valuation_as_of"])
    snapshot = ledger.mark_to_market(clean_id, exec_iso, valuation_prices, as_of=valuation_as_of)

    # 5. Sync paper_position_risk_state & paper_account_risk_state idempotently
    ks_state = dict(exec_result["kill_switch"])
    latest_account = ledger.get_account(clean_id) or account_info
    synced_peak = _historical_peak_from_ledger(ledger, clean_id, latest_account, ks_state)
    synced_peak = max(synced_peak, float(ks_state.get("peak_equity") or 0.0))
    ks_state["peak_equity"] = float(synced_peak)

    final_pos_states = dict(final_pos_risk_states)
    _sync_risk_states(
        db_path,
        clean_id,
        final_pos_states,
        ks_state,
        synced_peak,
        pending_ca_by_ticker=planned.get("pending_ca_by_ticker"),
        multi_sleeve_state=planned.get("multi_sleeve_state"),
    )

    # 6. Mark intent completed
    completed_at = datetime.now(timezone.utc)
    with _LOCK, duckdb_write_lock(path_str), duckdb.connect(path_str, read_only=False) as con:
        con.execute(
            """
            UPDATE paper_rebalance_intents
            SET status = 'completed',
                completed_at = COALESCE(completed_at, ?)
            WHERE intent_id = ?
            """,
            [completed_at, intent_id],
        )

    # Compute idempotent holding_sessions from entry_session + market trading calendar
    next_after_exec = MarketCalendar.get_next_trading_day(exec_d, market_or_ticker=spec.market)
    earliest_entry = exec_d
    for st in final_pos_states.values():
        ed = _parse_date(st["entry_session"], "entry_session")
        if ed < earliest_entry:
            earliest_entry = ed
    cal_sessions = _build_trading_sessions(spec.market, earliest_entry, next_after_exec)
    position_risk_with_holding = {
        tk: {
            **dict(st),
            "holding_sessions": compute_holding_sessions(
                st["entry_session"],
                next_after_exec,
                trading_sessions=cal_sessions,
            ),
        }
        for tk, st in final_pos_states.items()
    }

    out: dict[str, Any] = {
        "intent_id": intent_id,
        "account_id": clean_id,
        "market": spec.market,
        "currency": spec.currency,
        "config_sha256": spec.config_sha256,
        "decision_session": decision_iso,
        "execution_session": exec_iso,
        "vintage_id": planned.get("vintage_id"),
        "cost_schedule_version": planned.get("cost_schedule_version"),
        "sector_map_sha256": planned.get("sector_map_sha256"),
        "status": "completed",
        "reused_intent": intent_row is not None,
        "orders_total": len(executions),
        "orders_committed_now": committed_now,
        "orders_skipped_existing": skipped_existing,
        "solver_status": planned.get("solver_status"),
        "cash": float(latest_account["cash"]),
        "equity": snapshot.get("equity"),
        "peak_equity": synced_peak,
        "unorderable_sell_weight": float(planned.get("unorderable_sell_weight") or 0.0),
        "unmet_cap_reduction_weight": float(exec_result.get("unmet_cap_reduction_weight", 0.0)),
        "unliquidated_halted_weight": float(exec_result.get("unliquidated_halted_weight", 0.0)),
        "kill_switch": ks_state,
        "position_risk_states": position_risk_with_holding,
        "snapshot": snapshot,
    }
    sig_meta = planned.get("signal_metadata") or {}
    out["no_lookahead_verified"] = bool(sig_meta.get("no_lookahead_verified", True))
    if spec.signal_source == "multi_sleeve":
        out["sleeve_weights"] = dict(sig_meta.get("sleeve_weights") or {})
        out["regime_info"] = dict(sig_meta.get("regime_info") or {})
    return out
