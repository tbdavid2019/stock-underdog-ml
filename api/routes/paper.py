"""
api/routes/paper.py - Read-Only Paper Portfolio & Backtest Proof REST API

Strict 100% read-only endpoints (zero account creation, zero reset, zero order/rebalance execution,
zero broker connections) mounted under `/api/v1`:
1. GET /paper/accounts/{account_id}/summary
2. GET /paper/accounts/{account_id}/trades
3. GET /paper/accounts/{account_id}/equity-curve
4. GET /backtest/runs
5. GET /backtest/runs/{run_id}

Enforces status-code precedence on every endpoint:
429 (rate limit) -> 422 (format / pagination bounds) -> 401 (fail-closed auth) ->
404 (missing resource / uninitialized table) -> 503 (DuckDBBusyError / read-only lock IOException).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import hashlib
import hmac
import json
import logging
import math
import os
import re
from typing import Any, Dict, List, Optional

import duckdb
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response

from backtest.exit_rules import compute_holding_sessions
from backtest.paper import PaperLedger
from core.config import config
from core.duckdb_lock import DuckDBBusyError
from core.market_calendar import MarketCalendar
from core.netlimiter import paper_limiter, verify_paper_read_access
from data.duckdb_manager import DuckDBManager

logger = logging.getLogger("stock_app.routes.paper")

_VALID_ID_REGEX = re.compile(r"\A[a-zA-Z0-9_-]{1,64}\Z")


def _check_rate_limit(request: Request) -> None:
    """Enforce per-IP sliding window rate limit (429) before any validation or auth."""
    paper_limiter.check(request, limit=60)


router = APIRouter(
    tags=["Paper Portfolio & Backtest Proof"],
    dependencies=[Depends(_check_rate_limit)],
)


def _validate_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _VALID_ID_REGEX.fullmatch(value):
        raise HTTPException(
            status_code=422,
            detail=f"Invalid {field_name} format: must be 1-64 alphanumeric characters, underscores, or hyphens",
        )
    return value


def _get_public_paper_account_ids() -> set[str]:
    raw = os.getenv("PUBLIC_PAPER_ACCOUNT_IDS", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _authorize_paper_account(
    account_id: str,
    request: Request,
    x_api_key: Optional[str],
    authorization: Optional[str],
) -> None:
    """Allow public whitelist accounts read-only; fail-closed 401 for all private accounts."""
    if account_id in _get_public_paper_account_ids():
        return
    verify_paper_read_access(request, x_api_key=x_api_key, authorization=authorization)


def _is_missing_db_io_error(exc: Exception, db_path: str) -> bool:
    msg = str(exc).lower()
    if db_path != ":memory:" and not os.path.exists(db_path):
        return any(token in msg for token in ("does not exist", "no such file", "cannot open file"))
    return False


def _raise_for_db_error(exc: Exception, db_path: str, not_found_detail: str) -> None:
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, duckdb.CatalogException):
        raise HTTPException(status_code=404, detail=not_found_detail)
    if isinstance(exc, DuckDBBusyError):
        raise HTTPException(
            status_code=503,
            detail="Database is currently busy, please retry shortly",
        )
    if isinstance(exc, (duckdb.IOException, duckdb.ConnectionException)):
        if _is_missing_db_io_error(exc, db_path):
            raise HTTPException(status_code=404, detail=not_found_detail)
        raise HTTPException(
            status_code=503,
            detail="Database read-only lock conflict, please retry shortly",
        )
    logger.warning("Unexpected read-only query error: %s", exc)
    raise HTTPException(status_code=500, detail="Internal error querying paper/backtest store")


def _to_iso(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _finite_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _sanitize_json_value(value: Any) -> Any:
    """Recursively convert dates/datetimes and scrub non-finite floats so strict JSON never fails."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime):
        return _to_iso(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize_json_value(item) for item in value]
    return str(value)


def _parse_json_safe(raw: Any, default: Any = None) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return _sanitize_json_value(raw)
    if not isinstance(raw, str) or not raw.strip():
        return default
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return default
    return _sanitize_json_value(parsed)


def _normalize_canonical(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite float in canonical JSON")
        return round(obj, 10)
    if isinstance(obj, datetime):
        dt = obj.astimezone(timezone.utc) if obj.tzinfo else obj.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, (set, frozenset)):
        normalized_items = [_normalize_canonical(item) for item in obj]
        return sorted(
            normalized_items,
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False),
        )
    if isinstance(obj, (list, tuple)):
        return [_normalize_canonical(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _normalize_canonical(v) for k, v in obj.items()}
    return str(obj)


def _verify_canonical_hash(frozen_config_json: Any, stored_sha256: Any) -> bool:
    if not isinstance(frozen_config_json, str) or not isinstance(stored_sha256, str) or not stored_sha256.strip():
        return False
    try:
        parsed = json.loads(frozen_config_json)
        canonical = json.dumps(
            _normalize_canonical(parsed),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return hmac.compare_digest(computed, stored_sha256.strip().lower())
    except (TypeError, ValueError):
        return False


def _strict_json_response(payload: Dict[str, Any], *, no_store: bool = True) -> Response:
    sanitized = _sanitize_json_value(payload)
    body = json.dumps(sanitized, ensure_ascii=False, allow_nan=False)
    headers = {"Cache-Control": "no-store"} if no_store else None
    return Response(content=body, media_type="application/json", headers=headers)


def _parse_date_safe(val: Any) -> Optional[date]:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        clean = val.strip()[:10]
        if not clean:
            return None
        try:
            return date.fromisoformat(clean)
        except ValueError:
            return None
    return None


def _compute_position_holding_sessions(
    entry_session_val: Any,
    as_of_day: date,
    market: str,
) -> Optional[int]:
    entry_day = _parse_date_safe(entry_session_val)
    if entry_day is None:
        return None
    if as_of_day < entry_day:
        return 0
    try:
        resolved_market = MarketCalendar.resolve_market(market or "TW")
        next_after = MarketCalendar.get_next_trading_day(as_of_day, market_or_ticker=resolved_market)
        sessions: List[date] = []
        cur = entry_day
        while cur < next_after:
            if MarketCalendar.is_trading_day(cur, market_or_ticker=resolved_market):
                sessions.append(cur)
            cur += timedelta(days=1)
        return compute_holding_sessions(entry_day, next_after, trading_sessions=sessions)
    except Exception:
        return compute_holding_sessions(entry_day, as_of_day + timedelta(days=1), trading_sessions=None)


def _load_paper_account(db_path: str, account_id: str) -> tuple[PaperLedger, Dict[str, Any]]:
    ledger = PaperLedger(db_path=db_path, read_only=True)
    account = ledger.get_account(account_id)
    if account is None:
        raise HTTPException(status_code=404, detail=f"Paper account '{account_id}' not found")
    return ledger, account


def _optional_aux_query(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: List[Any],
    *,
    fetchall: bool = False,
) -> Any:
    try:
        cursor = con.execute(sql, params)
        return cursor.fetchall() if fetchall else cursor.fetchone()
    except duckdb.CatalogException:
        return [] if fetchall else None


# ==================== Paper Portfolio Read-Only Endpoints ====================


@router.get("/paper/accounts/{account_id}/summary", summary="唯讀查詢模擬帳戶摘要、綁定驗證與風控狀態")
def get_paper_account_summary(
    account_id: str,
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
):
    _validate_identifier(account_id, "account_id")
    _authorize_paper_account(account_id, request, x_api_key, authorization)

    db_path = config.db.DUCKDB_PATH
    try:
        ledger, acc = _load_paper_account(db_path, account_id)
    except Exception as exc:
        _raise_for_db_error(exc, db_path, f"Paper account '{account_id}' not found")

    binding_row = None
    risk_row = None
    pos_risk_rows: List[Any] = []
    snap_rows: List[Any] = []
    try:
        db_mgr = DuckDBManager(db_path=db_path, init_schema=False)
        with db_mgr._get_connection(read_only=True) as con:
            binding_row = _optional_aux_query(
                con,
                """
                SELECT strategy_name, config_sha256, source_run_id, frozen_config_json, bound_at
                FROM paper_account_bindings
                WHERE account_id = ?
                """,
                [account_id],
            )
            risk_row = _optional_aux_query(
                con,
                """
                SELECT peak_equity, kill_switch_active, trigger_reason, triggered_at, cooldown_until_session
                FROM paper_account_risk_state
                WHERE account_id = ?
                """,
                [account_id],
            )
            pos_risk_rows = _optional_aux_query(
                con,
                """
                SELECT ticker, entry_session, peak_adj_close, atr_value, pending_mandatory_exit, updated_at
                FROM paper_position_risk_state
                WHERE account_id = ?
                """,
                [account_id],
                fetchall=True,
            )
            snap_rows = _optional_aux_query(
                con,
                """
                SELECT session, payload_json
                FROM paper_equity_snapshots
                WHERE account_id = ?
                ORDER BY session ASC
                """,
                [account_id],
                fetchall=True,
            )
    except (DuckDBBusyError, duckdb.IOException, duckdb.ConnectionException) as exc:
        if isinstance(exc, (duckdb.IOException, duckdb.ConnectionException)) and _is_missing_db_io_error(exc, db_path):
            pass
        else:
            _raise_for_db_error(exc, db_path, f"Paper account '{account_id}' not found")
    except duckdb.CatalogException:
        pass

    parsed_snaps: List[Dict[str, Any]] = []
    snap_dates: List[date] = []
    for srow in snap_rows:
        s_date = _parse_date_safe(srow[0])
        if s_date is not None:
            snap_dates.append(s_date)
        s_obj = _parse_json_safe(srow[1], default={})
        if isinstance(s_obj, dict):
            parsed_snaps.append(s_obj)
    latest_snap_date: Optional[date] = max(snap_dates) if snap_dates else None

    acc_market = str(acc.get("market") or "TW")
    try:
        today_market = MarketCalendar._normalize_date(None, MarketCalendar.resolve_market(acc_market))
    except Exception:
        today_market = date.today()

    pos_risk_map: Dict[str, Dict[str, Any]] = {}
    for row in pos_risk_rows:
        pos_risk_map[str(row[0])] = {
            "entry_session": _to_iso(row[1]),
            "peak_adj_close": _finite_or_none(row[2]),
            "atr_value": _finite_or_none(row[3]),
            "pending_mandatory_exit": bool(row[4]),
            "risk_updated_at": _to_iso(row[5]),
        }

    initial_cash = float(_finite_or_none(acc.get("initial_cash")) or 0.0)
    cash = float(_finite_or_none(acc.get("cash")) or 0.0)
    raw_positions = acc.get("positions", {}) or {}

    realized_pnl = 0.0
    positions_market_value = 0.0
    unrealized_pnl = 0.0
    active_positions: List[Dict[str, Any]] = []

    for ticker, pdata in raw_positions.items():
        pos_realized = float(_finite_or_none(pdata.get("realized_pnl")) or 0.0)
        realized_pnl += pos_realized

        qty = float(_finite_or_none(pdata.get("quantity")) or 0.0)
        if qty <= 0.0:
            continue

        total_cost = float(_finite_or_none(pdata.get("total_cost")) or 0.0)
        last_price = _finite_or_none(pdata.get("last_price"))
        if last_price is not None:
            mkt_val = qty * last_price
            pos_unrealized = mkt_val - total_cost
        else:
            mkt_val = total_cost
            pos_unrealized = 0.0

        positions_market_value += mkt_val
        unrealized_pnl += pos_unrealized

        pos_item: Dict[str, Any] = {
            "ticker": ticker,
            "quantity": qty,
            "avg_cost": total_cost / qty if qty > 0.0 else 0.0,
            "total_cost": total_cost,
            "last_price": last_price,
            "last_price_at": _to_iso(pdata.get("last_price_at")),
            "market_value": mkt_val,
            "realized_pnl": pos_realized,
            "unrealized_pnl": pos_unrealized,
            "weight": 0.0,
        }
        if ticker in pos_risk_map:
            pos_risk = dict(pos_risk_map[ticker])
            last_price_date = _parse_date_safe(pdata.get("last_price_at"))
            risk_updated_date = _parse_date_safe(pos_risk.get("risk_updated_at"))
            ref_candidates = [
                d for d in (today_market, latest_snap_date, last_price_date, risk_updated_date)
                if d is not None
            ]
            as_of_day = max(ref_candidates) if ref_candidates else today_market
            pos_risk["holding_sessions"] = _compute_position_holding_sessions(
                pos_risk.get("entry_session"),
                as_of_day,
                acc_market,
            )
            pos_item.update(pos_risk)
        active_positions.append(pos_item)

    equity = cash + positions_market_value
    if equity > 0.0:
        for pos_item in active_positions:
            pos_item["weight"] = pos_item["market_value"] / equity

    total_return = (equity - initial_cash) / initial_cash if initial_cash > 0.0 else 0.0

    binding: Optional[Dict[str, Any]] = None
    if binding_row is not None:
        binding = {
            "strategy_name": binding_row[0],
            "config_sha256": binding_row[1],
            "source_run_id": binding_row[2],
            "bound_at": _to_iso(binding_row[4]),
            "hash_verified": _verify_canonical_hash(binding_row[3], binding_row[1]),
        }

    running_peak = initial_cash if initial_cash > 0.0 else 0.0
    max_drawdown_val = 0.0
    for snap in parsed_snaps:
        s_eq = _finite_or_none(snap.get("equity"))
        s_peak = _finite_or_none(snap.get("peak_equity"))
        s_dd = _finite_or_none(snap.get("drawdown"))
        s_mdd = _finite_or_none(snap.get("max_drawdown"))
        if s_eq is not None:
            running_peak = max(running_peak, s_eq)
        if s_peak is not None:
            running_peak = max(running_peak, s_peak)
        if s_eq is not None and running_peak > 0.0:
            max_drawdown_val = max(max_drawdown_val, max(0.0, (running_peak - s_eq) / running_peak))
        if s_dd is not None:
            max_drawdown_val = max(max_drawdown_val, max(0.0, s_dd))
        if s_mdd is not None:
            max_drawdown_val = max(max_drawdown_val, max(0.0, s_mdd))

    risk_state: Optional[Dict[str, Any]]
    if risk_row is not None:
        peak_equity = float(_finite_or_none(risk_row[0]) or max(initial_cash, equity))
        risk_state = {
            "peak_equity": peak_equity,
            "kill_switch_active": bool(risk_row[1]),
            "trigger_reason": risk_row[2],
            "triggered_at": _to_iso(risk_row[3]),
            "cooldown_until_session": _to_iso(risk_row[4]),
        }
    else:
        risk_state = None
        peak_equity = max(running_peak, equity, initial_cash)

    drawdown = max(0.0, (peak_equity - equity) / peak_equity) if peak_equity > 0.0 else 0.0
    max_drawdown = max(max_drawdown_val, drawdown)

    return _strict_json_response(
        {
            "success": True,
            "simulated": True,
            "account_id": account_id,
            "market": acc.get("market"),
            "currency": acc.get("currency"),
            "initial_cash": initial_cash,
            "cash": cash,
            "positions_market_value": positions_market_value,
            "equity": equity,
            "total_return": total_return,
            "realized_pnl": realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "drawdown": drawdown,
            "max_drawdown": max_drawdown,
            "binding": binding,
            "risk_state": risk_state,
            "positions": active_positions,
        }
    )


@router.get("/paper/accounts/{account_id}/trades", summary="唯讀分頁查詢模擬帳戶訂單與成交紀錄")
def get_paper_account_trades(
    account_id: str,
    request: Request,
    limit: int = Query(50, ge=1, le=200, description="每頁筆數 (1..200)"),
    offset: int = Query(0, ge=0, le=100_000, description="分頁位移 (0..100000)"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
):
    _validate_identifier(account_id, "account_id")
    _authorize_paper_account(account_id, request, x_api_key, authorization)

    db_path = config.db.DUCKDB_PATH
    try:
        _load_paper_account(db_path, account_id)
        db_mgr = DuckDBManager(db_path=db_path, init_schema=False)
        with db_mgr._get_connection(read_only=True) as con:
            total_row = con.execute(
                "SELECT COUNT(*) FROM paper_orders WHERE account_id = ?",
                [account_id],
            ).fetchone()
            total = int(total_row[0]) if total_row else 0
            rows = con.execute(
                """
                SELECT o.order_id, o.signal_id, o.ticker, o.side, o.decision_session,
                       o.quantity, o.status, o.payload_json, o.risk_json,
                       f.fill_id, f.filled_quantity, f.cancelled_quantity, f.remaining_quantity,
                       f.fill_price, f.commission, f.tax, f.payload_json
                FROM paper_orders o
                LEFT JOIN paper_fills f ON o.order_id = f.order_id
                WHERE o.account_id = ?
                ORDER BY o.decision_session DESC, o.order_id DESC
                LIMIT ? OFFSET ?
                """,
                [account_id, limit, offset],
            ).fetchall()
    except Exception as exc:
        _raise_for_db_error(exc, db_path, f"Paper account '{account_id}' not found")

    trades: List[Dict[str, Any]] = []
    for r in rows:
        order_payload = _parse_json_safe(r[7], default={})
        if not isinstance(order_payload, dict):
            order_payload = {}
        risk_decision = _parse_json_safe(r[8], default=None)
        fill_payload = _parse_json_safe(r[16], default=None)
        fill_capacity_basis = (
            (fill_payload.get("capacity_basis") if isinstance(fill_payload, dict) else None)
            or (risk_decision.get("capacity_basis") if isinstance(risk_decision, dict) else None)
            or (order_payload.get("capacity_basis") if isinstance(order_payload, dict) else None)
        )
        has_fill = r[9] is not None
        filled_qty = _finite_or_none(r[10]) if has_fill else None

        item = dict(order_payload)
        item.update(
            {
                "order_id": r[0],
                "account_id": account_id,
                "signal_id": r[1],
                "ticker": r[2],
                "side": r[3],
                "decision_session": _to_iso(r[4]),
                "quantity": _finite_or_none(r[5]),
                "status": r[6],
                "fill_id": r[9],
                "filled_quantity": filled_qty,
                "cancelled_quantity": _finite_or_none(r[11]),
                "remaining_quantity": _finite_or_none(r[12]),
                "fill_price": _finite_or_none(r[13]),
                "commission": _finite_or_none(r[14]),
                "tax": _finite_or_none(r[15]),
                "capacity_basis": fill_capacity_basis,
                "fill": fill_payload,
                "risk_decision": risk_decision,
            }
        )
        trades.append(item)

    return _strict_json_response(
        {
            "success": True,
            "simulated": True,
            "account_id": account_id,
            "total": total,
            "limit": limit,
            "offset": offset,
            "trades": trades,
        }
    )


@router.get("/paper/accounts/{account_id}/equity-curve", summary="唯讀查詢模擬帳戶淨值與回撤曲線")
def get_paper_account_equity_curve(
    account_id: str,
    request: Request,
    limit: int = Query(500, ge=1, le=500, description="每頁筆數 (1..500)"),
    offset: int = Query(0, ge=0, le=100_000, description="分頁位移 (0..100000)"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
):
    _validate_identifier(account_id, "account_id")
    _authorize_paper_account(account_id, request, x_api_key, authorization)

    db_path = config.db.DUCKDB_PATH
    try:
        _, acc = _load_paper_account(db_path, account_id)
        db_mgr = DuckDBManager(db_path=db_path, init_schema=False)
        with db_mgr._get_connection(read_only=True) as con:
            total_row = con.execute(
                "SELECT COUNT(*) FROM paper_equity_snapshots WHERE account_id = ?",
                [account_id],
            ).fetchone()
            total = int(total_row[0]) if total_row else 0
            rows = con.execute(
                """
                SELECT session, payload_json
                FROM paper_equity_snapshots
                WHERE account_id = ?
                ORDER BY session ASC
                LIMIT ? OFFSET ?
                """,
                [account_id, limit, offset],
            ).fetchall()
    except Exception as exc:
        _raise_for_db_error(exc, db_path, f"Paper account '{account_id}' not found")

    equity_curve: List[Dict[str, Any]] = []
    benchmark_curve: List[Dict[str, Any]] = []
    for row in rows:
        snap = _parse_json_safe(row[1], default={})
        if not isinstance(snap, dict):
            snap = {}
        snap.pop("input_prices", None)
        snap.pop("positions", None)
        snap.setdefault("session", _to_iso(row[0]))
        equity_curve.append(snap)

        if any(k in snap for k in ("benchmark_equity", "benchmark_value", "benchmark_return", "benchmark")):
            benchmark_curve.append(
                {
                    "session": snap.get("session"),
                    "benchmark_equity": _finite_or_none(snap.get("benchmark_equity")),
                    "benchmark_value": _finite_or_none(snap.get("benchmark_value")),
                    "benchmark_return": _finite_or_none(snap.get("benchmark_return")),
                    "benchmark": snap.get("benchmark"),
                }
            )

    return _strict_json_response(
        {
            "success": True,
            "simulated": True,
            "account_id": account_id,
            "market": acc.get("market"),
            "currency": acc.get("currency"),
            "initial_cash": _finite_or_none(acc.get("initial_cash")),
            "total": total,
            "limit": limit,
            "offset": offset,
            "count": len(equity_curve),
            "equity_curve": equity_curve,
            "benchmark_curve": benchmark_curve,
        }
    )


# ==================== Backtest Proof Read-Only Endpoints ====================


@router.get("/backtest/runs", summary="唯讀分頁查詢回測證明摘要清單 (不含大型曲線與交易明細)")
def list_backtest_runs(
    request: Request,
    market: Optional[str] = Query(None, description="市場篩選 (如 TW / US)"),
    run_type: Optional[str] = Query(None, description="回測類型篩選"),
    limit: int = Query(20, ge=1, le=100, description="每頁筆數 (1..100)"),
    offset: int = Query(0, ge=0, le=100_000, description="分頁位移 (0..100000)"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
):
    verify_paper_read_access(request, x_api_key=x_api_key, authorization=authorization)

    where_clauses: List[str] = []
    params: List[Any] = []
    if market and market.strip():
        where_clauses.append("UPPER(market) = UPPER(?)")
        params.append(market.strip())
    if run_type and run_type.strip():
        where_clauses.append("run_type = ?")
        params.append(run_type.strip())
    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    db_path = config.db.DUCKDB_PATH
    try:
        db_mgr = DuckDBManager(db_path=db_path, init_schema=False)
        with db_mgr._get_connection(read_only=True) as con:
            total_row = con.execute(
                f"SELECT COUNT(*) FROM backtest_runs {where_sql}",
                params,
            ).fetchone()
            total = int(total_row[0]) if total_row else 0
            rows = con.execute(
                f"""
                SELECT run_id, parent_run_id, sweep_id, fold_id, trial_id,
                       market, currency, strategy_name, run_type, report_tier, status,
                       vintage_id, data_snapshot_sha256, code_version, cost_schedule_version,
                       no_pretraining_contamination, no_oos_parameter_selection,
                       no_survivorship_bias, no_lookahead_verified,
                       trials_tested, capacity_basis, risk_free_basis,
                       config_sha256, summary_json, created_at
                FROM backtest_runs
                {where_sql}
                ORDER BY created_at DESC, run_id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
    except Exception as exc:
        _raise_for_db_error(exc, db_path, "Backtest runs table not initialized")

    runs: List[Dict[str, Any]] = []
    for r in rows:
        runs.append(
            {
                "run_id": r[0],
                "parent_run_id": r[1],
                "sweep_id": r[2],
                "fold_id": r[3],
                "trial_id": r[4],
                "market": r[5],
                "currency": r[6],
                "strategy_name": r[7],
                "run_type": r[8],
                "report_tier": r[9],
                "status": r[10],
                "vintage_id": r[11],
                "data_snapshot_sha256": r[12],
                "code_version": r[13],
                "cost_schedule_version": r[14],
                "anti_cheating_flags": {
                    "no_pretraining_contamination": bool(r[15]),
                    "no_oos_parameter_selection": bool(r[16]),
                    "no_survivorship_bias": bool(r[17]),
                    "no_lookahead_verified": bool(r[18]),
                },
                "trials_tested": int(r[19]) if r[19] is not None else 1,
                "capacity_basis": r[20],
                "risk_free_basis": r[21],
                "config_sha256": r[22],
                "summary": _parse_json_safe(r[23], default={}),
                "created_at": _to_iso(r[24]),
            }
        )

    return _strict_json_response(
        {
            "success": True,
            "total": total,
            "limit": limit,
            "offset": offset,
            "runs": runs,
        }
    )


@router.get("/backtest/runs/{run_id}", summary="唯讀查詢單筆回測完整證明、區段污染與明細")
def get_backtest_run_detail(
    run_id: str,
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
):
    _validate_identifier(run_id, "run_id")
    verify_paper_read_access(request, x_api_key=x_api_key, authorization=authorization)

    db_path = config.db.DUCKDB_PATH
    try:
        db_mgr = DuckDBManager(db_path=db_path, init_schema=False)
        with db_mgr._get_connection(read_only=True) as con:
            r = con.execute(
                """
                SELECT run_id, parent_run_id, sweep_id, fold_id, trial_id,
                       market, currency, strategy_name, run_type, report_tier, status,
                       vintage_id, data_snapshot_sha256, code_version, cost_schedule_version,
                       no_pretraining_contamination, no_oos_parameter_selection,
                       no_survivorship_bias, no_lookahead_verified,
                       trials_tested, capacity_basis, risk_free_basis,
                       config_sha256, config_json, summary_json,
                       equity_curve_json, trades_json, created_at
                FROM backtest_runs
                WHERE run_id = ?
                """,
                [run_id],
            ).fetchone()
            if r is None:
                raise HTTPException(status_code=404, detail=f"Backtest run '{run_id}' not found")

            seg_rows = _optional_aux_query(
                con,
                """
                SELECT segment_name, start_date, end_date, pretraining_contaminated,
                       signal_coverage_ratio, summary_json, created_at
                FROM backtest_run_segments
                WHERE run_id = ?
                ORDER BY start_date ASC NULLS LAST, segment_name ASC
                """,
                [run_id],
                fetchall=True,
            )
    except Exception as exc:
        _raise_for_db_error(exc, db_path, f"Backtest run '{run_id}' not found")

    segments: List[Dict[str, Any]] = []
    for s in seg_rows:
        segments.append(
            {
                "segment_name": s[0],
                "start_date": _to_iso(s[1]),
                "end_date": _to_iso(s[2]),
                "pretraining_contaminated": bool(s[3]),
                "signal_coverage_ratio": _finite_or_none(s[4]),
                "summary": _parse_json_safe(s[5], default={}),
                "created_at": _to_iso(s[6]),
            }
        )

    run_meta = {
        "run_id": r[0],
        "parent_run_id": r[1],
        "sweep_id": r[2],
        "fold_id": r[3],
        "trial_id": r[4],
        "market": r[5],
        "currency": r[6],
        "strategy_name": r[7],
        "run_type": r[8],
        "report_tier": r[9],
        "status": r[10],
        "vintage_id": r[11],
        "data_snapshot_sha256": r[12],
        "code_version": r[13],
        "cost_schedule_version": r[14],
        "anti_cheating_flags": {
            "no_pretraining_contamination": bool(r[15]),
            "no_oos_parameter_selection": bool(r[16]),
            "no_survivorship_bias": bool(r[17]),
            "no_lookahead_verified": bool(r[18]),
        },
        "trials_tested": int(r[19]) if r[19] is not None else 1,
        "capacity_basis": r[20],
        "risk_free_basis": r[21],
        "config_sha256": r[22],
        "created_at": _to_iso(r[27]),
    }

    return _strict_json_response(
        {
            "success": True,
            "run": run_meta,
            "summary": _parse_json_safe(r[24], default={}),
            "config": _parse_json_safe(r[23], default={}),
            "equity_curve": _parse_json_safe(r[25], default=[]),
            "trades": _parse_json_safe(r[26], default=[]),
            "segments": segments,
        }
    )
