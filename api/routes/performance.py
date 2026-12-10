"""Read-only queries for verified historical forecast performance."""
from datetime import datetime, timezone
import os
import threading
import time
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from core.config import config
from core.duckdb_lock import DuckDBBusyError
from core.market_calendar import MarketCalendar
from data.forecast_store import ForecastStore
from evaluators.forecast_performance import PerformanceQuery, _calendar_dates, rank_models, rank_stocks

router = APIRouter(prefix="/performance", tags=["Forecast performance"])

_PERF_CACHE_LOCK = threading.Lock()
_PERF_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_PERF_CACHE_TTL = 60.0
_PERF_CACHE_MAX_ENTRIES = 64
_PERF_SCAN_SEMAPHORE = threading.Semaphore(2)


def get_forecast_store():
    return ForecastStore(config.db.DUCKDB_PATH, read_only=True)


def _query(as_of, window, market, model_name, model_revision, feature_profile, horizon, target_type):
    if target_type != "price":
        raise HTTPException(status_code=422, detail="此版本的績效榜僅支援價格目標")
    effective_as_of = as_of or datetime.fromtimestamp((int(time.time()) // 30) * 30, tz=timezone.utc).isoformat()
    try:
        return PerformanceQuery(as_of=effective_as_of,
            window=window, market=market, model_name=model_name, model_revision=model_revision,
            feature_profile=feature_profile, horizon=horizon, target_type=target_type)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _min_target_date(query: PerformanceQuery) -> str | None:
    markets = [MarketCalendar.resolve_market(query.market)] if query.market else ["TW", "US", "JP"]
    dates: list[str] = []
    for market in markets:
        try:
            dates.extend(_calendar_dates(query, market))
        except Exception:
            continue
    return min(dates) if dates else None


def _db_signature(db_path: str) -> tuple[float, int] | None:
    if not db_path or db_path == ":memory:":
        return None
    try:
        st = os.stat(db_path)
        return (st.st_mtime, st.st_size)
    except OSError:
        return None


def _fetch(
    store,
    query: PerformanceQuery,
    *,
    ticker: str | None = None,
    settled_only: bool = True,
):
    try:
        if isinstance(store, ForecastStore):
            resolved_market = MarketCalendar.resolve_market(query.market) if query.market else None
            return store.query_records(
                as_of=query.as_of,
                ticker=ticker,
                market=resolved_market,
                horizon=query.horizon,
                min_target_date=_min_target_date(query),
                settled_only=settled_only,
            )
        return store.query_records(as_of=query.as_of)
    except DuckDBBusyError as exc:
        raise HTTPException(status_code=503, detail="預測驗證資料庫正忙，請稍候重試") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="預測驗證資料目前無法讀取") from exc


def _cached_compute(store, cache_key: tuple[Any, ...], producer: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(store, ForecastStore):
        return producer()
    full_key = (store.db_path, _db_signature(store.db_path), *cache_key)
    now = time.monotonic()
    with _PERF_CACHE_LOCK:
        entry = _PERF_CACHE.get(full_key)
        if entry is not None and (now - entry[0]) < _PERF_CACHE_TTL:
            return entry[1]
    acquired = _PERF_SCAN_SEMAPHORE.acquire(timeout=15.0)
    if not acquired:
        raise HTTPException(status_code=503, detail="預測驗證計算忙碌中，請稍候重試")
    try:
        with _PERF_CACHE_LOCK:
            entry = _PERF_CACHE.get(full_key)
            if entry is not None and (time.monotonic() - entry[0]) < _PERF_CACHE_TTL:
                return entry[1]
        value = producer()
        with _PERF_CACHE_LOCK:
            if len(_PERF_CACHE) >= _PERF_CACHE_MAX_ENTRIES:
                for old_k in list(_PERF_CACHE.keys())[:16]:
                    _PERF_CACHE.pop(old_k, None)
            _PERF_CACHE[full_key] = (time.monotonic(), value)
        return value
    finally:
        _PERF_SCAN_SEMAPHORE.release()


def _result(rows, query, ranker, ticker=None, limit=50, offset=0):
    if ticker is not None:
        rows = [r for r in rows if (r.get("forecast", r).get("ticker") or "").upper() == ticker.upper()]
    result = ranker(rows, query)
    result["status"] = "ready" if result["data"] else "insufficient_data"
    result["count"] = len(result["data"])
    result["data"] = result["data"][offset:offset + limit]
    result["limit"] = limit
    result["offset"] = offset
    return result


def performance_params(
    as_of: Optional[str] = Query(None), window: int = Query(60),
    market: Optional[str] = Query(None, pattern="^(TW|US|JP)$"),
    model_name: Optional[str] = Query(None), model_revision: Optional[str] = Query(None),
    feature_profile: Optional[str] = Query(None), horizon: int = Query(1, ge=1, le=30),
    target_type: str = Query("price", pattern="^(price|return|volatility)$"),
):
    return _query(as_of, window, market, model_name, model_revision, feature_profile, horizon, target_type)


@router.get("/stocks")
def get_stock_performance(query: PerformanceQuery = Depends(performance_params),
                          store: ForecastStore = Depends(get_forecast_store),
                          limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    key = ("stocks", query.as_of, query.window, query.market, query.model_name, query.model_revision,
           query.feature_profile, query.horizon, query.target_type, limit, offset)
    return _cached_compute(store, key, lambda: _result(_fetch(store, query, settled_only=True), query, rank_stocks, limit=limit, offset=offset))


@router.get("/models")
def get_model_performance(query: PerformanceQuery = Depends(performance_params),
                          store: ForecastStore = Depends(get_forecast_store),
                          limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    key = ("models", query.as_of, query.window, query.market, query.model_name, query.model_revision,
           query.feature_profile, query.horizon, query.target_type, limit, offset)
    return _cached_compute(store, key, lambda: _result(_fetch(store, query, settled_only=True), query, rank_models, limit=limit, offset=offset))


@router.get("/tickers/{ticker}")
def get_ticker_performance(ticker: str, query: PerformanceQuery = Depends(performance_params),
                           store: ForecastStore = Depends(get_forecast_store),
                           limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    key = ("ticker", ticker.upper(), query.as_of, query.window, query.market, query.model_name,
           query.model_revision, query.feature_profile, query.horizon, query.target_type, limit, offset)
    return _cached_compute(store, key, lambda: _result(_fetch(store, query, ticker=ticker, settled_only=True), query, rank_stocks, ticker=ticker, limit=limit, offset=offset))


models_router = APIRouter(prefix="/models", tags=["Model health"])


def _eval_health(as_of: Optional[str], market: Optional[str], model_name: Optional[str],
                 policy_mode: str, store: ForecastStore):
    from evaluators.model_health import evaluate_model_health
    iso = as_of or datetime.fromtimestamp((int(time.time()) // 30) * 30, tz=timezone.utc).isoformat()
    query_obj = PerformanceQuery(as_of=iso, market=market, model_name=model_name)
    key = ("health", iso, market, model_name, policy_mode)

    def _compute():
        rows = _fetch(store, query_obj, settled_only=False)
        denominator = {}
        for r in rows:
            f = r.get("forecast", r)
            t_date = f.get("target_date")
            t_ticker = f.get("ticker")
            if t_date and t_ticker:
                denominator.setdefault(t_date, set()).add(t_ticker)
        return evaluate_model_health(rows, as_of=query_obj.as_of,
                                     eligible_tickers_by_session=denominator,
                                     policy_mode=policy_mode)

    return _cached_compute(store, key, _compute)


@router.get("/health")
def get_performance_health(as_of: Optional[str] = Query(None),
                           market: Optional[str] = Query(None, pattern="^(TW|US|JP)$"),
                           model_name: Optional[str] = Query(None),
                           policy_mode: str = Query("observe_only", pattern="^(observe_only|enforce)$"),
                           store: ForecastStore = Depends(get_forecast_store)):
    return _eval_health(as_of, market, model_name, policy_mode, store)


@models_router.get("", summary="取得當前註冊啟用之時序大模型清單")
def list_active_models():
    """回傳系統當前註冊啟用之 AI 時序預測模型列表（動態熱拔插）"""
    from models.protocol import model_registry
    plugins = model_registry.list_active_plugins()
    return [
        {
            "id": getattr(p, "plugin_id", p.model_id),
            "name": getattr(p, "name", getattr(p, "plugin_id", p.model_id)),
            "display_name": p.display_name,
            "author": getattr(p, "author", "Unknown"),
            "version": p.version,
            "tag_name": getattr(p, "tag_name", getattr(p, "plugin_id", p.model_id))
        }
        for p in plugins
    ]


@models_router.get("/health")
def get_models_health(as_of: Optional[str] = Query(None),
                      market: Optional[str] = Query(None, pattern="^(TW|US|JP)$"),
                      model_name: Optional[str] = Query(None),
                      policy_mode: str = Query("observe_only", pattern="^(observe_only|enforce)$"),
                      store: ForecastStore = Depends(get_forecast_store)):
    return _eval_health(as_of, market, model_name, policy_mode, store)
