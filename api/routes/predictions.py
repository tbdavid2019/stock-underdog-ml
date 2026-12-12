import inspect
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Optional, List, Dict, Tuple, Any
from fastapi import APIRouter, Query, HTTPException, Depends, Response, Request
from api.schemas import PredictionResponse, StockPredictionItem, TickerResolutionResponse
from core.duckdb_lock import DuckDBBusyError
from core.netlimiter import default_limiter
from data.duckdb_manager import DuckDBManager
from data.forecast_store import ForecastStore

logger = logging.getLogger("stock_app.api.predictions")

router = APIRouter(prefix="/predictions", tags=["Predictions & Quant Signals"])

_PRED_CACHE: Dict[str, Tuple[float, PredictionResponse]] = {}
_PRED_CACHE_TTL = 30.0  # 30 seconds
_CACHE_LOCK = threading.Lock()
_MAX_CACHE_ENTRIES = 500


def _get_from_cache(key: str, ttl: float = _PRED_CACHE_TTL) -> Optional[PredictionResponse]:
    now = time.time()
    with _CACHE_LOCK:
        if key in _PRED_CACHE:
            ts, val = _PRED_CACHE[key]
            if now - ts < ttl:
                return val
    return None


def _set_in_cache(key: str, value: PredictionResponse, max_size: int = _MAX_CACHE_ENTRIES) -> None:
    now = time.time()
    with _CACHE_LOCK:
        if len(_PRED_CACHE) >= max_size:
            for k in list(_PRED_CACHE.keys())[:100]:
                _PRED_CACHE.pop(k, None)
        _PRED_CACHE[key] = (now, value)


def _normalize_index_name(index_name: Optional[str]) -> Optional[str]:
    if not index_name:
        return None
    parts = sorted(list(dict.fromkeys(
        p.strip() for p in str(index_name).replace("，", ",").split(",") 
        if p.strip() and p.strip().upper() not in ("ALL", "NONE", "NULL", "全部", "全部市場")
    )))
    return ",".join(parts) if parts else None


def _enrich_records_with_name(records: List[Dict[str, Any]], db: Optional[DuckDBManager] = None) -> List[Dict[str, Any]]:
    if not records or not db or not getattr(db, "enabled", False):
        return records
    missing = [r.get("ticker") for r in records if r.get("ticker") and not r.get("name")]
    if not missing:
        return records
    unique_missing = list(set(missing))
    try:
        name_map = {}
        with db._get_connection(read_only=True) as con:
            placeholders = ",".join(["?"] * len(unique_missing))
            try:
                rows = con.execute(f"""
                    SELECT normalized_symbol, COALESCE(name_local, name_en)
                    FROM market_universe
                    WHERE normalized_symbol IN ({placeholders})
                """, unique_missing).fetchall()
                for sym, n in rows:
                    if sym and n:
                        name_map[sym] = n
            except Exception:
                pass
            still_missing = [t for t in unique_missing if t not in name_map]
            if still_missing:
                try:
                    p_placeholders = ",".join(["?"] * len(still_missing))
                    p_rows = con.execute(f"""
                        SELECT ticker, name FROM company_profiles WHERE ticker IN ({p_placeholders})
                    """, still_missing).fetchall()
                    for t, n in p_rows:
                        if t and n:
                            name_map[t] = n
                except Exception:
                    pass
        for r in records:
            t = r.get("ticker")
            if t and not r.get("name") and t in name_map:
                r["name"] = name_map[t]
    except Exception:
        pass
    return records


def _build_prediction_response(records: List[Dict[str, Any]], db: Optional[DuckDBManager] = None) -> PredictionResponse:
    if db:
        records = _enrich_records_with_name(records, db)
    latest_ts = None
    if records:
        timestamps = [
            str(r.get("timestamp") or r.get("data_as_of") or "")
            for r in records
            if r.get("timestamp") or r.get("data_as_of")
        ]
        if timestamps:
            latest_ts = max(timestamps)
    batch_date = latest_ts[:10] if latest_ts else None
    return PredictionResponse(
        count=len(records),
        batch_date=batch_date,
        latest_batch_timestamp=latest_ts,
        data=records
    )


def get_duckdb():
    return DuckDBManager()


@router.get("/latest", response_model=PredictionResponse, summary="取得最新量化日報批次預測與指標")
def get_latest_predictions(
    index_name: Optional[str] = Query(None, description="指數篩選 (台灣50, 台灣中型100, S&P500)"),
    model_name: Optional[str] = Query(None, description="策略篩選 (季線支撐, Timestral, TimesFM, MOIRAI-2, 多維共振)"),
    batch_only: bool = Query(True, description="是否僅回傳最新執行批次 (預設: True；設為 False 則回傳各標的歷史最新一筆)"),
    limit: int = Query(50, ge=1, le=500, description="回傳數量"),
    offset: int = Query(0, ge=0, description="分頁偏移量"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    查詢最新量化批次運算結果。預設 (batch_only=True) 僅回傳最新成功執行批次之標的，並附帶 batch_date, data_as_of, age_hours 與 is_stale 狀態。
    """
    cache_key = f"latest_{_normalize_index_name(index_name)}_{model_name}_{batch_only}_{limit}_{offset}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached

    res = db.get_latest_predictions(
        index_name=index_name, 
        model_name=model_name, 
        limit=limit, 
        offset=offset, 
        batch_only=batch_only
    )
    records = _enrich_records_with_name(res.get("records", []), db)
    response_obj = PredictionResponse(
        count=len(records),
        batch_date=res.get("batch_date"),
        latest_batch_timestamp=res.get("latest_batch_timestamp"),
        is_stale=res.get("is_stale", False),
        data=records
    )
    _set_in_cache(cache_key, response_obj)
    return response_obj


@router.get("/resonance", response_model=PredictionResponse, summary="查詢多策略綜合優選與動態時序模型交集")
def get_resonance_candidates(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(50, ge=1, le=200, description="回傳數量上限"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    篩選同時符合「技術面均線買點 ∩ 已啟用時序基礎模型看漲共識 ∩ 投信/法人鎖碼 ∩ 估值篩選」的多策略綜合優選股票。
    目標價由當前啟用之時序大模型動態加權合成，隨模型池擴充自動納入最新模型。
    """
    cache_key = f"resonance_{_normalize_index_name(index_name)}_{limit}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached

    records = db.get_resonance_candidates(index_name=index_name, limit=limit)
    response_obj = _build_prediction_response(records, db)
    _set_in_cache(cache_key, response_obj)
    return response_obj


@router.get("/tri-bullish", response_model=PredictionResponse, summary="查詢 3 模型同步看漲 (TimesFM ∩ Timestral ∩ MOIRAI-2 全數潛力 > 0)")
def get_tri_bullish_candidates(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(50, ge=1, le=200, description="回傳數量上限"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    篩選 Google TimesFM、Mistral Timestral-209M、Salesforce MOIRAI-2 三大時序模型同步看漲標的。
    """
    cache_key = f"tri_bullish_{_normalize_index_name(index_name)}_{limit}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached

    records = db.get_tri_bullish_candidates(index_name=index_name, limit=limit)
    response_obj = _build_prediction_response(records, db)
    _set_in_cache(cache_key, response_obj)
    return response_obj


@router.get("/dual-bullish", response_model=PredictionResponse, summary="查詢雙模型以上看漲 (任 2 個時序大模型潛力 > 0)")
def get_dual_bullish_candidates(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(50, ge=1, le=200, description="回傳數量上限"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    篩選任 2 個時序大模型同步預測隔日漲幅大於 0 之潛力標的。
    """
    cache_key = f"dual_bullish_{_normalize_index_name(index_name)}_{limit}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached

    records = db.get_dual_bullish_candidates(index_name=index_name, limit=limit)
    response_obj = _build_prediction_response(records, db)
    _set_in_cache(cache_key, response_obj)
    return response_obj


@router.get("/dual-bearish", response_model=PredictionResponse, summary="查詢綜合避險排行 (≥2 個模型看跌或共振破底)")
def get_dual_bearish_candidates(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(50, ge=1, le=200, description="回傳數量上限"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    篩選至少 2 個時序大模型同步預測下跌，或具備看跌共振訊號之避險防守標的。
    """
    cache_key = f"dual_bearish_{_normalize_index_name(index_name)}_{limit}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached

    records = db.get_dual_bearish_candidates(index_name=index_name, limit=limit)
    response_obj = _build_prediction_response(records, db)
    _set_in_cache(cache_key, response_obj)
    return response_obj


@router.get("/screen", response_model=PredictionResponse, summary="多維量化自訂篩選器")
def screen_quant_candidates(
    direction: str = Query("bullish", description="交易方向: bullish (多方看漲) 或 bearish (空方避險)"),
    models: Optional[str] = Query(None, description="AI 時序模型 (逗號分隔，例如 timesfm,timestral,moirai)"),
    pe_range: Optional[str] = Query(None, description="本益比區間: low (<15), reasonable (15-25), growth (>25)"),
    min_potential: Optional[float] = Query(None, description="預期潛力空間門檻 (例如 3.0, 5.0, 8.0)"),
    risk_reward: bool = Query(False, description="高盈虧比 / 風報比優質"),
    ma60: bool = Query(False, description="季線 MA60 支撐 / 回調買點"),
    institutional: bool = Query(False, description="三大法人合買 (外資投信同步買超)"),
    index_name: Optional[str] = Query(None, description="指數代碼"),
    limit: int = Query(50, ge=1, le=200, description="回傳數量上限"),
    offset: int = Query(0, ge=0, description="分頁偏移"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    動態多維量化自訂篩選器，支援任意時序模型多選（使用者自行多選，所有選中模型皆須同方向）、
    估值區間、最小預期漲跌空間及核心因子（盈虧比、季線支撐、法人合買）。
    """
    model_list = sorted([m.strip().lower() for m in models.split(",") if m.strip()]) if models else None
    norm_models = ",".join(model_list) if model_list else ""
    cache_key = f"screen_{direction}_{norm_models}_{pe_range}_{min_potential}_{risk_reward}_{ma60}_{institutional}_{_normalize_index_name(index_name)}_{limit}_{offset}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached

    records = db.screen_candidates(
        direction=direction,
        models=model_list,
        pe_range=pe_range,
        min_potential=min_potential,
        risk_reward=risk_reward,
        ma60=ma60,
        institutional=institutional,
        index_name=index_name,
        limit=limit,
        offset=offset
    )
    response_obj = _build_prediction_response(records, db)
    _set_in_cache(cache_key, response_obj)
    return response_obj


@router.get("/ma-pullback", response_model=PredictionResponse, summary="查詢季線支撐技術面均線回調買點")
def get_ma_pullback_candidates(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    pullback_type: Optional[str] = Query(None, description="均線回調篩選 (MA60, MA120)"),
    limit: int = Query(50, ge=1, le=200, description="回傳數量上限"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    篩選處於中長期多頭趨勢且當前股價剛好回踩 MA60 季線或 MA120 半年線之支撐買點標的。
    """
    cache_key = f"ma_pullback_{_normalize_index_name(index_name)}_{pullback_type}_{limit}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached

    records = db.get_ma_pullback_candidates(index_name=index_name, pullback_type=pullback_type, limit=limit)
    response_obj = _build_prediction_response(records, db)
    _set_in_cache(cache_key, response_obj)
    return response_obj


def _cached_model_ranking(
    cache_prefix: str,
    index_name: Optional[str],
    limit: int,
    fetcher_fn,
    db: DuckDBManager,
) -> PredictionResponse:
    cache_key = f"{cache_prefix}_{_normalize_index_name(index_name)}_{limit}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached
    records = fetcher_fn(index_name=index_name, limit=limit)
    response_obj = _build_prediction_response(records, db)
    _set_in_cache(cache_key, response_obj)
    return response_obj


@router.get("/timestral/top-bullish", response_model=PredictionResponse, summary="查詢 Mistral Timestral-209M 預測漲幅 TOP N 潛力股")
def get_timestral_top_bullish(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(10, ge=1, le=100, description="取得前 N 檔"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    依據 Mistral Timestral-209M 時序大模型輸出之潛在漲幅百分比（P50 Potential %）由高到低排序，取得看漲排行。
    """
    return _cached_model_ranking("timestral_bullish", index_name, limit, db.get_timestral_top_bullish, db)


@router.get("/timestral/top-bearish", response_model=PredictionResponse, summary="查詢 Mistral Timestral-209M 預測跌幅 TOP N 避險股")
def get_timestral_top_bearish(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(10, ge=1, le=100, description="取得前 N 檔"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    依據 Mistral Timestral-209M 時序大模型輸出之潛在跌幅由大到小排序，用於避險或潛在破底防禦。
    """
    return _cached_model_ranking("timestral_bearish", index_name, limit, db.get_timestral_top_bearish, db)


@router.get("/timesfm/top-bullish", response_model=PredictionResponse, summary="查詢 Google TimesFM 預測漲幅 TOP N 潛力股")
def get_timesfm_top_bullish(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(10, ge=1, le=100, description="取得前 N 檔"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    依據 Google TimesFM 時序大模型輸出之潛在漲幅百分比（Potential %）由高到低排序，取得看漲排行。
    """
    return _cached_model_ranking("timesfm_bullish", index_name, limit, db.get_timesfm_top_bullish, db)


@router.get("/timesfm/top-bearish", response_model=PredictionResponse, summary="查詢 Google TimesFM 預測跌幅 TOP N 避險股")
def get_timesfm_top_bearish(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(10, ge=1, le=100, description="取得前 N 檔"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    依據 Google TimesFM 時序大模型輸出之潛在跌幅由大到小排序，用於避險或潛在破底防禦。
    """
    return _cached_model_ranking("timesfm_bearish", index_name, limit, db.get_timesfm_top_bearish, db)


@router.get("/moirai/top-bullish", response_model=PredictionResponse, summary="查詢 Salesforce MOIRAI-2 預測漲幅 TOP N 潛力股")
def get_moirai_top_bullish(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(10, ge=1, le=100, description="取得前 N 檔"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    依據 Salesforce MOIRAI-2 時序大模型輸出之潛在漲幅百分比（Potential %）由高到低排序，取得看漲排行。
    """
    cache_key = f"moirai_bullish_{_normalize_index_name(index_name)}_{limit}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached

    records = db.get_moirai_top_bullish(index_name=index_name, limit=limit)
    response_obj = _build_prediction_response(records, db)
    _set_in_cache(cache_key, response_obj)
    return response_obj


@router.get("/moirai/top-bearish", response_model=PredictionResponse, summary="查詢 Salesforce MOIRAI-2 預測跌幅 TOP N 避險股")
def get_moirai_top_bearish(
    index_name: Optional[str] = Query(None, description="指數篩選"),
    limit: int = Query(10, ge=1, le=100, description="取得前 N 檔"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    依據 Salesforce MOIRAI-2 時序大模型輸出之潛在跌幅由大到小排序，用於避險或潛在破底防禦。
    """
    cache_key = f"moirai_bearish_{_normalize_index_name(index_name)}_{limit}"
    cached = _get_from_cache(cache_key)
    if cached is not None:
        return cached

    records = db.get_moirai_top_bearish(index_name=index_name, limit=limit)
    response_obj = _build_prediction_response(records, db)
    _set_in_cache(cache_key, response_obj)
    return response_obj


@router.get("/history/{ticker}", response_model=PredictionResponse, summary="查詢單一標的歷史預測軌跡")
def get_ticker_history(
    ticker: str,
    limit: int = Query(30, ge=1, le=365, description="回溯筆數"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """
    取得指定股票代號（如 2330.TW、AAPL）的時間序列歷史預測與實際走勢軌跡，便於回測與可視化。
    """
    resolved = db.resolve_ticker(ticker)
    if not resolved:
        raise HTTPException(status_code=404, detail=f"查無法辨識的股票或公司名稱：{ticker}")

    stock_name = resolved.get("name")
    records = []
    try:
        raw_history = db.get_ticker_history(ticker=resolved["ticker"], limit=limit) or []
        records = [{**r, "verification_status": "legacy_unverified", "name": stock_name} for r in raw_history]
    except Exception as exc:
        logger.warning("查詢標的 %s 歷史預測失敗: %s", resolved.get("ticker"), exc)
        records = []
    try:
        store = ForecastStore(db.db_path, read_only=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        query_sig = inspect.signature(store.query_records)
        supports_pushdown = (
            "ticker" in query_sig.parameters and "horizon" in query_sig.parameters
        ) or any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in query_sig.parameters.values()
        )
        if supports_pushdown:
            evidence = store.query_records(
                as_of=now_iso,
                ticker=resolved["ticker"],
                horizon=1,
            )
        else:
            evidence = store.query_records(as_of=now_iso)
    except Exception:
        # Older databases do not yet contain the verification schema.
        evidence = []
    by_id = {}
    for entry in evidence:
        forecast = entry.get("forecast") or {}
        if forecast.get("ticker") != resolved["ticker"] or int(forecast.get("horizon", 1)) != 1:
            continue
        forecast_id = forecast.get("forecast_id")
        if not forecast_id:
            continue
        actual = entry.get("actual") or {}
        status = entry.get("status") or "unverified"
        if status == "settled" and str(actual.get("target_date")) != str(forecast.get("target_date")):
            status = "invalid"
        item = {"ticker": forecast["ticker"], "name": stock_name, "forecast_id": forecast_id,
            "model_name": forecast.get("model_name"), "model_revision": forecast.get("model_revision"),
            "forecast_session": forecast.get("last_complete_bar"), "target_date": forecast.get("target_date"),
            "timestamp": forecast.get("issued_at"), "current_price": forecast.get("current_price"),
            "predicted_price": forecast.get("predicted_price", forecast.get("prediction")),
            "verification_status": status, "actual_price": actual.get("actual_price", actual.get("actual")) if status == "settled" else None,
            "evidence_type": forecast.get("evidence_type"), "role": forecast.get("role"), "horizon": 1}
        previous = by_id.get(forecast_id)
        if previous is None or (status == "settled" and previous["verification_status"] != "settled"):
            by_id[forecast_id] = item
    records.extend(by_id.values())
    records.sort(key=lambda row: str(row.get("forecast_session") or row.get("timestamp") or ""), reverse=True)
    records = records[:limit]
    return PredictionResponse(count=len(records), data=records)


@router.get("/autocomplete", summary="標的即時自動補全（股票代號、中英文名稱）")
def autocomplete_stock_tickers(
    request: Request,
    q: str = Query("", max_length=64, description="查詢字串（如 2330, 台積, NVDA, TSMC）"),
    limit: int = Query(12, ge=1, le=50, description="最多回傳結果數"),
    db: DuckDBManager = Depends(get_duckdb)
):
    """即時檢索代號與名稱，回傳前綴或包含相符之標的清單。"""
    default_limiter.check(request)
    trimmed = (q or "").strip()
    if not trimmed:
        return {"query": q, "results": []}
    try:
        results = db.autocomplete_tickers(query=trimmed, limit=limit)
    except DuckDBBusyError as exc:
        raise HTTPException(status_code=503, detail="資料庫正忙，請稍後重試") from exc
    return {"query": q, "results": results}


@router.get("/resolve/{query}", response_model=TickerResolutionResponse, summary="解析股票代號或公司名稱")
def resolve_stock_ticker(query: str, db: DuckDBManager = Depends(get_duckdb)):
    """將股票代號、英文名稱或中文公司名稱解析為可查詢的標準代號。"""
    resolved = db.resolve_ticker(query)
    if not resolved:
        raise HTTPException(status_code=404, detail=f"查無法辨識的股票或公司名稱：{query}")
    return resolved


@router.get("/alignment/{ticker}", summary="取得多源量化訊號一致度卡與共振評估")
def get_stock_signal_alignment(ticker: str, request: Request, db: DuckDBManager = Depends(get_duckdb)):
    """
    聚合時序基礎模型、台股法人籌碼、Podcast 情報姿態與前沿雷達標選四維度，
    以確定性數值門檻合成多源訊號共振評估與背離警示。
    """
    default_limiter.check(request)
    from data.signal_alignment import compute_signal_alignment
    return compute_signal_alignment(ticker, db=db)

