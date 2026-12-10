import logging
import time
import threading
from typing import Dict, Any, Optional, List, Tuple
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
try:
    import yfinance as yf
except ImportError:
    yf = None

try:
    from data.duckdb_manager import DuckDBManager
except ImportError:
    DuckDBManager = None

from data.cache import CacheManager

logger = logging.getLogger("stock_app.fundamentals")

_MEM_CACHE_LOCK = threading.Lock()
_MEM_CACHE_MAX_SIZE = 1000


def sanitize_metric(val: Any) -> Optional[float]:
    """Safely converts a metric value to float or None"""
    if val is None:
        return None
    try:
        f_val = float(val)
        if f_val != f_val or f_val == float("inf") or f_val == float("-inf"):  # Check NaN / Inf
            return None
        return f_val
    except (ValueError, TypeError):
        return None


class FundamentalProvider:
    """Provider for stock fundamental and valuation metrics with 3-tier caching (L1 Mem -> L2 DuckDB -> L3 Disk)"""

    _MEM_CACHE: Dict[str, Tuple[float, Dict[str, Optional[float]]]] = {}

    @classmethod
    def _store_mem_cache(cls, ticker: str, val: Dict[str, Optional[float]], ts: Optional[float] = None) -> None:
        now = ts or time.time()
        with _MEM_CACHE_LOCK:
            if len(cls._MEM_CACHE) >= _MEM_CACHE_MAX_SIZE:
                for k in list(cls._MEM_CACHE.keys())[:200]:
                    cls._MEM_CACHE.pop(k, None)
            cls._MEM_CACHE[ticker] = (now, val)

    @classmethod
    def get_fundamentals(
        cls, 
        ticker: str, 
        use_cache: bool = True, 
        max_age_hours: int = 24,
        force_refresh: bool = False,
        *,
        check_db: bool = True,
        persist_db: bool = True,
    ) -> Dict[str, Optional[float]]:
        """
        Fetch fundamental metrics for a single stock ticker with 3-tier caching.
        
        Returns:
            dict containing 'pe', 'forward_pe', 'pb', 'ev_ebitda' (values are float or None)
        """
        now = time.time()

        # 1. L1 Memory Cache
        if use_cache and not force_refresh:
            with _MEM_CACHE_LOCK:
                if ticker in cls._MEM_CACHE:
                    ts, mem_data = cls._MEM_CACHE[ticker]
                    if now - ts < max_age_hours * 3600:
                        return mem_data

        # 2. L2 DuckDB Cache
        if check_db and use_cache and not force_refresh:
            try:
                if DuckDBManager is not None:
                    db = DuckDBManager()
                    db_data = db.get_company_fundamentals(ticker, max_age_hours=max_age_hours)
                    if db_data is not None:
                        res = {
                            "pe": sanitize_metric(db_data.get("pe")),
                            "forward_pe": sanitize_metric(db_data.get("forward_pe")),
                            "pb": sanitize_metric(db_data.get("pb")),
                            "ev_ebitda": sanitize_metric(db_data.get("ev_ebitda"))
                        }
                        cls._store_mem_cache(ticker, res, now)
                        return res
            except Exception as dbe:
                logger.debug(f"DuckDB 基本面讀取跳過 ({ticker}): {dbe}")

        # 3. L3 Disk JSON Cache
        if use_cache and not force_refresh:
            cached = CacheManager.get_fundamentals(ticker, max_age_hours=max_age_hours)
            if cached is not None:
                res = {
                    "pe": sanitize_metric(cached.get("pe")),
                    "forward_pe": sanitize_metric(cached.get("forward_pe")),
                    "pb": sanitize_metric(cached.get("pb")),
                    "ev_ebitda": sanitize_metric(cached.get("ev_ebitda"))
                }
                cls._store_mem_cache(ticker, res, now)
                # Sync back to DuckDB L2
                if persist_db:
                    try:
                        if DuckDBManager is not None:
                            DuckDBManager().save_company_fundamentals(ticker, res)
                    except Exception:
                        pass
                return res

        # 4. Fetch from yfinance
        result = {
            "pe": None,
            "forward_pe": None,
            "pb": None,
            "ev_ebitda": None
        }

        try:
            from data.fetcher import StockFetcher
            with StockFetcher._stock_fetch_circuit_lock:
                circuit_open = time.time() < StockFetcher._stock_fetch_circuit_open_until
            if circuit_open:
                # 熔斷中，優先嘗試讀取過期磁碟快取
                stale_cached = CacheManager.get_fundamentals(ticker, max_age_hours=None)
                if stale_cached is not None:
                    return {
                        "pe": sanitize_metric(stale_cached.get("pe")),
                        "forward_pe": sanitize_metric(stale_cached.get("forward_pe")),
                        "pb": sanitize_metric(stale_cached.get("pb")),
                        "ev_ebitda": sanitize_metric(stale_cached.get("ev_ebitda"))
                    }
                return result

            target_yf = yf
            if target_yf is None:
                import yfinance as target_yf
            stock = target_yf.Ticker(ticker)
            info = stock.info

            if isinstance(info, dict):
                result = {
                    "pe": sanitize_metric(info.get("trailingPE")),
                    "forward_pe": sanitize_metric(info.get("forwardPE")),
                    "pb": sanitize_metric(info.get("priceToBook")),
                    "ev_ebitda": sanitize_metric(info.get("enterpriseToEbitda"))
                }

            # Save to L1 memory, L2 DuckDB, and L3 disk (skip poisoning caches with all-None responses)
            has_any_metric = any(v is not None for v in result.values())
            if use_cache and has_any_metric:
                cls._store_mem_cache(ticker, result, now)
                if persist_db:
                    try:
                        if DuckDBManager is not None:
                            DuckDBManager().save_company_fundamentals(ticker, result)
                    except Exception as dbe:
                        logger.debug(f"寫入 DuckDB 基本面失敗 ({ticker}): {dbe}")
                CacheManager.set_fundamentals(ticker, result)

        except Exception as e:
            err_msg = str(e).lower()
            if "rate limited" in err_msg or "too many requests" in err_msg or "yfratelimiterror" in err_msg or "429" in err_msg:
                from data.fetcher import StockFetcher
                with StockFetcher._stock_fetch_circuit_lock:
                    StockFetcher._stock_fetch_circuit_open_until = time.time() + 600.0
                logger.warning(f"🚨 基本面抓取觸發 429 頻率限制，開啟熔斷 600 秒: {ticker}")
            stale_cached = CacheManager.get_fundamentals(ticker, max_age_hours=None)
            if stale_cached is not None:
                return {
                    "pe": sanitize_metric(stale_cached.get("pe")),
                    "forward_pe": sanitize_metric(stale_cached.get("forward_pe")),
                    "pb": sanitize_metric(stale_cached.get("pb")),
                    "ev_ebitda": sanitize_metric(stale_cached.get("ev_ebitda"))
                }
            logger.debug(f"獲取 {ticker} 基本面資料失敗: {e}")

        return result

    @classmethod
    def _stale_fallback(cls, ticker: str) -> Dict[str, Optional[float]]:
        stale_cached = CacheManager.get_fundamentals(ticker, max_age_hours=None)
        if stale_cached is not None:
            return {
                "pe": sanitize_metric(stale_cached.get("pe")),
                "forward_pe": sanitize_metric(stale_cached.get("forward_pe")),
                "pb": sanitize_metric(stale_cached.get("pb")),
                "ev_ebitda": sanitize_metric(stale_cached.get("ev_ebitda")),
            }
        return {"pe": None, "forward_pe": None, "pb": None, "ev_ebitda": None}

    @classmethod
    def get_fundamentals_batch(
        cls, 
        tickers: List[str], 
        max_workers: int = 4, 
        use_cache: bool = True,
        max_age_hours: int = 24,
        batch_timeout: float = 120.0,
    ) -> Dict[str, Dict[str, Optional[float]]]:
        """
        Concurrently fetch fundamental metrics for multiple stock tickers.
        Keeps all DuckDB reads and batch writes strictly on the calling thread
        and enforces a bounded batch deadline so hung sockets cannot stall cron jobs.
        """
        results: Dict[str, Dict[str, Optional[float]]] = {}
        now = time.time()
        db = None
        if use_cache and DuckDBManager is not None:
            try:
                db = DuckDBManager()
            except Exception:
                db = None

        # 1. Check L1 / L2 DuckDB / L3 Disk cache strictly on the calling thread
        pending_tickers: List[str] = []
        disk_backfill: Dict[str, Dict[str, Optional[float]]] = {}
        for ticker in tickers:
            if use_cache:
                hit = False
                with _MEM_CACHE_LOCK:
                    if ticker in cls._MEM_CACHE:
                        ts, mem_data = cls._MEM_CACHE[ticker]
                        if now - ts < max_age_hours * 3600:
                            results[ticker] = mem_data
                            hit = True
                if hit:
                    continue

                if db is not None:
                    try:
                        db_data = db.get_company_fundamentals(ticker, max_age_hours=max_age_hours)
                        if db_data is not None:
                            val = {
                                "pe": sanitize_metric(db_data.get("pe")),
                                "forward_pe": sanitize_metric(db_data.get("forward_pe")),
                                "pb": sanitize_metric(db_data.get("pb")),
                                "ev_ebitda": sanitize_metric(db_data.get("ev_ebitda")),
                            }
                            results[ticker] = val
                            cls._store_mem_cache(ticker, val, now)
                            continue
                    except Exception:
                        pass

                cached = CacheManager.get_fundamentals(ticker, max_age_hours=max_age_hours)
                if cached is not None:
                    val = {
                        "pe": sanitize_metric(cached.get("pe")),
                        "forward_pe": sanitize_metric(cached.get("forward_pe")),
                        "pb": sanitize_metric(cached.get("pb")),
                        "ev_ebitda": sanitize_metric(cached.get("ev_ebitda")),
                    }
                    results[ticker] = val
                    cls._store_mem_cache(ticker, val, now)
                    disk_backfill[ticker] = val
                    continue
            pending_tickers.append(ticker)

        if disk_backfill and db is not None:
            try:
                db.save_company_fundamentals_batch(disk_backfill)
            except Exception:
                pass

        if not pending_tickers:
            return results

        from data.fetcher import StockFetcher
        with StockFetcher._stock_fetch_circuit_lock:
            circuit_open = time.time() < StockFetcher._stock_fetch_circuit_open_until
        if circuit_open:
            for ticker in pending_tickers:
                results[ticker] = cls._stale_fallback(ticker)
            return results

        logger.info(f"📊 正在下載 {len(pending_tickers)} 支股票之基本面數據 (上限 {batch_timeout:.0f}s)...")

        fetched_to_persist: Dict[str, Dict[str, Optional[float]]] = {}
        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = {
                executor.submit(
                    cls.get_fundamentals,
                    ticker,
                    use_cache,
                    max_age_hours,
                    False,
                    check_db=False,
                    persist_db=False,
                ): ticker
                for ticker in pending_tickers
            }
            pending = set(futures.keys())
            deadline = time.monotonic() + max(0.1, float(batch_timeout))
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                done, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
                if not done:
                    break
                for future in done:
                    ticker = futures[future]
                    try:
                        res = future.result(timeout=0)
                        results[ticker] = res
                        if any(v is not None for v in res.values()):
                            fetched_to_persist[ticker] = res
                    except Exception as e:
                        logger.debug(f"批次獲取 {ticker} 基本面超時或錯誤: {e}")
                        results[ticker] = cls._stale_fallback(ticker)

            if pending:
                logger.warning(f"⏱️ 基本面批次抓取達到 {batch_timeout:.1f}s 上限，剩餘 {len(pending)} 檔降級為快取/空值以免阻塞排程")
                for future in pending:
                    ticker = futures[future]
                    future.cancel()
                    results[ticker] = cls._stale_fallback(ticker)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        if use_cache and fetched_to_persist and db is not None:
            try:
                db.save_company_fundamentals_batch(fetched_to_persist)
            except Exception as dbe:
                logger.debug(f"批次寫入 DuckDB 基本面失敗: {dbe}")

        return results
