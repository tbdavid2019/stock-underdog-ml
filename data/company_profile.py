"""
data/company_profile.py - 公司簡介與即時新聞提取服務 (支援 2md 原生批次、多級 Fallback 與並發節流)

整合 2md URL to Markdown API (https://2md.david888.com / https://2md.glsoft.ai / https://create360.ai)
提供股票代碼 (如 9945.TW, 2330.TW, AAPL) 之繁體中文公司簡介、核心營運業務、董事長/股本與最新新聞摘要。
支援 2md 原生批次 (POST /v1/batch)、全域信號量節流、超時延長與 DuckDB 股票名稱解析。
"""

import os
import re
import json
import time
import datetime
import logging
import threading
import urllib.parse
from typing import Dict, List, Optional, Any
import requests

from data.ticker_resolver import normalize_ticker, COMPANY_ALIASES
try:
    from data.duckdb_manager import DuckDBManager
except ImportError:
    DuckDBManager = None

logger = logging.getLogger("stock_app.company_profile")


class CompanyProfileService:
    """公司簡介與即時新聞服務 (支援 2md 原生批次、多級 Fallback、20天磁碟持久化快取與並發節流)"""

    FALLBACK_2MD_HOSTS = [
        "https://2md.david888.com",
        "https://2md.glsoft.ai",
        "https://create360.ai"
    ]

    # 並發信號量：嚴格限制最多同時並發 2 個 2MD 爬蟲連線，杜絕瞬間暴衝與 OOM
    _CRAWLER_SEMAPHORE = threading.Semaphore(2)

    # 超時時間配置 (秒)
    TIMEOUT_PROFILE = 10.0   # Yahoo Profile 需開 Chromium 動態渲染 (通常 4~7 秒)
    TIMEOUT_SEARCH = 5.0     # 2MD 即時新聞 SERP 搜尋
    TIMEOUT_BATCH = 25.0     # 2MD 原生微批次 (2~3 支) 充足安全超時 (避免過早判定失敗)
    TASK_WAIT_TIMEOUT = 12.0 # 外層執行緒等待上限

    # 磁碟持久化目錄與效期 (20 天持久化，常見霸榜公司無需每次重查 2MD)
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    CACHE_DIR = os.path.join(BASE_DIR, "cache", "company_profiles")
    CACHE_TTL = 86400 * 20  # 20 天快取 (20 days)

    # L1 In-memory cache: ticker -> (timestamp, data_dict)
    _CACHE: Dict[str, tuple] = {}
    _CACHE_LOCK = threading.Lock()
    _CACHE_MAX_SIZE = 500
    _SAFE_YAHOO_TICKER_RE = re.compile(r"^[A-Za-z0-9._=\-^]{1,24}$")

    @classmethod
    def _set_mem_cache(cls, ticker: str, ts: float, profile_data: Dict[str, Any]) -> None:
        with cls._CACHE_LOCK:
            if ticker not in cls._CACHE and len(cls._CACHE) >= cls._CACHE_MAX_SIZE:
                oldest_key = next(iter(cls._CACHE), None)
                if oldest_key is not None:
                    cls._CACHE.pop(oldest_key, None)
            cls._CACHE[ticker] = (ts, profile_data)

    @classmethod
    def _get_cache_filepath(cls, ticker: str) -> str:
        """取得特定股票代碼之持久化磁碟快取檔案路徑"""
        safe_name = ticker.replace("/", "_").replace("\\", "_").replace(":", "_").upper()
        return os.path.join(cls.CACHE_DIR, f"{safe_name}.json")

    @classmethod
    def _read_cache(cls, ticker: str) -> Optional[Dict[str, Any]]:
        """讀取兩層快取 (L1 記憶體 -> L2 磁碟持久化)，效期 20 天"""
        now = time.time()

        # 1. 檢查 L1 記憶體快取 (0ms 即時返回)
        with cls._CACHE_LOCK:
            entry = cls._CACHE.get(ticker)
        if entry is not None:
            ts, cached_data = entry
            if now - ts < cls.CACHE_TTL:
                return cached_data

        # 2. 檢查 L2 磁碟持久化快取 (微秒級，重啟後依舊生效)
        filepath = cls._get_cache_filepath(ticker)
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                cached_at = payload.get("cached_at", 0)
                profile = payload.get("profile")
                if profile and (now - cached_at < cls.CACHE_TTL):
                    # 回填至 L1 記憶體快取，加速後續訪問
                    cls._set_mem_cache(ticker, cached_at, profile)
                    logger.debug(f"📦 磁碟快取命中 (20天): {ticker}")
                    return profile
            except Exception as e:
                logger.debug(f"讀取公司磁碟快取失敗 {ticker}: {e}")

        return None

    @classmethod
    def _write_cache(cls, ticker: str, profile_data: Dict[str, Any], db: Optional[Any] = None):
        """寫入三層快取 (L1 記憶體 + L2 DuckDB + L3 磁碟持久化)，效期 20 天"""
        now = time.time()

        # 1. 寫入 L1 記憶體快取
        cls._set_mem_cache(ticker, now, profile_data)

        # 2. 判斷是否有實質內容（避免將暫時性網路中斷的空內容快取 20 天）
        has_content = bool(
            profile_data.get("business_summary") or
            (profile_data.get("industry") and profile_data.get("industry") != "綜合產業") or
            profile_data.get("chairman") or
            profile_data.get("market_cap")
        )
        if not has_content:
            return

        # 3. 寫入 L2 DuckDB 時序資料庫 (跨使用者持久化共享)
        if db is not None and hasattr(db, "save_company_profile"):
            try:
                db.save_company_profile(ticker, profile_data)
                logger.debug(f"🦆 公司資料已持久化至 DuckDB: {ticker}")
            except Exception as e:
                logger.debug(f"DuckDB 寫入公司快取失敗 {ticker}: {e}")

        # 4. 寫入 L3 磁碟持久化快取 (原子寫入避免並發衝突)
        try:
            os.makedirs(cls.CACHE_DIR, exist_ok=True)
            filepath = cls._get_cache_filepath(ticker)
            tmp_path = f"{filepath}.tmp.{threading.get_ident()}"
            payload = {
                "ticker": ticker,
                "cached_at": now,
                "cached_date": datetime.datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
                "profile": profile_data
            }
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
            os.replace(tmp_path, filepath)
            logger.debug(f"💾 公司資料已持久化至磁碟 (20天): {ticker}")
        except Exception as e:
            logger.warning(f"寫入公司磁碟快取失敗 {ticker}: {e}")

    @classmethod
    def _is_taiwan_ticker(cls, ticker: str) -> bool:
        t = str(ticker).strip().upper()
        return t.endswith(".TW") or t.endswith(".TWO") or (t.isdigit() and len(t) in (4, 5, 6))

    @classmethod
    def _is_contaminated_for_foreign(cls, profile: Dict[str, Any]) -> bool:
        """檢查非台股標的之資料是否包含台股/力積電污染"""
        if not profile or not isinstance(profile, dict):
            return False

        name = str(profile.get("name") or "")
        summary = str(profile.get("business_summary") or "")

        # 標題或簡介包含力積電
        if "力積電" in name or "力積電" in summary:
            return True

        # 簡介包含明顯台灣特徵或台灣財經網站
        bad_summary_keywords = ("tw.stock.yahoo.com", "cmoney.tw", "wantgoo", "goodinfo", "pchome", "股市爆料同學會", "玩股網")
        if any(k in summary for k in bad_summary_keywords):
            return True

        # 檢查新聞是否包含台灣財經網址或力積電/台股關鍵字
        bad_news_keywords = ("力積電", ".TW", ".TWO", "台股", "股市爆料同學會", "玩股網")
        bad_domains = ("tw.stock.yahoo.com", "cmoney.tw", "wantgoo", "goodinfo", "pchome", "cnyes")

        for item in profile.get("recent_news") or []:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "")
            url = str(item.get("url") or "").lower()
            if any(k in title for k in bad_news_keywords):
                return True
            if any(d in url for d in bad_domains):
                return True
            if any(k.lower() in url for k in ("力積電", ".tw/", "tw.stock.yahoo.com/quote/")):
                return True

        return False

    @classmethod
    def _clean_foreign_profile_if_needed(cls, ticker: str, profile: Dict[str, Any]):
        """針對非台股標的，強制清理任何可能混入的台股簡介與污染新聞"""
        if cls._is_taiwan_ticker(ticker):
            return

        # 0. 名稱校驗：若名稱含有力積電，重設為 raw_code 或 ticker
        name = str(profile.get("name") or "")
        if "力積電" in name:
            profile["name"] = profile.get("raw_code") or ticker

        # 1. 簡介校驗：若簡介含有力積電或台灣特徵，清空它
        summary = str(profile.get("business_summary") or "")
        bad_summary_keywords = ("力積電", "tw.stock.yahoo.com", "cmoney.tw", "wantgoo", "goodinfo", "股市爆料同學會", "玩股網", ".TW", ".TWO")
        if any(k in summary for k in bad_summary_keywords):
            profile["business_summary"] = ""

        # 2. 新聞校驗：丟棄台灣新聞
        if profile.get("recent_news"):
            bad_news_keywords = ("力積電", ".TW", ".TWO", "台股", "股市爆料同學會", "玩股網")
            bad_domains = ("tw.stock.yahoo.com", "cmoney.tw", "wantgoo", "goodinfo", "pchome", "cnyes")
            cleaned_news = []
            for item in profile["recent_news"]:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "")
                url = str(item.get("url") or "").lower()
                if any(k in title for k in bad_news_keywords):
                    continue
                if any(d in url for d in bad_domains):
                    continue
                if any(k.lower() in url for k in ("力積電", ".tw/", "tw.stock.yahoo.com/quote/")):
                    continue
                cleaned_news.append(item)
            profile["recent_news"] = cleaned_news

    @classmethod
    def get_company_profile(cls, ticker_raw: str, db: Optional[Any] = None, force_refresh: bool = False) -> Dict[str, Any]:
        """
        取得公司名稱、簡介、主要業務與最新新聞 (單一標的，支援 L1 記憶體 -> L2 DuckDB -> L3 磁碟)
        """
        ticker = normalize_ticker(ticker_raw).upper()
        now = time.time()
        is_tw = cls._is_taiwan_ticker(ticker)

        # 1. 檢查 L1 記憶體快取
        if not force_refresh:
            with cls._CACHE_LOCK:
                mem_entry = cls._CACHE.get(ticker)
            if mem_entry is not None:
                cached_at, mem_profile = mem_entry
                if now - cached_at < cls.CACHE_TTL:
                    if not is_tw and cls._is_contaminated_for_foreign(mem_profile):
                        logger.warning(f"⚠️ 偵測到非台股標的 {ticker} 記憶體快取含有台股/力積電污染，清除並強制重新抓取")
                        with cls._CACHE_LOCK:
                            cls._CACHE.pop(ticker, None)
                        cache_file = cls._get_cache_filepath(ticker)
                        if os.path.exists(cache_file):
                            try:
                                os.remove(cache_file)
                            except Exception:
                                pass
                        force_refresh = True
                    else:
                        cls._enrich_network_if_needed(ticker, mem_profile, db=db)
                        return mem_profile

        # 2. 檢查 L2 DuckDB 快取 (跨使用者共享)
        if not force_refresh and db is not None and hasattr(db, "get_company_profile"):
            try:
                db_profile = db.get_company_profile(ticker, max_age_seconds=cls.CACHE_TTL)
                if db_profile and db_profile.get("business_summary"):
                    if not is_tw and cls._is_contaminated_for_foreign(db_profile):
                        logger.warning(f"⚠️ 偵測到非台股標的 {ticker} DuckDB 快取含有台股/力積電污染，捨棄並重新抓取")
                        with cls._CACHE_LOCK:
                            cls._CACHE.pop(ticker, None)
                        cache_file = cls._get_cache_filepath(ticker)
                        if os.path.exists(cache_file):
                            try:
                                os.remove(cache_file)
                            except Exception:
                                pass
                        force_refresh = True
                    else:
                        cls._CACHE[ticker] = (now, db_profile)
                        cls._enrich_network_if_needed(ticker, db_profile, db=db)
                        return db_profile
            except Exception as e:
                logger.debug(f"DuckDB 讀取公司快取失敗 ({ticker}): {e}")

        # 3. 檢查 L3 磁碟快取 (20天)
        if not force_refresh:
            cached = cls._read_cache(ticker)
            if cached:
                if not is_tw and cls._is_contaminated_for_foreign(cached):
                    logger.warning(f"⚠️ 偵測到非台股標的 {ticker} 磁碟快取含有台股/力積電污染，予以刪除並重新抓取")
                    cache_file = cls._get_cache_filepath(ticker)
                    if os.path.exists(cache_file):
                        try:
                            os.remove(cache_file)
                        except Exception:
                            pass
                    force_refresh = True
                else:
                    # 自動回填至 L2 DuckDB
                    if db is not None and hasattr(db, "save_company_profile"):
                        try:
                            db.save_company_profile(ticker, cached)
                        except Exception:
                            pass
                    cls._enrich_network_if_needed(ticker, cached, db=db)
                    return cached

        # 2. 解析公司基本名稱
        stock_name = cls._resolve_stock_name(ticker, db)
        raw_code = ticker.split(".")[0] if is_tw else ticker

        profile_data = {
            "ticker": ticker,
            "raw_code": raw_code,
            "name": stock_name or raw_code,
            "registered_name": "",
            "unified_id": "",
            "capital": "",
            "industry": "綜合產業",
            "business_summary": "",
            "chairman": "",
            "market_cap": "",
            "established": "",
            "recent_news": [],
            "company_network": None,
            "links": cls._build_stock_links(ticker, raw_code, is_tw),
            "source": "2md"
        }

        # 3. 並發非同步獲取基本資料、新聞與企業股權網絡（美股與台股分流）
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=3) as executor:
            if not is_tw:
                f_prof = executor.submit(cls._fallback_yfinance, profile_data, ticker)
                f_news = executor.submit(cls._fetch_news_from_2md, profile_data, False)
                f_net = None
            else:
                f_prof = executor.submit(cls._fetch_profile_from_2md, profile_data, True)
                f_news = executor.submit(cls._fetch_news_from_2md, profile_data, True)
                try:
                    from data.company_network import CompanyNetworkService
                    f_net = executor.submit(CompanyNetworkService.get_company_network, ticker, db)
                except Exception:
                    f_net = None
            
            # 等待時間放寬至 12.0 秒，容納 Chromium 渲染完成
            try:
                f_prof.result(timeout=cls.TASK_WAIT_TIMEOUT)
            except Exception as e:
                logger.debug(f"Profile fetch task ended: {e}")
            try:
                f_news.result(timeout=cls.TASK_WAIT_TIMEOUT)
            except Exception as e:
                logger.debug(f"News fetch task ended: {e}")
            if f_net:
                try:
                    network = f_net.result(timeout=cls.TASK_WAIT_TIMEOUT)
                    if network:
                        profile_data["company_network"] = network
                        if network.get("unified_id") and not profile_data.get("unified_id"):
                            profile_data["unified_id"] = network["unified_id"]
                        if network.get("capital_formatted") and not profile_data.get("capital"):
                            profile_data["capital"] = network["capital_formatted"]
                        if network.get("representative") and not profile_data.get("chairman"):
                            profile_data["chairman"] = network["representative"]
                        if network.get("name") and not profile_data.get("registered_name"):
                            profile_data["registered_name"] = network["name"]
                        if network.get("web_url") and "links" in profile_data:
                            profile_data["links"]["network_graph"] = network["web_url"]
                        if network.get("image_url") and "links" in profile_data:
                            profile_data["links"]["network_image"] = network["image_url"]
                except Exception as e:
                    logger.debug(f"Company network task ended: {e}")

        # 4. 若未取得足夠簡介，或為非台股標的，強制執行 yfinance 覆蓋校正
        if not is_tw:
            if not profile_data.get("business_summary"):
                cls._fallback_yfinance(profile_data, ticker)
            cls._clean_foreign_profile_if_needed(ticker, profile_data)
        elif not profile_data.get("business_summary"):
            cls._fallback_yfinance(profile_data, ticker)

        # 5. 寫入三層快取 (L1 記憶體 + L2 DuckDB + L3 磁碟持久化 20 天)
        cls._write_cache(ticker, profile_data, db=db)
        return profile_data

    @classmethod
    def _enrich_network_if_needed(cls, ticker: str, cached: Dict[str, Any], db: Optional[Any] = None):
        """若快取中尚未包含企業網絡且為台股標的，自動並行或延遲補齊"""
        is_tw = ticker.endswith(".TW") or ticker.endswith(".TWO")
        if is_tw and not cached.get("company_network"):
            try:
                from data.company_network import CompanyNetworkService
                network = CompanyNetworkService.get_company_network(ticker, db)
                if network:
                    cached["company_network"] = network
                    if network.get("unified_id") and not cached.get("unified_id"):
                        cached["unified_id"] = network["unified_id"]
                    if network.get("capital_formatted") and not cached.get("capital"):
                        cached["capital"] = network["capital_formatted"]
                    if network.get("representative") and not cached.get("chairman"):
                        cached["chairman"] = network["representative"]
                    if network.get("name") and not cached.get("registered_name"):
                        cached["registered_name"] = network["name"]
                    if network.get("web_url"):
                        if "links" not in cached:
                            cached["links"] = {}
                        cached["links"]["network_graph"] = network["web_url"]
                    if network.get("image_url"):
                        if "links" not in cached:
                            cached["links"] = {}
                        cached["links"]["network_image"] = network["image_url"]
                    cls._write_cache(ticker, cached, db=db)
            except Exception as e:
                logger.debug(f"Backfill company network failed: {e}")

    @classmethod
    def _resolve_stock_name(cls, ticker: str, db: Optional[Any] = None) -> Optional[str]:
        """從 DuckDB 或別名表解析股票名稱 (嚴格區隔台股與國際市場標的以防碰撞)"""
        norm_ticker = normalize_ticker(ticker).strip().upper()
        # 1. 別名表反查
        for alias, t in COMPANY_ALIASES.items():
            if t.upper() == norm_ticker:
                return alias

        # 2. DuckDB 查詢 (安全容錯)
        if DuckDBManager is None and db is None:
            return None
        manager = db or (DuckDBManager() if DuckDBManager else None)
        if not manager:
            return None
        try:
            if hasattr(manager, "_get_connection"):
                with manager._get_connection(read_only=True) as con:
                    # 先查 market_universe 完整 Symbol
                    try:
                        row_u = con.execute(
                            "SELECT COALESCE(name_local, name_en) FROM market_universe WHERE upper(trim(normalized_symbol)) = ? AND COALESCE(name_local, name_en) IS NOT NULL AND COALESCE(name_local, name_en) != '' LIMIT 1",
                            [norm_ticker]
                        ).fetchone()
                        if row_u and row_u[0] and isinstance(row_u[0], str):
                            return str(row_u[0]).strip()
                    except Exception:
                        pass

                    is_tw = norm_ticker.endswith(".TW") or norm_ticker.endswith(".TWO")
                    if is_tw:
                        row = con.execute("SELECT name FROM tw_daily_bars WHERE ticker = ? AND name IS NOT NULL AND name != '' LIMIT 1", [norm_ticker]).fetchone()
                        if row and row[0] and isinstance(row[0], str):
                            return str(row[0]).strip()
                        row_inst = con.execute("SELECT name FROM tw_institutional_daily WHERE ticker = ? AND name IS NOT NULL AND name != '' LIMIT 1", [norm_ticker]).fetchone()
                        if row_inst and row_inst[0] and isinstance(row_inst[0], str):
                            return str(row_inst[0]).strip()
                        row_p = con.execute("SELECT name FROM company_profiles WHERE ticker = ? OR raw_code = ? LIMIT 1", [norm_ticker, norm_ticker.split(".")[0]]).fetchone()
                        if row_p and row_p[0] and isinstance(row_p[0], str):
                            return str(row_p[0]).strip()
                    else:
                        # 國際股票 (美股、日股、港股)：嚴格僅比對完整 ticker，禁止使用 raw_code 截斷比對避免碰撞 (如 6770.T 碰撞 6770 力積電)
                        row_p = con.execute("SELECT name FROM company_profiles WHERE upper(trim(ticker)) = ? LIMIT 1", [norm_ticker]).fetchone()
                        if row_p and row_p[0] and isinstance(row_p[0], str):
                            return str(row_p[0]).strip()
        except Exception as e:
            logger.debug(f"DuckDB stock name lookup failed: {e}")

        return None

    @classmethod
    def _fetch_profile_from_2md(cls, profile: Dict[str, Any], is_tw: bool):
        """利用 2md URL Reader 抓取 Yahoo 股市 Profile 頁面 (受信號量保護與放寬超時)"""
        ticker = str(profile.get("ticker") or "").strip().upper()
        if not cls._SAFE_YAHOO_TICKER_RE.match(ticker):
            logger.warning(f"拒絕不安全的 Yahoo Profile 標的代號格式: {ticker!r}")
            return
        safe_ticker = urllib.parse.quote(ticker, safe="._-^=")
        if is_tw:
            target_url = f"https://tw.stock.yahoo.com/quote/{safe_ticker}/profile"
        else:
            target_url = f"https://finance.yahoo.com/quote/{safe_ticker}/profile"

        text = ""
        with cls._CRAWLER_SEMAPHORE:
            for host in cls.FALLBACK_2MD_HOSTS:
                try:
                    reader_url = f"{host.rstrip('/')}/{target_url}"
                    resp = requests.get(reader_url, timeout=cls.TIMEOUT_PROFILE)
                    if resp.status_code == 200:
                        resp.encoding = "utf-8"
                        if len(resp.text) > 20:
                            text = resp.text
                            break
                except requests.exceptions.Timeout:
                    logger.warning(
                        f"2md profile timeout ({cls.TIMEOUT_PROFILE}s) on {host} for {ticker}，切換至下一台備援站..."
                    )
                    continue
                except (requests.exceptions.ConnectionError, requests.exceptions.HTTPError) as ce:
                    logger.warning(f"2md profile host {host} 連線異常 ({ce})，切換至下一台備援站...")
                    continue
                except Exception as e:
                    logger.debug(f"2md profile fetch error on {host} for {ticker}: {e}")
                    continue

        if not text:
            return

        cls._parse_profile_markdown(profile, text, is_tw=is_tw)

    @classmethod
    def _parse_profile_markdown(cls, profile: Dict[str, Any], text: str, is_tw: bool):
        """解析 Yahoo 股市 Profile Markdown 內容並填入 profile 字典"""
        if not text:
            return

        if is_tw:
            # 公司名稱
            name_m = re.search(r"公司名稱\s*\n\s*([^\n]+)", text)
            if name_m and name_m.group(1).strip() and (not profile.get("name") or profile["name"] == profile.get("raw_code")):
                profile["name"] = name_m.group(1).strip()

            # 產業類別
            ind_m = re.search(r"產業類別\s*\n\s*([^\n]+)", text)
            if ind_m and ind_m.group(1).strip():
                cat = ind_m.group(1).strip()
                if cat != "其他":
                    profile["industry"] = cat

            # 董事長
            chair_m = re.search(r"董事長\s*\n\s*([^\n]+)", text)
            if chair_m:
                profile["chairman"] = chair_m.group(1).strip()

            # 市值
            cap_m = re.search(r"市值\s*\(百萬\)\s*\n\s*([\d,\.]+)", text)
            if cap_m:
                try:
                    val = float(cap_m.group(1).replace(",", ""))
                    profile["market_cap"] = f"{val/100:.1f} 億元" if val > 100 else f"{val:.0f} 百萬元"
                except Exception:
                    pass

            # 成立時間
            est_m = re.search(r"成立時間\s*\n\s*([^\n]+)", text)
            if est_m:
                profile["established"] = est_m.group(1).strip()

            # 主要經營業務
            biz_m = re.search(r"主要經營業務\s*\n\s*([^\n#]+)", text)
            if biz_m:
                biz = biz_m.group(1).strip()
                biz = re.sub(r"\s+", " ", biz)
                profile["business_summary"] = biz[:300]

    @classmethod
    def _fetch_news_from_2md(cls, profile: Dict[str, Any], is_tw: bool):
        """利用 2md Live Search 抓取即時新聞與業務概述 (受信號量保護與放寬超時)"""
        ticker = profile["ticker"]
        name = profile.get("name") or ticker
        if is_tw:
            query = f"{ticker} {name} 公司簡介 營運 最新新聞"
        else:
            query = f"{ticker} {name} stock latest news"

        text = ""
        with cls._CRAWLER_SEMAPHORE:
            for host in cls.FALLBACK_2MD_HOSTS:
                try:
                    search_url = f"{host.rstrip('/')}/s/{urllib.parse.quote(query)}"
                    resp = requests.get(search_url, timeout=cls.TIMEOUT_SEARCH)
                    if resp.status_code == 200:
                        resp.encoding = "utf-8"
                        if len(resp.text) > 20:
                            text = resp.text
                            break
                except requests.exceptions.Timeout:
                    logger.warning(f"2md news timeout ({cls.TIMEOUT_SEARCH}s) on {host} for {ticker}")
                    continue
                except Exception as e:
                    logger.debug(f"2md news search error on {host} for {ticker}: {e}")
                    continue

        if not text:
            return

        cls._parse_news_markdown(profile, text)

    @classmethod
    def _parse_news_markdown(cls, profile: Dict[str, Any], text: str):
        """解析 Markdown 搜尋結果"""
        if not text:
            return

        ticker = str(profile.get("ticker") or "")
        is_tw = cls._is_taiwan_ticker(ticker)

        pattern = re.compile(r"\[(\d+)\] Title:\s*(.+?)\n\[\1\] URL Source:\s*(.+?)\n\[\1\] Description:\s*(.+?)(?=\n\[\d+\] Title|\Z)", re.DOTALL)
        matches = pattern.findall(text)
        news_items = []

        bad_news_keywords = ("力積電", ".TW", ".TWO", "台股", "股市爆料同學會", "玩股網")
        bad_domains = ("tw.stock.yahoo.com", "cmoney.tw", "wantgoo", "goodinfo", "pchome", "cnyes")

        for m in matches:
            title = m[1].strip()
            url = m[2].strip()
            desc = m[3].strip()
            if not title or len(title) < 4:
                continue

            # 若為非台股，嚴格過濾台灣財經網站與台股標題
            if not is_tw:
                url_lower = url.lower()
                if any(k in title for k in bad_news_keywords):
                    continue
                if any(d in url_lower for d in bad_domains):
                    continue
                if any(k.lower() in url_lower for k in ("力積電", ".tw/", "tw.stock.yahoo.com/quote/")):
                    continue

            # 只有台股才允許從新聞 Description 中汲取業務簡介！非台股一律使用 yfinance 官方簡介
            if is_tw and not profile.get("business_summary") and ("業務" in desc or "營運" in desc or "從事" in desc or "提供" in desc):
                profile["business_summary"] = desc[:200]

            news_items.append({
                "title": title,
                "url": url,
                "snippet": desc[:120] + ("..." if len(desc) > 120 else "")
            })
            if len(news_items) >= 4:
                break

        profile["recent_news"] = news_items

    @classmethod
    def _fetch_batch_from_2md(cls, urls: List[str]) -> List[Dict[str, Any]]:
        """
        呼叫 2md 原生批次 API (POST /v1/batch)，依序使用 FALLBACK_2MD_HOSTS 容災輪詢。
        在單一 HTTP 請求內並發取得多個網址之 Markdown 內容。
        """
        if not urls:
            return []

        with cls._CRAWLER_SEMAPHORE:
            for host in cls.FALLBACK_2MD_HOSTS:
                endpoint = f"{host.rstrip('/')}/v1/batch"
                try:
                    resp = requests.post(
                        endpoint,
                        json={"urls": urls},
                        headers={
                            "Content-Type": "application/json",
                            "Accept": "application/json"
                        },
                        timeout=cls.TIMEOUT_BATCH
                    )
                    if resp.status_code == 200:
                        resp_json = resp.json()
                        raw_data = resp_json.get("data", {})
                        if isinstance(raw_data, dict):
                            items = raw_data.get("data", [])
                        elif isinstance(raw_data, list):
                            items = raw_data
                        else:
                            items = []
                        if items:
                            return items
                except requests.exceptions.Timeout:
                    logger.warning(
                        f"2md batch timeout ({cls.TIMEOUT_BATCH}s) on {host} for {len(urls)} URLs，切換至下一台備援站..."
                    )
                    continue
                except (requests.exceptions.ConnectionError, requests.exceptions.HTTPError) as ce:
                    logger.warning(f"2md batch host {host} 連線異常 ({ce})，切換至下一台備援站...")
                    continue
                except Exception as e:
                    logger.debug(f"2md batch error on {host}: {e}")
                    continue

        return []

    @classmethod
    def _fallback_yfinance(cls, profile: Dict[str, Any], ticker: str):
        """使用 yfinance 作為快速解析或最後備援"""
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            info = t.info or {}
            is_tw = cls._is_taiwan_ticker(ticker)
            yf_name = info.get("shortName") or info.get("longName")
            if not profile.get("name") or profile["name"] == profile.get("raw_code"):
                profile["name"] = yf_name or profile.get("raw_code", ticker)
            elif not is_tw and yf_name and profile.get("name") != yf_name:
                # 若為非台股但先前名稱被誤設為中文或其他代號，僅在非港股且非合法別名時校正為官方 yfinance 英文名
                is_hk = ticker.upper().endswith(".HK")
                try:
                    from data.ticker_resolver import COMPANY_ALIASES
                    is_valid_alias = any(alias == profile.get("name") for alias, t in COMPANY_ALIASES.items() if t.upper() == ticker.upper())
                except Exception:
                    is_valid_alias = False
                if not is_hk and not is_valid_alias:
                    profile["name"] = yf_name
            if profile.get("industry") == "綜合產業" and (info.get("industry") or info.get("sector")):
                profile["industry"] = info.get("industry") or info.get("sector")

            # 簡介處理：非台股標的優先強制使用 yfinance 的 longBusinessSummary 覆蓋
            yf_summary = info.get("longBusinessSummary") or info.get("description")
            if not is_tw:
                if yf_summary:
                    profile["business_summary"] = yf_summary[:500]
                elif "力積電" in str(profile.get("business_summary") or ""):
                    profile["business_summary"] = ""
            else:
                if not profile.get("business_summary") and yf_summary:
                    profile["business_summary"] = yf_summary[:300]

            if not profile.get("market_cap") and info.get("marketCap"):
                mc = info["marketCap"]
                if mc >= 1_000_000_000:
                    profile["market_cap"] = f"${mc/1_000_000_000:.1f}B"
                elif mc > 0:
                    profile["market_cap"] = f"${mc/1_000_000:.0f}M"

            # 清理 recent_news (非台股)
            if not is_tw and profile.get("recent_news"):
                bad_news_keywords = ("力積電", ".TW", ".TWO", "台股", "股市爆料同學會", "玩股網")
                bad_domains = ("tw.stock.yahoo.com", "cmoney.tw", "wantgoo", "goodinfo", "pchome", "cnyes")
                cleaned_news = []
                for item in profile["recent_news"]:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title") or "")
                    url = str(item.get("url") or "").lower()
                    if any(k in title for k in bad_news_keywords):
                        continue
                    if any(d in url for d in bad_domains):
                        continue
                    if any(k.lower() in url for k in ("力積電", ".tw/", "tw.stock.yahoo.com/quote/")):
                        continue
                    cleaned_news.append(item)
                profile["recent_news"] = cleaned_news

        except Exception as e:
            logger.debug(f"yfinance profile fallback failed: {e}")

    @staticmethod
    def _build_stock_links(ticker: str, raw_code: str, is_tw: bool) -> Dict[str, str]:
        """建立常用外部行情鏈結"""
        if is_tw:
            return {
                "yahoo": f"https://tw.stock.yahoo.com/quote/{ticker}",
                "goodinfo": f"https://goodinfo.tw/tw/BasicInfo.asp?STOCK_ID={raw_code}",
                "cnyes": f"https://www.cnyes.com/twstock/{raw_code}",
                "tradingview": f"https://www.tradingview.com/symbols/TWSE-{raw_code}/",
                "network_graph": f"https://taiwan-company-network.david888.com/graph?company={raw_code}"
            }
        else:
            return {
                "yahoo": f"https://finance.yahoo.com/quote/{ticker}",
                "finviz": f"https://finviz.com/quote.ashx?t={ticker}",
                "tradingview": f"https://www.tradingview.com/symbols/{ticker}/"
            }

    @classmethod
    def get_company_profiles_batch(cls, tickers: List[str], db: Optional[Any] = None) -> Dict[str, Dict[str, Any]]:
        """
        使用 2md 原生批次 API (POST /v1/batch) 批次取得多支股票之公司簡介與即時新聞。
        搭配多站 Fallback 容災與並發信號量保護，避免瞬間暴衝與 OOM。
        """
        results = {}
        unique_tickers = list(dict.fromkeys([t.strip() for t in tickers if t and t.strip()]))
        if not unique_tickers:
            return results

        # 1. 優先回傳已在快取者 (L1 記憶體 -> L2 DuckDB -> L3 磁碟持久化，20天)
        missing = []
        now = time.time()
        for t in unique_tickers:
            norm = normalize_ticker(t).upper()
            is_tw = cls._is_taiwan_ticker(norm)
            # 檢查 L1 記憶體快取
            if norm in cls._CACHE:
                cached_at, mem_prof = cls._CACHE[norm]
                if now - cached_at < cls.CACHE_TTL:
                    if not is_tw and cls._is_contaminated_for_foreign(mem_prof):
                        cls._CACHE.pop(norm, None)
                        cache_file = cls._get_cache_filepath(norm)
                        if os.path.exists(cache_file):
                            try:
                                os.remove(cache_file)
                            except Exception:
                                pass
                    else:
                        results[norm] = mem_prof
                        continue

            # 檢查 L2 DuckDB
            if db is not None and hasattr(db, "get_company_profile"):
                try:
                    db_prof = db.get_company_profile(norm, max_age_seconds=cls.CACHE_TTL)
                    if db_prof and db_prof.get("business_summary"):
                        if not is_tw and cls._is_contaminated_for_foreign(db_prof):
                            cls._CACHE.pop(norm, None)
                            cache_file = cls._get_cache_filepath(norm)
                            if os.path.exists(cache_file):
                                try:
                                    os.remove(cache_file)
                                except Exception:
                                    pass
                        else:
                            cls._CACHE[norm] = (now, db_prof)
                            results[norm] = db_prof
                            continue
                except Exception:
                    pass

            # 檢查 L3 磁碟
            cached = cls._read_cache(norm)
            if cached:
                if not is_tw and cls._is_contaminated_for_foreign(cached):
                    cache_file = cls._get_cache_filepath(norm)
                    if os.path.exists(cache_file):
                        try:
                            os.remove(cache_file)
                        except Exception:
                            pass
                    missing.append(norm)
                else:
                    results[norm] = cached
                    if db is not None and hasattr(db, "save_company_profile"):
                        try:
                            db.save_company_profile(norm, cached)
                        except Exception:
                            pass
            else:
                missing.append(norm)

        if not missing:
            return results

        # 2. 為缺少快取的標的初始化 profile 結構
        profiles_to_fetch = {}
        for norm in missing:
            stock_name = cls._resolve_stock_name(norm, db)
            is_tw = cls._is_taiwan_ticker(norm)
            raw_code = norm.split(".")[0] if is_tw else norm
            profiles_to_fetch[norm] = {
                "ticker": norm,
                "raw_code": raw_code,
                "name": stock_name or raw_code,
                "industry": "綜合產業",
                "business_summary": "",
                "chairman": "",
                "market_cap": "",
                "established": "",
                "recent_news": [],
                "links": cls._build_stock_links(norm, raw_code, is_tw),
                "source": "2md_batch"
            }

        # 3. 台股標的：使用 2md 原生批次 API (POST /v1/batch) 抓取 Yahoo Profile 頁面
        tw_tickers = [t for t in missing if (t.endswith(".TW") or t.endswith(".TWO"))]
        batch_chunk_size = 3  # 每批 2~3 支微批次，兼顧伺服端 Chromium 資源與低延遲回應

        for i in range(0, len(tw_tickers), batch_chunk_size):
            chunk = tw_tickers[i:i + batch_chunk_size]
            urls_map = {
                f"https://tw.stock.yahoo.com/quote/{t}/profile": t
                for t in chunk
            }
            batch_items = cls._fetch_batch_from_2md(list(urls_map.keys()))

            for item in batch_items:
                item_url = item.get("url", "")
                content = item.get("content") or item.get("markdown") or ""
                matched_ticker = urls_map.get(item_url)
                if not matched_ticker:
                    for u, t in urls_map.items():
                        if u.rstrip("/") == item_url.rstrip("/"):
                            matched_ticker = t
                            break
                if matched_ticker and content:
                    cls._parse_profile_markdown(profiles_to_fetch[matched_ticker], content, is_tw=True)

        # 4. 補齊未取得業務簡介者 (使用 yfinance 作為快速補底)
        for norm in missing:
            prof = profiles_to_fetch[norm]
            is_tw = cls._is_taiwan_ticker(norm)
            if not is_tw or not prof.get("business_summary"):
                cls._fallback_yfinance(prof, norm)
            if not is_tw:
                cls._clean_foreign_profile_if_needed(norm, prof)
            # 寫入三層快取 (L1 記憶體 + L2 DuckDB + L3 磁碟持久化 20 天) 與回傳結果
            cls._write_cache(norm, prof, db=db)
            results[norm] = prof

        return results

    @classmethod
    def warmup_cache(cls, tickers: List[str], db: Optional[Any] = None):
        """背景預熱快取"""
        t = threading.Thread(target=cls.get_company_profiles_batch, args=(tickers, db), daemon=True)
        t.start()
