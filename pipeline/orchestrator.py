"""
Two-Stage Execution Pipeline Orchestrator.
Coordinates concurrent I/O data prefetching, strategy computation, composite evaluation,
AI narrative commentary synthesis, and sinks routing (database persistence & notifications).
"""
import logging
from typing import Dict, List, Optional, Any
import datetime
import uuid
import pandas as pd

from core.config import config
from core.device import DeviceManager
from data.fetcher import StockFetcher
from data.fundamentals import FundamentalProvider
from data.macro import MacroRegimeAnalyzer, MacroState
from strategies.base import StockContext, StrategyResult
from strategies.registry import StrategyRegistry
logger = logging.getLogger("stock_app.pipeline")


# Import optional foundation-model strategy modules to trigger registration
import strategies.ma_pullback
import strategies.sector_rotation
import strategies.institutional
try:
    import strategies.timestral
except Exception as exc:
    logger.warning("Optional strategy strategies.timestral unavailable: %s", exc)
try:
    import strategies.timesfm
except Exception as exc:
    logger.warning("Optional strategy strategies.timesfm unavailable: %s", exc)
try:
    import strategies.moirai
except Exception as exc:
    logger.warning("Optional strategy strategies.moirai unavailable: %s", exc)

from evaluators.composite_evaluator import CompositeEvaluator, EvaluationReport
from evaluators.ai_narrative import AINarrativeEngine
from evaluators.formatter import print_evaluation_report
from models.protocol import model_registry
from database import SupabaseManager
from data.duckdb_manager import DuckDBManager
from data.forecast_store import ForecastStore
from data.covariates import build_market_features
from pipeline.forecast_integration import attach_market_features, persist_forecast_results, retain_complete_bars
from data.clef_client import ClefDecisionClient
from notifier_dual import send_dual_strategy_results


class PipelineOrchestrator:
    """Orchestrator for executing quantitative stock selection pipelines"""

    def __init__(
        self, 
        enabled_strategies: Optional[List[str]] = None,
        strategy_weights: Optional[Dict[str, float]] = None,
        db_manager: Optional[SupabaseManager] = None,
        duckdb_manager: Optional[DuckDBManager] = None
    ):
        self.enabled_strategy_names = list(enabled_strategies or config.pipeline.ENABLED_STRATEGIES)
        # 自動納入 sector_rotation 與 institutional 策略若未指定
        if "sector_rotation" not in self.enabled_strategy_names:
            self.enabled_strategy_names.append("sector_rotation")
        if "institutional" not in self.enabled_strategy_names:
            self.enabled_strategy_names.append("institutional")

        self.strategies = StrategyRegistry.create_strategies(self.enabled_strategy_names)
        self.evaluator = CompositeEvaluator(weights=strategy_weights or config.pipeline.STRATEGY_WEIGHTS)
        self.ai_narrative_engine = AINarrativeEngine()
        self.db_manager = db_manager or SupabaseManager()
        self.duckdb_manager = duckdb_manager or DuckDBManager()
        self.clef_client = ClefDecisionClient(db=self.duckdb_manager)

    def run_index_analysis(
        self, 
        index_name: str, 
        stock_list: List[str], 
        period: str = "6mo",
        macro_state: Optional[MacroState] = None,
        persist_db: bool = True,
        send_notify: bool = True
    ) -> EvaluationReport:
        """
        Execute full pipeline for a single stock index.
        
        Stages:
        1. Stage 1 (I/O): Concurrent download of OHLCV and fundamental metrics.
        2. Stage 2 (Compute): Polymorphic strategy execution across all preloaded data.
        3. Stage 3 (Evaluation): Multi-factor composite scoring, intersection, and AI narrative synthesis.
        4. Stage 4 (Sinks): Output formatted console tables, send notifications, and save to DB.
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"📊 開始分析指數: {index_name} (共 {len(stock_list)} 支成分股)")
        logger.info(f"⚙️ 啟用策略: {', '.join([s.name for s in self.strategies])}")
        logger.info(f"{'='*70}\n")

        # ============= Stage 1: Batch I/O Prefetching =============
        if macro_state is None:
            macro_state = MacroRegimeAnalyzer.evaluate_market(index_name, period=period)

        logger.info("🌐 [Stage 1/4] 並發預載行情數據與基本面指標...")
        
        # 1.1 批次下載歷史行情
        data_map = StockFetcher.get_stock_data_batch(stock_list, period=period)
        
        # 1.2 批次下載基本面指標
        fundamentals_map = FundamentalProvider.get_fundamentals_batch(stock_list)

        # 1.3 建立 StockContext 字典
        contexts: Dict[str, StockContext] = {}
        for ticker in stock_list:
            if ticker in data_map and not data_map[ticker].empty:
                contexts[ticker] = StockContext(
                    ticker=ticker,
                    df=data_map[ticker],
                    fundamentals=fundamentals_map.get(ticker, {}),
                    metadata={"index_name": index_name}
                )

        model_names = {"timesfm", "timestral", "moirai", "moirai-2"}
        uses_forecasts = any(any(name in strat.name.lower() for name in model_names) for strat in self.strategies)
        decision_time = datetime.datetime.now(datetime.timezone.utc)
        run_id = str(uuid.uuid4())
        if uses_forecasts and contexts:
            retain_complete_bars(contexts, decision_time)
            contexts = {ticker: ctx for ticker, ctx in contexts.items() if not ctx.df.empty}
            try:
                profile = getattr(config.pipeline, "FORECAST_FEATURE_PROFILE", "price_only")
                matrices = (build_market_features(list(contexts), decision_time, lookback=128, profile=profile)
                            if profile != "price_only" else {})
            except Exception:
                logger.exception("市場協變量準備失敗，自動降級為 price_only 純時序預測")
                matrices = {}

            ready_matrices = {
                t: m for t, m in matrices.items()
                if getattr(m, "status", None) in {"ready", "full_features"}
            } if matrices else {}

            import os
            strict_covariates = os.getenv("STRICT_COVARIATE_MODE", "false").lower() in ("true", "1")

            if ready_matrices:
                attach_market_features(contexts, ready_matrices)
                if not strict_covariates:
                    for ticker, ctx in contexts.items():
                        if ctx.metadata.get("feature_status") == "features_unavailable":
                            logger.info(f"   ℹ️ {ticker} 協變量缺失，降級為 price_only 純時序預測")
                            ctx.metadata.update(feature_profile="price_only", feature_status="price_only")
                            ctx.metadata.pop("past_covariates", None)
            elif profile != "price_only" and strict_covariates:
                for ctx in contexts.values():
                    ctx.metadata.update(feature_profile=profile, feature_status="features_unavailable",
                                        feature_reason="covariate_pipeline_failure")
            else:
                if profile != "price_only":
                    logger.warning("⚠️ 市場協變量不可用或未就緒，自動平滑降級為 price_only 純時序預測模式以確保決策不中斷。")
                for ctx in contexts.values():
                    ctx.metadata.update(feature_profile="price_only", feature_status="price_only")
                    ctx.metadata.pop("past_covariates", None)

        logger.info(f"✅ 成功載入 {len(contexts)}/{len(stock_list)} 支股票數據\n")

        # ============= Stage 2: Strategy Execution =============
        logger.info("🤖 [Stage 2/4] 執行策略運算...")
        strategy_outputs: Dict[str, List[StrategyResult]] = {}

        for strat in self.strategies:
            strat_key = strat.name.lower()
            # Map canonical keys
            if "季線支撐" in strat.name or strat.name == "ma_pullback":
                strat_key = "ma_pullback"
            elif "板塊" in strat.name or strat.name == "sector_rotation":
                strat_key = "sector_rotation"
            elif "籌碼" in strat.name or strat.name == "institutional":
                strat_key = "institutional"
            else:
                # Dynamic model matching based on registry
                matched = False
                for p in model_registry.list_active_plugins():
                    p_name = getattr(p, "name", None) or getattr(p, "plugin_id", "")
                    p_tag = getattr(p, "tag_name", "").lower()
                    strat_lower = strat.name.lower()
                    if (p_name and p_name.lower() in strat_lower) or (p.plugin_id and p.plugin_id.lower() in strat_lower) or (p_tag and p_tag in strat_lower):
                        strat_key = getattr(p, "plugin_id", p_name.lower())
                        matched = True
                        break

            logger.info(f"   ▶ 正在執行策略: {strat.name} ({strat.category})...")
            results = strat.evaluate_batch(contexts)
            strategy_outputs[strat_key] = results
            hits = [r for r in results if r.is_hit]
            logger.info(f"   ✓ {strat.name} 計算完成 (符合條件: {len(hits)} 支)")

        logger.info("")

        if persist_db and uses_forecasts and self.duckdb_manager and self.duckdb_manager.enabled:
            try:
                store = ForecastStore(self.duckdb_manager.db_path)
                persist_forecast_results(store, contexts, strategy_outputs, issued_at=decision_time, run_id=run_id)
            except Exception:
                logger.exception("預測驗證紀錄寫入失敗")

        # ============= Stage 3: Composite Evaluation & AI Narrative =============
        logger.info("⭐ [Stage 3/4] 進行多策略綜合評分與交集分析...")
        mops_map: Dict[str, Dict[str, Any]] = {}
        if self.duckdb_manager and hasattr(self.duckdb_manager, "get_mops_factor_map"):
            try:
                mops_map = self.duckdb_manager.get_mops_factor_map(list(contexts.keys()), as_of=decision_time)
            except Exception as exc:
                logger.debug(f"MOPS 因子讀取略過: {exc}")

        report = self.evaluator.evaluate(
            index_name, 
            strategy_outputs, 
            fundamentals_map, 
            macro_state=macro_state,
            mops_map=mops_map,
        )

        # 3.0 Clef-Flash System One 決策模型批次推論 (若啟用且有共振候選標的)
        if getattr(report, "overlap_candidates", None) and config.clef.ENABLE_CLEF_DECISION:
            try:
                clef_verdicts = self.clef_client.evaluate_candidates_batch(
                    report.overlap_candidates,
                    macro_regime=getattr(macro_state, "regime", None)
                )
                for cand in report.overlap_candidates:
                    t = cand.get("ticker")
                    if t and t in clef_verdicts:
                        v = clef_verdicts[t]
                        cand["clef_verdict"] = v.to_dict()
                        if v.tag and v.tag not in cand.get("tags", []):
                            cand.setdefault("tags", []).append(v.tag)
            except Exception as e:
                logger.warning(f"⚠️ Clef batch evaluation skipped due to error: {e}")
        
        # 3.1 構造相容舊版結構字典，並附帶多維標籤與法人籌碼
        candidates_map = {}
        for s in getattr(report, "ranked_stocks", []):
            t = s.get("ticker") if isinstance(s, dict) else getattr(s, "ticker", None)
            if t:
                tags = s.get("tags", []) if isinstance(s, dict) else getattr(s, "tags", [])
                score = s.get("composite_score", 0.0) if isinstance(s, dict) else getattr(s, "composite_score", 0.0)
                signals = s.get("signals", []) if isinstance(s, dict) else getattr(s, "signals", [])
                candidates_map[t] = {
                    "tags": tags,
                    "composite_score": score,
                    "signals": signals
                }
        
        inst_summaries = {}
        for r in strategy_outputs.get("institutional", []):
            if r.metadata:
                inst_summaries[r.ticker] = r.metadata

        report_dict = {
            "ma_pullback_results": report.ma_pullback_results,
            "overlap_results": report.overlap_results,
            "overlap_candidates": getattr(report, "overlap_candidates", []),
            "ranked_stocks": getattr(report, "ranked_stocks", []),
            "macro_state": macro_state,
            "candidates_map": candidates_map,
            "institutional_summaries": inst_summaries
        }
        for attr in dir(report):
            if attr.endswith("_results") and attr not in report_dict:
                report_dict[attr] = getattr(report, attr, [])

        # 3.2 生成 AI 操盤解讀 (3-Tier Fallback)
        report.ai_summary = self.ai_narrative_engine.generate_narrative(
            index_name, 
            macro_state, 
            report_dict
        )
        report_dict["ai_summary"] = report.ai_summary

        # 輸出終端機美化報告
        print_evaluation_report(report, logger)

        # ============= Stage 4: Sinks (Notifications & DB) =============
        # 4.1 發送通知 (Telegram, Discord, Email)
        if send_notify:
            try:
                name_map = StockFetcher.get_index_name_map(index_name)
                send_dual_strategy_results(
                    index_name, 
                    report_dict, 
                    name_map=name_map,
                    macro_state=macro_state,
                    ai_summary=report.ai_summary
                )
            except Exception as e:
                logger.error(f"❌ 發送通知失敗 ({index_name}): {e}")

        # 4.2 寫入 Supabase 雲端資料庫
        if persist_db and self.db_manager and self.db_manager.enabled:
            try:
                self.db_manager.save_dual_strategy_results(index_name, report_dict, period=period)
            except Exception as e:
                logger.error(f"❌ Supabase 資料庫寫入失敗 ({index_name}): {e}")

        # 4.3 雙備份：寫入本地 DuckDB 時序資料庫
        if persist_db and self.duckdb_manager and self.duckdb_manager.enabled:
            try:
                self.duckdb_manager.save_dual_strategy_results(
                    index_name, 
                    report_dict, 
                    period=period, 
                    macro_state=macro_state
                )
            except Exception as e:
                logger.error(f"❌ DuckDB 本地寫入失敗 ({index_name}): {e}")

        return report

    def run_all_indices(
        self, 
        indices: Optional[Dict[str, List[str]]] = None,
        period: str = "6mo",
        persist_db: bool = True,
        send_notify: bool = True,
        market: str = "all",
        index_names: Optional[List[str]] = None
    ) -> Dict[str, EvaluationReport]:
        """
        Execute analysis across all major supported stock indices with pre-flight Macro check.
        Supports market segmentation (tw/us/all) and specific index selection.
        """
        if indices is None:
            if index_names:
                indices = {}
                for name in index_names:
                    norm_name = name.strip()
                    if norm_name in ("台灣50", "TW0050", "0050"):
                        indices["台灣50"] = StockFetcher.get_tw0050_stocks()
                    elif norm_name in ("台灣中型100", "TW0051", "0051"):
                        indices["台灣中型100"] = StockFetcher.get_tw0051_stocks()
                    elif norm_name in ("SP500", "S&P500", "sp500"):
                        indices["SP500"] = StockFetcher.get_sp500_stocks()
                    elif norm_name in ("台股活躍精選", "TW_ACTIVE", "ACTIVE850"):
                        indices["台股活躍精選"] = StockFetcher.get_tw_active_stocks(limit=850, exclude_indices=True)
                    elif norm_name in ("台股1000", "TW1000", "台股全市場1000"):
                        indices["台股1000"] = StockFetcher.get_tw1000_stocks()
                    elif norm_name in ("日經225", "日股225", "NIKKEI225", "N225", "JP225"):
                        indices["日經225"] = StockFetcher.get_nikkei225_stocks()
                    else:
                        logger.warning(f"⚠️ 未知指數名稱: {norm_name}，略過")
            elif market.lower() in ("tw", "taiwan"):
                indices = {
                    "台灣50": StockFetcher.get_tw0050_stocks(),
                    "台灣中型100": StockFetcher.get_tw0051_stocks(),
                    "台股活躍精選": StockFetcher.get_tw_active_stocks(limit=850, exclude_indices=True)
                }
            elif market.lower() in ("jp", "japan", "nikkei", "n225"):
                indices = {
                    "日經225": StockFetcher.get_nikkei225_stocks()
                }
            elif market.lower() in ("us", "usa", "sp500"):
                indices = {
                    "SP500": StockFetcher.get_sp500_stocks()
                }
            elif market.lower() == "all":
                indices = {
                    "台灣50": StockFetcher.get_tw0050_stocks(),
                    "台灣中型100": StockFetcher.get_tw0051_stocks(),
                    "台股活躍精選": StockFetcher.get_tw_active_stocks(limit=850, exclude_indices=True),
                    "SP500": StockFetcher.get_sp500_stocks(),
                    "日經225": StockFetcher.get_nikkei225_stocks()
                }
            else:
                indices = {
                    "台灣50": StockFetcher.get_tw0050_stocks(),
                    "台灣中型100": StockFetcher.get_tw0051_stocks(),
                    "台股活躍精選": StockFetcher.get_tw_active_stocks(limit=850, exclude_indices=True),
                    "SP500": StockFetcher.get_sp500_stocks()
                }

        # ============= Pre-flight Stage: Market Regime Gates =============
        tw_indices_present = any(name in ("台灣50", "台灣中型100", "TW0050", "TW0051", "0050", "0051", "台股活躍精選", "台股1000", "TW1000", "台股全市場1000") for name in indices.keys())
        us_indices_present = any(name in ("SP500", "S&P500", "sp500") for name in indices.keys())
        jp_indices_present = any(name in ("日經225", "日股225", "NIKKEI225", "N225", "JP225") for name in indices.keys())

        macro_states_map = {}
        if tw_indices_present:
            logger.info("🇹🇼 [Pre-flight] 評估台股大盤環境與籌碼/國際風控門檻...")
            macro_states_map["TW"] = MacroRegimeAnalyzer.evaluate_tw_market(period=period)
            tw_exposure = macro_states_map["TW"].exposure
            tw_exposure_text = f"{int(tw_exposure * 100)}%" if tw_exposure is not None else "資料不足"
            logger.info(f"   • 台股大盤狀態: {macro_states_map['TW'].regime_name} (建議曝險: {tw_exposure_text})\n")

        if us_indices_present:
            logger.info("🇺🇸 [Pre-flight] 評估美股宏觀環境與全球風控門檻...")
            macro_states_map["US"] = MacroRegimeAnalyzer.evaluate_us_market(period=period)
            us_exposure = macro_states_map["US"].exposure
            us_exposure_text = f"{int(us_exposure * 100)}%" if us_exposure is not None else "資料不足"
            logger.info(f"   • 美股市場狀態: {macro_states_map['US'].regime_name} (建議曝險: {us_exposure_text})\n")

        if jp_indices_present:
            logger.info("🇯🇵 [Pre-flight] 評估日股大盤趨勢與匯率/半導體連動風控門檻...")
            macro_states_map["JP"] = MacroRegimeAnalyzer.evaluate_jp_market(period=period)
            jp_exposure = macro_states_map["JP"].exposure
            jp_exposure_text = f"{int(jp_exposure * 100)}%" if jp_exposure is not None else "資料不足"
            logger.info(f"   • 日股大盤狀態: {macro_states_map['JP'].regime_name} (建議曝險: {jp_exposure_text})\n")

        all_reports = {}
        for index_name, stock_list in indices.items():
            if not stock_list:
                logger.warning(f"⚠️ 指數 {index_name} 成分股為空，跳過")
                continue
            is_tw = index_name in ("台灣50", "台灣中型100", "TW0050", "TW0051", "0050", "0051", "台股活躍精選", "台股1000", "TW1000", "台股全市場1000")
            is_jp = index_name in ("日經225", "日股225", "NIKKEI225", "N225", "JP225")

            # 若為中型100或活躍精選，二次確保排除重疊成分股（避免重複運算與寫入）
            if index_name in ("台灣中型100", "TW0051", "0051"):
                tw50_stocks = set(indices.get("台灣50", []) or indices.get("TW0050", []) or indices.get("0050", []))
                if tw50_stocks:
                    orig_len = len(stock_list)
                    stock_list = [s for s in stock_list if s not in tw50_stocks]
                    if len(stock_list) < orig_len:
                        logger.info(f"🛡️ 已過濾中型100中與台灣50重疊的 {orig_len - len(stock_list)} 檔成分股")
            elif index_name == "台股活躍精選":
                tw50_stocks = set(indices.get("台灣50", []) or indices.get("TW0050", []))
                tw51_stocks = set(indices.get("台灣中型100", []) or indices.get("TW0051", []))
                overlap_to_drop = tw50_stocks.union(tw51_stocks)
                if overlap_to_drop:
                    orig_len = len(stock_list)
                    stock_list = [s for s in stock_list if s not in overlap_to_drop]
                    if len(stock_list) < orig_len:
                        logger.info(f"🛡️ 已過濾台股活躍精選中與前兩層重疊的 {orig_len - len(stock_list)} 檔成分股")

            target_macro = macro_states_map.get("JP" if is_jp else ("TW" if is_tw else "US")) or MacroRegimeAnalyzer.evaluate_market(index_name, period=period)
            rep = self.run_index_analysis(
                index_name, 
                stock_list, 
                period=period, 
                macro_state=target_macro,
                persist_db=persist_db, 
                send_notify=send_notify
            )
            all_reports[index_name] = rep

        return all_reports
