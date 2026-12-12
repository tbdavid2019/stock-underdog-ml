"""
test/test_duckdb.py - 測試 DuckDB 本地資料庫模組
"""

import os
import unittest
from unittest.mock import patch
import duckdb
import pandas as pd
from data.duckdb_manager import DuckDBManager
from data.macro import MacroState


class TestDuckDBManager(unittest.TestCase):
    TEST_DB = "test/scratch/test_stock_quant.duckdb"

    def setUp(self):
        os.makedirs("test/scratch", exist_ok=True)
        if os.path.exists(self.TEST_DB):
            os.remove(self.TEST_DB)
        self.mgr = DuckDBManager(db_path=self.TEST_DB)

    def tearDown(self):
        if os.path.exists(self.TEST_DB):
            os.remove(self.TEST_DB)

    def test_schema_and_batch_insert(self):
        sample_records = [{
            "index_name": "台灣50",
            "model_name": "Timestral",
            "strategy_type": "Timestral",
            "ticker": "2330.TW",
            "current_price": 1000.0,
            "predicted_price": 1050.0,
            "potential": 5.0,
            "period": "6mo",
            "timestamp": "2026-09-01T10:00:00",
            "macro_regime": "全面多頭",
            "tags": ["Timestral看漲", "低PE"]
        }]
        inserted = self.mgr.save_predictions_batch(sample_records)
        self.assertEqual(inserted, 1)

        count = self.mgr.get_row_count("predictions")
        self.assertEqual(count, 1)

        df = self.mgr.query("SELECT ticker, potential, macro_regime FROM predictions WHERE ticker = '2330.TW'")
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["ticker"], "2330.TW")
        self.assertEqual(df.iloc[0]["potential"], 5.0)

    def test_save_dual_strategy_results(self):
        ma_pullback_df = pd.DataFrame([{
            "ticker": "2330.TW", "current_price": 1000.0, "ma60": 980.0, "pullback_type": "MA60 (+2.0%)", "pe": 22.0, "pb": 5.0
        }])
        timestral_results = [{
            "ticker": "2330.TW", "current_price": 1000.0, "predicted_price": 1050.0, "potential": 5.0, "pe": 22.0, "pb": 5.0
        }]
        overlap_df = pd.DataFrame([{
            "ticker": "2330.TW", "current_price": 1000.0, "predicted_price": 1050.0, "timestral_potential": 5.0, "pullback_type": "MA60 (+2.0%)", "ma60": 980.0, "pe": 22.0, "pb": 5.0
        }])

        results_dict = {
            "ma_pullback_results": ma_pullback_df,
            "timestral_results": timestral_results,
            "overlap_results": overlap_df
        }

        macro = MacroState(regime_name="全面多頭 (Bullish)", exposure=1.0)
        results_dict["candidates_map"] = {
            "2330.TW": {"tags": ["🏆三重共振", "土洋合買"], "composite_score": 85.0}
        }
        results_dict["institutional_summaries"] = {
            "2330.TW": {"trust_net_5d": 300, "foreign_net_5d": 800}
        }
        saved = self.mgr.save_dual_strategy_results("台灣50", results_dict, macro_state=macro)
        self.assertEqual(saved, 3)

        count = self.mgr.get_row_count("predictions")
        self.assertEqual(count, 3)

        # 驗證宏觀與法人籌碼寫入
        df = self.mgr.query("SELECT macro_regime, trust_net_5d, foreign_net_5d, tags FROM predictions WHERE ticker = '2330.TW' AND model_name = '多維共振'")
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["macro_regime"], "全面多頭 (Bullish)")
        self.assertEqual(df.iloc[0]["trust_net_5d"], 300)
        self.assertEqual(df.iloc[0]["foreign_net_5d"], 800)
        self.assertIn("🏆三重共振", df.iloc[0]["tags"])

    def test_clean_test_data_and_stats(self):
        # 寫入一筆測試資料
        self.mgr.save_predictions_batch([{
            "index_name": "DEBUG_TEST",
            "model_name": "DEBUG_MODEL",
            "strategy_type": "DEBUG",
            "ticker": "TEST_TICKER",
            "current_price": 100.0,
            "period": "6mo",
            "timestamp": "2026-09-01T10:00:00"
        }])

        stats = self.mgr.get_db_stats()
        self.assertNotIn("db_path", stats)
        self.assertNotIn("DEBUG_TEST", stats["indices"])
        self.assertNotIn("DEBUG_MODEL", stats["models"])

        # 執行清理
        deleted = self.mgr.clean_test_data()
        self.assertGreaterEqual(deleted, 0)

    def test_get_latest_predictions_timezone_and_midnight(self):
        # 寫入包含 UTC 與 Asia/Taipei 時區的最新批次資料
        sample_records = [
            {
                "index_name": "SP500",
                "model_name": "Timestral",
                "strategy_type": "Timestral",
                "ticker": "AAPL",
                "current_price": 200.0,
                "predicted_price": 210.0,
                "potential": 5.0,
                "period": "6mo",
                # UTC 時間：2026-09-09 16:30 UTC -> 台北時間 2026-09-10 00:30 (剛跨過台北午夜)
                "timestamp": "2026-09-09T16:30:00Z",
                "macro_regime": "全面多頭",
                "tags": ["Timestral看漲"]
            }
        ]
        self.mgr.save_predictions_batch(sample_records)
        res = self.mgr.get_latest_predictions(index_name="SP500")
        # 台北時間應準確換算為 2026-09-10 (而非 UTC 的 2026-09-09)
        self.assertEqual(res["batch_date"], "2026-09-10")
        self.assertEqual(len(res["records"]), 1)
        self.assertEqual(res["records"][0]["analysis_date"], "2026-09-10")
        self.assertGreaterEqual(res["records"][0]["age_hours"], 0.0)

    def test_get_latest_candidate_snapshot_merges_strategies(self):
        """驗證同一批次中季線支撐、Timestral、TimesFM、多維共振列能完整合併為單一 snapshot"""
        ts = "2026-10-08T10:00:00"
        records = [
            {
                "index_name": "台灣50",
                "model_name": "季線支撐",
                "strategy_type": "季線支撐",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "pullback_type": "MA60 (+2.0%)",
                "ma60": 980.0,
                "pe": 22.0,
                "pb": 5.0,
                "timestamp": ts,
                "tags": "季線支撐買點"
            },
            {
                "index_name": "台灣50",
                "model_name": "Timestral",
                "strategy_type": "Timestral",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "predicted_price": 1055.0,
                "potential": 5.5,
                "timestamp": ts,
                "tags": "Timestral看漲 | 科技龍頭"
            },
            {
                "index_name": "台灣50",
                "model_name": "TimesFM",
                "strategy_type": "TimesFM預測",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "predicted_price": 1048.0,
                "potential": 4.8,
                "timestamp": ts,
                "tags": "TimesFM看漲"
            },
            {
                "index_name": "台灣50",
                "model_name": "多維共振",
                "strategy_type": "多維共振",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "potential": 5.5,
                "composite_score": 88.5,
                "foreign_net_5d": 1000,
                "trust_net_5d": 500,
                "timestamp": ts,
                "tags": "👑四重共振 | 土洋合買"
            }
        ]
        self.mgr.save_predictions_batch(records)
        snap = self.mgr.get_latest_candidate_snapshot("2330.TW")

        self.assertIsNotNone(snap)
        self.assertEqual(snap["ticker"], "2330.TW")
        self.assertEqual(snap["current_price"], 1000.0)
        self.assertEqual(snap["timestral_potential"], 5.5)
        self.assertEqual(snap["timesfm_potential"], 4.8)
        self.assertEqual(snap["pullback_type"], "MA60 (+2.0%)")
        self.assertEqual(snap["ma60"], 980.0)
        self.assertEqual(snap["pe"], 22.0)
        self.assertEqual(snap["pb"], 5.0)
        self.assertEqual(snap["foreign_net_5d"], 1000)
        self.assertEqual(snap["trust_net_5d"], 500)
        self.assertEqual(snap["composite_score"], 88.5)
        self.assertIn("土洋合買", snap["tags"])
        self.assertIn("👑四重共振", snap["tags"])
        self.assertIn("季線支撐買點", snap["tags"])

    def test_get_latest_candidate_snapshot_preserves_zero_score(self):
        """驗證當儲存的綜合評分為 0.0 (例如宏觀風控曝險歸零) 時，不會被誤當缺失資料覆蓋為合成正分"""
        ts = "2026-10-08T10:00:00"
        records = [
            {
                "index_name": "台灣50",
                "model_name": "Timestral",
                "strategy_type": "Timestral",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "potential": 15.0,
                "composite_score": 0.0,  # 宏觀曝險為 0 時的風控歸零結果
                "timestamp": ts,
                "tags": "Timestral看漲"
            }
        ]
        self.mgr.save_predictions_batch(records)
        snap = self.mgr.get_latest_candidate_snapshot("2330.TW")
        self.assertIsNotNone(snap)
        self.assertEqual(snap["composite_score"], 0.0)

    def test_get_latest_candidate_snapshot_does_not_invent_missing_score(self):
        """驗證缺少正式綜合評分時保持缺失，不產生 50 分基準合成分數"""
        ts = "2026-10-08T10:00:00"
        self.mgr.save_predictions_batch([{
            "index_name": "台灣50",
            "model_name": "Timestral",
            "strategy_type": "Timestral",
            "ticker": "2330.TW",
            "current_price": 1000.0,
            "potential": 5.0,
            "timestamp": ts,
            "tags": "Timestral看漲"
        }])

        snap = self.mgr.get_latest_candidate_snapshot("2330.TW")

        self.assertIsNotNone(snap)
        self.assertIsNone(snap["composite_score"])
        self.assertIsNone(snap["score"])

    def test_get_resonance_candidates_excludes_defense_and_stale_history(self):
        """驗證 get_resonance_candidates 以最新快照為準，排除轉為防守的標的，且絕不回溯選取舊的看漲記錄"""
        records = [
            # STALE 標的：昨天為共振推薦，今天最新批次轉為防守
            {
                "index_name": "台灣50",
                "model_name": "多維共振",
                "strategy_type": "多維共振",
                "ticker": "STALE",
                "current_price": 100.0,
                "potential": 10.0,
                "timestamp": "2026-10-07T10:00:00",
                "tags": "🏆三重共振 | 土洋合買"
            },
            {
                "index_name": "台灣50",
                "model_name": "多維共振",
                "strategy_type": "多維共振",
                "ticker": "STALE",
                "current_price": 90.0,
                "potential": -10.0,
                "timestamp": "2026-10-08T10:00:00",
                "tags": "🏆三重共振 | 🔻防守"
            },
            # 正向標的：今日持續共振
            {
                "index_name": "台灣50",
                "model_name": "多維共振",
                "strategy_type": "多維共振",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "potential": 5.0,
                "timestamp": "2026-10-08T10:00:00",
                "tags": "👑四重共振 | 土洋合買"
            }
        ]
        self.mgr.save_predictions_batch(records)
        cands = self.mgr.get_resonance_candidates()
        tickers = [c["ticker"] for c in cands]
        self.assertIn("2330.TW", tickers)
        self.assertNotIn("STALE", tickers, "轉為防守的 STALE 標的不應入榜，且不應回溯取得前一天的共振記錄")

    def test_get_resonance_candidates_multiple_strategy_rows_in_batch(self):
        """驗證當最新批次中包含同一標的之非共振策略列 (如季線支撐、Timestral) 與共振列時，共振篩選優先於排序，不會漏失標的"""
        ts = "2026-10-08T12:00:00"
        records = [
            {
                "index_name": "台灣50",
                "model_name": "季線支撐",
                "strategy_type": "季線支撐",
                "ticker": "2454.TW",
                "current_price": 1200.0,
                "potential": None,
                "timestamp": ts,
                "tags": "季線支撐買點"
            },
            {
                "index_name": "台灣50",
                "model_name": "Timestral",
                "strategy_type": "Timestral",
                "ticker": "2454.TW",
                "current_price": 1200.0,
                "potential": 6.0,
                "timestamp": ts,
                "tags": "Timestral看漲"
            },
            {
                "index_name": "台灣50",
                "model_name": "多維共振",
                "strategy_type": "多維共振",
                "ticker": "2454.TW",
                "current_price": 1200.0,
                "potential": 6.5,
                "timestamp": ts,
                "tags": "🏆三重共振 | 土洋合買"
            }
        ]
        self.mgr.save_predictions_batch(records)
        cands = self.mgr.get_resonance_candidates()
        tickers = [c["ticker"] for c in cands]
        self.assertIn("2454.TW", tickers)
        matched = next(c for c in cands if c["ticker"] == "2454.TW")
        self.assertEqual(matched["potential"], 6.5)

    def test_get_resonance_candidates_scoped_by_index(self):
        """驗證當提供 index_name 時，即使同一時間戳其他指數存在相同標的之記錄，也不會跨指數混雜"""
        ts = "2026-10-08T15:00:00"
        records = [
            {
                "index_name": "台灣50",
                "model_name": "多維共振",
                "strategy_type": "多維共振",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "potential": 5.0,
                "timestamp": ts,
                "tags": "🏆三重共振"
            },
            {
                "index_name": "台灣中型100",
                "model_name": "多維共振",
                "strategy_type": "多維共振",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "potential": 9.9,
                "timestamp": ts,
                "tags": "🏆三重共振"
            }
        ]
        self.mgr.save_predictions_batch(records)
        cands_tw50 = self.mgr.get_resonance_candidates(index_name="台灣50")
        self.assertEqual(len(cands_tw50), 1)
        self.assertEqual(cands_tw50[0]["index_name"], "台灣50")
        self.assertEqual(cands_tw50[0]["potential"], 5.0)

        cands_tw100 = self.mgr.get_resonance_candidates(index_name="台灣中型100")
        self.assertEqual(len(cands_tw100), 1)
        self.assertEqual(cands_tw100[0]["index_name"], "台灣中型100")
        self.assertEqual(cands_tw100[0]["potential"], 9.9)

    def test_get_latest_candidate_snapshot_excludes_test_and_debug_indices(self):
        """驗證當同一時間戳存在測試/偵錯指數記錄時，get_latest_candidate_snapshot 不會將其併入快照中"""
        ts = "2026-10-08T18:00:00"
        records = [
            # 生產環境記錄
            {
                "index_name": "台灣50",
                "model_name": "Timestral",
                "strategy_type": "Timestral",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "potential": 4.5,
                "timestamp": ts,
                "tags": "PROD_TAG"
            },
            # 測試/偵錯記錄 (同時間戳)
            {
                "index_name": "DEBUG_INDEX_TEST",
                "model_name": "TimesFM",
                "strategy_type": "TimesFM預測",
                "ticker": "2330.TW",
                "current_price": 9999.0,
                "potential": -99.0,
                "timestamp": ts,
                "tags": "DEBUG_TAG"
            }
        ]
        self.mgr.save_predictions_batch(records)
        snap = self.mgr.get_latest_candidate_snapshot("2330.TW")
        self.assertIsNotNone(snap)
        self.assertEqual(snap["current_price"], 1000.0)
        self.assertEqual(snap["timestral_potential"], 4.5)
        self.assertIsNone(snap["timesfm_potential"])
        self.assertIn("PROD_TAG", snap["tags"])
        self.assertNotIn("DEBUG_TAG", snap["tags"])

    def test_get_resonance_candidates_with_null_tags(self):
        """驗證當最新批次中 model_name 為多維共振但 tags 為 NULL 時，不會因 SQL NULL 運算漏失標的"""
        ts = "2026-10-08T20:00:00"
        records = [
            {
                "index_name": "台灣50",
                "model_name": "多維共振",
                "strategy_type": "多維共振",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "potential": 6.0,
                "timestamp": ts,
                "tags": None  # NULL tags
            }
        ]
        self.mgr.save_predictions_batch(records)
        cands = self.mgr.get_resonance_candidates()
        tickers = [c["ticker"] for c in cands]
        self.assertIn("2330.TW", tickers)

    def test_company_profile_duckdb_caching(self):
        """驗證 DuckDB 支援公司基本面與即時新聞持久化快取，且支援代碼/別名雙向匹配"""
        profile_data = {
            "ticker": "2371.TW",
            "raw_code": "2371",
            "name": "大同",
            "registered_name": "大同股份有限公司",
            "unified_id": "11026506",
            "capital": "1000.00 億元",
            "industry": "綜合產業",
            "chairman": "張_華",
            "business_summary": "重電設備、家電及系統整合",
            "recent_news": [{"title": "大同得標新案", "date": "2026-10-15"}],
            "source": "2md"
        }
        # 1. 寫入 DuckDB
        saved = self.mgr.save_company_profile("2371.TW", profile_data)
        self.assertTrue(saved)

        # 2. 透過完整代號 (2371.TW) 命中
        res1 = self.mgr.get_company_profile("2371.TW")
        self.assertIsNotNone(res1)
        self.assertEqual(res1["name"], "大同")
        self.assertEqual(res1["unified_id"], "11026506")

        # 3. 透過純代號 (2371) 命中
        res2 = self.mgr.get_company_profile("2371")
        self.assertIsNotNone(res2)
        self.assertEqual(res2["chairman"], "張_華")

        # 4. 透過公司俗稱 (大同) 命中
        res3 = self.mgr.get_company_profile("大同")
        self.assertIsNotNone(res3)
        self.assertEqual(res3["ticker"], "2371.TW")

    def test_cross_market_company_profile_isolation(self):
        """驗證實體 DuckDB 在跨市場代碼相同 (6770.TW vs 6770.T) 時完全隔離不互相污染"""
        tw_profile = {
            "ticker": "6770.TW",
            "raw_code": "6770",
            "name": "力積電",
            "industry": "半導體業",
            "chairman": "黃崇仁",
            "source": "tw_test"
        }
        jp_profile = {
            "ticker": "6770.T",
            "raw_code": "6770.T",
            "name": "ALPS ALPINE CO LTD",
            "industry": "Electronic Components",
            "chairman": "Hideo Izumi",
            "source": "jp_test"
        }

        self.mgr.save_company_profile("6770.TW", tw_profile)
        self.mgr.save_company_profile("6770.T", jp_profile)

        # 1. 查 6770 (純代號) 必須且僅能命中台股力積電
        res_pure = self.mgr.get_company_profile("6770")
        self.assertIsNotNone(res_pure)
        self.assertEqual(res_pure["name"], "力積電")
        self.assertEqual(res_pure["ticker"], "6770.TW")

        # 2. 查 6770.TW 必須命中文力積電
        res_tw = self.mgr.get_company_profile("6770.TW")
        self.assertIsNotNone(res_tw)
        self.assertEqual(res_tw["name"], "力積電")

        # 3. 查 6770.T 必須命中日股 ALPS ALPINE，絕不可返回力積電
        res_jp = self.mgr.get_company_profile("6770.T")
        self.assertIsNotNone(res_jp)
        self.assertEqual(res_jp["name"], "ALPS ALPINE CO LTD")
        self.assertNotEqual(res_jp["name"], "力積電")

        # 4. 查大小寫不同的 alps alpine 亦可正常命中日股
        res_jp_lower = self.mgr.get_company_profile("alps alpine co ltd")
        self.assertIsNotNone(res_jp_lower)
        self.assertEqual(res_jp_lower["ticker"], "6770.T")

    def test_foreign_stock_institutional_flow_returns_empty(self):
        """驗證非台股代碼 (如日股 6770.T, 美股 AAPL) 絕不命中台股 (力積電 6770) 的法人時序、券商分點與摘要"""
        # 寫入力積電 (6770.TW) 的法人籌碼、券商分點與日 K
        inst_records = [{
            "date": "2026-11-01",
            "ticker": "6770.TW",
            "raw_code": "6770",
            "name": "力積電",
            "foreign_net": 1200,
            "trust_net": 500,
            "dealer_net": 100,
            "total_net": 1800,
            "foreign_ratio": 15.2,
            "total_shares": 1000000,
            "foreign_shares": 152000,
            "market": "TWSE",
            "created_at": "2026-11-01 18:00:00"
        }]
        self.mgr.save_institutional_flows_batch(inst_records)

        broker_records = [{
            "date": "2026-11-01",
            "ticker": "6770.TW",
            "raw_code": "6770",
            "broker_name": "台灣摩根士丹利",
            "broker_id": "1470",
            "buy_vol": 800,
            "sell_vol": 100,
            "net_vol": 700,
            "pct": 12.5,
            "rank": 1,
            "side": "buy",
            "created_at": "2026-11-01 18:00:00"
        }]
        self.mgr.save_broker_trades_batch(broker_records)

        bars_records = [{
            "date": "2026-11-01",
            "ticker": "6770.TW",
            "raw_code": "6770",
            "name": "力積電",
            "open": 24.5,
            "high": 25.2,
            "low": 24.3,
            "close": 25.0,
            "volume": 15000000,
            "trade_value": 375000000.0,
            "transaction": 5000
        }]
        self.mgr.save_daily_bars_batch(bars_records)

        # 1. 驗證台股 6770.TW 與 6770 可正常查詢
        df_inst_tw = self.mgr.get_institutional_flow_for_ticker("6770.TW")
        self.assertFalse(df_inst_tw.empty)
        self.assertEqual(df_inst_tw.iloc[0]["name"], "力積電")

        df_broker_tw = self.mgr.get_broker_trades_for_ticker("6770.TW")
        self.assertFalse(df_broker_tw.empty)
        self.assertEqual(df_broker_tw.iloc[0]["broker_name"], "台灣摩根士丹利")

        summary_tw = self.mgr.get_broker_top_summary("6770.TW")
        self.assertTrue(len(summary_tw.get("top_buyers", [])) > 0 or len(summary_tw.get("buy_top", [])) > 0)

        # 2. 驗證日股 6770.T 絕不命中力積電的法人資料與券商分點
        df_inst_jp = self.mgr.get_institutional_flow_for_ticker("6770.T")
        self.assertTrue(df_inst_jp.empty, f"非台股 6770.T 不應返回台股法人時序，但得到: {df_inst_jp}")

        df_broker_jp = self.mgr.get_broker_trades_for_ticker("6770.T")
        self.assertTrue(df_broker_jp.empty, f"非台股 6770.T 不應返回台股券商分點，但得到: {df_broker_jp}")

        summary_jp = self.mgr.get_broker_top_summary("6770.T")
        self.assertEqual(summary_jp.get("top_buyers", []), [])
        self.assertEqual(summary_jp.get("top_sellers", []), [])
        self.assertEqual(summary_jp.get("buy_top", []), [])
        self.assertEqual(summary_jp.get("sell_top", []), [])

        inst_summary_jp = self.mgr.get_institutional_flow_summary("6770.T")
        self.assertEqual(inst_summary_jp, {})

        bars_jp = self.mgr.get_daily_bars_for_ticker("6770.T")
        self.assertTrue(bars_jp.empty, f"非台股 6770.T 不應透過 raw_code 截斷比對命中 6770.TW 的日 K，但得到: {bars_jp}")

        # 3. 驗證美股 AAPL 與港股 0700.HK 同樣回傳空
        self.assertTrue(self.mgr.get_institutional_flow_for_ticker("AAPL").empty)
        self.assertTrue(self.mgr.get_broker_trades_for_ticker("AAPL").empty)
        self.assertEqual(self.mgr.get_broker_top_summary("AAPL")["top_buyers"], [])
        self.assertEqual(self.mgr.get_institutional_flow_summary("AAPL"), {})

        self.assertTrue(self.mgr.get_institutional_flow_for_ticker("0700.HK").empty)
        self.assertTrue(self.mgr.get_broker_trades_for_ticker("0700.HK").empty)

    def test_company_tender_duckdb_alias_resolution(self):
        """驗證 DuckDB 標案情報支援 2371.TW、2371 與名稱大同交叉命中快取"""
        tender_data = {
            "ticker": "2371.TW",
            "raw_code": "2371",
            "name": "大同股份有限公司",
            "tax_id": "11026506",
            "wins": 3350,
            "participations": 5657,
            "win_rate_pct": 59.2,
            "known_award_total": 111200000000,
            "web_url": "https://tobid.tw/?vendor=11026506"
        }
        saved = self.mgr.save_company_tender("2371.TW", tender_data)
        self.assertTrue(saved)

        # 透過 2371.TW 命中
        t1 = self.mgr.get_company_tender("2371.TW")
        self.assertIsNotNone(t1)
        self.assertEqual(t1["wins"], 3350)

        # 透過 2371 命中
        t2 = self.mgr.get_company_tender("2371")
        self.assertIsNotNone(t2)
        self.assertEqual(t2["wins"], 3350)

        # 透過統編命中
        t3 = self.mgr.get_company_tender("11026506")
        self.assertIsNotNone(t3)
        self.assertEqual(t3["wins"], 3350)

    def test_company_network_duckdb_alias_resolution(self):
        """驗證 DuckDB 企業網絡支援代碼與統編跨維度檢索"""
        net_data = {
            "ticker": "2371.TW",
            "raw_code": "2371",
            "name": "大同股份有限公司",
            "unified_id": "11026506",
            "capital": 100000000000.0,
            "representative": "張_華",
            "relationships": {"downstream": [{"name": "福華電子", "code": "8085"}]}
        }
        saved = self.mgr.save_company_network("2371.TW", net_data)
        self.assertTrue(saved)

        n1 = self.mgr.get_company_network("2371.TW")
        self.assertIsNotNone(n1)
        self.assertEqual(n1["unified_id"], "11026506")

        n2 = self.mgr.get_company_network("2371")
        self.assertIsNotNone(n2)
        self.assertEqual(n2["representative"], "張_華")

    def test_timestral_predictions_and_dual_model_consensus(self):
        """驗證 Timestral 預測儲存、查詢與雙大模型共振旗標"""
        ts = "2026-10-16T12:00:00"
        records = [
            {
                "index_name": "台灣50",
                "model_name": "Timestral",
                "strategy_type": "Timestral預測",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "predicted_price": 1035.0,
                "potential": 3.5,
                "timestral_predicted_price": 1035.0,
                "timestral_potential": 3.5,
                "timestral_p10": 980.0,
                "timestral_p90": 1060.0,
                "timestamp": ts,
                "tags": "Timestral強 | 高風報比"
            },
            {
                "index_name": "台灣50",
                "model_name": "多維共振",
                "strategy_type": "多維共振",
                "ticker": "2330.TW",
                "current_price": 1000.0,
                "predicted_price": 1040.0,
                "potential": 4.0,
                "timestral_predicted_price": 1035.0,
                "timestral_potential": 3.5,
                "timesfm_predicted_price": 1045.0,
                "timesfm_potential": 4.5,
                "dual_model_consensus": True,
                "timestamp": ts,
                "tags": "🏆多維共振 | 雙大模型共振"
            }
        ]
        saved = self.mgr.save_predictions_batch(records)
        self.assertEqual(saved, 2)

        # 驗證 Timestral top bullish 查詢
        bullish = self.mgr.get_timestral_top_bullish("台灣50", limit=5)
        self.assertTrue(any(r["ticker"] == "2330.TW" for r in bullish))

        # 驗證多維共振查詢命中 dual_model_consensus
        resonance = self.mgr.get_resonance_candidates("台灣50", limit=5)
        self.assertTrue(any(r["ticker"] == "2330.TW" for r in resonance))

        # 驗證 candidate snapshot 能合併 Timestral 欄位
        snap = self.mgr.get_latest_candidate_snapshot("2330.TW")
        self.assertIsNotNone(snap)
        self.assertEqual(snap["timestral_potential"], 3.5)
        self.assertEqual(snap["timestral_predicted_price"], 1035.0)
        self.assertTrue(snap["dual_model_consensus"])

    def test_get_ticker_history_deduplication(self):
        # 寫入同一天但不同批次（例如 台灣50 在 13:59:33 與 台灣中型100 在 13:59:48）的重複資料
        records = [
            # 13:59:33 (台灣50)
            {
                "index_name": "台灣50",
                "model_name": "TimesFM",
                "strategy_type": "TimesFM預測",
                "ticker": "2360.TW",
                "current_price": 2025.0,
                "predicted_price": 2038.8,
                "potential": 1.68,
                "timestamp": "2026-10-16T13:59:33.504356+08:00"
            },
            {
                "index_name": "台灣50",
                "model_name": "Timestral",
                "strategy_type": "Timestral預測",
                "ticker": "2360.TW",
                "current_price": 2025.0,
                "predicted_price": 2049.3,
                "potential": 2.21,
                "timestamp": "2026-10-16T13:59:33.504356+08:00"
            },
            # 13:59:48 (台灣中型100) - 重複跑
            {
                "index_name": "台灣中型100",
                "model_name": "TimesFM",
                "strategy_type": "TimesFM預測",
                "ticker": "2360.TW",
                "current_price": 2025.0,
                "predicted_price": 2038.8,
                "potential": 1.68,
                "timestamp": "2026-10-16T13:59:48.341102+08:00"
            },
            {
                "index_name": "台灣中型100",
                "model_name": "Timestral",
                "strategy_type": "Timestral預測",
                "ticker": "2360.TW",
                "current_price": 2025.0,
                "predicted_price": 2049.3,
                "potential": 2.21,
                "timestamp": "2026-10-16T13:59:48.341102+08:00"
            },
            # 前一天 2026-10-15 的正常歷史資料
            {
                "index_name": "台灣50",
                "model_name": "TimesFM",
                "strategy_type": "TimesFM預測",
                "ticker": "2360.TW",
                "current_price": 2000.0,
                "predicted_price": 2020.0,
                "potential": 1.0,
                "timestamp": "2026-10-15T14:00:00.000000+08:00"
            }
        ]
        self.mgr.save_predictions_batch(records)

        history = self.mgr.get_ticker_history("2360.TW", limit=10)
        # 預期：2026-10-16 僅保留 1 筆 TimesFM 與 1 筆 Timestral，不可有 4 筆；加上 10-15 的 1 筆，共 3 筆
        self.assertEqual(len(history), 3, f"歷史紀錄應依日期與模型去重，實際取得 {len(history)} 筆")
        
        # 且 2026-10-16 的記錄若台灣50存在，優先保留台灣50歸屬
        oct16_records = [r for r in history if r["timestamp"].startswith("2026-10-16")]
        self.assertEqual(len(oct16_records), 2)
        models_oct16 = {r["model_name"] for r in oct16_records}
        self.assertEqual(models_oct16, {"TimesFM", "Timestral"})
        for r in oct16_records:
            self.assertEqual(r["index_name"], "台灣50")

    def test_get_ticker_history_recalculates_t1_potential(self):
        # 測試舊紀錄若 potential 為 T+5 (9.74%)，但 predicted_price 為 136.44，current_price 為 132.74
        # get_ticker_history 自動校正 potential 為 ((136.44 - 132.74) / 132.74) * 100 = 2.79%
        record = {
            "index_name": "台灣50",
            "model_name": "TimesFM",
            "strategy_type": "TimesFM預測",
            "ticker": "9999.TW",
            "current_price": 132.74,
            "predicted_price": 136.44,
            "potential": 9.74,  # 舊版 T+5 偏離值
            "timesfm_predicted_price": 136.44,
            "timesfm_potential": 9.74,
            "timestamp": "2026-10-20T14:00:00.000000+08:00"
        }
        self.mgr.save_predictions_batch([record])
        history = self.mgr.get_ticker_history("9999.TW", limit=5)
        self.assertEqual(len(history), 1)
        r = history[0]
        self.assertEqual(r["potential"], 2.79)
        self.assertEqual(r["timesfm_potential"], 2.79)

    def test_ma_pullback_queries_do_not_misclassify_other_technical_strategies(self):
        """驗證季線支撐查詢不誤判其他技術策略，且不改寫無關策略的買點標籤"""
        self.mgr.save_predictions_batch([
            {
                "index_name": "台灣50",
                "model_name": "突破策略",
                "strategy_type": "突破策略",
                "ticker": "2330.TW",
                "current_price": 980.0,
                "predicted_price": None,
                "ma60": 960.0,
                "pullback_type": None,
                "timestamp": "2026-10-01T08:00:00+08:00",
                "tags": "突破買點 | 土洋合買",
            },
            {
                "index_name": "台灣50",
                "model_name": "季線支撐",
                "strategy_type": "季線支撐",
                "ticker": "2317.TW",
                "current_price": 200.0,
                "predicted_price": None,
                "ma60": 195.0,
                "pullback_type": None,
                "timestamp": "2026-10-10T08:00:00+08:00",
                "tags": "季線支撐買點",
            },
        ])

        latest_other = self.mgr.get_latest_predictions(model_name="突破策略", batch_only=False)
        self.assertEqual(len(latest_other["records"]), 1)
        self.assertEqual(latest_other["records"][0]["model_name"], "突破策略")
        self.assertEqual(latest_other["records"][0]["tags"], "突破買點 | 土洋合買")

        cands = self.mgr.get_ma_pullback_candidates()
        cand_tks = {c["ticker"] for c in cands}
        self.assertEqual(cand_tks, {"2317.TW"})

    def test_legacy_duckdb_migration_adds_multi_sleeve_columns_and_tables(self):
        """驗證舊版 28 欄 backtest_runs 且缺少新表的 DuckDB 會觸發安全遷移且具冪等性"""
        legacy_db = "test/scratch/test_legacy_multi_sleeve_migration.duckdb"
        partial_db = "test/scratch/test_partial_backtest_runs_probe.duckdb"
        for path in (legacy_db, partial_db):
            if os.path.exists(path):
                os.remove(path)
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(path)

        legacy_backtest_runs_ddl = """
            CREATE TABLE backtest_runs (
                run_id VARCHAR PRIMARY KEY,
                parent_run_id VARCHAR,
                sweep_id VARCHAR,
                fold_id VARCHAR,
                trial_id VARCHAR,
                market VARCHAR NOT NULL,
                currency VARCHAR NOT NULL,
                strategy_name VARCHAR NOT NULL,
                run_type VARCHAR NOT NULL,
                report_tier VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                vintage_id VARCHAR,
                data_snapshot_sha256 VARCHAR NOT NULL,
                code_version VARCHAR NOT NULL,
                cost_schedule_version VARCHAR NOT NULL,
                no_pretraining_contamination BOOLEAN NOT NULL,
                no_oos_parameter_selection BOOLEAN NOT NULL,
                no_survivorship_bias BOOLEAN NOT NULL,
                no_lookahead_verified BOOLEAN NOT NULL,
                trials_tested INTEGER NOT NULL DEFAULT 1,
                capacity_basis VARCHAR,
                risk_free_basis VARCHAR,
                config_sha256 VARCHAR NOT NULL,
                config_json VARCHAR NOT NULL,
                summary_json VARCHAR NOT NULL,
                equity_curve_json VARCHAR,
                trades_json VARCHAR,
                created_at TIMESTAMPTZ NOT NULL
            );
        """

        try:
            # 先建立完整舊版表結構，再將 backtest_runs 降為舊版 28 欄並移除兩張新表
            DuckDBManager(db_path=legacy_db)
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(legacy_db)
            with duckdb.connect(legacy_db, read_only=False) as con:
                con.execute("DROP TABLE paper_sleeve_signal_history;")
                con.execute("DROP TABLE paper_allocator_state;")
                con.execute("DROP TABLE backtest_runs;")
                con.execute(legacy_backtest_runs_ddl)
                con.execute(
                    """
                    INSERT INTO backtest_runs VALUES (
                        'legacy-run-1', NULL, NULL, NULL, NULL,
                        'TW', 'TWD', 'ma_pullback', 'single', 'exploratory', 'completed',
                        NULL, 'snap-sha', 'v1', 'cost-v1',
                        TRUE, TRUE, FALSE, TRUE, 1,
                        'open_volume', 'taiwan_1y', 'cfg-sha', '{}', '{}',
                        NULL, NULL, TIMESTAMPTZ '2026-01-01 00:00:00+00'
                    )
                    """
                )

            # 即使新表存在但 backtest_runs 缺 3 個 JSON 欄，欄位探針仍應判定未就緒
            DuckDBManager(db_path=partial_db)
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(partial_db)
            with duckdb.connect(partial_db, read_only=False) as con:
                con.execute("DROP TABLE backtest_runs;")
                con.execute(legacy_backtest_runs_ddl)

            partial_probe_mgr = DuckDBManager(db_path=partial_db, init_schema=False)
            self.assertFalse(partial_probe_mgr._schema_ready_read_only())

            pre_mgr = DuckDBManager(db_path=legacy_db, init_schema=False)
            self.assertFalse(pre_mgr._schema_ready_read_only())

            migrated_mgr = DuckDBManager(db_path=legacy_db)
            self.assertTrue(migrated_mgr._schema_ready_read_only())

            # 驗證即使重跑完整 _init_schema() 亦具冪等性
            with patch.object(migrated_mgr, "_schema_ready_read_only", return_value=False):
                self.assertTrue(migrated_mgr._init_schema())
            self.assertTrue(migrated_mgr._schema_ready_read_only())

            with duckdb.connect(legacy_db, read_only=True) as con:
                tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
                self.assertIn("paper_sleeve_signal_history", tables)
                self.assertIn("paper_allocator_state", tables)

                bt_cols = [row[1] for row in con.execute("PRAGMA table_info('backtest_runs')").fetchall()]
                self.assertEqual(len(bt_cols), 31)
                self.assertIn("regime_history_json", bt_cols)
                self.assertIn("sleeve_weights_history_json", bt_cols)
                self.assertIn("sleeve_attribution_json", bt_cols)

                signal_cols = [
                    row[1] for row in con.execute("PRAGMA table_info('paper_sleeve_signal_history')").fetchall()
                ]
                self.assertEqual(
                    signal_cols,
                    [
                        "account_id",
                        "decision_session",
                        "sleeve_id",
                        "sleeve_type",
                        "config_sha256",
                        "scores_json",
                        "is_contaminated",
                        "recorded_at",
                    ],
                )

                state_cols = [
                    row[1] for row in con.execute("PRAGMA table_info('paper_allocator_state')").fetchall()
                ]
                self.assertEqual(
                    state_cols,
                    [
                        "account_id",
                        "config_sha256",
                        "prev_sleeve_weights_json",
                        "current_sleeve_weights_json",
                        "last_decision_session",
                        "updated_at",
                    ],
                )

                migrated_row = con.execute(
                    "SELECT run_id, regime_history_json, sleeve_weights_history_json, sleeve_attribution_json "
                    "FROM backtest_runs WHERE run_id = 'legacy-run-1'"
                ).fetchone()
                self.assertEqual(migrated_row, ("legacy-run-1", None, None, None))
        finally:
            for path in (legacy_db, partial_db):
                DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(path)
                if os.path.exists(path):
                    os.remove(path)

    @staticmethod
    def _make_factor_research_row(
        run_id: str = "fr-run-1",
        *,
        research_family_id: str = "fam-momentum-v1",
        family_correction_version: int = 1,
        market: str = "US",
        trials_tested: int = 2,
        family_trials_tested: int = 2,
        run_pvalues=None,
        created_at: str = "2026-10-01T12:00:00Z",
    ):
        return {
            "run_id": run_id,
            "research_family_id": research_family_id,
            "family_correction_version": family_correction_version,
            "market": market,
            "start_date": "2024-01-02",
            "end_date": "2025-12-31",
            "config_sha256": "cfg-sha-001",
            "data_snapshot_sha256": "snap-sha-001",
            "report_tier": "exploratory_survivorship_biased_replay",
            "no_survivorship_bias": False,
            "no_lookahead_verified": False,
            "no_oos_parameter_selection": False,
            "neutralization_mode": "sector_beta",
            "sector_classification_vintage": "current_static_snapshot",
            "source_tiers": {"bars": "exploratory_yfinance", "sector": "current_static_snapshot"},
            "trials_tested": trials_tested,
            "family_trials_tested": family_trials_tested,
            "run_pvalues": [0.012, 0.24] if run_pvalues is None else run_pvalues,
            "factors": ["momentum_20d", "low_vol_60d"],
            "horizons": [5, 20],
            "summary": {
                "ic_by_regime": {"bull": {"momentum_20d": {"5": {"mean_ic": 0.045}}}},
                "bh_fdr_rejected": 1,
            },
            "ic_series": {"momentum_20d": {"5": [{"date": "2024-01-05", "ic": 0.05}]}},
            "quantile_stats": {"momentum_20d": {"5": {"spread_ann": 0.12}}},
            "decay_stats": {"rolling_60d_decay_windows": []},
            "correlation_matrix": {"factors": ["momentum_20d", "low_vol_60d"], "matrix": [[1.0, -0.15], [-0.15, 1.0]]},
            "created_at": created_at,
        }

    def test_factor_research_runs_schema_and_legacy_migration(self):
        """驗證 factor_research_runs 26 欄結構及對缺少該表的舊版 DuckDB 之自動遷移與冪等性"""
        legacy_db = "test/scratch/test_legacy_factor_research_migration.duckdb"
        if os.path.exists(legacy_db):
            os.remove(legacy_db)
        DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(legacy_db)

        try:
            DuckDBManager(db_path=legacy_db)
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(legacy_db)
            with duckdb.connect(legacy_db, read_only=False) as con:
                con.execute("DROP TABLE factor_research_runs;")

            pre_mgr = DuckDBManager(db_path=legacy_db, init_schema=False)
            self.assertFalse(pre_mgr._schema_ready_read_only())

            migrated_mgr = DuckDBManager(db_path=legacy_db)
            self.assertTrue(migrated_mgr._schema_ready_read_only())

            with patch.object(migrated_mgr, "_schema_ready_read_only", return_value=False):
                self.assertTrue(migrated_mgr._init_schema())
            self.assertTrue(migrated_mgr._schema_ready_read_only())

            with duckdb.connect(legacy_db, read_only=True) as con:
                cols = [row[1] for row in con.execute("PRAGMA table_info('factor_research_runs')").fetchall()]
                self.assertEqual(
                    cols,
                    [
                        "run_id",
                        "research_family_id",
                        "family_correction_version",
                        "market",
                        "start_date",
                        "end_date",
                        "config_sha256",
                        "data_snapshot_sha256",
                        "report_tier",
                        "no_survivorship_bias",
                        "no_lookahead_verified",
                        "no_oos_parameter_selection",
                        "neutralization_mode",
                        "sector_classification_vintage",
                        "source_tiers_json",
                        "trials_tested",
                        "family_trials_tested",
                        "run_pvalues_json",
                        "factors_json",
                        "horizons_json",
                        "summary_json",
                        "ic_series_json",
                        "quantile_stats_json",
                        "decay_stats_json",
                        "correlation_matrix_json",
                        "created_at",
                    ],
                )
        finally:
            DuckDBManager._SCHEMA_INITIALIZED_PATHS.discard(legacy_db)
            if os.path.exists(legacy_db):
                os.remove(legacy_db)

    def test_save_factor_research_run_rejects_nan_and_inf_strictly(self):
        """驗證 save_factor_research_run 嚴格執行 allow_nan=False，拒絕 NaN/Infinity（含預序列化字串）"""
        bad_nan = self._make_factor_research_row("bad-nan")
        bad_nan["summary"] = {"mean_ic": float("nan")}
        with self.assertRaises(ValueError):
            self.mgr.save_factor_research_run(bad_nan)
        self.assertIsNone(self.mgr.get_factor_research_run("bad-nan"))

        bad_inf = self._make_factor_research_row("bad-inf")
        bad_inf["ic_series"] = {"momentum_20d": [float("inf")]}
        with self.assertRaises(ValueError):
            self.mgr.save_factor_research_run(bad_inf)
        self.assertIsNone(self.mgr.get_factor_research_run("bad-inf"))

        bad_str = self._make_factor_research_row("bad-str")
        bad_str["summary_json"] = '{"mean_ic": NaN}'
        with self.assertRaises(ValueError):
            self.mgr.save_factor_research_run(bad_str)
        self.assertIsNone(self.mgr.get_factor_research_run("bad-str"))

    def test_factor_research_run_save_get_list_and_family_pvalues(self):
        """驗證 save/get/list（list 排除 ic_series）與同家族跨執行 p-value 累積不重複計數"""
        run1 = self._make_factor_research_row(
            "fr-run-1",
            research_family_id="fam-alpha",
            family_correction_version=1,
            market="TW",
            trials_tested=2,
            family_trials_tested=2,
            run_pvalues=[0.01, 0.25],
            created_at="2026-10-01T10:00:00Z",
        )
        run2 = self._make_factor_research_row(
            "fr-run-2",
            research_family_id="fam-alpha",
            family_correction_version=2,
            market="TW",
            trials_tested=1,
            family_trials_tested=3,
            run_pvalues=[0.03],
            created_at="2026-10-02T10:00:00Z",
        )
        run3 = self._make_factor_research_row(
            "fr-run-3",
            research_family_id="fam-other",
            family_correction_version=1,
            market="US",
            trials_tested=1,
            family_trials_tested=1,
            run_pvalues=[0.42],
            created_at="2026-10-03T10:00:00Z",
        )

        self.mgr.save_factor_research_run(run1)
        self.mgr.save_factor_research_run(run2)
        self.mgr.save_factor_research_run(run3)

        # 單筆查詢 (read_only=True) 包含完整欄位與 ic_series 及最新家族版本旗標
        got1 = self.mgr.get_factor_research_run("fr-run-1")
        self.assertIsNotNone(got1)
        self.assertEqual(got1["run_id"], "fr-run-1")
        self.assertEqual(got1["market"], "TW")
        self.assertEqual(got1["start_date"], "2024-01-02")
        self.assertEqual(got1["end_date"], "2025-12-31")
        self.assertFalse(got1["no_lookahead_verified"])
        self.assertFalse(got1["no_oos_parameter_selection"])
        self.assertEqual(got1["run_pvalues"], [0.01, 0.25])
        self.assertEqual(got1["source_tiers"]["bars"], "exploratory_yfinance")
        self.assertIn("momentum_20d", got1["ic_series"])
        self.assertEqual(got1["latest_family_correction_version"], 2)
        self.assertFalse(got1["family_correction_is_latest"])

        got2 = self.mgr.get_factor_research_run("fr-run-2")
        self.assertIsNotNone(got2)
        self.assertEqual(got2["latest_family_correction_version"], 2)
        self.assertTrue(got2["family_correction_is_latest"])
        self.assertIsNone(self.mgr.get_factor_research_run("nonexistent-run"))
        self.assertIsNone(self.mgr.get_factor_research_run("  "))

        # 清單查詢排除大型 ic_series_json blob 並支援過濾與分頁
        tw_list = self.mgr.list_factor_research_runs(market="tw", limit=10, offset=0)
        self.assertEqual([r["run_id"] for r in tw_list], ["fr-run-2", "fr-run-1"])
        for item in tw_list:
            self.assertNotIn("ic_series", item)
            self.assertNotIn("ic_series_json", item)
            self.assertIn("summary", item)

        fam_page = self.mgr.list_factor_research_runs(
            research_family_id="fam-alpha", limit=1, offset=1
        )
        self.assertEqual([r["run_id"] for r in fam_page], ["fr-run-1"])

        # 跨執行同家族 p-value 查詢按時間順序回傳各自原始 p-value，避免重複計數
        fam_pvals = self.mgr.get_family_run_pvalues("fam-alpha")
        self.assertEqual(
            fam_pvals,
            [
                {"run_id": "fr-run-1", "family_correction_version": 1, "run_pvalues": [0.01, 0.25]},
                {"run_id": "fr-run-2", "family_correction_version": 2, "run_pvalues": [0.03]},
            ],
        )
        flattened = [p for entry in fam_pvals for p in entry["run_pvalues"]]
        self.assertEqual(flattened, [0.01, 0.25, 0.03])
        self.assertEqual(self.mgr.get_family_run_pvalues("missing-fam"), [])

    def test_save_factor_research_run_with_family_fdr_atomic_versioning(self):
        """驗證 save_factor_research_run_with_family_fdr 在單一交易內原子遞增版本並重算家族多重檢定"""
        r1 = self._make_factor_research_row(
            "fr-atom-1",
            research_family_id="fam-atomic",
            family_correction_version=99,  # stale caller value must be overwritten atomically to 1
            trials_tested=2,
            family_trials_tested=2,
            run_pvalues=[
                {"trial_key": "mom|h=5", "p_value": 0.01},
                {"trial_key": "vol|h=5", "p_value": 0.40},
            ],
            created_at="2026-10-01T10:00:00Z",
        )
        r1["summary"] = {
            "status": "ok",
            "trials": {
                "mom|h=5": {"p_value": 0.01},
                "vol|h=5": {"p_value": 0.40},
            },
        }
        out1 = self.mgr.save_factor_research_run_with_family_fdr(r1)
        self.assertEqual(out1["family_correction_version"], 1)
        self.assertEqual(out1["family_trials_tested"], 2)
        self.assertEqual(out1["summary"]["family_multiple_testing"]["family_correction_version"], 1)
        self.assertEqual(out1["summary"]["family_multiple_testing"]["prior_trials_count"], 0)
        self.assertAlmostEqual(out1["summary"]["trials"]["mom|h=5"]["family_bonferroni_p_value"], 0.02, places=10)

        r2 = self._make_factor_research_row(
            "fr-atom-2",
            research_family_id="fam-atomic",
            family_correction_version=1,  # stale caller value must be overwritten atomically to 2
            trials_tested=1,
            family_trials_tested=1,
            run_pvalues=[{"trial_key": "rev|h=5", "p_value": 0.02}],
            created_at="2026-10-02T10:00:00Z",
        )
        r2["summary"] = {
            "status": "ok",
            "trials": {"rev|h=5": {"p_value": 0.02}},
        }
        out2 = self.mgr.save_factor_research_run_with_family_fdr(r2)
        self.assertEqual(out2["family_correction_version"], 2)
        self.assertEqual(out2["family_trials_tested"], 3)
        fmt2 = out2["summary"]["family_multiple_testing"]
        self.assertEqual(fmt2["prior_trials_count"], 2)
        self.assertEqual(fmt2["current_trials_count"], 1)
        self.assertAlmostEqual(fmt2["bonferroni_p_values"][0], 0.06, places=10)
        # BH-FDR for sorted [0.01, 0.02, 0.40] -> rank 2 (0.02): min(1, 0.02 * 3 / 2) = 0.03
        self.assertAlmostEqual(fmt2["bh_fdr_p_values"][0], 0.03, places=10)
        self.assertTrue(out2["summary"]["trials"]["rev|h=5"]["is_statistically_significant_fdr"])

        got1 = self.mgr.get_factor_research_run("fr-atom-1")
        got2 = self.mgr.get_factor_research_run("fr-atom-2")
        self.assertEqual(got1["latest_family_correction_version"], 2)
        self.assertFalse(got1["family_correction_is_latest"])
        self.assertEqual(got2["latest_family_correction_version"], 2)
        self.assertTrue(got2["family_correction_is_latest"])

        # list_factor_research_runs computes latest_family_correction_version over full table
        # even when WHERE or LIMIT/OFFSET excludes the latest run
        listed_v1_only = self.mgr.list_factor_research_runs(
            research_family_id="fam-atomic", limit=1, offset=1
        )
        self.assertEqual([r["run_id"] for r in listed_v1_only], ["fr-atom-1"])
        self.assertEqual(listed_v1_only[0]["latest_family_correction_version"], 2)
        self.assertFalse(listed_v1_only[0]["family_correction_is_latest"])

        # Cross-market family: filtering market="US" still sees TW v3 as latest
        r3_tw = self._make_factor_research_row(
            "fr-atom-3",
            research_family_id="fam-atomic",
            family_correction_version=1,
            market="TW",
            trials_tested=1,
            family_trials_tested=1,
            run_pvalues=[{"trial_key": "mom|h=10", "p_value": 0.15}],
            created_at="2026-10-03T10:00:00Z",
        )
        r3_tw["summary"] = {"status": "ok", "trials": {"mom|h=10": {"p_value": 0.15}}}
        self.mgr.save_factor_research_run_with_family_fdr(r3_tw)
        us_filtered = self.mgr.list_factor_research_runs(market="US", research_family_id="fam-atomic")
        self.assertEqual(len(us_filtered), 2)
        for item in us_filtered:
            self.assertEqual(item["latest_family_correction_version"], 3)
            self.assertFalse(item["family_correction_is_latest"])

        # Attempting to move an existing run_id to a different research_family_id must fail
        moved = self._make_factor_research_row(
            "fr-atom-1",
            research_family_id="fam-other-illegal",
            family_correction_version=1,
            trials_tested=1,
            family_trials_tested=1,
            run_pvalues=[{"trial_key": "mom|h=5", "p_value": 0.01}],
            created_at="2026-10-01T10:00:00Z",
        )
        moved["summary"] = {"status": "ok", "trials": {"mom|h=5": {"p_value": 0.01}}}
        with self.assertRaisesRegex(ValueError, "cannot move existing run_id to a different research_family_id"):
            self.mgr.save_factor_research_run_with_family_fdr(moved)


if __name__ == "__main__":
    unittest.main()
