# Design

## Context

`backtest/signal_engine.py` 目前的 `StrategySpec` 採 `signal_source in ("factor_composite", "foundation_model")`，`_normalize_canonical()` 會對 dataclass 呼叫 `asdict()` 序列化所有欄位，且 `backtest/paper_rebalancer.py` 以 `StrategySpec(**dict(parsed_obj))` 還原綁定。`backtest/portfolio_backtest.py` 使用 28 個位置參數寫入 `backtest_runs`，`DuckDBManager._REQUIRED_SCHEMA_TABLES` 尚未包含 `backtest_runs`，且 `_schema_ready_read_only()` 僅探測既有表與兩個舊欄位。本設計在零破壞既有雜湊、模擬盤綁定與舊資料庫遷移的前提下引入多策略袖套層。

## Goals / Non-Goals

**Goals:**
- 建立 Plan 1–3 共用的標準 `SleeveSignalResult` 契約與顯式 `to_dict()`／`from_dict()` 序列化，確保跨版本 `config_sha256` 穩定。
- 鎖定可完全重現的 PIT Regime 規則、交易日索引結算邊界、完整可行單純形投影、降倉清倉規則與模擬盤 EMA 狀態同步。
- 修正 `backtest_runs` 位置寫入與 `_schema_ready_read_only()` 遷移盲區。

**Non-Goals:**
- 不在 `strategies/registry.py`（線上即時選股策略表）混入回測 PIT 袖套；回測袖套註冊集中在 `backtest/signal_engine.py`。
- 不新增外部最佳化套件（純 Python + NumPy + DuckDB）。

## Decisions

1. **顯式嵌套 `to_dict()` / `from_dict()` 與向後相容雜湊**：
   - **選擇**：在 `_SUPPORTED_SIGNAL_SOURCES` 加入 `"multi_sleeve"`；`AlphaSleeveSpec`、`RegimeAllocatorSpec` 與 `StrategySpec` 均實作顯式 `to_dict()`／`from_dict()`（禁止依賴 `_normalize_canonical()` 對巢狀 dataclass 呼叫 `asdict()`）。`StrategySpec.to_dict()` 於 `sleeves is None`／`regime_allocator is None` 省略該鍵，並對每個袖套顯式呼叫 `sleeve.to_dict()`（其於 `neutralization_mode == "none"` 時省略該鍵）；`from_dict()` 強制轉型 `list[dict] -> tuple[AlphaSleeveSpec, ...]`、ISO 字串轉 `date`、拒絕未知鍵並容許省略之預設選填鍵。`__post_init__` 驗證 `n * min_w <= 1.0 <= n * max_w` 與 `signal_source == "multi_sleeve"` 一致性。
2. **確定性 PIT Regime 決策優先序與單一曝險權威**：
   - **選擇**：先於列層級剔除任何 `available_at IS NULL` 或無時區時間戳之無效列，再依嚴格安全優先序判定（避免缺值誤落入 `choppy_neutral` 或 `bull_low_vol`）：（1）`credit_stress`（有效 `HYG_IEF_PRICE_RATIO < MA20` 且有效 `VIX >= 22.0`，`exposure_cap = 0.35`）>（2）`high_vol_stress`（有效 `VIX >= 25.0`，`0.50`）>（3）`insufficient_macro_data`（PIT 過濾後任一必要序列 `VIX`、`HYG_IEF_PRICE_RATIO` 或基準 `MA60` 缺值，`0.50`）>（4）`choppy_neutral`（基準 `adj_close < MA60` 或 `UST_10Y_2Y < 0`，`0.75`）>（5）`bull_low_vol`（所有必要指標齊備且正常，`1.00`）。啟用 `regime_allocator` 時取代舊 `use_macro_regime_gate` 作為單一宏觀曝險權威。`live_pit` 雙驗 `available_at <= decision_at AND ingested_at <= decision_at`；`replay_vintage_id` 若含 `ingested_at > decision_at` 必標 `no_lookahead_verified = False`。
3. **交易日索引結算邊界、As-of-`s` 訊號重建與完整單純形投影**：
   - **選擇**：`s, t` 為 `MarketCalendar` 0-based 交易日索引，每袖套宣告 `H >= 1`。歷史訊號 `s` 必須以 `decision_at(s)` 當時 PIT 可見資料重建（嚴禁混入 `s..t` 之間新寫入修訂）。報酬定義為 `r_i(s) = (adj_close(s+H) / adj_open(s+1)) - 1`，其中 `adj_open(d)` 優先取 `adj_open > 0`，否則推導為 `raw_open(d) * (adj_close(d) / raw_close(d))`（三者須 `> 0`；停牌缺值剔除不前向填補；若 `(s, s+H]` 內下市且具 `delist_return` 則按其結算）。僅承認 `s + H <= t` 且全數報酬列於 `decision_at(t)` PIT 可見之樣本。
   - 配權計算：滾動 `60` 日（`min_settled_sessions = 20`）平均 average-rank RankIC → `w_oos = softmax(score / tau)`（`tau = 0.05`）→ `w_mix = (1 - lam) * w_prior + lam * w_oos`（`lam = 0.35`）→ EMA（`alpha = 0.30`）。所有 `foundation_model` 袖套均須綁定凍結 `(model_name, model_revision) -> cutoff_date` 對照表（未知 revision 一律視為污染）。污染剔除後若 `k == 0` 則全權重與曝險皆 `0.0`；否則令 `target_sum = min(1.0, sum(max_w_i))`、`min_eff_i = min(min_w_i, target_sum / k)`，以確定性 water-filling 投影至 `[min_eff_i, max_w_i]` 使 `sum(w) == target_sum`，`effective_max_total_weight = min(spec.max_total_weight, regime_exposure_cap * target_sum)`。
   - **降倉與清倉執行**：當 `effective_max_total_weight` 下降（含降至 `0.0`）時，即使在非調倉日或持倉不在共變異宇宙內，`rebalance_core.py` 亦須執行等比減倉／清倉，並獨立揭露因停牌／跌停無法成交之 `unliquidated_halted_weight`。
4. **模擬盤 EMA 狀態持久化與歸因對帳**：
   - **選擇**：新增 `paper_sleeve_signal_history` 與 `paper_allocator_state`（原子保存 `prev_sleeve_weights_json`、`current_sleeve_weights_json`、`last_decision_session`，於 `rebalance_anchor_session` 由 `w_prior(regime)` 初始化並隨 `paper_account_risk_state` 冪等更新；同日重試若 `last_decision_session == current_session` 直接復用 `current_sleeve_weights_json` 不重複套用 EMA）。
   - **歸因拆解、分市況績效與失靈區間**：`sleeve_attribution_json` 明確拆出 `gross_return`、`cost_drag`（手續費＋證交稅＋滑價）、`turnover`、`top_bottom_tickers`（Top 5 / Bottom 5 損益貢獻股）與「袖套代理貢獻 + 優化器交互／成本殘差 = 投組淨報酬」。`by_regime` 嚴格以決策日 `regime(t-1)` 對齊交易日 `t` 報酬（防收盤崩盤馬後炮歸因），回撤定義為**單一連續市況段落內最大回撤**（附 `episode_count`、`worst_episode_window`）；`N >= 10` 輸出累積報酬與勝率，**僅於 `N >= 20 AND std > 1e-12` 時輸出年化報酬與超額 Sharpe（對 `r_rf`，另報對基準 `benchmark_excess_return`）**，袖套僅統計 `w_sleeve > 0` 之活躍日。`rolling_decay_windows` 採固定型別 `{entity_id, metric_type ("rolling_60d_benchmark_excess_return" | "rolling_60d_rank_ic"), start_date, end_date, duration_sessions, dominant_regime, min_rolling_value, window_excess_return}`（`min_periods=60`、總期數 `< 79` 回 `[]`）。
5. **資料庫安全遷移與完整 `data_snapshot_sha256` 覆蓋**：
   - **選擇**：`portfolio_backtest.py` 改為顯式欄位名 `INSERT INTO backtest_runs (...) VALUES (...)`；`DuckDBManager._REQUIRED_SCHEMA_TABLES` 補入 `backtest_runs`、`paper_sleeve_signal_history`、`paper_allocator_state`，`_schema_ready_read_only()` 補齊 `backtest_runs` 新 3 欄探針；`data_snapshot_sha256` 覆蓋當次實際消耗之全部 PIT 輸入欄位（包含 `raw_open`、`adj_open`、`raw_close`、`adj_close`、`delist_return`、總經列、預測紀錄與袖套清單摘要）。

## Risks / Trade-offs

- **[Risk] 既有已綁定模擬盤帳戶因 `StrategySpec` 欄位擴充觸發雜湊拒絕** → **Mitigation**: 顯式 `to_dict()` 省略預設欄位，以黃金 SHA-256 測試鎖死舊版單策略與 Plan 1 多袖套向後相容。
- **[Risk] 停牌／跌停造成實際曝險暫時高於 `effective_max_total_weight`** → **Mitigation**: 明確重排未成交強制減倉並揭露 `unliquidated_halted_weight`，不靜默假裝已平倉。

## Migration Plan

1. 實作 `backtest/regime_allocator.py` 與 `SleeveSignalResult` 契約並驗證單元測試。
2. 更新 `signal_engine.py`（顯式 `to_dict`/`from_dict`/黃金雜湊）、`DuckDBManager` 遷移與 `_schema_ready_read_only()`、`portfolio_backtest.py` 顯式欄位寫入。
3. 更新 `rebalance_core.py`（降倉清倉規則）與 `paper_rebalancer.py`（`paper_allocator_state`）並驗證舊 DB 升級與模擬盤一致測試。
