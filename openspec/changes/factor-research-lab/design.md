# Design

## Context

Plan 1 已建立 `SleeveSignalResult` 與多袖套回測閉環；`backtest/signal_engine.py` 目前的 `generate_factor_signals()` 尚未接收 `sector_map` 與 `benchmark_bars`，`backtest/metrics.py` 僅有雙變數 OLS `compute_capm_hac` 尚未抽出單樣本均值 HAC 工具。本設計建立獨立、統計嚴謹且消除循環依賴的 Factor Lab 與中性化管線。

## Goals / Non-Goals

**Goals:**
- 提供秒級純 NumPy 橫截面因子評測（RankIC、嚴格最小樣本 HAC、跨實驗家族 Bonferroni/BH-FDR、Jegadeesh-Titman Quintile＋下市結算、排序衰減與頂層換手率、相關矩陣）。
- 以明確兩階段順序消除「中性化前剔除 `forced_zero_tickers`」與「依最終排名判定 `alpha_decay` 出場」的循環依賴。
- 定義含完整誠實旗標（`no_lookahead_verified`、`source_tiers_json`、`research_family_id`）之 `factor_research_runs` DDL。

**Non-Goals:**
- 不在研究引擎中模擬含滑價／漲跌停之真實帳本撮合（撮合交由 `portfolio_backtest.py`）。

## Decisions

1. **交易日索引前瞻報酬、`adj_open` 推導、下市結算與 Jegadeesh-Titman `1/h` 重疊分層**：
   - **選擇**：以 `MarketCalendar` 0-based 交易日索引計算 `open(t+1) -> close(t+H)` 還原總報酬，其中 `adj_open(d)` 優先取 `adj_open > 0`，否則推導為 `raw_open(d) * (adj_close(d) / raw_close(d))`（停牌缺值不前向填補；若期間下市且具 `delist_return` 則按其結算，無下市資料則標記 `no_survivorship_bias = False` 並揭露 `forward_drop_rate`）。對 `h > 1` 之 Quintile 採 Jegadeesh-Titman `1/h` 重疊 tranche 單日報酬複利，杜絕重疊視窗虛增 `~h` 倍報酬。
   - **分市況 IC 與失靈偵測**：`FactorLab` 接受可選 `covariate_store` 與 `pit_mode`（未提供或無資料時標記 `regime_diagnostics_status: "unavailable"`，絕不假造 `insufficient_macro_data`；使用總經重播時同步傳播至 `no_lookahead_verified` 與 `data_snapshot_sha256`）。按決策日 `regime(t)` 與 `(factor, horizon)` 分組計算 `summary_json["ic_by_regime"]`（要求 `N >= max(10, H)` 報平均 RankIC、`N >= 20 AND std > 1e-12` 才報 `ic_ir`，並附 `effective_independent_obs = round(N / H, 2)` 與 `overlapping_small_sample` 旗標），並將 `min_periods=60` 連續 `>= 20` 日 `<= 0` 之失靈區間固定寫入 `decay_stats_json["rolling_60d_decay_windows"]`（日／滾動序列存 `ic_series_json`）。
2. **嚴格最小樣本 HAC 與跨執行試驗家族多重檢定**：
   - **選擇**：於 `backtest/metrics.py` 抽出 `compute_mean_hac_tstat(series, max_lag=...)`，針對步長 `H` 令 `max_lag = max(H - 1, int(4 * (N / 100.0) ** (2.0 / 9.0)))`，並統一強制最小樣本門檻 **`N >= max(30, max_lag + 3)`**（對所有合法 `H >= 1` 恆滿足 `max_lag <= N - 3 < N - 2`）；不足時回傳 `status="insufficient_samples"`、`t_stat=None`、`p_value=None`、`is_statistically_significant=False`。
   - 每筆 `factor_research_runs` 的 `run_pvalues_json` **僅儲存當次執行本身**之原始 p-value 清單（絕不存累積向量，杜絕重複計數）；當同 `research_family_id` 新增試驗時，串接該家族全體歷史列之 `run_pvalues_json` 呼叫 `adjust_multiple_testing()` 重算當前版本（遞增 `family_correction_version`），並於讀取同家族舊列時標示其快照已過期或即時回傳最新家族校正 p-value；一般探索型 Factor Lab 強制 `no_oos_parameter_selection = False`。
3. **兩階段中性化與出場順序、靜態產業傳播與 `low_vol` 保護**：
   - **選擇**：明確拆成兩階段以杜絕循環依賴：
     - **Stage 1（訊號前硬排除 → Winsorize → 中性化 → 正交性驗證與最終排序）**：先排除黑天鵝、停牌、缺報價／缺 Beta（`< 30` 日重疊）標的，先對原始因子執行 winsorize `[-3, 3]`，再將樣本 `< 2` 之孤立產業併入 `"_OTHER_"`，以 `np.linalg.lstsq(X, y, rcond=1e-8)` 計算殘差並執行線性 Z-score（不再對殘差進行非線性截尾以免重新引入風格暴露），最後驗證殘差與有效產業／Beta 之相關絕對值皆 `<= 1e-6`（不符則 fail-closed 標記無效）。
     - **Stage 2（排名出場 → ADMM）**：`rebalance_core.py` 依 Stage 1 最終排名評估 `min_rank_keep`（`alpha_decay`）出場，並與 Stage 1 硬排除清單合併為最終 `forced_zero_tickers` 送入 ADMM。
   - 支援在 `AlphaSleeveSpec.neutralization_mode` 與 `StrategySpec.neutralization_mode` 設定（預設 `"none"`，`to_dict()` 於 `"none"` 省略鍵值保舊雜湊）；凡使用靜態產業標籤（`sector_classification_vintage == "current_static_snapshot"`）於歷史中性化，MUST 同步將 `no_lookahead_verified = False` 傳播至 Factor Lab 與交易回測報告。
4. **`factor_research_runs` 標準 DDL**：
   - **選擇**：於 `DuckDBManager._init_schema()`（更新 `_REQUIRED_SCHEMA_TABLES`）建立 `factor_research_runs(run_id VARCHAR PRIMARY KEY, research_family_id VARCHAR, family_correction_version INTEGER, market VARCHAR, start_date DATE, end_date DATE, config_sha256 VARCHAR, data_snapshot_sha256 VARCHAR, report_tier VARCHAR, no_survivorship_bias BOOLEAN, no_lookahead_verified BOOLEAN, no_oos_parameter_selection BOOLEAN, neutralization_mode VARCHAR, sector_classification_vintage VARCHAR, source_tiers_json VARCHAR, trials_tested INTEGER, family_trials_tested INTEGER, run_pvalues_json VARCHAR, factors_json VARCHAR, horizons_json VARCHAR, summary_json VARCHAR, ic_series_json VARCHAR, quantile_stats_json VARCHAR, decay_stats_json VARCHAR, correlation_matrix_json VARCHAR, created_at TIMESTAMPTZ)`。

## Risks / Trade-offs

- **[Risk] 免費現存股票池與靜態產業標籤存在倖存者與事後分類偏差** → **Mitigation**: 強制記錄 `report_tier="exploratory_survivorship_biased_replay"`、`no_survivorship_bias=False`、`no_lookahead_verified=False` 與 `sector_classification_vintage="current_static_snapshot"`。
- **[Risk] 標的數少於 10 檔時 5 分層每層樣本不足** → **Mitigation**: 自動降階並揭露 `quantile_granularity`，並列值一律採確定性 average rank。

## Migration Plan

1. 抽出 `backtest/metrics.py::compute_mean_hac_tstat()`（統一強制 `N >= max(30, max_lag + 3)` 守衛）並驗證解析解測試。
2. 實作 `backtest/factor_lab.py`、`factor_research_runs` DDL（更新 `_REQUIRED_SCHEMA_TABLES`）與 `scripts/run_factor_lab.py`。
3. 擴充 `signal_engine.py` 與 `rebalance_core.py` 兩階段中性化與參數傳遞，驗證黃金雜湊與 ADMM 回歸測試全綠。
