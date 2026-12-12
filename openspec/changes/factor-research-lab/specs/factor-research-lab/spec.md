# Spec Delta: factor-research-lab

## Purpose

提供純 PIT、零外部重型依賴的橫截面因子研究引擎，驗證 Alpha 預測力、跨試驗家族多重檢定顯著性、無複利高估之分層單調性、換手衰減與共線性，並支援產業及 Beta 中性化。

## ADDED Requirements

### Requirement: Cross-Sectional IC, Valid-Lag HAC and Family Multiplicity Control
系統 SHALL 以 0-based 交易日索引計算 `open(t+1) -> close(t+H)` 還原總報酬（缺 `adj_open` 採 `raw_open * adj_close / raw_close`，下市套用 `delist_return`）之每日 Pearson IC 與 average-rank RankIC；令 `max_lag = max(H - 1, NW_lag)`，僅在 `N >= max(30, max_lag + 3)` 時執行 HAC 檢定否則標記 `insufficient_samples`，並由同 `research_family_id` 各次單獨 `run_pvalues_json` 彙整重算 Bonferroni／BH-FDR。

#### Scenario: Insufficient sample size for long horizon suppresses misleading HAC significance
- **WHEN** 對 `H = 20` 步長僅有 `N = 15` 筆有效 IC 觀測日執行顯著性檢定
- **THEN** 引擎不以截斷 lag 產出虛假顯著性，回傳 `status: "insufficient_samples"`、`t_stat: null`、`p_value: null` 與 `is_statistically_significant: false`

#### Scenario: Monotonic synthetic factor passes HAC and cumulative family FDR without NaN
- **WHEN** 對與未來 `H = 5` 日報酬單調正相關（含並列 tie）且 `N >= 60` 之合成因子執行診斷
- **THEN** 引擎輸出平均 `rank_ic > 0.5`、`ic_ir > 1.0`、有限 HAC `t_stat` 與跨家族 BH-FDR 校正 p-value，且全欄位通過 `allow_nan=False`

### Requirement: Non-Overstated Quintile Portfolio and Dual Turnover Decay Metrics
系統 SHALL 以 Jegadeesh-Titman `1/h` 重疊分層日報酬（納入 `delist_return`）建構分層投組（預設 5 分層，有效標的 `< 2 * n_quantiles` 自動降階並揭露 `quantile_granularity`），輸出 Q1–Q5 報酬與 Q5−Q1 價差，並同時輸出滯後 `1/5/10/20` 日排序自我相關半衰期與頂層分組換手率。

#### Scenario: Overlapping multi-day horizon does not inflate annualized quintile return
- **WHEN** 對 `h = 20` 日前瞻視窗執行 Quintile 評估
- **THEN** 系統採 `1/20` 重疊分層日報酬複利而非直接連乘 20 日重疊報酬，避免累積報酬被虛增約 20 倍

### Requirement: Regime-Conditioned IC and Rolling Alpha-Decay Window Detection
系統 SHALL 在提供可選 `covariate_store` 時按決策日 `regime(t)` 與 `(factor, horizon)` 計算分市況 RankIC 與 IC_IR（未提供則標記 `regime_diagnostics_status: "unavailable"`，不假造 `insufficient_macro_data`；需 `N >= max(10, H)`、且 `ic_ir` 需 `N >= 20 AND std > 1e-12`，附 `effective_independent_obs = round(N / H, 2)`），並於 `decay_stats_json` 輸出 `min_periods=60` 失靈區間，且同步傳播總經 PIT 模式至 `no_lookahead_verified` 與 `data_snapshot_sha256`。

#### Scenario: Factor that works in bull markets but fails in stress regimes is diagnosed clearly
- **WHEN** 傳入 `covariate_store` 評估動能因子，其在決策日 `bull_low_vol` 具正 RankIC，於 `high_vol_stress` 連續 `>= 20` 日滾動 60 日 RankIC `<= 0`
- **THEN** 系統於 `summary_json["ic_by_regime"]` 區分市況表現與 `effective_independent_obs`，並於 `decay_stats_json["rolling_60d_decay_windows"]` 依 `(factor, horizon)` 列出失靈起迄日與主導市況

### Requirement: Pairwise Correlation Matrix and Clean PIT Neutralization
系統 SHALL 輸出多因子橫截面相關係數矩陣（標示 `|corr| >= 0.7` 冗餘對），並提供僅用 `< decision_session` 滾動市場 Beta 與產業分組之殘差中性化管線；擬合前 MUST 僅先剔除訊號前硬排除標的（黑天鵝、停牌、過期／下市），且不足 30 日 Beta 標的採統一排除策略避免混尺。

#### Scenario: Sector and Beta neutralization strips systematic exposure accurately
- **WHEN** 原始動能因子對產業指示變數及滾動 Beta 高度線性相關且啟用 `sector_beta` 中性化
- **THEN** 中性化後殘差與各有效產業啞變數及滾動 Beta 之橫截面相關絕對值皆 `<= 1e-6`，且孤立單股產業不引發奇異矩陣錯誤

### Requirement: Reproducible Factor Lab Persistence with Full Honest Disclosure
系統 SHALL 將報告持久化至 DuckDB `factor_research_runs`（更新 `_REQUIRED_SCHEMA_TABLES` 經寫鎖序列化），記錄 `research_family_id`、`family_trials_tested`、`no_oos_parameter_selection`（探索研究預設 `false`）、`no_lookahead_verified`、`no_survivorship_bias`、`sector_classification_vintage`、`source_tiers_json` 與 `data_snapshot_sha256`。

#### Scenario: Exploratory current-universe factor lab run discloses all non-PIT sources honestly
- **WHEN** 使用現今股票名單、靜態產業表或補抓因子執行 `run_factor_lab.py` 並落盤
- **THEN** 紀錄強制標記 `no_survivorship_bias: false`、`no_lookahead_verified: false`、`no_oos_parameter_selection: false` 與 `sector_classification_vintage: "current_static_snapshot"` 且通過 `allow_nan=False`
