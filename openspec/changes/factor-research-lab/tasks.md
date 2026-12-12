# Tasks

## 1. Cross-Sectional IC, Valid-Lag HAC, Family Multiplicity & Quintile Engine

- [ ] 1.1 在 `backtest/metrics.py` 抽出純 NumPy `compute_mean_hac_tstat(series, max_lag)`（強制 `N >= max(30, max_lag + 3)` 守衛，不足回傳 `insufficient_samples`）；建立 `backtest/factor_lab.py` 實作 0-based 交易日索引 `open(t+1) -> close(t+H)`（含 `adj_open` 推導與 `delist_return` 結算）、`forward_drop_rate`、average-rank RankIC／Pearson IC、HAC 與跨 `research_family_id` 之 Bonferroni／BH-FDR 校正；新增 `test/test_factor_lab.py` 驗證合成單調因子、`H=20, N=15` 不足樣本守衛、並列 tie 與零變異守衛，執行全綠。
- [ ] 1.2 在 `backtest/factor_lab.py` 實作 Jegadeesh-Titman `1/h` 重疊分層日報酬 Quintile（含小截面自動降階與 `quantile_granularity` 揭露）、滯後 `1/5/10/20` 日排序自我相關半衰期、頂層分組換手率、可選 `covariate_store` 驅動之決策日 `summary_json["ic_by_regime"]`（`N>=max(10,H)`、`ic_ir` 需 `N>=20`、`effective_independent_obs`、無資料回 `unavailable` 且傳播 PIT 狀態）、`decay_stats_json["rolling_60d_decay_windows"]`（`min_periods=60`）及多因子相關係數矩陣（標示 `|corr| >= 0.7`）；補充單元測試驗證 `h=20` 無複利高估、下市報酬計入、市況失靈偵測與共線偵測，執行全綠。

## 2. Two-Stage PIT Neutralization & Signal Engine Wiring

- [ ] 2.1 在 `backtest/factor_lab.py` 實作嚴格 `< decision_session` 滾動市場 Beta 估計（最低 30 日重疊）與 `neutralize_factor_cross_section()`（先 winsorize 再 OLS 殘差化與線性 Z-score，並驗證最終相關 `<= 1e-6` fail-closed）；更新 `backtest/signal_engine.py`（接收 `sector_map`、`sector_classification_vintage`、`benchmark_bars`，`to_dict()` 於 `"none"` 省略輸出）、`backtest/rebalance_core.py`（落實兩階段順序：先硬排除→中性化排序→再算 `alpha_decay` 併入 ADMM `forced_zero_tickers`）及 `backtest/portfolio_backtest.py`／`backtest/paper_rebalancer.py`（傳入 `sector_map`/`sector_classification_vintage`/`benchmark_bars` 並將靜態產業之 `no_lookahead_verified=False` 寫入報告）；新增殘差正交性（`|corr| <= 1e-6`）、無循環依賴、`low_vol` 保護與黃金雜湊測試，執行全綠。

## 3. DuckDB Persistence & Factor Lab CLI

- [ ] 3.1 在 `data/duckdb_manager.py` 建立完整 `factor_research_runs` 表（含 `research_family_id`、`family_correction_version`、`family_trials_tested`、`run_pvalues_json`、`no_lookahead_verified`、`no_oos_parameter_selection`、`source_tiers_json`，僅存單次原始 p-value 並支援跨家族即時重算不重複計數）並更新 `_REQUIRED_SCHEMA_TABLES` 與寫鎖寫入方法（強制 `allow_nan=False`）；建立 `scripts/run_factor_lab.py` CLI 並更新 `backtest/README.md` 與 `docs/CHANGELOG.md`，以離線測試 DB 驗證端對端執行與持久化全綠。
