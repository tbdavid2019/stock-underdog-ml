# Proposal

## Why

在將資金交由 ADMM 投資組合優化器（`backtest/turnover_optimizer.py`）之前，目前缺乏獨立且統計嚴謹的橫截面因子檢驗與去風格偏差工具：無法事先量測單一因子或 Alpha 袖套的每日 RankIC／IC_IR、多重檢定校正後顯著性、五分位（Quintile）單調報酬、換手衰減與因子共線性，也缺乏產業與市場 Beta 中性化管線，易讓看似高 Sharpe 的訊號實為隱藏產業或市場 Beta 曝險。

## What Changes

- **純 Python/NumPy 橫截面因子研究引擎 (`backtest/factor_lab.py`、`backtest/metrics.py`)**：
  - 前置依賴 Plan 1 之 `SleeveSignalResult` 契約；於 `backtest/metrics.py` 抽出可重用單樣本 `compute_mean_hac_tstat(series, max_lag)`（`max_lag >= horizon - 1`），計算嚴格 PIT 交易日對齊（`open(t+1) -> close(t+H)` 還原總報酬）之每日橫截面 Pearson IC 與 average-rank Spearman RankIC、IC_IR、Bonferroni／BH-FDR 跨因子×步長多重檢定校正與 `forward_drop_rate` 揭露。
  - 採用 **Jegadeesh-Titman `1/h` 重疊分層日報酬**計算 Quintile（Q1–Q5）累積與年化報酬及 Q5−Q1 多空價差（杜絕重疊步長複利高估），並明確拆解「訊號排序自我相關衰減（含半衰期）」與「頂層分組投組換手率」，同時輸出 **分 Regime 條件 IC（`ic_by_regime`）與滾動 60 日 RankIC 失靈區間（`decay_windows`）** 及多因子相關係數矩陣。
- **PIT 產業與滾動 Beta 中性化管線 (`backtest/factor_lab.py`、`backtest/signal_engine.py`)**：
  - 在擬合殘差化前強制先剔除 `forced_zero_tickers` 與缺值標的、統一處理不足 30 日 Beta 標的，並支援於單袖套（避免洗掉 `low_vol` Alpha）或合成層配置 `neutralization_mode`（`StrategySpec.to_dict()` 於預設 `"none"` 省略輸出以維持舊 `config_sha256`）。
  - 擴充 `generate_signals()`／`generate_factor_signals()` 接收 `sector_map` 與 `benchmark_bars`。
- **研究結果持久化與 CLI (`data/duckdb_manager.py`、`scripts/run_factor_lab.py`)**：
  - 於 `DuckDBManager`（含 `_REQUIRED_SCHEMA_TABLES` 與寫鎖）建立標準 DDL `factor_research_runs` 表，誠實記錄 `report_tier`、`no_survivorship_bias`、`sector_classification_vintage`、`trials_tested`、`data_snapshot_sha256` 與 `allow_nan=False` 報表。
- **非目標（Non-Goals）**：
  - 不引入 `alphalens`、`statsmodels` 或 `scikit-learn`；不含新外部爬蟲（Plan 3）或網頁觸發端點（Plan 4）。

## Capabilities

### New Capabilities

- `factor-research-lab`: 定義橫截面單因子 IC／RankIC、多重檢定校正、Jegadeesh-Titman 分層收益、排序衰減與換手率、因子共線性矩陣、PIT 中性化及研究結果持久化規格。

### Modified Capabilities

- `turnover-aware-allocation`: 新增進入 ADMM 凸優化器前之中性化 Alpha 訊號（先排除 `forced_zero_tickers`）與 `signal_engine` 參數傳遞契約。

## Impact

- **前置依賴**：Plan 1（`multi-sleeve-regime-allocator`）之 `SleeveSignalResult` 與 `AlphaSleeveSpec` 介面。
- **新增檔案**：`backtest/factor_lab.py`、`scripts/run_factor_lab.py`、`test/test_factor_lab.py`
- **修改檔案**：`backtest/metrics.py`、`backtest/signal_engine.py`、`backtest/rebalance_core.py`、`backtest/portfolio_backtest.py`、`backtest/paper_rebalancer.py`、`data/duckdb_manager.py`、`backtest/README.md`、`docs/CHANGELOG.md`
- **相依套件**：無新增第三方套件（純 Python + NumPy + DuckDB）。
