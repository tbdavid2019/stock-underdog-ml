# Proposal

## Why

目前 `backtest/signal_engine.py` 的 `StrategySpec` 僅支援二選一單一訊號源（靜態權重 `factor_composite` 或單一 `foundation_model`），無法同時協調動能、季線支撐（`ma_pullback`）、低波、法人籌碼、基本面與多個時序基礎模型（`timesfm`、`timestral`、`moirai`），也欠缺依市場風險狀態（Regime）與各策略樣本外表現動態切換權重的上層配置器。為邁向機構級多策略量化平台，須先建立向後相容、可追責且嚴守 Point-in-Time（PIT）邊界的多策略袖套與 Regime 動態配權骨幹。

## What Changes

- **多策略袖套規格與統一介面 (`backtest/signal_engine.py`)**：
  - 新增 `AlphaSleeveSpec`、`RegimeAllocatorSpec` 與統一 `SleeveSignalResult` 契約，於 `StrategySpec` 提供 `signal_source="multi_sleeve"` 及選填 `sleeves`、`regime_allocator`。`StrategySpec.to_dict()` 於兩者為 `None` 時省略輸出，確保既有單策略 `config_sha256` 與 `paper_account_bindings` 100% 向後相容，並新增 `StrategySpec.from_dict()` 支援巢狀反序列化。
  - 支援在單一投組同時註冊並平行運算量化因子袖套（`momentum`、`ma_pullback`、`low_vol`、`institutional_flow`、`fundamental_pit`）與 `ForecastStore` 基礎模型袖套（保留逐袖套 `model_weight_cutoff_date` 污染隔離）。
- **純 PIT 市場 Regime 分類器與滾動樣本外配權器 (`backtest/regime_allocator.py`)**：
  - 建立零即時網路請求且具明確決策優先序與預設門檻的 PIT Regime 分類器（`credit_stress (0.35)` > `high_vol_stress (0.50)` > `insufficient_macro_data (0.50)` > `choppy_neutral (0.75)` > `bull_low_vol (1.00)`），啟用時取代舊 `use_macro_regime_gate` 作為單一宏觀曝險權威以杜絕重複降倉。
  - 建立嚴格結算邊界（`open(s+1) -> close(s+H)` 於 `decision_at(s+H)` 結算，故 `s + H <= t`）之滾動樣本外 RankIC／Sharpe 配權器，含污染樣本剔除、不可行權重現金降曝險保護與模擬盤歷史袖套分數同步。
- **安全資料庫遷移、顯式寫入、分 Regime 績效診斷與歸因持久化 (`backtest/portfolio_backtest.py`、`backtest/paper_rebalancer.py`、`data/duckdb_manager.py`)**：
  - 將 `portfolio_backtest.py` 之位置參數 `INSERT INTO backtest_runs` 改為顯式欄位名寫入，於 `DuckDBManager._schema_ready_read_only()` 補齊新欄位檢查（經 `core/duckdb_lock.py` 序列化），保存 `regime_history_json`、`sleeve_weights_history_json`、`sleeve_attribution_json`（內含 **Gross vs Net 成本拖累／Top-Bottom 持股貢獻拆解**、按決策日 `regime(t-1)` 分組之 **單一段落內回撤分 Regime 績效矩陣**，以及 **滾動 60 日失靈區間**）並將多源輸入納入 `data_snapshot_sha256`。
- **非目標（Non-Goals）**：
  - 本階段不含 Factor Lab 統計報表（Plan 2）、台股分點／產業鏈 PIT 擴充（Plan 3）與網頁互動工作台（Plan 4）。

## Capabilities

### New Capabilities

- `multi-sleeve-allocation`: 定義獨立 Alpha 袖套統一契約、嚴格結算邊界之滾動樣本外配權、污染隔離現金降級與歸因對帳規格。

### Modified Capabilities

- `macro-regime-filter`: 新增嚴格 PIT（拒絕 NULL／naive 時間戳、跨時區保護）、具確定優先序與單一曝險權威之離線 Regime 分類需求。
- `historical-trading-simulation`: 擴充多袖套 `StrategySpec` 向後相容序列化、`backtest_runs` 顯式欄位遷移持久化、`data_snapshot_sha256` 覆蓋與模擬盤同源執行需求。

## Impact

- **新增檔案**：`backtest/regime_allocator.py`、`test/test_regime_allocator.py`、`test/test_multi_sleeve_backtest.py`
- **修改檔案**：`backtest/signal_engine.py`、`backtest/rebalance_core.py`、`backtest/portfolio_backtest.py`、`backtest/paper_rebalancer.py`、`data/duckdb_manager.py`、`scripts/run_portfolio_backtest.py`、`backtest/README.md`、`docs/CHANGELOG.md`
- **相依套件**：無新增第三方依賴（純 Python + NumPy + DuckDB）。
