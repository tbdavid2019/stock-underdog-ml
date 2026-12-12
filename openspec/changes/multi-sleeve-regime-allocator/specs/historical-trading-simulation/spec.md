# Spec Delta: historical-trading-simulation

## ADDED Requirements

### Requirement: Multi-Sleeve Attribution Persistence, Explicit Migration and Paper Parity
系統 SHALL 以顯式欄位名稱寫入 `backtest_runs`（新增 `regime_history_json`、`sleeve_weights_history_json`、`sleeve_attribution_json` 並更新 `DuckDBManager._schema_ready_read_only()` 欄位檢查與 `data_snapshot_sha256` 多源清單），輸出袖套歸因與成本殘差對帳，且 `paper_rebalancer.py` MUST 共用相同滾動 OOS 視窗與 `StrategySpec.from_dict()` 驗算。

#### Scenario: Existing DuckDB database upgrades idempotently and persists multi-sleeve runs
- **WHEN** 啟動時開啟不含新欄位之既有 DuckDB 檔案並執行一次多袖套回測
- **THEN** 系統在跨行程寫鎖下自動補齊 3 個欄位、顯式欄位寫入嚴格 `allow_nan=False` 歸因 JSON，且總歸因加成本／交互殘差等於投組實際淨報酬

#### Scenario: Paper rebalancer reproduces historical rolling OOS sleeve weights
- **WHEN** `paper_rebalancer.py` 載入凍結之多袖套 `paper_account_bindings` 執行每日調倉
- **THEN** 系統透過 `StrategySpec.from_dict()` 通過 `config_sha256` 驗算，並由持久化袖套分數歷史或 PIT 滾動重播產出與歷史回測位元一致之當日袖套配權

### Requirement: Regime-Conditioned Performance Breakdown and Rolling Failure-Window Diagnostics
系統 SHALL 於 `sleeve_attribution_json` 輸出 Gross/Cost Drag/Top-Bottom 持股歸因、`by_regime` 矩陣與具型別之 `rolling_decay_windows`（`min_periods=60`，總期數 `< 79` 回 `[]`）。`by_regime` MUST 以決策日 `regime(t-1)` 分組、回撤採單一連續段落內最大回撤（附 `episode_count`），`N >= 10` 報累積報酬與勝率、`N >= 20 AND std > 1e-12` 才報年化報酬與超額 Sharpe（對 `rf`），全數通過 `allow_nan=False`。

#### Scenario: Disjoint sparse regime episodes never produce phantom drawdown or extreme annualization
- **WHEN** `credit_stress` 於不同年度零星出現兩段共 `12` 日（零曝險日報酬零變異），而 `bull_low_vol` 出現 `180` 日
- **THEN** `by_regime.credit_stress` 回傳 `episode_count: 2`、單段落內最大回撤、`annualized_return: null` 與 `excess_sharpe: null`（標記 `insufficient_samples` 或 `zero_variance`），絕不跨年拼接幽靈回撤或虛算極端年化值
