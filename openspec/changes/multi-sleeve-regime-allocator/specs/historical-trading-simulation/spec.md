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
