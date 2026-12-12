# Tasks

## 1. Unified Sleeve Contract, PIT Regime Classifier & Rolling OOS Allocator

- [ ] 1.1 建立 `backtest/regime_allocator.py`，定義 `AlphaSleeveSpec`、`RegimeAllocatorSpec`、`SleeveSignalResult`（均具顯式 `to_dict()`／`from_dict()`）、`classify_pit_regime()`（先剔除 `available_at IS NULL`/naive 列再依 `credit_stress > high_vol_stress > insufficient_macro_data (0.50) > choppy_neutral > bull_low_vol` 判定，確保缺值絕不放寬曝險，含跨時區防護）及 `allocate_sleeve_weights()`（0-based 交易日索引 `s + H <= t`、as-of-`s` 訊號重建、`adj_open` 推導與 `delist_return` 結算、average-rank RankIC、water-filling 完整單純形投影含 `k==0`/`k*max_w<1`/`min_eff` 現金降級）；新增 `test/test_regime_allocator.py` 驗證缺值降級為 `insufficient_macro_data`、跨時區 TW/US 不洩漏、s..t 晚到修訂隔離、不可行上下限降級與零 `NaN`，執行全綠。
- [ ] 1.2 在 `backtest/signal_engine.py` 擴充 `_SUPPORTED_SIGNAL_SOURCES` 加入 `"multi_sleeve"` 與選填 `sleeves`/`regime_allocator`，實作顯式 `StrategySpec.to_dict()`（呼叫嵌套 `.to_dict()` 並省略預設 `None` 鍵）與 `StrategySpec.from_dict()` 遞迴還原，支援動能、`ma_pullback`（`季線支撐`）、低波、法人籌碼、PIT 基本面與 `ForecastStore` 基礎模型袖套及 `regime_allocator` 取代舊 `use_macro_regime_gate` 規則；於 `test/test_signal_engine.py` 新增黃金 `config_sha256` 向後相容、反序列化往返與不重複降倉測試，執行全綠。

## 2. Explicit DuckDB Migration, Cap-Reduction Liquidation & Paper EMA Parity

- [ ] 2.1 在 `data/duckdb_manager.py` 於 `core/duckdb_lock.py` 寫鎖下為 `backtest_runs` 新增 `regime_history_json`、`sleeve_weights_history_json`、`sleeve_attribution_json` 及 `paper_sleeve_signal_history`、`paper_allocator_state` 表，並更新 `_REQUIRED_SCHEMA_TABLES`（含 `backtest_runs`）與 `_schema_ready_read_only()` 欄位檢查；修改 `backtest/portfolio_backtest.py` 將 28 欄位置參數 `INSERT INTO backtest_runs` 改為顯式欄位名寫入、擴充 `data_snapshot_sha256` 涵蓋 `raw_open`/`adj_open`/`delist_return`/總經/預測/袖套完整消耗清單、計算可對帳袖套歸因與 `allow_with_flag` 區段標記，並擴充 `scripts/run_portfolio_backtest.py` CLI。
- [ ] 2.2 更新 `backtest/rebalance_core.py`（支援 `effective_max_total_weight` 降倉跨全持倉執行與 `unliquidated_halted_weight` 揭露）與 `backtest/paper_rebalancer.py`（改用 `StrategySpec.from_dict()` 驗算綁定並讀寫 `paper_allocator_state`／`paper_sleeve_signal_history` 確保遞迴 EMA 位元一致）；新增 `test/test_multi_sleeve_backtest.py` 驗證舊版 DuckDB 自動升級、零曝險全持倉降倉、歸因對帳與模擬盤 EMA 一致，執行全綠。
- [ ] 2.3 更新 `backtest/README.md` 與 `docs/CHANGELOG.md`，記錄多策略袖套規格、PIT Regime 決策門檻、交易日索引結算邊界與 CLI 範例。
