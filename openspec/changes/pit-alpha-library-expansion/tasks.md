# Tasks

## 1. Append-Only PIT Storage & Single-Vintage / Single-Snapshot Selection

- [ ] 1.1 在 `data/duckdb_manager.py`（經 `core/duckdb_lock.py` 寫鎖並更新 `_REQUIRED_SCHEMA_TABLES`）建立 `tw_broker_trades_pit`、`tw_broker_vintage_commits`（禁止 `row_count==0`、密封禁追加、寫入期計算 `row_count`/`batch_sha256` 與 `commit.available_at = max(row.available_at)`、另提供離線 `verify_pit_batch_integrity()` 避免查詢期重複重掃，串接 `save_broker_trades()`）與 `industry_chain_pit_snapshots`、`industry_chain_snapshot_commits`（含 `effective_from`/`available_at`/`completed_at`/`is_deleted`）；落實 `live_pit` 全成員四時間戳驗證與 `replay_vintage_id` 標記 `no_lookahead_verified=false`，更新 `data/industry_chain_fetcher.py` 並新增密封追加拒絕、未來生效圖譜隔離與多 vintage 去重測試，執行全綠。

## 2. Pluggable Alpha Adapters & Strict PIT Alignment

- [ ] 2.1 建立 `backtest/alpha_library.py`，以 Plan 1 `SleeveSignalResult` 契約實作三大離線 Alpha 模組：`broker_concentration`（split 正規化股數 20D ADV 比與集中度）、`supply_chain_momentum`（對鄰居與鄰居市場基準均套用 UTC `available_at`/`ingested_at` 檢查、單一最新快照與最低鄰居守衛）與 `model_consensus`（凍結 `(model_name, model_revision) -> cutoff_date` 對照表 fail-closed、離散度懲罰公式與 `min_clean_models`）；新增 `test/test_pit_alpha_library.py` 驗證 TW↔US 鄰居與 `SPY` 跨時區不洩漏、快照移除邊、未知 revision fail-closed 與張轉股一致，執行全綠。
- [ ] 2.2 更新 `data/signal_alignment.py::compute_signal_alignment()` 新增 `strict_pit=True`、`as_of: datetime`（拒絕 naive）與 `forecast_store` 參數，確保全維度雙時間戳驗證與 `pit_verified` 狀態回傳；新增測試驗證絕不回退舊 `predictions` 表，執行全綠。

## 3. Signal Engine, Factor Lab & Provenance Propagation

- [ ] 3.1 將 `broker_concentration`、`supply_chain_momentum` 與 `model_consensus` 註冊進 `backtest/signal_engine.py` 與 `backtest/factor_lab.py`，確保 `provenance_digest`、`source_tiers` 與 `no_lookahead_verified` 同步傳播至 `portfolio_backtest.py`（`backtest_runs`）與 `factor_lab.py`（`factor_research_runs`）；更新 `backtest/README.md` 與 `docs/CHANGELOG.md` 並驗證端對端離線測試全綠。
