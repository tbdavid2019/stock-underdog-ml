# Design

## Context

`stock-underdog-ml` 已具備 `tw_broker_trades`（由 `DuckDBManager.save_broker_trades` 寫入）、`data/industry_chain_fetcher.py`（存 4 碼台股 `"3017"`）與 `data/signal_alignment.py`（目前以牆鐘時間讀 `predictions`）。本設計建立防版本重複加總、跨市場時區隔離且全維度誠實揭露的 PIT Alpha 模組群。

## Goals / Non-Goals

**Goals:**
- 為台股分點與產業鏈建立具單一最新完整版本選取（杜絕跨 vintage／跨 snapshot 重複疊加）的 append-only PIT 表。
- 確保 `supply_chain_momentum` 對鄰居與鄰居基準皆強制 UTC 雙時間戳檢查；確保 `model_consensus` 以凍結 `(model_name, model_revision) -> cutoff_date` 對照表 fail-closed 驗證。
- 將 `no_lookahead_verified` 與 `source_tiers` 同步傳播至 Plan 1 `backtest_runs` 與 Plan 2 `factor_research_runs`。

**Non-Goals:**
- 不破壞既有前台看板讀取舊表的查詢相容性。

## Decisions

1. **分點表 DDL、密封不可變批次提交與雙模式 PIT 查詢**：
   - **選擇**：新增 `tw_broker_trades_pit(trade_date DATE, ticker VARCHAR, broker_id VARCHAR, vintage_id VARCHAR, buy_shares BIGINT, sell_shares BIGINT, net_shares BIGINT, available_at TIMESTAMPTZ NOT NULL, ingested_at TIMESTAMPTZ NOT NULL, source_tier VARCHAR NOT NULL, content_sha256 VARCHAR NOT NULL, PRIMARY KEY (trade_date, ticker, broker_id, vintage_id))` 與密封提交表 `tw_broker_vintage_commits(vintage_id VARCHAR, trade_date DATE, ticker VARCHAR, available_at TIMESTAMPTZ NOT NULL, completed_at TIMESTAMPTZ NOT NULL, row_count INTEGER NOT NULL, batch_sha256 VARCHAR NOT NULL, PRIMARY KEY (vintage_id, trade_date, ticker))`。
   - **批次密封、寫入期校驗與時間戳不變量**：禁止 `row_count == 0` 之空分點批次提交；寫入提交紀錄時強制 `commit.available_at = max(row.available_at)`、`commit.completed_at >= max(row.ingested_at)` 並於**寫入期**計算寫入 `row_count` 與 `batch_sha256`；一旦批次已提交，任何對同 `(vintage_id, trade_date, ticker)` 追加新列之嘗試 MUST fail-closed 拋出 `ValueError`。查詢端直接依已提交清單快速選取單一最新 `vintage_id`（避免每次查詢重掃千萬列算雜湊，並另提供離線完整性稽核函式 `verify_pit_batch_integrity()`）。`live_pit` 嚴格要求提交與全體成員皆滿足 `available_at <= decision_at AND completed_at <= decision_at AND ingested_at <= decision_at`；鎖定 `replay_vintage_id` 允許重播 `available_at <= decision_at` 之歷史補抓批次並標記 `no_lookahead_verified = False`。
2. **產業鏈 PIT 圖譜密封快照、生效時間與跨市場雙時間戳基準**：
   - **選擇**：新增 `industry_chain_pit_snapshots(snapshot_id VARCHAR, source VARCHAR, ticker VARCHAR, related_ticker VARCHAR, relation_type VARCHAR, weight DOUBLE, is_deleted BOOLEAN NOT NULL DEFAULT FALSE, effective_from TIMESTAMPTZ NOT NULL, available_at TIMESTAMPTZ NOT NULL, ingested_at TIMESTAMPTZ NOT NULL, source_tier VARCHAR NOT NULL, content_sha256 VARCHAR NOT NULL, PRIMARY KEY (snapshot_id, source, ticker, related_ticker, relation_type))` 與密封 `industry_chain_snapshot_commits(snapshot_id VARCHAR, source VARCHAR, effective_from TIMESTAMPTZ NOT NULL, available_at TIMESTAMPTZ NOT NULL, completed_at TIMESTAMPTZ NOT NULL, row_count INTEGER NOT NULL, batch_sha256 VARCHAR NOT NULL, PRIMARY KEY (snapshot_id, source))`（同具密封禁止追加、寫入期驗算 `row_count`/`batch_sha256`、`commit.available_at = max(row.available_at)` 與 `commit.effective_from = max(row.effective_from)` 不變量；清空全圖譜須寫入明確 `is_deleted = TRUE` 列，不允許無成員之 `row_count == 0` 提交）。
   - 查詢對每個 `source` 僅選取單一最新已提交快照（濾除 `is_deleted = TRUE` 且逐成員驗證 `effective_from <= decision_at AND available_at <= decision_at`，避免今日揭露但下月生效之圖譜提前取代現行圖譜）；`live_pit` 另強制 `completed_at <= decision_at AND ingested_at <= decision_at`，而鎖定 `replay_vintage_id` 允許重播靜態／補抓快照並強制標記 `no_lookahead_verified = False`。`supply_chain_momentum` 對每個鄰居 `j` 之行情與 **`j` 所屬市場基準（`SPY`/`0050.TW`）** 均套用同等 UTC 雙模式 PIT 檢查。
3. **`model_consensus` 凍結 `(model_name, model_revision) -> cutoff_date` 對照表**：
   - **選擇**：在 `StrategySpec`／`AlphaSleeveSpec` 中要求凍結可雜湊之 `model_revision_cutoffs: Mapping[str, str]`（鍵為 `f"{normalize_model_name(model)}@{revision}"`），凡 `forecast_records` 出現未登錄之 `model_revision` 一律 fail-closed 視為污染，避免新版本模型繼承舊版截止日。在乾淨集合上以 `mean(mu) / (1.0 + dispersion_lambda * std(mu) / (abs(mean(mu)) + 1e-8))`（預設 `dispersion_lambda = 0.5`、`min_clean_models = 2`）輸出 `SleeveSignalResult`。
4. **`signal_alignment.py` 全維度 `strict_pit=True`**：
   - **選擇**：`compute_signal_alignment(ticker, db=None, *, strict_pit=False, as_of=None, forecast_store=None)` 於 `strict_pit=True` 時強制要求 aware `as_of`（否則 `ValueError`），全維度驗證雙時間戳並輸出 `pit_verified` 狀態映射，徹底隔離舊 `predictions` 表。

## Risks / Trade-offs

- **[Risk] 既有內嵌供應鏈圖譜與歷史匯入分點缺乏原始發行證明** → **Mitigation**: 標記 `source_tier` 為 `"static_embedded_map"` 或 `"backfilled_legacy_import"`，早於 `ingested_at` 之回放一律傳播 `no_lookahead_verified = False` 至 `backtest_runs` 與 `factor_research_runs`。

## Migration Plan

1. 在 `DuckDBManager`（寫鎖下）建立 `tw_broker_trades_pit` 與 `industry_chain_pit_snapshots`、更新 `_REQUIRED_SCHEMA_TABLES` 並串接 `save_broker_trades()`。
2. 實作 `backtest/alpha_library.py` 並掛載進 `signal_engine.py`、`factor_lab.py` 與 `portfolio_backtest.py`。
3. 更新 `data/signal_alignment.py` 新增 `strict_pit=True` + `as_of` 並執行完整隔離測試。
