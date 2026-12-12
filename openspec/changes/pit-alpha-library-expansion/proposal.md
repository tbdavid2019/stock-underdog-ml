# Proposal

## Why

目前系統已累積台股券商分點（`tw_broker_trades`）、AI 產業價值鏈圖譜（`data/industry_chain_fetcher.py`）與多模型預測對齊（`ForecastStore` / `data/signal_alignment.py`）等研究資產，但缺乏嚴格的 append-only 雙時間戳（`available_at`、`ingested_at`）保護、跨市場時區隔離與統一 `SleeveSignalResult` 轉接介面，無法安全接入 Plan 1 多袖套與 Plan 2 Factor Lab。

## What Changes

- **台股主力分點 PIT 表與 `broker_concentration` Alpha (`data/duckdb_manager.py`、`backtest/alpha_library.py`)**：
  - 新增 append-only `tw_broker_trades_pit`（更新 `_REQUIRED_SCHEMA_TABLES`），強制標準化股票代號（如 `2330.TW`）、統一換算為**股數**（`net_shares` 並以 `cumulative_split_factor` 對齊 20D ADV，杜絕張／股混用）、保存 `available_at`、`ingested_at`、`source_tier` 與 `content_sha256` 同鍵異值 fail-closed；若回放使用歷史補抓列則誠實標記 `no_lookahead_verified: false`。
- **AI 產業價值鏈 PIT 版本快照與 `supply_chain_momentum` Alpha (`data/industry_chain_fetcher.py`、`data/duckdb_manager.py`、`backtest/alpha_library.py`)**：
  - 新增 append-only `industry_chain_pit_snapshots` 與不可變提交清單 `industry_chain_snapshot_commits`（含正規化代號、`snapshot_id`、`effective_from`、`available_at`、`completed_at`、`is_deleted`、`ingested_at`、`source_tier`、`content_sha256`），按 `source` 選取單一最新已提交完整快照；靜態內嵌圖譜於早於 `ingested_at` 之回放強制標記 `graph_vintage_tier: "static_embedded_map"` 與 `no_lookahead_verified: false`。
  - 計算跨市場上下游動能擴散時強制以 UTC `available_at <= decision_at` 過濾鄰居日線（防台股 `t` 日看到美股 `t` 日收盤），並以**鄰居所屬市場基準**計算超額動能。
- **多模型共識 Alpha (`model_consensus`) 與 `signal_alignment.py` 全維度 `strict_pit`**：
  - 共用 Plan 1 `SleeveSignalResult` 契約與基礎模型資格檢查，以明確離散度懲罰公式合成 `timesfm`/`timestral`/`moirai` 乾淨預測並納入 `data_snapshot_sha256`。
  - `data/signal_alignment.py::compute_signal_alignment()` 新增 `strict_pit: bool = False`、`as_of: datetime | None = None` 與 `forecast_store`，在 `strict_pit=True` 下對所有維度（含 Podcast／Discovery）實施雙時間戳檢查與 `pit_verified` 揭露。
- **非目標（Non-Goals）**：
  - 不破壞既有前台看板讀取 `tw_broker_trades` / `tw_industry_relations` / `predictions` 的舊查詢路徑；不含網頁工作台（Plan 4）。

## Capabilities

### New Capabilities

- `pit-alpha-library`: 定義跨市場 PIT Alpha 統一轉接契約、`supply_chain_momentum` 版本化圖譜與跨時區鄰居基準規則，以及 `model_consensus` 離散度懲罰與污染隔離規格。

### Modified Capabilities

- `institutional-flow-analysis`: 新增以標準股數與 `content_sha256` 保護之 append-only `tw_broker_trades_pit` 及雙模式 PIT 誠實揭露需求。
- `signal-alignment-synthesis`: 新增帶強制 aware `as_of` 時間戳之全維度 `strict_pit=True` 對齊模式。

## Impact

- **前置依賴**：Plan 1（`SleeveSignalResult` 契約）與 Plan 2（`backtest/factor_lab.py` 因子評估介面）。
- **新增檔案**：`backtest/alpha_library.py`、`test/test_pit_alpha_library.py`
- **修改檔案**：`data/duckdb_manager.py`、`data/industry_chain_fetcher.py`、`data/signal_alignment.py`、`backtest/signal_engine.py`、`backtest/factor_lab.py`、`backtest/portfolio_backtest.py`、`docs/CHANGELOG.md`、`backtest/README.md`
- **相依套件**：無新增第三方套件（純 Python + NumPy + DuckDB）。
