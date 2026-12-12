# Spec Delta: institutional-flow-analysis

## ADDED Requirements

### Requirement: Append-Only Share-Normalized PIT Broker Flow with Sealed Batch Commits
系統 SHALL 新增 append-only `tw_broker_trades_pit` 與不可變密封提交表 `tw_broker_vintage_commits`（禁止 `row_count == 0` 空分點提交、提交後禁對同 `vintage_id` 追加列、於寫入提交階段驗算 `row_count`/`batch_sha256` 與 `commit.available_at = max(row.available_at)`，查詢端直接依已提交索引讀取並支援可選離線抽驗以維持高速）。`live_pit` 強制四時間戳 `<= decision_at`；重播較晚批次標記 `no_lookahead_verified: false`，ADV 採 split 正規化股數。

#### Scenario: Multiple vintages for same date never double-count broker net shares
- **WHEN** 同一 `(trade_date, ticker)` 存在兩組不同完整 `vintage_id` 之分點批次，且今日另補抓一筆歷史資料
- **THEN** 系統僅讀取 `<= decision_at` 之單一最新完整 `vintage_id` 不重複加總；`live_pit` 模式排除今日補抓列，同鍵異值寫入拋出衝突例外
