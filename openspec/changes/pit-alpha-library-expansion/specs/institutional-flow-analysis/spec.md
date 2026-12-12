# Spec Delta: institutional-flow-analysis

## ADDED Requirements

### Requirement: Append-Only Share-Normalized PIT Broker Flow with Sealed Batch Commits
系統 SHALL 新增 append-only `tw_broker_trades_pit` 與不可變密封提交表 `tw_broker_vintage_commits`（提交後禁止對同 `vintage_id` 追加列、讀取驗算 `row_count`/`batch_sha256`、`commit.available_at = max(row.available_at)`）。`live_pit` 強制全成員與提交均滿足 `available_at <= decision_at AND completed_at <= decision_at AND ingested_at <= decision_at`；鎖定重播使用較晚提交批次時必標 `no_lookahead_verified: false`，ADV 統一 split 正規化股數。

#### Scenario: Multiple vintages for same date never double-count broker net shares
- **WHEN** 同一 `(trade_date, ticker)` 存在兩組不同完整 `vintage_id` 之分點批次，且今日另補抓一筆歷史資料
- **THEN** 系統僅讀取 `<= decision_at` 之單一最新完整 `vintage_id` 不重複加總；`live_pit` 模式排除今日補抓列，同鍵異值寫入拋出衝突例外
