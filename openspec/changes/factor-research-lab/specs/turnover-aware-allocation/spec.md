# Spec Delta: turnover-aware-allocation

## ADDED Requirements

### Requirement: Two-Stage Neutralization and Exit Ordering Preserving Forced-Zero and Legacy Hash
系統 SHALL 允許於 `AlphaSleeveSpec`（單袖套層，預設 `"none"`）或 `StrategySpec` 合成層啟用中性化，採明確兩階段順序：先排除訊號前硬排除標的（黑天鵝、停牌、缺報價）後執行中性化與排序，再依最終排序評估 `alpha_decay` 出場並合併送入 ADMM `forced_zero_tickers`；使用靜態產業表 MUST 傳播 `no_lookahead_verified: false`，預設 `"none"` 時 `to_dict()` 省略該鍵保舊雜湊。

#### Scenario: Pre-signal exclusion, neutralization, and rank-based exit avoid circular dependency
- **WHEN** 同時啟用 `sector_beta` 中性化與 `min_rank_keep` 排名出場且存在黑天鵝標的
- **THEN** 黑天鵝標的於中性化前即剔除、中性化後之最終排名決定 `alpha_decay` 出場並併入 ADMM `forced_zero_tickers`（權重嚴格 `0.0`），且未啟用中性化之舊 `StrategySpec` 雜湊不變
