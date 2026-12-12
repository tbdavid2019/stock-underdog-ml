# Spec Delta: macro-regime-filter

## ADDED Requirements

### Requirement: Deterministic Point-in-Time Historical Macro Regime Classification
系統 SHALL 提供純 PIT 離線 Regime 分類器，先濾除所有 `available_at IS NULL` 或無時區時間戳之 `CovariateStore` 列，再嚴格依安全優先序 `credit_stress (0.35) > high_vol_stress (0.50) > insufficient_macro_data (0.50) > choppy_neutral (0.75) > bull_low_vol (1.00)` 判定狀態（僅使用 `available_at <= decision_at`，`live_pit` 另驗 `ingested_at <= decision_at`），確保缺值永不誤落入較寬鬆曝險。

#### Scenario: Cross-timezone US close never leaks into same-day Taiwan decision
- **WHEN** 計算台股 `t` 日（`18:00 Asia/Taipei`）之 Regime，資料庫中存在美股 `t` 日收盤（`16:00 America/New_York`）寫入之 `VIX` 或 `HYG_IEF_PRICE_RATIO`
- **THEN** 分類器依 UTC 時間戳嚴格排除美股 `t` 日收盤資料，僅使用 `available_at <= decision_at(t)` 之既有觀測值

#### Scenario: Regime allocator supersedes legacy macro gate without double scaling
- **WHEN** `StrategySpec` 同時帶有預設 `use_macro_regime_gate=True` 與啟用之 `regime_allocator`
- **THEN** 系統以 `regime_allocator` 作為單一宏觀曝險上限權威輸出 `effective_max_total_weight`，不重複相乘舊閘門折數

#### Scenario: Missing or null-timestamp covariates trigger conservative fallback without overriding stricter stress caps
- **WHEN** 某交易日未觸發更嚴格之 `credit_stress`（`0.35`）或 `high_vol_stress`（`0.50`），且欠缺任一必要非空 `available_at` 之總經或基準序列
- **THEN** 分類器標記 `regime_id: "insufficient_macro_data"` 並套用保守曝險上限（預設 `0.50`），絕不放寬至 `choppy_neutral` 或 `bull_low_vol` 且不產生 `NaN`
