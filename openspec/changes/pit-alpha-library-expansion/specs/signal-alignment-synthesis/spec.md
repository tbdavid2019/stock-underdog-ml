# Spec Delta: signal-alignment-synthesis

## ADDED Requirements

### Requirement: Full-Dimension Strict PIT Alignment Mode with Explicit Decision Timestamp
`data/signal_alignment.py::compute_signal_alignment()` SHALL 支援 `strict_pit=True` 與必填具時區之 `as_of: datetime` 參數；在該模式下所有參與維度均 MUST 通過 `available_at <= as_of AND ingested_at <= as_of` 驗證（模型僅讀 `ForecastStore` 嚴禁回退舊 `predictions` 表），缺乏可驗證雙時間戳之維度 MUST 標記為 `unavailable` 並輸出 `pit_verified` 狀態表。

#### Scenario: Strict PIT alignment rejects naive as_of and marks unverified dimensions unavailable
- **WHEN** 以 `strict_pit=True` 與具時區 `as_of` 呼叫訊號對齊，而 `forecast_records` 無有效紀錄且 Podcast 維度缺乏 `ingested_at`
- **THEN** 系統不回退查詢舊 `predictions` 表，將無紀錄或無雙時間戳之維度標記 `unavailable` 與 `pit_verified: false`，若傳入 naive `as_of` 則立即拋出 `ValueError`
