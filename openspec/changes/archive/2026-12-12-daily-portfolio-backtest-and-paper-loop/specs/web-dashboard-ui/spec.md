# Spec Delta: web-dashboard-ui

## ADDED Requirements

### Requirement: Read-Only Backtest Proof and Paper Portfolio Dashboard Tab
前端儀表板 SHALL 提供唯讀「回測證明 & 模擬盤」分頁（支援 RWD、深淺主題與繁中／英文切換），呈現四大證明 KPI、四項正交防作弊燈號與 `report_tier`、淨值 vs 基準折線圖、容量衰退表、同台 PK 表及模擬帳戶持倉與交易明細，且 MUST 嚴格維持唯讀邊界（無建立、重設、調倉或真實下單控制項，憑證僅存於瀏覽器本機狀態）。

#### Scenario: User inspects a verified backtest run and equity curve against benchmark
- **WHEN** 使用者切換至「回測證明 & 模擬盤」分頁並選取一筆回測紀錄
- **THEN** 畫面渲染四大證明 KPI 卡、四顆防作弊稽核燈號、策略淨值 vs 大盤基準折線圖、容量掃描表與同台 PK 表，且所有 `null` 指標（如基準缺漏或樣本不足）清楚顯示為「資料不足／不適用」而非 `NaN`

#### Scenario: Unauthorized or empty state degrades gracefully without exposing write controls
- **WHEN** 訪客未輸入 API 憑證（`401`）、後端尚無任何回測／模擬帳戶紀錄（`404`）或資料庫寫入鎖忙碌（`503`）
- **THEN** 頁面明確顯示對應狀態提示（授權需求、尚無紀錄或資料庫忙碌稍後重試），不顯示任何建立／重設／下單按鈕，且不影響操盤看板與其他分頁運作
