# Spec Delta: web-dashboard-ui

## ADDED Requirements

### Requirement: Read-Only Backtest Proof and Paper Portfolio Dashboard Tab
前端儀表板 SHALL 提供唯讀「回測證明 & 模擬盤」分頁（支援桌面與行動端 RWD、深淺主題與繁中／英文切換），以 Chart.js 與結構化卡片呈現：（1）**四大證明 KPI 卡**（CAPM 年化 Alpha 含 HAC t-stat／p-value、超額報酬 Sharpe 含 95% 信賴區間、Max Drawdown 與交易日水下天數、Beta 與 Information Ratio）；（2）**四項正交防作弊稽核燈號**與 `report_tier` 誠實分級標示；（3）**淨值曲線 vs 同幣別大盤基準（`0050.TW` / `SPY`）** 互動折線圖；（4）**多資金規模容量衰退表**與**多策略同台 PK 表**（區分污染與純淨區段）；（5）**模擬帳戶總覽與切換器**（顯示 `simulated: true` 標示、現金、持倉、已實現／未實現損益、凍結設定指紋、Kill-Switch 狀態與分頁歷史交易表）。

該分頁 MUST 嚴格維持唯讀邊界，不渲染任何建立帳戶、重設資金、觸發調倉或真實下單操作；私有端點憑證僅由使用者於前端輸入並存於瀏覽器本機狀態（嚴禁硬編碼），遇 `401`、`404`（尚無回測或帳戶資料）與 `503`（資料庫鎖忙碌）皆須顯示清楚提示而不中斷主站其餘分頁。

#### Scenario: User inspects a verified backtest run and equity curve against benchmark
- **WHEN** 使用者切換至「回測證明 & 模擬盤」分頁並選取一筆回測紀錄
- **THEN** 畫面渲染四大證明 KPI 卡、四顆防作弊稽核燈號、策略淨值 vs 大盤基準折線圖、容量掃描表與同台 PK 表，且所有 `null` 指標（如基準缺漏或樣本不足）清楚顯示為「資料不足／不適用」而非 `NaN`

#### Scenario: Unauthorized or empty state degrades gracefully without exposing write controls
- **WHEN** 訪客未輸入 API 憑證或後端尚無任何回測／模擬帳戶紀錄
- **THEN** 頁面明確提示需要授權憑證（`401`）或尚無紀錄（`404`/空狀態），不顯示任何建立／重設／下單按鈕，且不影響操盤看板與其他分頁運作
