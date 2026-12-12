# Spec Delta: web-dashboard-ui

## ADDED Requirements

### Requirement: Progressive Auth-Gated Interactive Research Workbench UI
系統 SHALL 將互動工作台邏輯獨立封裝於 `/static/js/workbench.js`（掛載至 `index.html` importmap），於「回測證明 & 模擬盤」分頁依授權狀態漸進顯示：未認證訪客 DOM 不得渲染任何提交或取消控制項；手動金鑰僅存於 JS 記憶體（禁存 `localStorage`/URL），錯誤訊息一律純文字渲染防 XSS。

#### Scenario: Unauthenticated visitor sees strict read-only audit DOM
- **WHEN** 訪客未登入 Passkey 且未輸入管理員金鑰開啟回測分頁
- **THEN** 頁面維持原有唯讀稽核視圖，DOM 中零個提交回測、取消或修改控制項

#### Scenario: Authenticated admin submits multi-sleeve or Factor Lab job and tracks progress
- **WHEN** 管理員透過 Passkey 解鎖後勾選多袖套與中性化設定並點擊執行
- **THEN** 前端發送 `POST /api/v1/workbench/jobs/backtest`、自動輪詢 `GET /api/v1/workbench/jobs/{job_id}`，並於完成後載入對應 `run_id` 與歸因圖表

### Requirement: Sleeve Attribution, Regime Diagnostics, Presets and Factor Lab Analytics
工作台前端 SHALL 以 Chart.js 與終端風格表格呈現命名策略範本收藏／載入、2–5 組投組並排比較、分 Regime 績效矩陣（標示 `< 10` 日樣本不足）、帶 Regime 色塊背景之滾動 60 日超額報酬／RankIC 失靈期高亮圖、袖套動態權重與歸因對帳表，以及 Factor Lab（RankIC、Quintile、衰減、相關熱圖），支援雙主題切換且零寫死假資料。

#### Scenario: Factor Lab and sleeve attribution charts update cleanly on theme toggle
- **WHEN** 管理員載入 Factor Lab 結果與多袖套歸因後切換深／淺色主題
- **THEN** 所有 Chart.js 實例立即重繪對應網格與文字對比色，相關矩陣清晰呈現正負共線強度
