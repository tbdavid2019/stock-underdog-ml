# Spec Delta: quant-research-workbench

## Purpose

定義認證隔離之非同步量化研究工作台排程引擎，透過獨立 SQLite WAL 原子狀態機、單一持有鎖排程器、`spawn` 子行程執行、嚴格同源 CSRF 與可對帳發布邊界，確保安全可控取消與零行程內 DuckDB 衝突。

## ADDED Requirements

### Requirement: Strict Auth Method Binding, Canonical Origin CSRF and Honest OOS Flags
系統 SHALL 透過單一認證依賴回傳已驗證之 `auth_method`（`"api_key"` 或 `"passkey"`；未設 `WATCHLIST_API_KEY` 一律回 `401`）。凡 `auth_method == "passkey"` 之寫入請求（含取消）MUST 比對標準化之精確應用來源（含 scheme、host 與 port，拒絕空／`null`／跨 port `Origin`）否則回 `403`；請求設 `extra="forbid"`，伺服器主導 `run_id` 與防作弊旗標，互動實驗預設 `no_oos_parameter_selection: false`。

#### Scenario: Cookie write with missing, null, cross-port Origin or invalid header fails CSRF
- **WHEN** 請求攜帶有效 Passkey Cookie，但 `Origin` 為空、`"null"` 或不同 port（即使夾帶無效 `X-API-Key`）
- **THEN** 系統判定 `auth_method="passkey"`，不因無效 Header 跳過並立即回傳 `403`

#### Scenario: Caller attempting to forge proof flags or run_id is rejected
- **WHEN** 已認證管理員在提交請求中夾帶 `no_survivorship_bias: true` 或自訂 `run_id`
- **THEN** 伺服器於手動解析 `Model.model_validate_json()` 時拒絕未宣告欄位並回傳 `422`

### Requirement: Atomic SQLite WAL Queue, Fenced Scheduler and Isolated Subprocess
系統 SHALL 以 `BEGIN IMMEDIATE` SQLite WAL 交易原子執行配額檢查與單一勝出任務認領（`max_workers=1`、`MAX_QUEUED_JOBS=4`，飽和回 `429 + Retry-After`），由跨行程 `fcntl.flock` 鎖保護單一排程器與租約（`worker_lease_id` + `heartbeat_at`，禁以裸 PID 判活）。計算於頂層可 pickle 之 `spawn` 子行程先 RO 讀完關閉再執行，寫回 DuckDB 採寫鎖與跨行程檔案鎖退避（逾時回 `503`）。

#### Scenario: Concurrent submissions respect queue cap atomically without RO/RW conflict
- **WHEN** 兩筆已認證提交於佇列剩 1 格時併發到達，且背景子行程執行期間線上持續發起 `GET /api/v1/paper/*`
- **THEN** `BEGIN IMMEDIATE` 僅放行 1 筆回 `202`、另 1 筆回 `429 + Retry-After`，且背景與線上讀取不觸發同行程 DuckDB 設定衝突

### Requirement: Durable Fenced Committing Boundary, Owner Cancellation and Sanitized Errors
系統 SHALL 落實不可變終態狀態機（`queued -> running -> committing -> succeeded` 或 `cancelling -> cancelled | failed`）：子行程全程持有每任務 `fcntl.flock` 柵欄鎖，發布前於寫鎖內以 SQLite `UPDATE ... WHERE job_id=? AND status='running' AND worker_lease_id=?` 原子轉 `committing`（受影響列數為 0 即中止不寫 DuckDB，進入後取消回 `409`）；啟動復原 MUST 先無條件吊銷舊租約再搶任務鎖對帳 DuckDB `result_run_id`，錯誤訊息禁洩漏路徑或金鑰。

#### Scenario: Crash during committing reconciles idempotently without losing committed run
- **WHEN** 子行程於 `committing` 階段寫入 `backtest_runs` 後、更新 SQLite 前異常終止，伺服器重啟復原
- **THEN** 排程器在取得 `fcntl.flock` 後查核 `result_run_id` 已存於 DuckDB 並冪等補轉為 `succeeded`，若不存在則轉為淨化之 `failed`

### Requirement: Named Strategy Presets Library and Multi-Run Regime Comparison
系統 SHALL 於 SQLite WAL 建立 `workbench_presets`（含 `schema_version`、`COLLATE NOCASE` 唯一名稱、上限 `100` 筆、重名回 `409`、走 `<= 64 KB` Pre-Parse 與 `extra="forbid"` 驗證）；`GET /runs/compare` MUST 去重並限 `2..5` 筆、預設拒絕跨市場（`422` 除非 `allow_cross_market=true`），同時回傳 `full_run_kpis`、共同交集重基準 `1.0` 之 `aligned_overlap`、`compatibility_warnings` 與舊 DB 降級。

#### Scenario: Admin saves validated preset and compares compatible or mismatched runs safely
- **WHEN** 已認證管理員建立重複名稱範本，或查詢 `GET /api/v1/workbench/runs/compare?run_ids=r1,r2` 比較兩筆不同起迄日（同市場）回測
- **THEN** 重名範本回 `409` 而不拋 `500`；並排比較回傳 `compatibility_warnings: ["date_range_mismatch"]`、`full_run_kpis` 與重基準至 `1.0` 之 `aligned_overlap`（跨市場未帶允許旗標回 `422`、不存在回 `404`）
