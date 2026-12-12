# Proposal

## Why

完成 Plan 1–3 後，系統已具備多袖套／Regime 配權、Factor Lab 統計診斷與三大 PIT Alpha 模組，但仍需在終端機執行 CLI；現有網頁「回測證明 & 模擬盤」為嚴格唯讀檢視頁。為讓管理員能安全地於瀏覽器組裝多策略實驗、檢視歸因與 Factor Lab 診斷，同時不干擾線上 `read_only=True` DuckDB 查詢與唯讀審計邊界，須建構具備嚴格認證、SQLite WAL 任務佇列與子行程隔離的「Quant Research Workbench」。

## What Changes

- **獨立 SQLite WAL 任務與策略範本庫 ＋ 隔離子行程排程器 (`backtest/workbench_jobs.py`、`api/main.py`)**：
  - 將 `backtest_jobs` 狀態機與命名策略組合收藏表 **`workbench_presets`** 儲存於獨立 SQLite WAL（`data/storage/workbench_jobs.sqlite`），徹底避免與 FastAPI 線上 `read_only=True` DuckDB 連線發生單行程 RO/RW 設定衝突；重型計算於隔離 `spawn` 子行程（`max_workers=1`、佇列上限 `4`）執行，先 RO 讀快照後關閉連線於記憶體運算，僅最後寫入結果時短暫取得 `core/duckdb_lock.py` 寫鎖。
  - 支援明確狀態機（`queued -> running -> committing -> succeeded` 或 `cancelling -> cancelled | failed`）、排程器持有控制代碼硬終止取消、每任務柵欄鎖（`fcntl.flock`）防孤兒行程晚寫，以及 FastAPI `lifespan` 依 `fcntl.flock` 與心跳租約執行 `committing` 冪等對帳復原。
- **嚴格認證與完整工作台 REST 端點 (`api/routes/workbench.py`、`api/schemas.py`)**：
  - 維持 `api/routes/paper.py` 100% GET 唯讀不動；新增全部受管理員認證（`Passkey` Cookie 或 `WATCHLIST_API_KEY`，預設 Fail-Closed `401`）之 `/api/v1/workbench/*` 端點群（回測提交、Factor Lab 提交、任務查詢／取消、命名策略範本 CRUD、多組回測並排比較 `/runs/compare`、袖套歸因與 Factor Lab 結果讀取）。
  - 修正 Cookie 寫入 CSRF 檢查：僅在 API Key 驗證成功時免驗 Origin，凡以 Passkey Cookie 認證之寫入強制要求非空且精確含 scheme／host／port 之同源 `Origin`（含 `/cancel`）；採手動 Pre-Parse 本文解析（`<= 64 KB`）落實狀態碼順序 `IP 限流 429 -> 認證 401 -> CSRF 403 -> 參數驗證 422 -> 佇列配額 429 -> 404/409 -> 503`，並禁止前端偽造 `run_id` 或防作弊旗標（`extra="forbid"`，互動回測預設 `no_oos_parameter_selection=false`）。
- **授權漸進解鎖之互動前端工作台 (`api/static/js/workbench.js`、`api/templates/partials/tab_backtest_paper.html`)**：
  - 維持訪客零寫入控制項之唯讀稽核視圖；管理員解鎖後漸進顯示多袖套勾選、Regime／中性化／ADMM 調參、背景任務追蹤、**命名策略範本收藏／載入與 2–5 組投組並排比較**、**分 Regime 績效矩陣與滾動 60 日失靈區間（Regime 色塊背景）**、袖套權重時序／歸因表與 Factor Lab（RankIC、Quintile、衰減曲線、相關矩陣熱圖）；手動金鑰僅存 JS 記憶體且錯誤訊息純文字渲染防 XSS。
- **非目標（Non-Goals）**：
  - 嚴禁觸發真實券商下單、即時外部抓網或開放未認證訪客查詢私有實驗結果。

## Capabilities

### New Capabilities

- `quant-research-workbench`: 定義受認證隔離之 SQLite WAL 任務狀態機、子行程離線研究排程、嚴格 CSRF、伺服器主導防作弊旗標與硬取消生命週期契約。

### Modified Capabilities

- `fastapi-rest-service`: 新增獨立於唯讀 `paper.py` 之外的 `/api/v1/workbench/*` 完整管理員端點群、精確狀態碼優先序與 `lifespan` 啟動復原需求。
- `web-dashboard-ui`: 升級「回測證明 & 模擬盤」分頁，依授權狀態漸進解鎖互動研究工作台、袖套歸因與 Factor Lab 視覺化且維持訪客唯讀與前端安全衛生。

## Impact

- **前置依賴**：Plan 1（`multi-sleeve-regime-allocator`）、Plan 2（`factor-research-lab`）與 Plan 3（`pit-alpha-library-expansion`）。
- **新增檔案**：`backtest/workbench_jobs.py`、`api/routes/workbench.py`、`api/static/js/workbench.js`、`test/test_workbench_jobs.py`、`test/test_api_workbench.py`、`test/test_workbench_ui.py`
- **修改檔案**：`api/main.py`、`api/schemas.py`、`api/templates/index.html`、`api/templates/partials/tab_backtest_paper.html`、`api/static/js/backtest-paper.js`、`api/static/js/app.js`、`docs/CHANGELOG.md`、`README.md`
- **相依套件**：無新增外部 Broker（純 FastAPI + Python 內建 `sqlite3` / `multiprocessing(spawn)` + DuckDB `core/duckdb_lock.py`）。
