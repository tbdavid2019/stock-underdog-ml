# Design

## Context

Plan 1–3 已建立多袖套回測、Factor Lab 與 PIT Alpha 模組，既有 `api/routes/auth.py` 支援 WebAuthn Passkey 管理員登入與 `WATCHLIST_API_KEY`。但實作上有四項核心系統邊界須事前鎖死：（1）FastAPI 宣告 Pydantic Body 參數時 `await request.json()` 早於 `Depends` 執行；（2）DuckDB 禁止同行程同時開 RO/RW，且跨行程寫鎖與 RO 讀取仍可能短暫爭用檔案鎖；（3）裸 PID 判活有 PID 重用與多 worker 競爭風險；（4）WebAuthn RP 允許跨 port，但 Cookie 不分 port。本設計以最小依賴完整封閉上述四項邊界。

## Goals / Non-Goals

**Goals:**
- 透過「SQLite WAL `BEGIN IMMEDIATE` 原子佇列 ＋ `fcntl.flock` 單一排程器租約 ＋ 隔離 `spawn` 子行程 ＋ `committing` 發布邊界」確保並發安全、硬取消與崩潰冪等對帳。
- 透過手動 Body 解析（`request: Request` + 64 KB 上限 + `Model.model_validate_json()`）嚴格實現 `IP 429 -> 認證 401 -> CSRF 403 -> 參數 422 -> 佇列 429 -> 404/409 -> 503`。
- 保持 `api/routes/paper.py` 100% 唯讀與訪客 DOM 零寫入元件。

**Non-Goals:**
- 不提供多租戶權限分級（僅單一管理員角色）或外部 Celery/Redis 依賴。
- 不透過網頁執行即時行情抓取或真實券商下單。

## Decisions

1. **原子 SQLite WAL 佇列、`fcntl.flock` 單一排程器與 `committing` 發布協議**：
   - **選擇**：使用 Python `sqlite3`（WAL、`busy_timeout=5000`）於 `data/storage/workbench_jobs.sqlite` 建立並管理 `backtest_jobs` 資料表（欄位：`job_id`, `job_type`, `status`, `worker_lease_id`, `heartbeat_at`, `payload_json`, `result_run_id`, `error_message`, `created_at`, `updated_at`）與 `workbench_presets` 資料表（欄位：`preset_id`, `name TEXT NOT NULL COLLATE NOCASE UNIQUE`, `schema_version INTEGER NOT NULL DEFAULT 1`, `description`, `market`, `preset_type`, `payload_json`, `source_run_id`, `research_family_id`, `tags_json`, `created_at`, `updated_at`；上限 `MAX_WORKBENCH_PRESETS = 100`，名稱正規化 `strip()` 限 `1..80` 字，重名 `sqlite3.IntegrityError` 轉為 `409 Conflict`，讀取回傳 `is_compatible: bool` 容忍未來 Schema 演進）。
   - **原子配額與單一認領**：`POST` 提交在 `BEGIN IMMEDIATE` 內檢查 `COUNT(*) WHERE status IN ('queued','running','committing','cancelling') < 1 + MAX_QUEUED_JOBS` 並寫入 `queued`；背景排程器以跨行程 `fcntl.flock`（`data/storage/workbench_scheduler.lock`）確保即使部署多 worker 也僅單一實例認領與調度任務，認領同樣使用 `BEGIN IMMEDIATE` 確認不存在其他 `running/committing/cancelling` 任務並寫入新 `worker_lease_id` 與 `heartbeat_at`。
   - **隔離 `spawn` 子行程與雙重柵欄發布邊界**：執行入口為頂層可 pickle 函式（僅接收基本型別路徑／JSON 字串），啟動後立即取得每任務專屬 `fcntl.flock`（`data/storage/workbench_job_<job_id>.lock`）並持續持有至退出；取得任務鎖後**立即於讀取 DuckDB 與運算前**在 SQLite 檢查 `SELECT 1 FROM backtest_jobs WHERE job_id=? AND status='running' AND worker_lease_id=?`（若租約已被復原吊銷則直接退出，杜絕延遲孤兒子行程與新任務並發計算）。確認有效後先以 `read_only=True` 讀完本地 PIT 快照並關閉連線於記憶體運算；落盤前在 `core/duckdb_lock.py` 寫鎖內再以 SQLite `BEGIN IMMEDIATE` 執行單條條件更新 `UPDATE backtest_jobs SET status='committing', result_run_id=? WHERE job_id=? AND status='running' AND worker_lease_id=?`（若 `rowcount == 0` 立即中止絕不寫入 DuckDB，一旦進入 `committing` 則 `/cancel` 回 `409 Conflict`），通過才寫入 DuckDB（含短退避重試），寫畢再轉 `succeeded`。
   - **安全取消與 `lifespan` 無條件吊銷柵欄復原**：`POST /cancel` 僅原子把 `queued` 直接改 `cancelled`、或把 `running` 改 `cancelling`；擁有該 `multiprocessing.Process` 控制代碼的排程器偵測到 `cancelling` 後呼叫 `proc.terminate()` → `join(5)` → `kill()`。重啟時 `api/main.py` `lifespan` 在取得 `workbench_scheduler.lock` 後，對每筆遺留 `running`/`cancelling`/`committing` 任務 MUST **第一步即在 SQLite 無條件吊銷其舊 `worker_lease_id`**（即使該子行程尚未搶到任務鎖，之後發布也必然因租約不符而中止），接著嘗試非阻塞取得 `workbench_job_<job_id>.lock` 確認子行程已退出（未退出則延後重試不提前判死），取得鎖後對 `committing` 查核 DuckDB `result_run_id` 冪等對帳為 `succeeded` 或 `failed`。
2. **Pre-Parse 狀態碼順序與嚴格精確來源 CSRF**：
   - **選擇**：所有接收 JSON 本文之寫入端點（`POST /jobs/backtest`、`POST /jobs/factor-lab`、`POST /presets`）路由簽名一律接收 `request: Request`（路徑參數 `job_id`/`preset_id` 維持 `str` 於認證後再驗格式，避免 `422` 搶跑於 `401`/`403` 前），讓 Router/Route `Depends` 依序執行：（1）`paper_limiter.check`（`429`）→（2）`verify_workbench_access` 回傳 `auth_method: Literal["api_key", "passkey"]`（未設金鑰或無效一律 `401`）→（3）**所有 `POST` 與 `DELETE` 端點**（含 `/presets`、`/presets/{preset_id}`、`/jobs/{job_id}/cancel`）執行 `enforce_workbench_csrf`（只要 `auth_method == "passkey"`，強制 `Origin` 非空、正規化大小寫與尾斜線，且**精確比對應用規範 Origin 含 scheme + host + port**，拒絕 `null`、空值或跨 port 回 `403`）。接著在 Handler 內讀取 `<= 64 KB` 本文並以 `Model.model_validate_json()`（`extra="forbid"`、限制 `<= 10` 年、`<= 100` 檔、禁止自訂 `run_id`／防作弊旗標）轉為 `422`；最後執行佇列／上限檢查（`429 + Retry-After`）與重名檢查（`409`）。互動實驗一律預設 `no_oos_parameter_selection = False`（除非執行凍結 Walk-Forward 驗證）。
3. **完整 REST 端點清單、並排比較安全邊界與舊 DB 容錯**：
   - **端點清單**（全掛載於 `/api/v1/workbench` 且全需管理員認證；所有 `POST`/`DELETE` 強制走 Pre-Parse `IP 429 -> 401 -> 403 -> 422`）：`POST /jobs/backtest`、`POST /jobs/factor-lab`、`GET /jobs`（`limit 1..50`）、`GET /jobs/{job_id}`、`POST /jobs/{job_id}/cancel`、`GET /runs/{run_id}/attribution`（攔截舊未遷移 DB 之 `duckdb.BinderException` 或 `NULL` 欄位安全回傳空結構）、`GET /runs/compare`（去重限制 `2..5` 筆 `run_id`；預設跨市場回 `422` 除非 `allow_cross_market=true`；輸出 `compatibility_warnings`、`full_run_kpis`、共同日期交集重基準至 `1.0` 之 `aligned_overlap`、`by_regime` 摘要與誠實旗標，不含逐股持倉大物件，同樣容錯舊 DB 缺欄）、`GET /factor-runs`、`GET /factor-runs/{run_id}`、`GET /presets`、`POST /presets`、`DELETE /presets/{preset_id}`（不存在回 `404`）。

## Risks / Trade-offs

- **[Risk] 跨行程 DuckDB 寫入與線上密集 RO 讀取短暫衝突** → **Mitigation**: 子行程僅於最後單列寫入時持寫鎖並具短退避重試；線上 API 既有 `503` 攔截 `DuckDBBusyError` 與 `duckdb.IOException`。
- **[Risk] `TestClient(app)` 單元測試環境沒有預先建立 SQLite/DuckDB 檔案** → **Mitigation**: `lifespan` 復原優雅處理缺失檔案或忙碌鎖，不阻礙測試或唯讀模式啟動。

## Migration Plan

1. 實作 `backtest/workbench_jobs.py`（SQLite WAL `BEGIN IMMEDIATE` + `fcntl.flock` + `spawn` 頂層入口 + `committing` 發布對帳）與單元測試。
2. 實作 `api/routes/workbench.py`（手動 Pre-Parse Body 驗證 + 精確 Origin CSRF）、`api/schemas.py` 與 `api/main.py` `lifespan`。
3. 建立 `api/static/js/workbench.js`、註冊 `index.html` importmap、更新 `tab_backtest_paper.html`、重編 CSS 並驗證訪客唯讀 DOM 與雙主題 UI 測試。
