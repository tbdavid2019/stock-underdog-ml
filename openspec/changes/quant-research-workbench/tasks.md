# Tasks

## 1. Atomic SQLite WAL Job Store, Fenced Scheduler & Subprocess Runner

- [ ] 1.1 建立 `backtest/workbench_jobs.py`，於獨立 SQLite WAL（`data/storage/workbench_jobs.sqlite`）建立 `backtest_jobs` 與 `workbench_presets` 表並實作 `BEGIN IMMEDIATE` 原子配額檢查／單一認領、`fcntl.flock` 跨行程單一排程器鎖與 `worker_lease_id`/`heartbeat_at` 租約、頂層可 pickle 之 `multiprocessing(spawn)` 子行程執行器（取得 `workbench_job_<job_id>.lock` 後立即於讀庫／運算前驗證 `status='running' AND worker_lease_id=?` 防止延遲孤兒並發計算，互動回測預設 `no_oos_parameter_selection=False`）、寫鎖內 `UPDATE backtest_jobs SET status='committing' WHERE job_id=? AND status='running' AND worker_lease_id=?` 原子發布（`rowcount==0` 絕不寫 DuckDB、進入後取消回 `409`）、排程器自有控制代碼硬終止取消、啟動先無條件吊銷舊租約再搶任務鎖對帳復原及錯誤淨化；新增 `test/test_workbench_jobs.py` 驗證併發提交配額原子性、範本 CRUD 持久化、並發 RO 讀取無同行程衝突、取消競爭與延遲孤兒雙重柵欄測試，執行全綠。

## 2. Authenticated Pre-Parse REST API (`api/routes/workbench.py`) & Lifespan

- [ ] 2.1 在 `api/schemas.py` 定義 `extra="forbid"` 嚴格模型（限日期 `<= 10` 年、股票池 `<= 100` 檔、禁止自訂 `run_id` 或防作弊旗標），建立 `api/routes/workbench.py` 掛載 12 個管理員端點（含 `GET/POST/DELETE /presets` 與 `GET /runs/compare`）；所有 `POST`/`DELETE`（含 `POST /presets` 與 `DELETE /presets/{preset_id}`）路徑參數維持 `str` 並採手動 Pre-Parse（`<= 64 KB`）使 Router `Depends` 嚴格先執行 `IP 429 -> verify_workbench_access 401 -> enforce_workbench_csrf 403`（比對精確含 scheme/host/port 應用 Origin）再進行 `Model.model_validate_json`（`422`）、重名衝突（`409`）與配額檢查（`429 + Retry-After`）；`GET /runs/compare` 實作去重 `2..5` 筆、預設跨市場 `422`、`compatibility_warnings`、`full_run_kpis`、`aligned_overlap` 與舊 DB `BinderException` 降級；於 `api/main.py` 加入 `lifespan` 優雅復原並維持 `api/routes/paper.py` 100% 唯讀。
- [ ] 2.2 新增 `test/test_api_workbench.py` 驗證未認證畸形 JSON＋滿佇列必回 `401`（含 `POST /presets`）、`Origin: null`/空 Origin/跨 port/無效 Header＋Cookie 必回 `403`（含 `DELETE /presets/{id}`）、偽造防作弊旗標回 `422`、重名範本回 `409`、跨市場比較預設 `422` 與 `aligned_overlap` 對齊、併發滿佇列回 `429 + Retry-After`、進入 `committing` 取消回 `409`、未遷移 DB 歸因／比較回空結構，並重跑 `test/test_api_paper_and_backtest.py` 確認唯讀邊界零迴歸，執行全綠。

## 3. Auth-Gated Interactive Workbench Frontend UI

- [ ] 3.1 建立獨立模組 `api/static/js/workbench.js` 並註冊於 `api/templates/index.html` importmap，更新 `api/templates/partials/tab_backtest_paper.html`、`api/static/js/backtest-paper.js` 與 `api/static/js/app.js`：未認證訪客 DOM 零寫入元件；手動金鑰僅存 JS 記憶體且錯誤訊息純文字渲染；管理員解鎖後漸進顯示多袖套與 Regime／中性化／ADMM 表單、命名策略範本收藏／載入抽屜、2–5 組投組並排比較表、任務進度與取消按鈕，以及分 Regime 績效矩陣、帶 Regime 色塊背景之滾動 60 日失靈期高亮圖、袖套權重時序、歸因對帳表與 Factor Lab（RankIC、Quintile、衰減曲線、相關熱圖），執行 `bash scripts/build_css.sh` 重編 CSS。
- [ ] 3.2 新增 `test/test_workbench_ui.py` 驗證 SSR 頁面結構、importmap 掛載 `/static/js/workbench.js`、訪客零控制項、無硬編碼金鑰／無 `localStorage` 存金鑰／無 `v-html` 錯誤渲染與雙主題 i18n 鍵值；更新 `docs/CHANGELOG.md` 與 `README.md` 記錄工作台權限邊界與功能限制，執行相關 API/UI 測試全綠。
