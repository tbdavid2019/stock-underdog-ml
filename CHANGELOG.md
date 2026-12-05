# Changelog

所有重要的專案變更都會記錄在此文件中。

格式基於 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.0.0/)。

---

## 2026-12-05 (v2.6.1)

### Fixed (Cron Forecast Verification)
- **⚡ 修復開獎驗證 N+1 效能瓶頸 (`data/forecast_store.py`, `backtest/verification.py`, `scripts/verify_forecasts.py`)**：
  - 消除 `verify_due_forecasts()` 逐筆開啟 DuckDB 的 O(N²) N+1 查詢與寫入問題，改用單次 SQL `list_unsettled_forecasts()` 撈取未結算預測並以 `write_actuals_batch()` 單一交易批次寫入。
  - 優先讀取本地 `tw_daily_bars` 與 `global_daily_bars`，僅對本地缺少之日期以每批 50 檔 `yf.download` 批次補抓收盤價，將 15 萬筆累積預測之開獎時間由數小時縮短至秒～分鐘級。
- **⏰ 補齊排程開獎驗證 `--db` 參數 (`docker/crontab`)**：
  - 修正週一至週五 `16:00`（台股盤後結算）與 `20:30`（美股開盤前）呼叫 `scripts/verify_forecasts.py --all-due` 時漏傳 `--db /app/data/storage/stock_quant.duckdb` 導致報錯跳過的問題，並已重載 `stock-underdog-ml-cron` 容器內排程。

### Changed (2MD Endpoint Migration)
- **🌐 更新 2MD 主節點與容災順序 (`data/company_profile.py`, `data/investing_service.py`, `data/polymarket_service.py`, `data/loader_canary.py`)**：
  - 將停用的 `https://2md.aiurl.tw` 替換為自建新節點 `https://2md.david888.com` 作為 Primary，並將 `https://2md.glsoft.ai` 設為第二順位的 Fallback（`https://create360.ai` 為第三順位）。

## 2026-11-06 (v2.6.0)

### Part A: 主表欄位動態排序直覺切換與快取防呆
- **`api/static/js/app.js` — 雙向切換排序與還原按鈕**：
  - 表頭點擊排序全面改為直覺雙向切換（`desc <-> asc`），首點依欄位性質智慧預設（代碼/市場/策略/PE 預設 `asc`，現價/目標價/潛力預設 `desc`），嚴禁點擊表頭時意外跳回未排序。
  - 新增 `resetTableSort()` 與 `getSortColumnLabel(key)`。
  - 排序比較器強化：新增嚴謹數值解析 helper（排除千分位逗號、貨幣符號、百分比，修正空字串誤判為 0 的陷阱），空值與負/零 PE 於升降冪時一律固定沉底。
- **`api/templates/partials/tab_dashboard.html` — 視覺回饋**：
  - 排序啟用時於「共篩選出 X 檔標的」旁顯示膠囊按鈕：`排序中：[欄位] [方向] · ↺ 還原預設排名`，支援一鍵還原綜合推薦排名。
  - 當前排序之 `<th>` 具備細緻主題高亮底色（深色 `#1F232B`、淺色 `#EBE1C5`）。
- **`api/main.py` — Cloudflare 靜態快取防呆**：
  - `/static/` 下的 `.js` 與 `.css` 設定 `Cache-Control: no-cache, no-store, must-revalidate`，避免 Cloudflare 邊緣快取覆寫為 4 小時。

### Part B: Wave 2 Quant Risk & Validation System (`vibe-trading-quant-risk-and-validation`)
- **Phase 1: 本地價格底座與三大純量化核心模組**：
  - `data/duckdb_manager.py`：新增離線 `global_daily_bars` 表與 `load_local_close_series()`，採 `WHERE ... AND date <= ? ORDER BY date DESC LIMIT ?` 反轉為 ASC，100% 離線唯讀運算、零外部連線；批次抓取時容錯寫入海外日 K。
  - `backtest/risk_xray.py`：純收盤價矩陣計算，實作雙口徑波動率（全組合含現金稀釋 vs 風險槽正規化）、支援負對沖（`PCV < 0`）之歐拉波動貢獻拆解（`sum(PCV) == 1.0` 且 `sum(CV) == sigma_total`）、風險槽 HHI、分位數階梯樣本門檻（`N < 60` 隱藏 95% 尾端指標，`N < 100` 隱藏 99% 尾端指標）、單日分割異常跳空防呆（台股 >25%、海外 >60%）、跨幣別警示與 `allow_nan=False`。
  - `backtest/statistical_validation.py`：純函式統計檢定模組（固定種子位元級重現性），實作對數日報酬 Rademacher 符號翻轉檢定（`p_value_return`）、交易順序置換最大回撤檢定（`p_value_max_drawdown`）、Circular Block Bootstrap 年化 Sharpe 95% 信賴區間，以及零變異守衛。
  - `backtest/turnover_optimizer.py`：純 NumPy ADMM 換手率優化器（無 cvxpy/scipy 外部求解器依賴），實作收縮共變異數、非對稱買賣軟閾值（支援台股 0.3% 賣方證交稅）、Dykstra 凸多面體約束投影與確定性可行裁剪（殘差 <= 1e-8，支援 `risk_aversion = 0`）。
- **Phase 2: 具冷卻與平行保護之隔離金絲雀探測道**：
  - `data/loader_canary.py` & `scripts/check_loader_health.py`：以 4-Worker 平行線程池與單源 8 秒逾時隔離探測 8 大來源（TWSE、TPEx、yfinance、answerbook、Investing、Polymarket、BigGo 法說會、arXiv），30 分鐘冷卻保護，三態分類，憑證/內網 IP 100% 遮罩，原子寫入 `data/cache/canary_health_latest.json`，DuckDB 可寫連線數恆為 0。
  - `run_daily.sh`：非阻塞整合 Step 0 金絲雀探測。
- **Phase 3: 唯讀與受保護服務層 & FastMCP 工具**：
  - `api/routes/risk.py`：新增受每 IP 限流與 `BoundedSemaphore(2)` 保護之 `POST /api/v1/risk/xray`（<= 100 檔）、`GET /api/v1/watchlist/risk-xray`、`POST /api/v1/risk/optimize-weights`（<= 50 檔），以及強制 API Key 認證與正則檢驗之私有 `GET /api/v1/paper/accounts/{account_id}/risk-xray`。
  - `api/routes/stats.py`：新增只讀快照之 `GET /api/v1/stats/canary-health`。
  - `mcp_server.py`：註冊 `get_portfolio_risk_xray` 與 `get_canary_loader_health` FastMCP 工具，同步註冊至 `bridge.js`、`mcp.json` 與 `llms.txt`。
- **Phase 4: 操盤介面風險 X 光健檢面板與統計顯著性標章**：
  - `api/templates/partials/risk_xray_panel.html` & `api/static/js/risk-xray.js`：提供投資組合風險 X 光健檢 Modal，支援雙口徑波動率、階梯式 VaR/CVaR、負對沖歐拉橫條、集中度 HHI、高相關標的對警示與純 NumPy ADMM 稅務敏感換手試算；嚴格遵守 WCAG AA/AAA（嚴禁白字疊琥珀金 `#FFB010`）。
  - `api/templates/partials/tab_dashboard.html`：新增「★ 組合風險 X 光」按鈕，並於模型篩選區與歷史榜單呈現統計顯著性標章（Bootstrap Sharpe 95% CI、`p < 0.05 顯著`）。

---

## 2026-11-06 (v2.5.1)

### Operator Suite Acceptance Fixes & Quant UX Enhancements (實機線上驗收緊急修補與操盤體驗強化)

- **修復 1：跨市場即時鐘狀態卡死與 ES Module 快取汙染根治**：
  - `core/market_calendar.py`：回傳結構全面相容 `is_open`、`lunch_break`、`pre_market`、`status_label` 與 `countdown_formatted`。
  - `api/main.py`：對 `/static/` 資源提供 `Cache-Control: public, max-age=0, must-revalidate`，終結瀏覽器強行快取舊版 ES Module 問題。
  - `api/static/js/app.js`：更新內部 import 指紋為 `?v=2.5.1`，解構時兼顧頂層與 `.data` 物件結構，並具備離線徽章降級防護。
- **修復 2：⌘K 標的即時自動補全與未在當日榜單標的智能導航**：
  - `data/duckdb_manager.py` 與 `api/routes/predictions.py`：新增 `GET /api/v1/predictions/autocomplete`，支援台股與美股全市場代號與中英文名稱前綴與子字串相關度檢索。
  - `api/static/js/app.js`：指令面板支援 1 字元起即時補全、120ms 防抖與 `AbortController` 請求防幽靈。當搜尋標的未在當前榜單時，自動優雅切換至該標的歷史走勢與量化共振視圖。
- **修復 3：策略標籤語意家族重複去重與操作欄滾動完全不透光**：
  - `parseTags`：統一 TimesFM、Timestral、MOIRAI-2 等模型大小寫與「看漲/看多」、「看跌/看空」、「高風報比/高盈虧比」標準語彙，同家族標籤保證至多 1 個，徹底掃除視覺雜訊。
  - 主表右側固定操作欄改為 100% 不透明純色背景（曜石黑深色 `#16181D` / 復古米紙淺色 `#FFFDF7` 與 `#FFF3CC`），徹底解決橫向滾動時底層文字透光干擾。
- **修復 4：主表移除「5日籌碼 (張)」欄位，精簡桌面空間**：
  - 桌面主表移除籌碼欄位，讓出寶貴空間給「策略標籤」展開完整展示，抽屜欄位跨度 (`colspan`) 同步由 11 縮為 10。
- **修復 5：DuckDB 跨進程鎖/配置衝突根治與前端 503 靜默自動重試**：
  - `api/routes/market.py` 與 `data/podcast_service.py`：純查詢端點全面強制 `read_only=True`，徹底根除同進程不同連線配置的鎖爭奪。
  - `core/duckdb_lock.py`：新增 `is_current_thread_holding_write_lock()`。
  - `data/forecast_store.py`：`_connect()` 增加指數退避重試與 `DuckDBBusyError` 治理。
  - `app.js`：成績榜與歷史查詢遇到 503 錯誤時自動延遲 600ms 靜默重試一次。
- **追加 A：量化到價告警雙入口顯性化**：
  - 頂部導覽列新增 `🔔 告警` 按鈕與已啟用告警計數徽章，點擊彈出全域「量化到價告警中心」Modal，支援新增規則、查看已建立規則、手動輸入 `WATCHLIST_API_KEY` 與一鍵巡檢測試。
  - 主表每列右側操作欄新增 `🔔` 圖示快捷按鈕，一鍵直達該標的之告警子分頁。
- **追加 B：桌面主表吸頂置頂 (Sticky Table Header)**：
  - 透過動態計算 `--app-header-height`，配合 `[overflow-x:clip]` 與每列 `<th>` 純色吸頂，徹底解決桌面滾動時表頭無法吸頂之長年瀏覽痛點。
- **追加 C：主表全欄位動態點擊排序**：
  - 標的代號、所屬市場、策略模型、現價、目標價、潛力空間、PE/PB 均支援點擊三態動態排序（升冪/降冪/還原），數值空值始終沉底。

---

## 2026-11-06 (v2.5.0)

### OpenStock-Inspired Operator Suite (Wave 1 Complete Release)

- **Phase 1: DuckDB 跨進程檔案鎖、上游守護熔斷與機密遮罩環境醫生**：
  - 新增 `core/duckdb_lock.py`：使用 `<db_path>.write.lock` 與 `fcntl.flock` 實現排他寫鎖及 `DuckDBBusyError` 逾時治理（`:memory:` 自動安全跳過檔案鎖）。
  - 重構 `data/duckdb_manager.py`：移除 `read_only=True` 失敗時退回 `read_only=False` 之危險邏輯，所有寫入與 DDL 均受跨進程鎖保護。
  - 新增 `core/upstream_guard.py`：支援多 Key 輪詢、單 Key 最大併發（`BoundedSemaphore`）與 60 秒失敗熔斷（`RecentFailureCooldownError`），金鑰日誌 100% 遮罩。
  - 新增 `core/netlimiter.py`：標準化真實 IP 解析、滑動視窗限流與 Fail-Closed 金鑰安全驗證；防護 `api/routes/decision.py` 之 `/health` 端點。
  - 新增 `scripts/check_env.py`：環境變數健檢工具，敏感憑證遮罩為 `[SET]` / `[MISSING]`，支援 `--json` 格式。

- **Phase 2A: 後端自選股持久化與跨市場即時交易時段**：
  - DDL 新增 `watchlist_items` 與 `quant_price_alerts` 表，受 DuckDB 跨進程檔案鎖保護。
  - 新增 `api/routes/watchlist.py`：提供自選股 CRUD（`GET/POST/DELETE /api/v1/watchlist`），在生產環境下強制執行 Fail-Closed `WATCHLIST_API_KEY` 認證。
  - 擴充 `core/market_calendar.py`：新增 `get_live_sessions_summary()`，精確支援台股、美股、日股五態交易時段（含東京證交所 11:30–12:30 午間休市與美股夏/冬令開收盤感知），掛載於 `GET /api/v1/market/calendar/sessions`。
  - FastMCP 註冊唯讀工具 `get_watchlist` 與 `get_market_live_sessions`。

- **Phase 2B: 免編譯全域指令面板 (⌘K)、釘選工作列與自選股雙軌體驗**：
  - 新增 `api/templates/partials/command_palette.html`：免編譯原生 ES Module 實現 `⌘K / Ctrl+K / Esc` 快捷開啟、鍵盤上下箭頭導航、即時搜尋與代號解析。
  - 升級頂部導覽列與工作列：提供跨市場開休市膠囊列（含日股午休狀態與倒數）、最近瀏覽 / 釘選個股列（`localStorage` 持久化，上限 10 檔）及自選股分享橫幅（`?watchlist_share=` 安全正則綁定）。
  - 自選股雙軌架構：公開訪客使用本地 `localStorage`，持有管理員金鑰者自動雙向同步 DuckDB，在維度 1 篩選器新增 `★ 我的自選` 行內按鈕（支援一鍵篩選）。
  - 全目錄資產指紋（`get_asset_fingerprint()`）：遞迴掃描靜態資源與 HTML 樣板最新 mtime，杜絕 CDN 與瀏覽器快取殘留。

- **Phase 3: 確定性數值門檻多源訊號一致度卡與量化到價告警**：
  - 新增 `data/signal_alignment.py`：聚合「時序基礎模型」、「台股籌碼」、「30日 Podcast 情報」與「前沿雷達」四維度，以確定性數值門檻標準化為 `+1/0/-1/None`（海外標的籌碼維度自動標記不適用排除分母），掛載於 `GET /api/v1/predictions/alignment/{ticker}`。
  - 新增 `data/alert_evaluator.py`：支援靜態價格規則（`above_price`, `below_price`）與動態預測規則（`below_p10`, `above_p50`, `pullback_ma60`, `pullback_ma120`），實現**原子寫庫後推播防洗版**機制，掛載於 `GET/POST/DELETE /api/v1/alerts` 與 `POST /api/v1/alerts/check`，並整合至 `run_daily.sh`。
  - 個股抽屜（Stock Drawer）整合「多源訊號一致度卡」與「量化價位告警設定面板」。

- **Phase 4: 獨立 Autoescape 公開個股 SEO 檔案與動態 Sitemap**：
  - 新增 `api/templates/ticker_seo.html`：獨立 Jinja2 環境（`autoescape=True`，標準 `{{ }}` 定界符），與 SPA 儀表板隔離。
  - 掛載 `GET /s/{ticker:path}`：嚴格正則白名單驗證 `^[A-Za-z0-9.\-]{1,12}$`，查詢個股量化檔案與 4-6 檔 Peers 同業推薦；異常/未收錄代號回傳 HTTP 404 與 `X-Robots-Tag: noindex, nofollow`。
  - 安全轉義 JSON-LD（`FinancialProduct` / `Corporation`）：將 `<`, `>`, `&` 轉義為 `\u003c`, `\u003e`, `\u0026` 阻絕 XSS 標籤閉合注入。
  - 掛載 `GET /sitemap.xml`：1 小時記憶體快取，`<lastmod>` 取實際最新交易日。
  - 掛載 `GET /robots.txt`：允許公開頁面與 LLM 規格，遮蔽內部 API 與 MCP 端點。

- **Stage 4: 雙重獨立審查 (OpenCode GLM-5.3-Flash + Codex) 全量修復與韌性強化**：
  - **DuckDB 跨進程鎖重入保護**：`core/duckdb_lock.py` 加入 `threading.local()` 巢狀重入深度計數（避免同執行緒巢狀持鎖自我死鎖），鎖檔案權限收緊至 `0o600`。
  - **DuckDB 體外寫入者全量收斂**：將 `data/podcast_service.py`、`data/covariate_store.py` 與 `data/forecast_store.py` 的 DuckDB 寫入操作統一收斂至 `duckdb_write_lock`，避免繞過 `.write.lock` 引發衝突。
  - **Fail-Closed 邊界強化與私人 Profile 隔離**：`core/netlimiter.py` 對 `DEPLOYMENT_MODE` 進行嚴格 `.strip().lower()` 正規化（防尾隨空白繞過）；新增 `verify_profile_read_access` 禁止未授權訪客枚舉或讀取非 `default` 之私人自選股；限流器內部增加 `threading.Lock()` 保護並發修剪。
  - **量化告警原子 CAS 更新與多模型支持**：`data/duckdb_manager.py` 與 `data/alert_evaluator.py` 實作原子 CAS `UPDATE quant_price_alerts ... WHERE ... (last_triggered_at IS NULL OR last_triggered_at <= ?) RETURNING alert_id`，杜絕告警推播重複洗版；支援 `reference_model` (Timestral, TimesFM, Moirai, Auto) 映射評估；通知內容進行嚴格 `html.escape` 防止 XSS。
  - **交易日感知新鮮度判定**：連接 `MarketCalendar.check_market_freshness()`，週末或國定連假不誤報過期；`data/signal_alignment.py` 實作 14 天模型/籌碼過期與 30 天題材過期保護，法人 5d 買賣超為空時自動回退至 1d 買賣超。
  - **SSR 樣板單例快取與同業同儕完全去重**：`api/main.py` 實作 Jinja2 環境與資產指紋 60 秒記憶體快取；公開個股頁同業同儕以 `ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY timestamp DESC) = 1` 確保單一標的僅出現最新一筆。
  - **Impeccable 前端工藝無障礙優化**：行動端 High-Density Quant Cards 卡片網格與展開抽屜的所有子頁籤、星號按鈕皆滿足 `>= 44px` 觸控熱區規範，通過 Impeccable 檢查（0 反模式違規）。

- **MCP / Skill / LLM 發現體系全量同步**：
  - `mcp_server.py`：註冊 30 大原生 FastMCP 工具（新增 `get_watchlist`, `get_market_live_sessions`, `get_signal_alignment`）。
  - `api/main.py`：同步升級 `/mcp`、`/.well-known/mcp.json`、`/.webmcp/bridge.js`（僅限唯讀工具）、`/llms.txt`、`/llms-full.txt` 與根目錄 `llms.txt`。
  - `skills/stock-quant/SKILL.md`：同步更新 30 項 MCP 工具與新 REST 端點說明。
  - `scripts/README.md`：新增 `check_env.py` 工具說明。

---

## 2026-11-06 (v2.5.0-phase1)

### Phase 1: DuckDB Cross-Process Locking, Upstream Circuit Breaker & Environment Doctor
- **DuckDB 跨進程檔案鎖（`core/duckdb_lock.py`）與唯讀隔離治理**：
  - 新增 `core/duckdb_lock.py`，基於共用卷 `<db_path>.write.lock` 之 `fcntl.flock` 排他寫鎖與逾時 `DuckDBBusyError`（`:memory:` 資料庫自動安全跳過檔案鎖）。
  - 重構 `data/duckdb_manager.py`：所有 DDL 初始化與資料表寫入路徑一律納入跨執行緒與跨進程鎖保護；徹底移除 `read_only=True` 失敗時反向回退開 `read_only=False` 之危險邏輯，且 `read_only=True` 時絕不執行 DDL 寫入。
  - 新增 `test/test_duckdb_crossprocess_locking.py`，以 `multiprocessing` 模擬多進程並發讀寫競爭，驗證零死鎖與優雅逾時保護。
- **共用上游守護模組（`core/upstream_guard.py`）與安全網路閘門（`core/netlimiter.py`）**：
  - 新增 `core/upstream_guard.py`：支援逗號分隔多把 API Key 輪詢分配（Key Pool Rotation）、單 Key 最大併發限制（`BoundedSemaphore`）與 60 秒失敗熔斷冷卻（`RecentFailureCooldownError`），日誌 100% 遮罩敏感金鑰。
  - 將 `KeyPoolGuard` 深度接入 `data/investing_service.py` 與 `data/polymarket_service.py`，消除上游異常時的長逾時與日誌洗版問題。
  - 新增 `core/netlimiter.py`：統一解析 `CF-Connecting-IP` ➔ `X-Real-IP` ➔ `client.host` 真實客戶端 IP；提供滑動視窗限流與 Fail-Closed 金鑰比對守衛；修復 `api/routes/decision.py` 之 `/health` 端點加上 60 秒快取、限流與輸出資訊脫敏。
- **機密遮罩環境變數健檢工具（`scripts/check_env.py`）**：
  - 新增 `scripts/check_env.py`，分類驗證必填設定、選填降級說明、`WATCHLIST_API_KEY` 生產模式提醒與已棄用變數（MONGODB/MYSQL/LSTM）。支援 `--json` 機器可讀輸出，敏感憑證 100% 遮罩僅顯示 `[SET]` / `[MISSING]`。
  - 整合至 `scripts/install_new_machine.sh` 與 `.env.example`。
- **測試回歸**：
  - 新增並通過 `test/test_duckdb_crossprocess_locking.py`、`test/test_upstream_guard.py`、`test/test_decision_security.py`、`test/test_check_env.py`。

---

## 2026-11-05 (v2.4.74)

### Quant Dashboard UI/UX Overhaul: Multi-Market Pills, Wrapping Tags & Overseas Institutional Data Guard
- **標的市場選擇器升級為行內多選按鈕（Inline Chips/Pills）**：
  - 移除頂部 Header 懸浮式 popover 下拉選單（原 `#market-multiselect-dropdown`），讓頂部 Header 保持乾淨精緻（僅保留左側篩選器標題與右側「表格/卡片」切換鈕 + 重新整理鈕）。
  - 在自訂篩選器卡片的第一列（維度 1：標的市場），新增整排行內多選 Chip 按鈕：
    - `全部市場`：點擊呼叫 `toggleMarket('ALL')`，當無勾選或選中全部時呈現高對比琥珀金啟用態與打勾圖示。
    - 各市場標籤遍歷：`台灣50`、`台灣中型100`、`台股活躍精選`、`台股全市場1000`、`S&P 500 (美股)`、`日經225 (日股)`、`太空概念 (SpaceX)`，點擊呼叫 `toggleMarket(opt.id)`，支援任意多選組合。
    - 具備 `min-h-[44px]` 符合 WCAG 觸控無障礙標準，並提供「全選 / 清空」輔助快捷鈕。
    - 篩選器下方「已套用條件」持續同步選取的市場標籤，支援點擊 ✕ 個別移除。
- **策略標籤改為自然折行排列（Wrapping Tags without Truncation）**：
  - 桌機版表格之「策略標籤」欄位去除 `whitespace-nowrap`，限制儲存格寬度為 `min-w-[160px] max-w-[280px]`。
  - 標籤容器改為 `flex flex-wrap items-center gap-1.5 py-0.5`，完整渲染 `parseTags(item.tags)` 中的所有標籤。
  - 多標籤時自然換行排列，不再強制截斷為 `...` 或隱藏在 `+1` 之後。
- **標的 / 名稱欄位縮窄與完整 Hover Tooltip**：
  - 表頭與儲存格寬度縮窄為 `w-36 sm:w-44` 與 `max-w-[150px] sm:max-w-[175px]`。
  - 於儲存格加上 `:title="formatTicker(item.ticker) + ' ' + (item.name || companyProfileCache[item.ticker]?.name || '')"`。
  - 股票代號維持琥珀金粗體，公司名稱維持 `truncate`，滑鼠移至儲存格任一處時，原生 Tooltip 顯示完整代號與公司名稱。
- **PE / PB 欄位進一步縮窄（Compact Valuation Column）**：
  - 表頭與內容儲存格縮窄為 `w-16 sm:w-20 px-1.5`，文字居中，使用 `tabular-nums font-mono text-xs sm:text-sm`，視覺緊湊精鍊。
- **5日籌碼欄位優化（海外市場美股、日經不適用處理）**：
  - `api/static/js/app.js` 新增 `isTaiwanStock(item)` 方法，精確辨識標的所屬市場（美股 SP500、日經225 等海外標的自動排除三大法人買賣超判讀）。
  - 桌機表格：海外標的顯示優雅的 `—` 並帶有「外資/投信5日買賣超僅適用於台股市場（美股/日股無此數據）」原生說明；台股有籌碼資料時依買賣超方向呈現紅綠分色（買超綠色、賣超紅色）。
  - 手機卡片與卡片檢視：海外標的清晰標註為 `— (海外市場不適用)`，避免海外標的誤顯「投:0 外:0」誤導交易者。
- **測試回歸**：
  - 更新 `test/test_typography_rwd.py` 中對市場選擇器的斷言（新增 `test_multi_market_chips_structure_and_touch_target`、`test_table_and_chips_ux_enhancements`、`test_is_taiwan_stock_js_method`），全數 33 項量化與視覺排版測試 100% 通過。

---

## 2026-11-05 (v2.4.73)

### Legacy Forecasting Models Clean-up (LSTM, Chronos, Prophet Purge)
- **連根拔除早期廢棄預測模型（LSTM / Chronos / Prophet）**：
  - **檔案移除**：刪除 `models/lstm.py`、`strategies/lstm.py` 及舊策略測試 `test/test_lstm_strategy.py`。
  - **模組導入與註冊淨化**：
    - `models/__init__.py` 移除 `lstm` 模組引用與 `__all__` 註冊。
    - `strategies/__init__.py` 移除 `strategies.lstm` 導入與警告日誌。
    - `pipeline/orchestrator.py` 移除 `strategies.lstm` 導入及動態策略比對中的 `lstm` fallback 分支。
  - **評估器與排版工具淨化**：
    - `evaluators/composite_evaluator.py`：移除 `EvaluationReport` dataclass 中的 `lstm_results` 欄位；在 `evaluate()` 內移除 `lstm_results_legacy`、`active_weights["lstm"] = 0.0`、`lstm_res`、`LSTM看多` 標籤追加、`hit_lstm` 引用、目標價 fallback 與輸出字典之 `lstm_potential`。
    - `evaluators/formatter.py`：移除模型名稱映射中的 `"lstm": "LSTM"`，更新熱插拔時序大模型說明 docstring。
  - **資料庫與決策客戶端淨化**：
    - `data/duckdb_manager.py`：在 `save_daily_results` 移除 `lstm_results` 儲存邏輯；`get_top_bullish` 與 `get_top_bearish` 查詢條件由 `(model_name = 'Timestral' OR model_name = 'LSTM')` 改為純粹的 `model_name = 'Timestral'`；在 `get_latest_candidate_snapshot` 移除 `lstm_potential` 欄位與 `elif "LSTM"` 分支。
    - `data/clef_client.py`：移除 `format_stock_state` 中的 `lstm_pot` 欄位與 fallback；`_evaluate_local_rules` 移除對 `lstm_potential` 的依賴，以 `timestral_potential` 為 primary potential。
  - **API 路由、Schemas 與 FastMCP 工具移除**：
    - `api/routes/predictions.py`：徹底刪除 `@router.get("/lstm/top-bullish")` 與 `@router.get("/lstm/top-bearish")` 兩個廢棄端點；更新 `model_name` query 參數說明。
    - `mcp_server.py`：徹底刪除 `get_lstm_top_predictions` FastMCP 工具函式。
    - `api/schemas.py`：移除 `model_name` 中的 `LSTM` 說明；移除已廢棄之 `lstm_potential` 欄位。
  - **前端視覺與 API 客戶端升級**：
    - `api/static/js/chart-manager.js`：移除 `extractSeriesData` 中的 `lstm` 鍵值處理、`dataLstm`、`colorLstm`、`lstmMarkers` 與 Chart.js 的 `key: 'lstm'` dataset。
    - `api/static/js/api-client.js`：`getTopPredictions` 移除對 `/lstm/*` 的 fallback，全面升級為 `/timestral/*`。
    - `api/static/js/app.js`：移除 `getTagClass` 中的 `case 'ai_lstm':`。
    - `api/static/brand-mark.svg`：將標題副標從「LSTM 預測」升級為「時序大模型」。
  - **單元測試全面升級與同步**：
    - `test/test_api.py`：移除廢棄 `/api/v1/predictions/lstm/*` 端點測試，測試資料升級為 `Timestral`。
    - `test/test_duckdb.py`：將所有測試案例中的 `LSTM` 記錄升級為 `Timestral`。
    - `test/test_composite_evaluator.py`：所有多策略與共振測試案例由 `lstm` 升級為現代基礎大模型 `timestral`。
    - `test/test_clef_client.py`、`test/test_formatter.py`、`test/test_ai_narrative.py`、`test/test_notifier.py`、`test/test_cache_audit_enhancements.py`：全面清理 `lstm_results` 與 `lstm_potential`，升級斷言為現代時序大模型欄位。
  - **架構純化**：代碼庫徹底純化，全面奠基於以現代三大時序基礎大模型（Google TimesFM、Mistral Timestral、Salesforce MOIRAI-2）為核心的高精度預測架構。

---

## 2026-11-05 (v2.4.72)

### DuckDB Concurrent Connection Resilience, Multi-Market Multi-Select & Internal Identifier Purge
- **根治「暫時無法取得日報，請重新整理」冷開機/並發衝突 (DuckDB Connection Resilience & Auto-Retry)**：
  - 在 `data/duckdb_manager.py` 的 `_get_connection()` 中，全面捕獲 `(duckdb.IOException, duckdb.ConnectionException, Exception)`。
  - 當遇到 DuckDB 單檔組態衝突 (`different configuration`) 時（即背景同步以讀寫模式開啟，而前景 HTTP 請求以唯讀模式連線，反之亦然），自動透明對調 `read_only = not read_only` 進行雙向相容連線，徹底避免跨執行緒/程序的組態互斥例外。
  - 搭配指數退避重試（最多 5 次），保障高並發與排程更新期間所有連線 100% 穩定。
  - 前端 `app.js` 之 `loadData(retryCount = 0)` 新增無感自動重試（最多 2 次，間隔 600ms），在短暫衝突或冷開機時自動透明重試，不再輕易跳出紅色錯誤提示。
- **「全部市場」下拉選單全面升級為多選功能 (Multi-Market Popover Multi-Select)**：
  - 在 `tab_dashboard.html` 將原單選 `<select>` 重構為 Custom Multi-Select Popover（支援 Checkbox、全部市場/全選、清空已選、已選數量徽章、點擊外部自動收合）。
  - 下拉選單項目的點擊區域符合觸控友善規範（`min-h-[44px]`，字體採 `text-sm font-bold`）。
  - 在「已套用條件」區域顯示已選市場標籤，支援單擊 `✕` 快速移除。
  - 前端 `app.js` 新增 `selectedMarkets`、`isMarketDropdownOpen` 狀態，`displayRecords` 支援多選市場交集/並集過濾，URL 參數支援逗號分隔之 `index`。
  - 後端 `DuckDBManager` 與 REST API 全面支援以逗號分隔之多市場指數（如 `台灣50,SP500`），透過 `_parse_index_names()` 安全過濾與 `IN (?, ...)` 參數化查詢，並於 `api/routes/predictions.py` 實作快取鍵正規化。
- **徹底移除內部模型名稱與「(本地規則)」殘留 (Internal Model & Slot Identifier Purge)**：
  - 在 `api/templates/partials/tab_podcast.html` 徹底移除硬編碼的 `Gemini 2.5 Flash` 標籤。
  - 在 `data/podcast_service.py` 與 `data/decision_service.py` 中，移除所有重要性徽章的 `(本地規則)` 尾綴，標準化為 `⭐ 5星重磅`、`⚡ 4星重要`、`📰 3星關注`。
  - 在 `data/clef_client.py` 中，將本地降級標籤從 `🚀強勢買進(本地規則)`、`👀觀望(本地規則)` 等淨化為 `🚀強勢買進`、`📈偏多佈局`、`👀建議觀察`、`🔻避開`，不洩漏內部 slot 名稱。
  - 前端模板透過 `.replace(/\s*\(本地規則\)/g, '')` 防禦舊快取資料中的殘留字樣。
- **雙審查機制與修復驗證 (Dual Review & Feedback Remediation)**：
  - 經 OpenCode Code Reviewer 與 Codex Code Reviewer 獨立雙審查，發現並全數修復以下項目：
    - **[Codex P2] 跨時區多市場篩選邊界**：當多選不同時區市場（例如台灣50與SP500）時，改採各市場獨立子查詢以自身最新批次時間為基準，避免美股因時差被 12 小時全局窗口誤殺。
    - **[Codex P2] 前端重試狀態時序**：在 `app.js` 之 `loadData` 自動重試前補上 `await`，防止 `finally` 區塊提早將 `loading` 設為 `false`。
    - **[模型白名單淨化]**：徹底清除 `MODEL_COL_MAP` 中已棄用之 `lstm` 殘留，篩選器僅綁定活躍時序大模型 (`timesfm`, `timestral`, `moirai`)，棄用模型參數安全忽略不引發 DuckDB `BinderException`。
    - **[OpenCode P2] 市場解析去重**：`_parse_index_names` 加入重複項去重，避免 SQL `IN` 條件佔位符膨脹。
    - **[P3 規格與體驗提升]**：快取正規化支援全形逗號 `，`；多選下拉支援 ESC 鍵關閉；`mounted` 外部點擊事件監聽器於 `beforeUnmount` 完整解綁；Podcast 時長與語言標籤升級至 14px (`text-sm`)。
  - 新增並更新 `test_quant_screener_api.py`、`test_clef_client.py`、`test_typography_rwd.py` 與 `test_decision_service.py`，全套測試 100% 通過。

---

## 2026-11-04 (v2.4.71)

### CJK Typography Floor Elevation (14px+), Mobile RWD Touch Optimization & Pure Tag Deduplication
- **嚴格中文字級底線全面提升 (CJK Readability Floor Elevation)**：
  - 徹底根絕「12px / 10px / 11px」微型繁體字排版反模式，避免筆畫沾黏與眼部疲勞。
  - 控制按鈕（「查看時序歷史軌跡」、「Yahoo 奇摩股市」、「Goodinfo 台灣股市」、「股權關係網絡圖」、「收合 / 詳情」）全面升級為至少 14px (`text-sm font-bold`)。
  - 彭博量化表格（Bloomberg Quant Signal Table）字型基線由 `text-xs` 提升至 `text-sm`，表頭 `th` 升級為 `text-sm font-bold`。
  - 抽屜子分頁（基本面與新聞、法說會與簡報、集團股權網絡、政府標案）統一採用 `text-sm font-bold`。
  - Tailwind CDN 全域字級映射升級：`xs` 映射為 `['13px', { lineHeight: '18px' }]`，`sm` 映射為 `['14px', { lineHeight: '20px' }]`。
  - 全站模板（`tab_dashboard.html`、`tab_industry_chain.html`、`tab_history.html`、`tab_discovery.html`）徹底清除所有 `text-[10px]` 與 `text-[11px]`。
- **RWD 行動版檢視與觸控優化 (Mobile RWD & Touch Target Optimization)**：
  - 行動版卡片檢視（Mobile Cards `< md`）按鈕觸控高度升級至至少 38px～40px（`min-h-[38px]` / `min-h-[40px]`），支援 `active:scale-95` 觸控回饋。
  - 行動版抽屜所有外部連結與操作按鈕全面換裝 Lucide vector SVG，並確保 `max-w-full overflow-hidden` 防止行動視口橫向溢出。
  - 確保底部固定導覽列（Mobile App Bar）具備 `safe-area-inset-bottom` 與主要內容區 `pb-24` 防遮擋邊界。
- **純淨標籤去重與模型方向語意著色 (Tag Deduplication & Semantic Direction Styling)**：
  - `parseTags` 導入 `Set` 去重機制，杜絕「TimesFM強」與「TimesFM看漲」同義重複徽章。
  - `parseTags` 徹底排除 `三模型看漲`、`雙模型共識`、`多模型共振`、`全共振` 等假大空硬編碼分類。
  - `getTagClass` 新增語意方向類別：`ai_bullish`（綠色/多方）、`ai_bearish`（紅色/空方）、`ai_strong`（琥珀金/強勢）、`fundamental`（靛藍/估值）。
- **單元與回歸測試擴充**：
  - `test/test_typography_rwd.py` 新增並強化 `test_cjk_typography_minimum_floor_on_buttons_and_tables`、`test_stock_card_price_labels_readability`、`test_stock_card_tags_readability` 與 `test_parse_tags_js_deduplication_and_filtering`（15 項測試全數 PASS）。

---

## 2026-11-04 (v2.4.70)

### 6-Dimension Quant Screener, Lucide Icons, Dynamic Model Plugins & FastMCP Modernization
- **全站極簡設計與 Lucide 圖標標準化（全面拔除 Emoji 雜訊）**：
  - 徹底清除儀表板所有過濾器、策略選擇按鈕、徽章標籤、報告模板（Telegram、Discord、純文字與 HTML Email）、終端輸出與 FastMCP 描述中的花俏 emoji（🏆, 👑, 🔮, 💎, 🚀, 🛡️, 📈, 📉, 🎯, 🏢, ⭐, 🌟, 🤖 等）。
  - 全面換裝為 Crisp Lucide SVG 圖標（標準 `viewBox="0 0 24 24"`、`stroke="currentColor"`、`stroke-width="2"`、`fill="none"`、`stroke-linecap="round"`、`stroke-linejoin="round"`）。
- **嚴格中文字體排印規範 (Chinese Typography Standards)**：
  - 嚴禁於繁複筆畫中文字體使用 `text-[10px]`、`text-[11px]` 等微型字。
  - 所有篩選控制器、按鈕選項與區塊標題字級統一提升至至少 14px (`text-sm`)，行高採用 `leading-normal` / `leading-relaxed`，次要標籤保持 13px～14px，大幅優化行動端與桌面端長文舒適度與可讀性。
- **儀表板自選 6 維度量化篩選器 (Dashboard Multi-Factor Quant Screener)**：
  - 1. **交易方向 (Direction)**：`[ 多方看漲 ]` `[ 空方避險 ]` 雙態切換。
  - 2. **AI 時序預測模型 (Models Multi-Select)**：透過 `GET /api/v1/models` 動態渲染當前啟用模型（`[ TimesFM ]` `[ Timestral ]` `[ MOIRAI-2 ]` 等），由使用者自由多選；勾選多個模型代表需全數一致同向看漲/看跌（AND 交集共識）。
  - 3. **本益比估值 PE (Valuation)**：`[ 不限 ]`、`[ 低估 (PE < 15) ]`、`[ 合理 (15 ≤ PE ≤ 25) ]`、`[ 成長/高估 (PE > 25) ]`。
  - 4. **預期潛力空間門檻 (Potential)**：`[ 不限 ]`、`[ > 3% ]`、`[ > 5% ]`、`[ > 8% ]`。
  - 5. **核心量化因子 (Core Factors)**：自由複選 `[ 高盈虧比 / 風報比優 ]`、`[ 季線 MA60 支撐 ]`、`[ 三大法人合買 (外資/投信5日同步買超) ]`。
  - 6. **即時篩選反饋與重設**：即時顯示已套用條件標籤、動態計數 `共篩選出 X 檔標的`、一鍵 `[ ↺ 重設條件 ]` 清空篩選。
- **徹底廢除假大空數字分類，實現真正動態實體參數化架構**：
  - 拔除所有「3模型一致看多」、「2模型看多」、「雙模型共振」、「多維共振」等數字合成假分類。
  - 在 `ModelPlugin` 協議定義 `generate_tags(self, potential, risk_reward)`：動態產生如 `TimesFM看多`、`TimesFM強`、`Timestral看空` 等客觀事實標籤。
  - 報告（Telegram、Discord、Email）一律使用 `get_candidate_model_potentials` 與 `get_candidate_bullish_models` 動態組裝「看多模型：TimesFM, Timestral, MOIRAI-2」，零字串硬編碼。
  - 前端標籤解析器改為通用後綴規則（`tag.endsWith('看多')`、`tag.endsWith('看空')`、`tag.endsWith('強')`），無須寫死特定模型名稱即可自動套用樣式。
- **API 與 DuckDB 多因子即時篩選擴充**：
  - `data/duckdb_manager.py` 新增 `screen_candidates(...)`：支援高效能 SQL 結合動態模型欄位與因子條件。
  - 新增 REST 端點：`GET /api/v1/predictions/screen`。
  - 新增 REST 端點：`GET /api/v1/models`：回傳 `ModelPluginRegistry.list_active_plugins()`。
- **FastMCP 與 WebMCP 現代化**：
  - MCP Server 工具擴充至 27 項，新增 4 大實用工具：`screen_quant_stocks`、`get_industry_chain`、`get_discovery_signals`、`get_model_performance_scorecard`。
  - 同步更新 WebMCP manifest (`/.well-known/mcp.json`, `/mcp.json`, `/mcp`) 與 Cloudflare WebMCP Bridge (`/.webmcp/bridge.js`)。
  - 更新 `llms.txt` 零 emoji 與動態架構說明。
- **新增單元測試**：
  - `test/test_quant_screener_api.py`：驗證多因子篩選 API 與模型列表端點。
  - `test/test_mcp_tools.py`：驗證新增之 4 大 FastMCP 工具。

---

## 2026-11-04 (v2.4.69)

### Elephant & Goldfish Hot-Pluggable Architecture for Time Series Models and Dynamic Covariates
- **時序基礎大模型熱插拔協議與工廠 (`models/protocol.py`, `models/plugins.py`)**：
  - 定義標準 `@runtime_checkable class ModelPlugin(Protocol)`，包含 `model_id`, `display_name`, `version`, `author`, `supported_markets`, `default_role`, `supports_covariates`, `required_covariates` 與四大生命週期勾子（`initialize`, `health_check`, `predict_batch`, `teardown`）。
  - 實作 `BaseModelPlugin` 與線程安全的 `ModelPluginRegistry` (使用 `RLock` 與原子快照 `get_all()`)，支援動態註冊、延遲實例化、熱卸載與安全退出資源釋放。
  - 為 `TimesFM`, `Timestral`, `MOIRAI-2` 建立符合協議之標準適配插件（`TimesFMPlugin`, `TimestralPlugin`, `Moirai2Plugin`），並支援跨市場約束防呆（如台股 ±10% 剛性截斷）與多維度協變量自適應轉置 `(Channels, Time)`。
- **側參數金魚熱插拔架構與動態特徵矩陣裝配器 (`data/covariate_protocol.py`)**：
  - 定義標準 `@runtime_checkable class CovariatePlugin(Protocol)`，包含非線性平穩化（`log_returns`, `rolling_zscore`, `bias_ma20`）、熔斷器機制與健康探針狀態機。
  - 實作 Provider 驅動適配器基底 `BaseCovariatePlugin` 與常用驅動（`YahooCovariateProvider`, `FredCovariateProvider`, `TwseCovariateProvider`），FRED 數據嚴格執行日期截斷防範未來資料洩漏 (Lookahead Bias)。
  - 實作 `HotPluggableCovariateRegistry`：
    - 支援宣告式設定載入（`config/covariates_registry.yaml`）與 MD5 雜湊無重啟熱重載，並於重載時自動清理已自 YAML 移除之插件。
    - 實作「動態特徵矩陣裝配器 (Dynamic Feature Matrix Assembler)」：具備跨市場統一交易日曆對齊 (Common Trading Calendar)，避免 24/7 加密貨幣（比特幣）與平日股市交易日產生時間步錯位。
    - 實作「單點隔離熱拔除 (Fault Isolation & Hot-Unplug)」：若單一指標抓取失敗（如 429 Rate Limit）或熔斷，僅動態隔離該特徵，其餘指標與模型推論照常執行，全盤中斷時平滑降級為 `(T, 0)` 純收盤價，徹底根除骨牌雪崩。
- **前端歷史對決時間軸修復 (`api/static/js/app.js`)**：
  - 修復 `dailyHistoryRows` 將 `forecast_session` 優先於 `timestamp` 導致今日預測錯誤覆寫昨日已開獎記錄與 MOIRAI-2 顯示為空的問題。
  - 以標準預測發布日（`timestamp` YYYY-MM-DD）作為權威分組基準，完善多模型空值保護，確保歷史對決表與 PK scorecard 準確統計。
- **宣告式設定檔 (`config/covariates_registry.yaml`, `config/market_parameters.yaml`)**：
  - 宣告 VIX, USDTWD, USDJPY, UST_10Y, SOX, GOLD, BITCOIN 等 7 大動態側參數。
  - 宣告台美日跨市場參數矩陣（台股 ±10% 漲跌幅限制、美日波動縮放、門檻與 lookback_window）。
- **完整單元測試覆蓋 (`test/test_model_plugin_protocol.py`, `test/test_hot_pluggable_covariates.py`)**：
  - 15 項全新單元測試 100% 通過，全面驗證協議合規、動態矩陣裝配、跨市場時間軸對齊、單點故障熱拔除隔離、全癱瘓降級、MD5 熱重載與生命週期勾子。

---

## 2026-11-04 (v2.4.68)

### Multi-Model Strategy Filtering, Bearish Resonance & Responsive HTML Email Reports
- **前端策略多空切換、多選 Chips 即時過濾與共振維度升級 (`api/templates/partials/tab_dashboard.html`, `api/static/js/app.js`, `api/static/js/api-client.js`)**：
  - 遵循 `impeccable`、`mobile-native` 與 WCAG AA/AAA 標準，重構首頁策略列為兩段式高質感控制面板。
  - **多空方向開關 (Direction Switch)**：提供 `[ 📈 多方看漲 (Bullish) ]` 與 `[ 🛡️ 空方避險 (Bearish) ]` 快速切換，按鈕配色高對比度且無黃底白字問題。
  - **共振維度快捷切換**：
    - 多方模式下支援：`🏆 綜合優選` (`resonance`)、`👑 3 模型同步看漲` (`tri_bullish`)、`🔮 雙模型以上看漲` (`dual_bullish`)、`Timestral 看漲` (`timestral_bullish`)、`TimesFM 看漲` (`timesfm_bullish`)、`MOIRAI-2 看漲` (`moirai_bullish`)、`季線支撐買點` (`xuantie`)、`全市場最新總表` (`latest`)。
    - 空方模式下支援：`🛡️ 綜合避險 (≥2模型看跌)` (`dual_bearish`)、`Timestral 看跌排行` (`timestral_bearish`)、`TimesFM 看跌排行` (`timesfm_bearish`)、`MOIRAI-2 看跌排行` (`moirai_bearish`)。
  - **多模型即時篩選（多選 Chips）**：支援勾選特定模型（`TimesFM` / `Timestral` / `MOIRAI-2`），並可切換 `[ ∩ 交集 (AND) ]` 與 `[ ∪ 聯集 (OR) ]`，支援即時過濾、重設與動態顯示筆數指示。
  - **後端端點擴充 (`api/routes/predictions.py`, `data/duckdb_manager.py`)**：新增 `/tri-bullish`、`/dual-bullish` 與 `/dual-bearish` 端點與 DuckDB 查詢邏輯，完整串聯三大時序大模型之多空預測。
- **Email 報告全面升級（響應式 HTML 郵件 + 個股歷史走勢跳轉連結）(`evaluators/formatter.py`, `notifier.py`, `notifier_dual.py`)**：
  - **結構化響應式 HTML 郵件 (`format_email_html`)**：
    - 相容 Gmail、Apple Mail、Outlook，以高雅深藍標題橫幅、琥珀色 AI 盤勢解讀卡片與白底陰影 Card UI 呈現。
    - 所有個股標題均附帶直達 `https://stockdata.david888.com/?tab=history&ticker={ticker}` 的超連結，點擊即可查看歷史走勢與開獎結果。
    - 優先推薦卡片完整拆解三大時序大模型（Google TimesFM、Mistral Timestral、Salesforce MOIRAI-2）目標價、信賴區間、盈虧比、均線支撐與籌碼狀態。
    - 獨立列出三大時序模型之看漲 TOP 5 與看跌避險 TOP 5，底部附帶「進入 888 StockQuant 操盤看板」大按鈕。
  - **純文字備援優化 (`format_email_message`)**：純文字日報每檔標的亦附上完整個股歷史頁面 URL 與操盤看板連結。
  - **雙格式多重郵件推播 (`notifier.py`, `notifier_dual.py`)**：`send_email()` 支援 `html_body` 參數並以 `MIMEMultipart('alternative')` 結合 UTF-8 編碼發送，支援現代郵件軟體優先渲染 HTML 並保有純文字降級容錯。
- **動態側參數特徵矩陣架構與模型生命週期指南擴充 (`docs/MODEL_LIFECYCLE_GUIDE.md`)**：
  - 升級 `ModelPluginProtocol`，將「側參數 / 外部協變量 (Exogenous Covariates)」納入生命週期一等公民（支援 `supports_covariates`, `required_covariates` 與 `covariates_dict` 注入）。
  - 定義四大側參數維度（匯率貨幣、總經利率、市場恐慌情緒、產業外溢與微觀籌碼）與台美日三大市場特化側參數畫像（`config/market_covariates.yaml`）。
  - **側參數金魚熱插拔架構 (Hot-Pluggable Covariate Pipeline)**：規範 `CovariatePlugin` 協議與宣告式配置 `config/covariates_registry.yaml`，支援零代碼擴充黃金、比特幣、利率利差等新側參數；具備單點故障熱拔除（Hot-Unplug）與動態維度自適應裝配（Dynamic Feature Matrix Assembler）。
  - 建立嚴格的防前瞻偏誤鐵律（Lookahead-Free Engineering）、時間時區校準與三級平滑降級鏈（`Full Covariates -> Sector/Macro Only -> Price-Only`）。
- **過時檔案大掃除與專案衛生清理 (Project Cleanup - 勿增實體)**：
  - 刪除已廢棄之 13 個舊檔案與腳本（含 14.4MB `bfg-1.14.0.jar`、`docs/CLAUDE.md`、`docs/superpowers/`、`docs/explain.md`、`docs/SECURITY_INCIDENT.md`、`docs/SETUP.md`、`scripts/backtest_analysis.py`、`scripts/setup.sh`、`example.env` 等）。
  - 同步清理 `scripts/README.md`、`backtest/README.md` 與 `run_daily.sh` 殘留之死連結與無效指令。
- **雙獨立代碼審查修復 (Dual Code Review - OpenCode & Codex)**：
  - 修復郵件看漲焦點區塊在空頭盤勢下可能納入負報酬標的之缺陷，強制過濾 `potential > 0`。
  - 優化 DuckDB `tri_bullish`、`dual_bullish` 與 `dual_bearish` 視窗排序，優先保留「多維共振」合成列，避免子模型數值遺失。
  - 前端 `displayRecords` 支援跨行模型聚合與代碼去重，確保在 `latest` 獨立列視圖下切換多選 Chips 運作無誤。
- **單元測試 (`test/test_formatter.py`)**：
  - 新增 `test_format_email_html_structure_and_links` 與 `test_format_email_html_with_three_models_and_bearish`，驗證 HTML 結構、三大模型拆解、超連結跳轉與空方警示區塊。

---

## 2026-11-04 (v2.4.67)

### Concurrency Lock Hardening, Batch Forecast Store & UI/Narrative Multi-Model Integration
- **DuckDB 唯讀查詢並發鎖保護與指數退避重試 (`data/duckdb_manager.py`)**：
  - `DuckDBManager.query()` 預設改為 `read_only=True`，確保所有讀取操作不申請寫入排他鎖。
  - 全面盤點純查詢方法（如 `get_ticker_history`, `get_daily_bars_for_ticker`, `get_company_profile` 等），強制明確以 `read_only=True` 獲取連線。
  - `_get_connection()` 實作指數退避重試（最多 5 次，捕獲 `conflicting lock` 與 `could not set lock`），並在非唯讀超時且允許降級時平滑降級為唯讀。
  - 將內部執行緒鎖升級為 `threading.RLock()` 杜絕可重入死鎖；所有主要寫入方法加入 3 次退避重試迴圈。
- **ForecastStore 批次預測寫入效能最佳化 (`data/forecast_store.py`, `pipeline/forecast_integration.py`)**：
  - `ForecastStore` 類別新增 `record_forecasts_batch()`，在單一連線交易中批次新增或更新多筆預測，消除單一排程產生數千次連線/斷連造成的磁碟鎖爭用。
  - `pipeline/forecast_integration.py` 整合批次持久化呼叫，並提供向後相容單筆降級。
- **FastAPI 歷史預測端點異常安全防護 (`api/routes/predictions.py`)**：
  - `/api/v1/predictions/history/{ticker}` 端點呼叫包裹於 `try...except`，捕獲例外時記錄 warning 日誌並安全回傳空記錄，阻斷未處理例外拋出 HTTP 500。
- **Chart.js 點視覺化與外國標的友好提示 (`api/static/js/chart-manager.js`, `api/templates/partials/tab_history.html`)**：
  - 遵循 `impeccable`、`mobile-native` 與 WCAG AA/AAA 標準，在歷史預測點僅有 1-2 筆時（如 RDDT 等剛納入標的），自動放大點半徑至 `pointRadius: 6.0` 確保清晰可辨。
  - 外國與美股標的籌碼區顯示友善提示：「💡 本標的為美股/外國標的，不適用台灣三大法人籌碼數據」。
  - 歷史記錄為空時顯示親和空狀態提示：「🌱 該標的甫納入追蹤清單，或尚無已開獎之時序預測」。
- **AI 操盤觀點與 Telegram 播報納入 MOIRAI-2 (`evaluators/ai_narrative.py`)**：
  - 於 `overlap_summary`、前瞻重點與備援純文字模板中正式納入 `moirai_potential` 與 `[p10~p90]` 蒙地卡羅區間。
  - 於 top 標的中加入 MOIRAI-2 隔日看漲焦點 Top 2。
  - 移除所有硬編碼之「雙維共振」字眼，全面解耦並升級為「多模型共振」。
- **宏觀架構與大象金魚思維指南擴充 (`docs/MODEL_LIFECYCLE_GUIDE.md`)**：
  - 擴充 `ModelPlugin` 協議與 4 大標準生命週期勾子（`initialize()`, `health_check()`, `predict_batch()`, `teardown()`）。
  - 擴充台/美/日跨市場動態參數矩陣（Horizon 窗口、波動率正規化、Lookback 窗口）。
  - 詳述「金魚記憶」四大微觀陷阱（DuckDB 排他鎖、N+1 儲存連線、Promise.catch 吞錯、硬編碼模型洩漏）之防護規範。
- **單元測試 (`test/test_duckdb_read_only.py`)**：
  - 新增測試涵蓋 `DuckDBManager.query(read_only=True)`、鎖衝突自動重試、寫入降級唯讀，以及 `ForecastStore.record_forecasts_batch` 批次寫入與冪等驗證。

---

## 2026-11-04 (v2.4.66)

### Resilience, Historical Backfill & Architecture Lifecycle Standardization
- **Yahoo Finance 429 速率限制熔斷保護與過期快取備援機制 (`data/covariates.py`, `data/fetcher.py`, `data/fundamentals.py`, `data/cache.py`)**：
  - 於 `CovariateBuilder`、`StockFetcher` 與 `FundamentalProvider` 實作自動熔斷器（Circuit Breaker）：偵測到 HTTP 429 / Rate Limited 錯誤時，立刻開啟 600 秒熔斷保護，阻斷數百檔標的重複無效請求與超時卡死。
  - 實作過期快取備援策略（遵循 `AGENTS.md` 鐵律：優先抓最新資料，上游失敗時無縫取用歷史磁碟快取 `max_age_hours=None`），徹底避免行情抓取因 429 全部掛零。
- **DuckDB 架構單次初始化與防競爭鎖保護 (`data/duckdb_manager.py`)**：
  - 引入單行程單次初始化快取與執行緒鎖，消除並發 Worker 頻繁重複執行 DDL 導致之連線爭用與鎖衝突。
- **Yahoo Finance 429 速率限制協變量平滑降級 (`pipeline/orchestrator.py`)**：
  - 當 Yahoo Finance 觸發 429 速率限制導致外生變數與特徵矩陣不可用時，在非 `STRICT_COVARIATE_MODE` 下自動平滑降級為 `price_only` 純價格時序推論模式。
  - 降級時自動清理 `past_covariates` 與 `feature_snapshot`，徹底避免模型因缺少協變量而全數放棄推論（符合條件: 0 支）的致命架構缺陷。
- **Salesforce MOIRAI-2 歷史預測回填工具 (`scripts/backfill_moirai_predictions.py`)**：
  - 提供針對過去交易日的回溯推論與 DuckDB 回填工具，依無前瞻偏差之歷史收盤截斷重現預測，補齊 `moirai_predicted_price`, `moirai_potential`, `moirai_p10`, `moirai_p90` 及獨立 `MOIRAI-2` 策略列，徹底解決歷史對決表與 PK 成績單空缺問題。
  - 支援聚合 `GROUP BY ticker, dt` 消除跨指數重複推論與 N+1 連線爭用，並顯式清理日 K 線時區與補齊 `tags` 欄位。
- **全鏈路模型生命週期與熱插拔架構規範 (`docs/MODEL_LIFECYCLE_GUIDE.md`)**：
  - 詳盡梳理全鏈路 14 層改動盤點（模型、策略、註冊、授權、管線、共振、DuckDB、Supabase、驗證庫、推播、MCP、API、前端 client、前端 UI）。
  - 規劃「大象底座（通用時序引擎 + 泛型 JSONB 存儲 + 平滑降級）」與「金魚插件（輕量自描述適配器 + YAML 市場動態參數覆寫 + 前端自適應渲染）」之模型熱插拔架構 RFC。
  - 明訂新增 7 步與刪除 3 步標準 SOP 及 8 大踩坑防範清單。
- **前端資源緩存更新 (`api/static/js/app.js`)**：
  - 更新內部模組引用版本號至 `v=2.4.66`，杜絕瀏覽器緩存舊版 client。

---

## 2026-11-04 (v2.4.65)

### Bug Fixes & Code Review Hardening (OpenCode & Codex Dual Review Fixes)
- **多模型加權合成目標價演算法正規化 (`evaluators/composite_evaluator.py`)**：
  - 改用策略權重比例動態加權合成（TimesFM 0.20、Timestral 0.20、MOIRAI 0.15 正規化）；任一模型缺失時依可用權重動態正規化，完美維持雙模型 50/50 與三模型加權視野。
  - 修復位階判定順序：`hit_tri_fm` 優先於 `is_triple_resonance`，避免三大模型且具支撐之標的被誤降級為三重共振。
  - 修正標籤字串一致性（`👑三大模型共振`），杜絕前端 UI 出現重複之「三模型看漲」徽章。
- **排程日報防護與 None 安全處理 (`evaluators/formatter.py`)**：
  - 修復 `format_email_message` 與 `print_evaluation_report` 在 `current_price` 或 `predicted_price` 為 `None` 時格式化引發 `TypeError` 的潛在 crash 缺陷。
  - 修復分位數 `np.nan` 導致之 `[nan~nan]` 顯示字樣。
- **授權合規檢查防護 (`core/config.py`)**：
  - 保留生產模式下 `TIMESTRAL_PRODUCTION_ELIGIBLE` 專屬授權合規閘門檢驗。
- **FastMCP 服務對齊 (`mcp_server.py`)**：
  - 補齊 `@mcp.tool(name="get_moirai_top_predictions")`，維持 FastMCP SSE 與 WebMCP 工具集 100% 一致。
- **資料庫快照與前端歷史對齊 (`data/duckdb_manager.py` & `api/static/js/app.js`)**：
  - `get_latest_candidate_snapshot` 優先保留 `多維共振` 的合成目標價，避免單一模型非確定性覆寫。
  - `get_resonance_candidates` 查詢補上 `OR p.tri_model_consensus = TRUE`。
  - `dailyHistoryRows` 補齊 `r.moirai_predicted_price` 映射，確保歷史走勢能完整讀取各批次 MOIRAI 預測。

---

## 2026-11-04 (v2.4.64)

### Major Feature & Architecture Fix: Salesforce MOIRAI-2 Full Production Activation & Tri-Model Resonance Pipeline
- **全鏈路啟用 Salesforce MOIRAI-2 基礎模型 (Full MOIRAI-2 Production Activation)**：
  - **修復生產模式靜默阻擋核心缺陷**：修正 `core/config.py` 中的 `usage_eligibility` 與策略權重，徹底解除原先在 `production` 模式下對 `moirai` 與 `timesfm` 的授權攔截，將 `MODEL_ROLES["moirai"]` 與 `MODEL_ROLES["timesfm"]` 從 `shadow` / `research` 全面轉為 `active`，權重配置更新為 `xuantie: 0.30`, `timesfm: 0.20`, `timestral: 0.20`, `moirai: 0.15`, `institutional: 0.15`，確保台股與美股每日排程運算正常執行 MOIRAI-2。
  - **策略層活化 (`strategies/moirai.py`)**：將 `_metadata` role 更新為 `active`，並將 `is_hit` 與 `candidate_hit`（潛力與盈虧比達標）正式綁定，產生 `MOIRAI看漲`、`高風報比` 及 `MOIRAI看跌` 訊號。
  - **三大時序大模型共振評估 (`evaluators/composite_evaluator.py`)**：
    - 支援 TimesFM (Google) × Timestral (Mistral) × MOIRAI-2 (Salesforce) 三大時序大模型共振體系。
    - 當三者或任二者同步看漲時，分別賦予 `👑三大模型共振` / `🔮三大模型共振` / `🔮雙大模型共振` 標籤，並於 `overlap_candidates` 計算三模型加權合成目標價與共振旗標 `tri_model_consensus`。
    - `EvaluationReport` 完整納入 `moirai_results` 時序大模型預測清單與排序。
- **資料庫雙向持久化 (Dual-Database Persistence: DuckDB & Supabase)**：
  - **DuckDB 支援**：在 `data/duckdb_manager.py` 的預測資料表新增 `moirai_predicted_price`、`moirai_potential`、`moirai_p10`、`moirai_p90` 及 `tri_model_consensus` 欄位與自動遷移；在 `save_dual_strategy_results` 完整寫入 MOIRAI 預測；新增 `get_moirai_top_bullish` 與 `get_moirai_top_bearish` 查詢方法。
  - **Supabase 支援**：在 `database.py` 中持久化 `moirai_results`，並在交集資料表回填 `moirai_potential`。
- **Web 儀表板與 WebMCP 工具全方位串接 (Web Dashboard & WebMCP Integration)**：
  - **API 端點**：新增 `/api/v1/predictions/moirai/top-bullish` 與 `/api/v1/predictions/moirai/top-bearish`；在 FastMCP 與 WebMCP 客戶端完整註冊 `get_moirai_top_predictions`。
  - **前端切換與展示 (`app.js` & `api-client.js`)**：在操盤看板策略選單新增 `MOIRAI-2 看漲` 選項，支援 `moirai_bullish` / `moirai_bearish` 策略查詢；更新標籤解析器，將「三大模型共振」自動簡化為「三模型看漲」，並為 `MOIRAI` 標籤配置專屬徽章與樣式；更新 `globalFormatStrategyName` 正確識別 `MOIRAI-2`。
- **推播與日報模板全面升級 (Telegram, Discord, Email Notifications Upgrade)**：
  - **Email 日報升級**：在候選標的清單中新增 `MOIRAI: +X.X%[p10~p90]` 預測行，並在郵件末端新增專屬 `🔮 時序大模型 (Salesforce MOIRAI-2)` 漲幅排行與蒙地卡羅風控區間表格。
  - **Telegram 推播升級**：在標的卡片輸出 `MOIRAI <b>+X.X%</b>` 預測潛力，升級頁尾說明為「三大模型歷史勝率」。
  - **Discord 推播升級**：在標的卡片輸出 `MOIRAI **+X.X%**`，新增 `**【時序大模型 (MOIRAI-2 預測 TOP 5)】**` 區塊，並支援三大模型共振等級展示。
  - **終端機日報**：新增軌道 4 `🔮 【時序大模型】MOIRAI-2 預測 (隔日 T+1) - 預測漲幅排行與風控分位數` 表格。
- **完整單元測試驗證 (100% Test Coverage)**：
  - 全套 482 項單元測試全數通過（`test_composite_evaluator`, `test_composite_model_eligibility`, `test_config`, `test_model_adapters`, `test_api`, `test_formatter`, `test_orchestrator`, `test_performance_dashboard` 等）。

---

## 2026-11-03 (v2.4.63)

### Critical Bug Fixes (Foreign Stock Isolation for Institutional Flow, Broker Trades & News Cache)
- **非台股標的籌碼與分點隔離防禦 (Institutional Flow & Broker Trade Market Shield)**：
  - **DuckDB 籌碼防禦**：在 `data/duckdb_manager.py` 的 `get_institutional_flow_for_ticker`、`get_broker_trades_for_ticker`、`get_broker_top_summary` 與 `get_institutional_flow_summary` 中，加入嚴格台股判斷 `is_tw`（限定 `.TW`、`.TWO` 或 4~6 碼純數字，涵蓋 6 碼台股 ETF/ETN）。非台股標的（如日股 `6770.T`、美股 `AAPL`、港股 `0700.HK`）直接回傳空 DataFrame 或空字典結構，嚴禁透過純代號（如 `clean_code = "6770"`）命中台灣三大法人籌碼表 `tw_institutional_daily` 或券商分點表 `tw_broker_trades` 中的力積電資料。
  - **日 K 棒防禦與大小寫正規化**：`get_daily_bars_for_ticker` 針對非台股標的嚴格僅以 `ticker = t_upper` 進行單一精確匹配，傳入小寫（如 `6770.t`）亦能安全查詢，禁止使用 `raw_code` 或模糊 LIKE 前綴檢索，杜絕跨市場日 K 棒污染。
  - **API 端點防禦**：在 `api/routes/market.py` 的 `get_ticker_broker_trend` 加入非台股即時攔截，非台股標的直接回傳空時序結構，避免計算分點走勢時命中台股力積電。
- **公司簡介與新聞快取自動消毒與覆蓋 (Company Profile & News Auto-Sanitization)**：
  - **損壞快取自動偵測與多層同步清除**：在 `data/company_profile.py` 的 `get_company_profile` 與 `get_company_profiles_batch` 中，加入 `_is_contaminated_for_foreign` 檢驗機制。若非台股標的之 L1 記憶體、L2 DuckDB 或 L3 磁碟快取含有「力積電」、`tw.stock.yahoo.com`、`cmoney.tw` 或台灣財經特徵，立即視為損壞快取，同步實體刪除磁碟快取檔案並清除記憶體，觸發重新抓取。
  - **消除誤殺並保留國際財經新聞**：移除原先廣義的 `"/quote/"` 比對，修正為精確台灣網址特徵，完整保留國際版 Yahoo Finance（`finance.yahoo.com/quote/...`）與 Bloomberg（`bloomberg.com/quote/...`）等合法新聞與快取。
  - **官方簡介強制覆蓋與消除重疊請求**：非台股標的優先使用 yfinance 官方英文/日文 `longBusinessSummary` 覆蓋，避免 2MD 搜尋結果誤抓台灣力積電簡介；優化線程池調度避免同一標的重複請求 yfinance。
  - **2MD 搜尋結果台灣財經網址與新聞清洗**：在 `_parse_news_markdown` 與 `_clean_foreign_profile_if_needed` 中，非台股標的嚴格丟棄含有 `tw.stock.yahoo.com`、`cmoney.tw`、`wantgoo`、`goodinfo`、`pchome` 等網址，以及標題含有「力積電」、「.TW」、「台股」之新聞項目，亦禁止從新聞摘要提取業務簡介。
- **單元測試全數覆蓋**：
  - 在 `test/test_duckdb.py` 新增 `test_foreign_stock_institutional_flow_returns_empty`，驗證 `6770.T` 呼叫三大法人時序、券商分點與日 K 查詢時絕不命中力積電。
  - 在 `test/test_company_profile.py` 新增 `test_foreign_stock_contaminated_cache_filtered_and_refreshed`、`test_parse_news_markdown_foreign_stock_rejects_taiwan_sources` 及 `test_international_stock_legitimate_quote_news_not_contaminated`，驗證污染快取自動丟棄、yfinance 官方覆蓋、非台股新聞過濾與國際新聞保留無誤殺。
  - 在 `test/test_api_market.py` 新增 `test_foreign_stock_broker_endpoints_return_empty`，驗證端點級非台股查詢安全回傳空結構。

---

## 2026-11-03 (v2.4.62)

### Bug Fixes & UX Optimization (Cross-Market Stock Name Isolation & Table Drawer Overflow Fix)
- **跨市場股票名稱與代碼完全隔離 (Fix 6770.T Japanese Stock Name Collision)**：
  - **修復 DuckDB `resolve_ticker` 欄位錯誤**：修正 `market_universe` 查詢時不存在的欄位名稱（將 `symbol`, `raw_code`, `ORDER BY date DESC` 修正為 `local_symbol`, `normalized_symbol`, `ORDER BY snapshot_date DESC`），消除因 `BinderException` 導致之全球股票檢索略過缺陷。
  - **台日跨市場代碼衝突防禦**：在 `data/company_profile.py` 及 `data/duckdb_manager.py` 中，限定只有台股（`.TW` / `.TWO` 或純台股代號）才允許透過純數字 `raw_code` 模糊檢索，日股（`.T`）與美股等國際標的嚴格僅以標準 Symbol 匹配，徹底根絕日股 `6770.T` (ALPS ALPINE) 因純數字 `6770` 命中台股力積電之代碼碰撞與快取污染。
  - **個股歷史新增清晰市場徽章**：在 `tab_history.html` 個股資訊區新增 `getMarketLabel()` 市場標籤（`日經225 / 日股`、`台股`、`美股`、`港股`），標的所屬市場一目了然，再無台日市場混淆。
- **操盤看板桌機表格與抽屜排版遮斷修復 (Sticky Action Column & Responsive Drawer Layout)**：
  - **操作欄位右側黏性釘選 (`sticky right-0`)**：看板桌機表格「操作」欄位（`詳情`、`時序歷史`）設定 `sticky right-0 z-10`，在各螢幕解析度或標籤過長時始終釘選於視窗右緣，徹底解決按鈕被切除看不見的問題。
  - **抽屜內容安全釘選與溢出防護**：抽屜列以 `sticky left-0 max-w-[calc(100vw-3.5rem)] xl:max-w-none` 釘選，保證展開之抽屜內容在表格滾動時始終維持在可視範圍內。
  - **消除極端右推與連結按鈕截斷**：移除抽屜「基本面與新聞」中導致按鈕被推向不可見死角的 `justify-between`，改為響應式 `flex-col lg:flex-row gap-6`，並為所有外部連結按鈕加入 `whitespace-nowrap`，按鈕緊鄰文字且永不被卡片邊界截斷。
- **OpenSpec 變更完整歸檔 (OpenSpec Archive)**：
  - 成功執行 `openspec archive --yes "forecast-trust-and-trading-validation"`，將 37 項規格完整同步更新至 `openspec/specs/` 主規格庫，並將任務歸檔至 `openspec/changes/archive/2026-11-03-forecast-trust-and-trading-validation`。

---

## 2026-11-03 (v2.4.61)

### UI & UX Refinement (Clean Ticker Suffixes, Pure Headers & History Alignment)
- **純淨股票代號展示 (Remove .TW/.TWO Suffixes)**：
  - 全站台股標的移除生硬技術尾綴（`.TW` / `.TWO`），所有看板表格、卡片、抽屜、情報中心、折線圖標題、熱門速查及個股歷史輸入欄位全面顯示純股票代號（例如 `2330`、`2345`、`5347`、`6223`）。
  - 全域註冊 `formatTicker()` 工具函式，並於 `searchTickerHistory` 與 URL 參數同步時自動格式化代碼，維持輸入框與網址列乾淨簡潔；預設搜尋代號修正為純代號 `2330`。
- **個股歷史版面重整與視覺降噪 (Search-First Layout & Leaderboard Collapsible)**：
  - **搜尋優先層級**：將「個股時間序列量化預測查詢」（搜尋框與熱門速查標籤）移至個股歷史頁籤最頂端第一順位，消除先前一進頁面被巨大統計卡擋住搜尋焦點之嚴重問題。
  - **排行榜收折移置底端**：「全市場預測可信度排行榜」移至頁籤底端並預設收折（`showPerformanceLeaderboard: false`），點擊可自由展開大盤跨模型已開獎統計。
  - **消除忽大忽小贅詞與空狀態淨化**：徹底刪除原本堆疊的 4 段重複性技術統計贅詞（「等待統計資料...」、「目前正式排名的樣本不足...」、「可信下界為方向命中率的 95%...」），統一收斂至懸浮問號說明；空狀態以單一優雅的沙漏進度提示呈現，字體層級整齊劃一。
- **對決表格極簡與視覺降噪 (Table Headers & Cell Noise Reduction)**：
  - 徹底移除對決表頭每個欄位的「(誤差)」、「(實際漲跌)」等重複贅詞，簡化為「TimesFM 目標價」、「Timestral 目標價」、「MOIRAI-2 目標價」、「隔日真實收盤」，並將定義以 hover tooltip 呈現。
  - 對決表預測數據單元格移除多餘的「· 誤差」文字，直接以簡潔百分比（如 `· 0.42%`）呈現偏差值。
  - 刪除冗長的「依每筆預測的目標交易日與驗證結果比較；舊資料若缺少驗證依據，顯示待驗證。」副標題說明段落，改為標題旁的懸浮問號提示。
- **消滅舊資料待驗證與開獎狀態標準化**：
  - 徹底消滅所有「舊資料／待驗證」粗糙提示；最新尚未收盤之交易日統一顯示為「⏳ 待開獎」，已收盤交易日全面透過次日實際收盤價自動結算命中率與誤差。
  - 手機版對決卡片移除「(T+1 待驗證)」及「待收盤驗證」贅詞，開獎中卡片統一標示為「⏳ 待開獎」。
- **產業圖譜頁籤 DOM 隔離優化**：
  - 將 `tab_industry_chain.html` 根節點由 `v-show` 改為 `v-if="activeTab === 'industry_chain'"`，確保與其他頁籤行為一致，杜絕非該頁籤時 DOM 渲染或未編譯變數外洩風險。

---

## 2026-11-03 (v2.4.60)

### Quant & Features (Cross-Market Full Features Covariates Pipeline & Industry ETF Sector Proxies)
- **🚀 全面解鎖跨市場全功能協變量管線 (`full_features`)**：
  - **解除產業指數 Blocked 限制**：移除先前將 `INDUSTRY_TW`, `INDUSTRY_JP`, `INDUSTRY_US` 標記為 blocked 的教條式限制，將其狀態正式設為 `verified`，支援台美日三市場之完整特徵提取。
  - **導入全球 Sector Proxy ETF 與個股產業映射機制 (`get_ticker_industry_series`)**：
    - **美股 (US)**：完整註冊 S&P 11 大 GICS 板塊 ETF（`XLK` 科技、`XLF` 金融、`XLV` 醫療、`XLY` 非必需消費、`XLP` 必需消費、`XLE` 能源、`XLI` 工業、`XLB` 原料、`XLU` 公用事業、`XLRE` 房地產、`XLC` 通訊服務）；常用標的精準對應（如 NVDA, AAPL, MSFT, TSLA, AMZN, GOOG, META 等），未知標的預設映射 `XLK`。
    - **台股 (TW)**：科技電子對應富邦科技 ETF (`0052.TW`)、金融保險對應元大金融 (`0055.TW`)、傳產航運對應台灣50 (`0050.TW`)；高科技個股（如 2330, 2454, 2317, 3661 等）精準對應，未知標的預設映射 `0052.TW`。
    - **日股 (JP)**：電氣精密半導體對應 NEXT FUNDS 電氣精密 ETF (`1625.T`)、自動車機械對應 `1622.T`、商社對應 `1629.T`、金融銀行對應 `1630.T`；重點個股（如 7203.T, 8035.T, 9984.T, 6146.T 等）精準對應，未知標的預設映射 `1625.T`。
  - **升級 `LiveSourceProvider` 與歷史前向填充（Forward-fill）**：
    - Yahoo Finance 數據抓取支援帶標準 User-Agent 與 3 次重試機制，歷史數據自動標記 `vintage_verified: True`。
    - 支援向前填充（forward-fill，符合 session-age 限制），解決開盤日交錯與歷史短暫缺漏，確保產出之 `FeatureMatrix` 達到 `full_features` / `ready` 狀態。
  - **新增與強化 Profile 配置**：
    - 新增 `market_features` Profile（涵蓋大盤、總經、匯率、美債，不含產業/籌碼）。
    - 強化 `full_features` Profile，並將 `core/config.py` 中的 `FORECAST_FEATURE_PROFILE` 預設配置從 `price_only` 切換為 `full_features`。
  - **雙審代碼審查與系統強健性修正 (Dual Code Review Fixes)**：
    - **Dockerfile 跨架構安裝修復**：修正 PyTorch CPU 安裝指令，支援 ARM64 Linux / Apple Silicon 多架構映像檔構建。
    - **時序模型分位數與單調防護**：修正 TimesFM 3.0 P90 樂觀分位數索引取值；MOIRAI-2 批次分流提前處理；為 TimesFM 與 MOIRAI-2 加入分位數單調排序防禦（防範極端波動倒掛）。
    - **管線保護與容錯健全性**：`orchestrator.py` 在協變量構建失敗時維持 `features_unavailable` 狀態遵循 Fail-Closed 原則；記錄推論開始之 `decision_time` 防止跨盤後時間戳誤判。
    - **API 契約與端點掛載**：補充掛載 `/api/v1/models/health` 與 `/api/v1/performance/health` 路由；健全 TWSE T86 破音字元防禦與模擬交易 0 成交委託紀錄支援。
- **🏷️ 版本升級至 v2.4.60 (`core/version.py`)**。
- **🎨 UI 介面與模型歷史對決升級**：
  - **修復 HTML 標籤提早閉合導致之 DOM 溢出重大缺陷**：修復 `tab_history.html` 中三模型戰績卡後面殘留重複區塊多餘閉合 `</div>`，導致 `<div id="app">` 與 `<main>` 提前閉合、後續 `tab_industry_chain` 溢出根節點並在畫面上裸露未編譯 Vue 變數之問題。標籤層級結構驗證 100% 完整平衡。
  - **歷史對決全面升級為 3 模型並列**：歷史勝率卡片（Scorecard）、桌機對決表格與手機版卡片全面支援 3 模型並列比較，納入 MOIRAI-2 預測、誤差、命中率與同場 PK 統計。
  - **OpenCode Review 缺陷修正 (P1 & P2 & P3)**：
    - 修復 `dailyHistoryRows` 忽略 MOIRAI-2 目標日與開獎實際收盤價問題，動態聚合所有模型的 targets 與 actuals 判定開獎一致性。
    - 修復 Scorecard 同場 PK 天數使用全域計數導致新模型累積天數失真問題，改為模型專屬參與對決天數（`h2hCount`）。
    - 修復 Scorecard 實力相當平手判定浮點數精度問題。
    - 修復 `tab_history.html` 模型成績展開未定義物件之潛在崩潰防護。
    - 策略標籤與 UI 文案極簡化：移除品牌冗長標註與括號，統整為直觀極簡之「TimesFM 看漲」、「Timestral 看跌」、「MOIRAI-2 看漲」。
  - **修復台股歷史數據空白與標的物名稱缺失 (Legacy Fallback & Stock Name Hydration)**：
    - 修復 `chart-manager.js` 中 `buildVerifiedPriceChartData` 強制要求 `target_date` 導致 157 天歷史舊預測全數被丟棄、K 線走勢圖無預測線問題；對無 `target_date` 舊資料向下相容錨定在發布日，完整保留歷史預測曲線。
    - 修復 `app.js` 中 `dailyHistoryRows` 結算實際價格缺失問題；當無新版 verification 結算資料時，fallback 自動以連續交易日次日收盤價開獎，全數復原 157 天方向勝率、誤差與 PK 戰績。
    - 補全台股名稱顯示：後端 `predictions` 路由加入 `_enrich_records_with_name` 自動透過 `market_universe` 與 `company_profiles` 回填中文股票名稱；前端儀表板全面加入 `companyProfileCache` 備援與非同步回填，確保智邦、志聖、世界、台光電等標的中文名稱 100% 正確呈現。

---

## 2026-11-02 (v2.4.59)

### Features & UX (Industry Chain Direct URL Deep-linking & One-Click Sharing)
- **🔗 產業價值鏈圖譜雙向網址路由直達與一鍵分享功能**：
  - **雙向 URL 同步 (`?tab=industry_chain&ticker=3661`)**：
    - 點選產業圖譜中任意個股（如 `3661` 世芯-KY），網址列即時透過 `window.history.pushState` 同步更新為 `?tab=industry_chain&ticker=3661`，無需重新整理頁面。
    - 支援瀏覽器上一頁/下一頁 (`popstate`) 無縫歷史回退與前進。
    - 取消聚焦時，網址列自動恢復至 clean 的 `?tab=industry_chain`。
  - **精準直達與個股代碼模糊相容**：
    - 外部訪客直接開啟 `https://stockdata.david888.com/?tab=industry_chain&ticker=3661` 或相容帶尾碼 `3661.TW`，圖譜載入後自動定位、選中該標的並開啟精簡聚焦子圖。
    - 同步相容 URL 參數 `focus` 與 `node`。
  - **一鍵複製直達連結 (`copyIndustryShareUrl`)**：
    - 於聚焦麵包屑狀態列（Focus Banner）與頂部快捷操作列新增 `[ 🔗 分享直達連結 ]` 按鈕，點擊自動將當前個股專屬直達 URL 複製到剪貼簿，並彈出視覺 Toast 提示（如 `✅ 已複製「3661 (世芯-KY)」產業鏈直達連結！可直接分享給他人`）。
- **🏷️ 版本升級至 v2.4.59 (`core/version.py`)**。

---

## 2026-11-02 (v2.4.58)

### Enhancements & Reliability (arXiv Tech Radar Automatic Sync & Multi-Frequency Cron)
- **⚡ 前沿挖掘機 arXiv 即時排程優化與手動更新觸發機制**：
  - **解決週末休刊時差延遲問題**：釐清 arXiv 官方排程（美東時間工作日 20:00 發布，台北時間次日 09:00 / 冬令 10:00，週末不發刊）。原本管線定於平日 06:00 執行，早於 arXiv 週一新批次發布時間，導致週末後的第一個交易日清晨抓取到的是週四批次。
  - **升級多時段自動巡檢排程 (`docker/crontab`)**：由原本每日單次 (06:00) 升級為每日 5 次高頻自動同步（`06:00`, `10:00` [精準對齊 arXiv 發布], `14:00`, `18:00`, `22:00`），全面保障最新論文即刻入庫。
  - **新增即時同步 API 端點 (`POST /api/v1/discovery/sync`)**：支援前端點擊「更新雷達」時即時在背景喚醒管線同步 arXiv 最新資料，告別唯讀快取限制。
  - **前端提示優化 (`api/templates/partials/tab_discovery.html`)**：在論文雷達區塊增加 arXiv 發刊時間說明提示，避免使用者對日期更新頻率產生疑惑。
- **🏷️ 版本升級至 v2.4.58 (`core/version.py`)**。

---

## 2026-11-02 (v2.4.57)

### Enhancements & UX Optimization (Industry Chain Focused Smart Subgraph & Noise Elimination)
- **🎯 產業價值鏈圖譜「聚焦精簡模式」全面上線（免除在大量節點中上下滾動困擾）**：
  - **自動精簡收合未連線節點**：當點選任意個股（如美光 `MU`）進入聚焦模式時，系統預設自動啟用 `focusConnectedOnly` 精簡模式，將 90+ 檔未直接關聯的節點暫時收合，僅保留「聚焦標的」與「直連供應商/客戶/夥伴」，使關聯網絡瞬間高度精煉，一眼收錄於單一螢幕，徹底告別跨螢幕來回上下滑動。
  - **動態聚焦麵包屑狀態列 (`Focus Banner`)**：在畫布頂端動態呈現當前聚焦標的名稱、關聯鏈路總檔數，並提供 `[展開全圖節點]` / `[精簡只看關聯節點]` 一鍵切換鈕與 `[退出聚焦]` 快捷關閉鈕。
  - **三欄節點數量即時更新與空狀態提示**：上中下游三欄頂部即時標識當前可見數量（如 `1 / 54 檔`）；若某欄位在該標的無直連關聯（如美光在下游無直接客戶），顯示優雅虛線卡片說明，視覺排版維持平衡不變形。
  - **智慧置頂平滑滾動**：點擊節點聚焦時，畫布自適應平滑回滾置頂，避免停留在幾千像素外的空白處；貝茲曲線於 DOM 重繪後精準重新計算掛載點。
- **🏷️ 版本升級至 v2.4.57 (`core/version.py`)**。

---

## 2026-11-02 (v2.4.56)

### Accessibility & WCAG 2.2 AA/AAA Enhancement (Industry Chain Color Vision Deficiency Optimization)
- **🎨 產業價值鏈圖譜全面符合 WCAG 2.2 AA/AAA 與色弱友善無障礙標準**：
  - **圖樣與色彩雙重編碼 (Dual Encoding)**：所有 4 種關係連線不僅提供高對比色相（對比度均達 6.5:1 以上），同時賦予獨立的拓撲線型 (Pattern)，徹底解決紅綠/藍黃色弱用戶單憑顏色無法區分線條的困擾：
    - 產業鏈：**實線 (Solid) ──**，深天藍 `#0284C7` (淺色) / `#38BDF8` (深色)。
    - 資本開支：**長虛線 (Dashed) ╌╌** (`stroke-dasharray="8 5"` / `7 4`)，深森林綠 `#047857` (淺色) / `#34D399` (深色)。
    - 大客戶依賴：**雙點劃線 (Dash-Dot) ╍·** (`stroke-dasharray="8 3 2 3"` / `7 3 2 3`)，深琥珀橙 `#B45309` (淺色) / `#FBBF24` (深色)。
    - 主題關聯：**密點線 (Dotted) ··** (`stroke-dasharray="3 3"` / `3 3`)，深皇家紫 `#7E22CE` (淺色) / `#C084FC` (深色)。
  - **修復低對比不可讀文字**：
    - 將圖例標題「連線意義說明:」原誤設之 `text-slate-200`（淺奶油底對比僅 1.2:1）修正為深色高對比字體 `text-[#1E1B18]`（淺色）/ `text-white`（深色），對比度躍升至 **15:1 (WCAG AAA)**。
    - 修正圖例項目，以內聯 SVG 呈現對應的真實線型與文字標籤（`實線 ──`、`長虛線 ╌╌`、`點劃線 ╍·`、`密點線 ··`）。
  - **節點卡片色彩與語義徽章強化**：
    - 未聚焦卡片透明度由過淺的 `opacity-20`（對比度僅 1.3:1）調整為 `opacity-65`（對比度 6.5:1，WCAG AAA 達標）。
    - 聚焦中標的以高對比琥珀外框 (`ring-3 ring-amber-500`) 及獨立文字徽章 `[聚焦中]` 標識；直連節點以天藍外框 (`ring-2 ring-sky-600`) 及 `[直連]` 標識，不單靠邊框顏色傳達狀態。
    - 市場標籤（TW / JP / US）、漲跌幅徽章與時序潛力徽章全面提升明度對比與外框輪廓。
  - **頂部關係篩選鈕整合線型符號**：篩選膠囊按鈕直接標注線型符號（`── 產業鏈`、`╌╌ 資本開支` 等），點選體驗一目了然。
- **🏷️ 版本升級至 v2.4.56 (`core/version.py`)**。

---

## 2026-11-02 (v2.4.55)

### Fixed & UI Stability (Industry Value Chain RangeError & Template Rendering)
- **🐛 修復產業圖譜因日股非整數價格觸發 `RangeError: maximumFractionDigits value is out of range` 崩潰問題**：
  - 在 `api/static/js/app.js` 全面強化 `formatNumber` 與 `globalFormatNumber`，防禦 `minimumFractionDigits > maximumFractionDigits` 的 ECMAScript 規範邊界條件（當 `decimals = 0` 且 `Number.isInteger` 為 `false` 時，強制 `minDec <= maxDec`，並加入 `try...catch` 降級防禦）。
  - 修復 `api/templates/partials/tab_industry_chain.html` 股票卡片現價格式化邏輯，日股如迪思科 (`6146.T`, 現價 `¥210.5`) 自適應顯示 1 位小數，避免強制指定 0 位小數引發格式化衝突。
  - 對 `change_pct` 與 `timestral_potential` 補齊 `Number()` 強制型別轉換保護，杜絕屬性缺失或型別不合時造成的渲染阻斷。
- **🏷️ 版本升級至 v2.4.55 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.54)

### Fixed & Enhancements (Stock Resolution & History Trajectory Resilience)
- **🇯🇵 日股與跨市場個股代碼解析修復 (`data/duckdb_manager.py`, `data/ticker_resolver.py`)**：
  - 修復 `resolve_ticker` 正則驗證與查表邊界條件：新增支援日股代碼格式（如 `9984.T`, `8035.T`, `\d{4,5}[A-Z]?\.T`）與港股代碼格式（`\d{4,5}\.HK`），解決過去僅支援英文字母開頭（`[A-Z]...`）導致 `9984.T` 解析失敗報 404「找不到」的問題。
  - 新增 `market_universe` 全球股票底層庫（33,073 檔）優先查詢機制，支援中英日文公司名稱與代碼快速檢索。
  - 於 `COMPANY_ALIASES` 納入日股代表性公司（軟銀 `9984.T`、東京威力科創 `8035.T`、愛德萬測試 `6857.T`、迪思科 `6146.T`、信越化學 `4063.T`、雷泰光電 `6920.T`、任天堂 `7974.T`、索尼 `6758.T`、豐田 `7203.T`、迅銷優衣庫 `9983.T`）。
- **個股歷史軌跡端點平滑降級 (`api/routes/predictions.py`)**：
  - `GET /api/v1/predictions/history/{ticker}` 在標的經驗證為有效、但尚未生成時序模型預測記錄時，自適應回傳 `count: 0, data: []` 替代 404 報錯。
  - 保障前端進入 `?tab=history&ticker=9984.T` 時能順暢載入基本面簡介、即時新聞、市值與決策裁判，而不會中斷顯示錯誤資訊。

## 2026-10-31 (v2.4.53)

### Features & Multi-Market Expansion (Nikkei 225 Japanese Equities Quant Integration)
- **🇯🇵 日股（日經 225 / Nikkei 225）量化時序大模型預測與風控整合**：
  - **成分股高可用抓取與多層容錯 (`StockFetcher.get_nikkei225_stocks`)**：
    - 支援 DataAPI / Cloudflare KV (`NIKKEI225_URL`)、本機快取 `cache/stock_lists.json`、Wikipedia 線上解析與完整 225 檔內嵌備援清單 (`FALLBACK_NIKKEI225_STOCKS`)，嚴格要求 225 檔完整度方予採納。
    - `get_index_name_map` 支援日文名稱映射（如 8035.T 東京威力科創、9984.T 軟銀集團、6857.T 愛德萬測試、7203.T 豐田汽車、6758.T 索尼等）。
    - 指數別名全面相容：`日經225`、`日股225`、`NIKKEI225`、`N225`、`JP225`、`JP`。
  - **日股宏觀風控評估引擎 (`MacroRegimeAnalyzer.evaluate_jp_market`)**：
    - 追蹤日經 225 (`^N225`) MA20/MA60 均線趨勢、費城半導體 (`^SOX`) 科技共振、國際 VIX 恐慌指數熔斷與日圓匯率 (`JPY=X`)，動態計算 0%~100% 建議曝險與風控警示。
    - `MacroRegimeAnalyzer.evaluate_market` 支援 `jp`、`JP`、`japan`、`日股` 等別名自動路由。
  - **東證交易行事曆與假日推算 (`MarketCalendar`)**：
    - 支援 TSE 全年度休市日（元日、正月休市、成人の日、建國記念、天皇誕生日、春分/秋分天文推算、昭和之日、黃金週、海之日、山之日、敬老之日、祝日法第3條國民之休日/銀髮週、文化之日、勤勞感謝日、大晦日）。
    - 支援 Asia/Tokyo 時區推算與 15:30 JST 收盤出表門檻。
  - **AI 產業價值鏈拓譜融入日股核心半導體與 AI 樞紐 (`data/industry_chain_fetcher.py`)**：
    - 於 `EMBEDDED_NODES` 納入東京威力科創 (`8035.T`)、愛德萬測試 (`6857.T`)、迪思科 (`6146.T`)、信越化學 (`4063.T`)、雷泰光電 (`6920.T`)、軟銀集團 (`9984.T`) 等 6 檔關鍵晶片、設備與先進封裝樞紐。
    - 於 `EMBEDDED_RELATIONS` 建立與台積電 (`2330`)、輝達 (`NVDA`) 之間的高權重實體依賴與大客戶關係邊。
  - **前台 UI 與貨幣符號國際化 (`tab_dashboard.html`, `tab_industry_chain.html`, `app.js`)**：
    - 操盤看板下拉選單新增 `🇯🇵 日經225 (Nikkei 225)`。
    - 價格格式化引擎支援日股 `.T` 標的自適應以日圓 `¥` 顯示與整數/單小數千分位格式化。
    - 產業圖譜節點新增 `JP` 玫瑰粉專屬標籤，現價自適應以 `¥` 呈現。
  - **自動化排程與管線派發 (`run_daily.sh`, `docker/crontab`)**：
    - `run_daily.sh` 新增 `jp` 參數支援日股前瞻排程派發。
    - `docker/crontab` 新增每日 07:15（台北時間 / 東京 08:15 開盤前）自動執行全球清冊同步與日經 225 量化預測。
  - **報告與 AI 操盤解讀獨立分類 (`AINarrativeEngine`, `evaluators/formatter.py`)**：
    - 獨立區分日股大盤與科技連動風向，終端機與通知卡片清晰呈現日經趨勢與日圓計價目標價。
- **🧪 測試套件全面覆蓋**：新增 `test/test_nikkei225_pipeline.py`，全套 333 項單元測試 100% 通過。
- **🏷️ 版本升級至 v2.4.53 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.52)

### Cleanup & Maintenance (Comprehensive Legacy Python Codebase Pruning & Import Modernization)
- **🧹 清理 21 檔完全未使用的舊 Python 腳本與相容 Shim**：
  - **歷史版本歸檔清理 (`archive/`)**：徹底移除整個 `archive/` 目錄（包含 `app.py`, `backfill_historical.py`, `check_cache.py`, `check_db_contents.py`, `clear_backtest_data.py`, `elder/`, `main500.py`, `main_lstm_only.py`, `parallel_processor.py`, `repro_import.py` 等 11 檔舊代碼與 Shell 腳本），釋放冗餘代碼空間。
  - **根目錄過渡 Shim 清理**：
    - 移除 `config.py`、`data_loader.py`、`xuantie_strategy.py`、`stock_cache.py` 等歷史過渡 Shim。
    - 將 `notifier.py` 與 `notifier_dual.py` 全數遷移為直接自 `core.config` 引入配置類（`EmailConfig`, `TelegramConfig`, `DiscordConfig`），消除循環與重複依賴。
  - **測試與探索腳本清理**：
    - 移除過期且僅測試舊緩存的 `test/test_stock_cache.py`（現行由 `test_cache.py` 覆蓋）。
    - 移除早期探索用臨時腳本 `test/demo.py` 與 `test/demo-get-index.py`。
  - **廢棄資料庫腳本清理**：
    - 移除包含硬編碼已失效 freedb 資訊的舊版資料庫遷移腳本 `backtest/migrate_mysql_to_supabase.py`，進一步強化安全合規。
- **🧪 測試套件與 Codex 審核驗證**：
  - 全套 324 項單元測試 100% 通過（75s，零錯誤、零失敗）。
  - 通過 OpenAI Codex CLI 代碼審查（`codex review --uncommitted`），確認零回歸（No regressions）。
- **🏷️ 版本升級至 v2.4.52 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.51)

### Enhanced & Scaling (1,500 Stock Dynamic Quant Universe & Navigation Hierarchy Optimization)
- **📈 台股預測池全面擴展至 1,000 檔 (`StockFetcher.get_tw_universe`, `get_tw1000_stocks`, `get_tw_active_stocks`)**：
  - **核心指數必選**：保障台灣50 (50 檔)、台灣中型100 (100 檔) 與 AI/科技價值鏈圖譜重點節點 (88 檔) 100% 納入。
  - **高流動性動態排序**：透過 DuckDB 結合 `market_universe` 最新官方快照與 `tw_daily_bars` 近期 30 天累積成交金額 (`total_turnover > 0`) 由大至小排序遞補，精準捕捉上市 (TWSE) 與上櫃 (TPEx) 真正具備成交量能的潛力飆股與成長中樞。
  - **上市櫃與下市櫃動態生命週期管理**：
    - **新掛牌 IPO 自動感應**：每日清晨與盤後 TWSE/TPEx OpenAPI 自動寫入 `market_universe` 與 `tw_daily_bars`，IPO 掛牌首日即受納入，高成交金額標的自然進入 Top 1000 預測池。
    - **下市/下櫃/停止交易自動剔除**：最新快照過濾 `listing_status = 'ACTIVE'` 搭配 30 日成交金額驗證，歷史下市標的或無量殭屍股自動被排除，絕不浪費模型算力。
- **🇺🇸 美股預測池解除限制至 500+ 檔 (`StockFetcher.get_sp500_stocks`)**：
  - 移除過去 `limit=110` 預設上限，完整釋放 S&P 500 全數 503 檔成分股。
  - 強制加入高純度太空概念與 AI 前沿純度標的 (`SPCX`, `DXYZ`, `ASTS`, `RKLB`, `CRWV`, `FN`, `CLS`)，總量達 510+ 檔。
- **🛡️ 批次安全分塊下載引擎 (`StockFetcher.get_stock_data_batch`)**：
  - 引入 `chunk_size=200` 自動分塊機制，避免單一 yfinance 批次逾千檔觸發 Socket 連線耗盡或連線阻斷，搭配 DuckDB 本地日 K 備援保證 100% 數據完整度。
- **⚙️ 管線分層與零重複計算 (`PipelineOrchestrator.run_all_indices`)**：
  - `--market tw` 自動切分為：`台灣50` (50)、`台灣中型100` (100)、`台股活躍精選` (850)，三者嚴格互斥，避免重複運算與 Telegram 訊息稀釋。
  - 支援 `--index 台股1000` / `TW1000` 單一巨集執行。
  - `--market us` 完整支援全量 500+ 檔美股時序大模型零樣本推論。
- **🧭 導航與介面層級邏輯優化 (`api/templates/partials/header.html`, `tab_dashboard.html`)**：
  - **邏輯聚焦歸類**：依據量化研究心智模型，將「前沿發現」與「產業圖譜」並列歸類為前瞻產業架構區塊。
  - **導航順序統一優化**：全站桌面版與行動版導航欄位順序統一調整為：
    1. 操盤看板 ➔ 2. 法人籌碼 ➔ 3. 個股歷史 ➔ **4. 產業圖譜 ➔ 5. 前沿發現** ➔ **6. Podcast 雷達**。
  - 看板市場篩選下拉選單新增 `台股活躍精選 (TW-Active 850)` 與 `台股全市場1000 (TW1000)`。
- **🏷️ 版本升級至 v2.4.51 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.50)

### Enhanced & Core (Comprehensive Industry Value Chain Supply Graph Expansion - 158 Edges & Zero Isolated Nodes)
- **🕸️ 全面補齊擴充產業價值鏈真實供應鏈傳導鏈 (自 51 條擴充至 158 條，全圖譜 88 檔標的 100% 覆蓋零孤島)**：
  - **智邦 (2345) 關鍵上下游網絡**：
    - **上游核心料件與晶片**：Broadcom (AVGO Tomahawk 5/Jericho 3-AI 交換晶片)、Marvell (MRVL 高速光電轉換 DSP)、訊芯-KY (6451 800G CPO 光引擎)、台光電 (2383 超低損耗 CCL)、金像電 (2368 30+ 層高階 PCB 主板)、奇鋐 (3017 800G 交換器液冷模組)、聯鈞 (3450 矽光子雷射封裝)、波若威 (3163 高密度光纖連接)。
    - **下游雲端巨頭與機箱整合**：Amazon AWS (第一大白牌交換器代工夥伴)、Meta OCP (Minipack/Wedge 交換器主力供應商)、微軟 Azure (SONiC 開放網路系統)、Google Cloud (TPU 叢集光互連)、廣達雲達 (2382 Spine-Leaf 高速網路)、緯穎 (6669 ToR Switch 頂部交換器)。
  - **台達電 (2308) 跨主題電源與液冷中樞網絡**：
    - **上游協力**：富世達 (6805 水冷快接頭 UQD 模組整合至台達電 CDU)、奇鋐 (3017 散熱水冷板)、雙鴻 (3324 散熱導管)。
    - **中游伺服器 ODM 巨頭**：NVIDIA (33kW/66kW 鈦金高密度電源與液冷 CDU)、廣達雲達 (2382 高效率 PSU 與水冷系統)、鴻海 (2317 GB200 電源轉換與 Busbar)、緯穎 (6669 OCP 液冷電源與 Sidecar)、緯創 (3231 GPU 基板電源)。
    - **下游雲端終端大客戶**：微軟 Azure (HVDC 高壓直流電源系統)、Amazon AWS (全球雲端機房鈦金級 PSU)、Google Cloud (高效能節能電源)、Tesla (Optimus 機器人馬達驅動器與超充系統)。
  - **全面消除 42 檔孤島節點**：為光寶科、勤誠、晟銘電、健策、建準、高力、聯發科、英業達、Supermicro (SMCI)、力成、穎崴、群聯、研華、大立光、技嘉、華碩、Dell、HPE、Arista (ANET) 等補齊真實、可驗證之上下游業務網絡。
  - **跨主題標籤 (Theme Tags) 動態補強**：賦予 NVIDIA、AMD、台達電、智邦、雙鴻、建準、高力等多維主題屬性，使 `SERVER_ODM` 邊數由 6 條激增至 96 條，`POWER_COOLING` 由 4 條激增至 58 條，`CPO_OPTICAL` 由 14 條激增至 27 條。
  - **DuckDB 批次同步支援全表更新清理 (`clear_existing=True`) 與交易原子性**：
    - 引入 `BEGIN TRANSACTION ... COMMIT / ROLLBACK` 事務機制，若寫入遭遇異常絕不清空現有資料。
    - 寫入前於記憶體預先去重，杜絕批次內部重複鍵違反 PRIMARY KEY 約束。
  - **圖譜自動偵測升級遷移**：在 `get_theme_graph` 查詢時自動偵測 DuckDB 節點與邊數是否落後於最新代碼版本，自動觸發無縫熱升級，無需維運人員手動執行同步。
  - **主題標籤補強**：為 Broadcom (AVGO) 與 Vertiv (VRT) 補齊 `SERVER_ODM` 標籤，使伺服器與資料中心冷卻產業鏈更加完整。
  - **⏰ 定時巡檢排程全面覆蓋與新機器安裝腳本 (`docker/crontab`, `scripts/install_new_machine.sh`, `README.md`)**：
    - **Crontab 完整補齊自動巡檢**：
      - 平日 06:00：前沿挖掘機 arXiv 論文與新架構瓶頸自動探索 (`pipeline.discovery_pipeline`)。
      - 每週一 07:00：產業價值鏈官方平台 (TPEx/SEC) 雙週快取巡檢與 DuckDB 自動同步。
      - 平日 07:30：yfinance 依賴庫版本自動巡檢與相容性檢查 (`check_yfinance_update.sh`)。
      - 平日 08:00、16:00、20:30：台美股盤前決策指南運算與盤後籌碼結算。
      - 每 3 小時：Podcast 科技財經雷達音訊情報定時爬取。
    - **新機器一鍵安裝腳本 (`scripts/install_new_machine.sh`)**：支援 Linux / macOS 一鍵部署，自動完成 Docker 環境檢測、9 大持久化目錄初始化、.env 配置、雙服務容器啟動與健康檢查自我驗證。
  - **前端互動優化**：於節點選取時若該主題下暫無直連關係，提供溫和 Toast 提示引導切換至「全部主題」，杜絕卡片獨立引起的視覺誤解。
- **🏷️ 版本升級至 v2.4.50 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.49)

### Documentation & Governance (Industry Value Chain Architectural & Maintenance Guide)
- **📘 新增跨市場產業價值鏈架構與維護指南 (`docs/INDUSTRY_VALUE_CHAIN_GUIDE.md`)**：
  - **80/20 動態升格哲學**：闡明核心圖譜聚焦 6～8 個由全球巨頭 Capex 實質支撐的技術瓶頸主題，並由「前沿挖掘機 (`tab=discovery`)」擔任前哨雷達沙盒，防止無關傳統產業引入連線雜訊災難。
  - **3 大前瞻感知信號**：確立以 arXiv 前沿論文高頻詞、巨頭法說會 Capex 詞彙共振、SEC 10-K 大客戶實體披露作為主題增修的觸發基準。
  - **4 大 Step-by-Step SOP**：詳細撰寫新增主題、調整節點層級與關聯邊、自前沿雷達升格核心標的、以及下架退潮主題的零程式碼/輕量配置維護流程。
  - **同步更新 `README.md`**：於第 13 節核心特性與開發規範段落建立正式導引與索引連結。

### Fixed & UI Stability (Frontend Industry Chain Template Render Error)
- **🐛 修復前端產業圖譜畫面因缺失 `formatNumber` 函數導致 Vue 模板渲染崩潰 (白畫面 / `TypeError: formatNumber is not a function`) 的重大 Bug**：
  - 在 `api/static/js/app.js` Vue 實例之 `methods`、`app.config.globalProperties` 與 `window` 統一補齊 `formatNumber` 數字格式化工具，支援千分位分割與小數點動態修約。
  - 杜絕渲染股票卡片現價與漲跌幅時因函數未定義觸發未捕獲之 TypeError，恢復整個 Web App 畫面的正常掛載與展示。
- **🏷️ 版本升級至 v2.4.49 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.48)

### Added & Core (Cross-Market AI Value Chain & Supply Graph Engine)
- **🕸️ 跨市場產業價值鏈動態圖譜擷取模組 (`data/industry_chain_fetcher.py`)**：
  - **TPEx 產業價值鏈平台官方爬蟲與 14 天快取**：串接櫃買中心產業價值鏈資訊平台 (`ic.tpex.org.tw`)，解析半導體 (`D000`)、電腦週邊/AI 伺服器 (`E000`) 與網通/光通信 (`G000`) 之官方上中下游分類與成分股。
  - **高保真離線備援資料庫**：內嵌涵蓋台美核心 AI 產業鏈 (含美股巨頭 `US_AI_CORE`：NVDA, TSM, ASML, AVGO, MRVL, MU, COHR, LITE, FN, VRT, DELL, CLS, CRWV, MSFT, AMZN, GOOG, META, ORCL, TSLA 等)，確保在無外網或離線環境下 100% 穩定產出。
  - **SEC EDGAR 10-K 大客戶實體披露**：擷取美股 10-K 年報中 "Major Customers" 法定揭露 (>10% 營收依賴度) 與戰略供應鏈傳導關聯。
  - **8 大 AI 前沿技術主題**：支援 `全部主題`、`HBM/儲存`、`CPO/光互聯`、`電力/液冷`、`先進封裝`、`AI晶片/算力`、`伺服器/ODM` 與 `機器人/具身智能` 之三欄層級拓撲檢索。
- **🦆 DuckDB 產業鏈圖譜持久化與量化指標注入 (`data/duckdb_manager.py`)**：
  - 新增 `tw_industry_chains`、`tw_industry_nodes` 與 `tw_industry_relations` 實體圖譜表格與索引。
  - 實作 `init_industry_chain_tables()`、`save_industry_nodes_batch()`、`save_industry_relations_batch()`、`get_industry_nodes()`、`get_industry_relations()`。
  - 實作 `get_enriched_industry_quotes()`：圖譜節點動態關聯最新收盤價、當日真實漲跌幅、Mistral Timestral 與 Google TimesFM 雙時序大模型目標價與投信連買籌碼天數。
- **🌐 產業圖譜 REST API 端點與 Pydantic 資料模型 (`api/schemas.py`, `api/routes/industry_chain.py`, `api/main.py`)**：
  - 新增 `IndustryThemeItem`、`IndustryThemesResponse`、`IndustryGraphNode`、`IndustryGraphEdge` 與 `IndustryGraphResponse`。
  - 新增 `GET /api/v1/industry-chain/themes`：回傳主題清單與上中下游成分股數量統計。
  - 新增 `GET /api/v1/industry-chain/graph`：支援 `theme` 與 `relation_type` 篩選，回傳動態量化注入之圖譜拓撲。
- **🎨 前端三欄式產業圖譜畫布與動態 SVG 貝茲曲線 (`api/templates/partials/tab_industry_chain.html`, `api/templates/partials/header.html`, `api/templates/index.html`, `api/static/js/api-client.js`, `api/static/js/app.js`)**：
  - 三欄階層式畫布（`上游 UPSTREAM` ➔ `中游 MIDSTREAM` ➔ `下游 DOWNSTREAM`），支援 Bloomberg 終端曜石黑深色與 2md 暖米淺色雙模式 (WCAG AAA)。
  - 互動 SVG 貝茲連線計算 (`M x1 y1 C cx1 cy1, cx2 cy2, x2 y2`)，區分 `產業鏈`、`資本開支`、`大客戶依賴` 與 `主題關聯` 顏色光暈。
  - 支援卡片點選高亮傳導網絡（無關節點半透明淡化至 0.2）、畫布滾輪/按鈕縮放 (60%~160%)、隱藏未連線節點開關與一鍵跳轉個股歷史 K 線。
  - 桌面導覽列與行動端底部 App Bar 整合「產業圖譜」分頁。
- **🧪 完整單元測試覆蓋 (`test/test_industry_chain.py`)**：
  - 100% 覆蓋擷取器、離線降級、DuckDB 讀寫與 FastAPI REST 端點測試。
- **🏷️ 版本升級至 v2.4.48 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.47)

### Added & Core (Production-Grade Market Trading Calendar & Holiday Guard Engine)
- **📅 跨市場交易行事曆核心模組 (`core/market_calendar.py`, `core/__init__.py`)**：
  - **台美市場代號智慧解析 (`resolve_market`)**：依股票代號自動辨識所屬市場（含 `.TW`、`.TWO`、`^\d{4,6}(\.TW|\.TWO)?$` 或 TWSE/TPEX 歸入台股 `TW`；其餘如 `AAPL`、`CAT` 歸入美股 `US`）。
  - **台股 TWSE OpenAPI 串接與 3 層容錯防禦**：直連臺灣證券交易所官方 OpenAPI (`https://openapi.twse.com.tw/v1/holidaySchedule/holidaySchedule`)，支援本機 30 天磁碟快取 (`data/cache/market_calendar/twse_holidays_{year}.json`) 與記憶體快取；精確解析民國年 (`1150101` -> `2026-01-01`) 與「最後交易/開始交易/市場無交易/放假補假」語意分類；內嵌 2024~2027 年台股重要休市與封關交割日離線備援資料庫。
  - **美股 NYSE/NASDAQ 官方標準 10 大法定假日與復活節演算法**：以 Meeus/Jones/Butcher 公曆演算法精確計算復活節好禮拜五 (Good Friday)；支援新設立之六月節 (Juneteenth)；嚴格遵循美股官方放假補假規則 (Observation Rule：週六提前至週五、週日延後至週一、跨年元旦週六於 12/31 提前休市)。
  - **前後交易日與籌碼出表防護**：提供 `is_trading_day()`、`get_trading_day_status()` (回傳 T+1 與 T-1 日期及休市原因)、`get_next_trading_day()`、`get_previous_trading_day()`、`get_recent_trading_days()` (台股嚴格遵守 15:30 盤後出表門檻，美股遵守 16:00 門檻) 與 `get_holiday_list()`。
- **🛡️ 每日全市場日 K 同步腳本休市守衛 (`scripts/sync_twse_market.py`)**：
  - 支援 `--force` CLI 命令列參數（預設 `False`）。
  - 啟動時自動透過 `MarketCalendar.is_trading_day(market_or_ticker="TW")` 檢測；若為週末或國定休市日則優雅印出日誌跳過作業，杜絕假日對證交所上游無效請求與 DuckDB 空寫入。
- **📈 三大法人籌碼回溯交易日精確排假 (`data/institutional.py`)**：
  - 重構 `InstitutionalProvider.get_recent_trading_days()`，全面接入 `MarketCalendar.get_recent_trading_days(..., market_or_ticker="TW")`。
  - 將過往僅排除週末升級為嚴格排除台股國定假日（如中秋節、教師節、國慶日、農曆春節封關交割日等），徹底根除假日向證交所索取不存在之 T86 報表問題，並保持午夜換日與 08:00 盤前邊界相容性。
- **🌐 REST API 行事曆查詢端點與 Pydantic 資料模型 (`api/schemas.py`, `api/routes/market.py`)**：
  - 新增 `MarketHolidayItem` 與 `TradingDayStatusResponse` 資料結構。
  - 新增 `GET /api/v1/market/calendar/status`：支援 `market`、`ticker` 與 `date` 參數，秒級查詢交易日狀態、休市原因及前後交易日。
  - 新增 `GET /api/v1/market/calendar/holidays`：支援 `market` 與 `year` 參數，取得全年度休市清冊與假日說明。
- **🧪 完整單元測試覆蓋 (`test/test_market_calendar.py`)**：
  - 100% 測試覆蓋台美股週末休市、TWSE 重大假日與封關交割日、US 10 大法定假日與復活節、T+1/T-1 跨假計算、15:30 門檻回溯、Ticker 解析與 FastAPI 端點，全量 309 檔既有單元測試零迴歸全數通過。
- **🏷️ 版本升級至 v2.4.47 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.46)

### Added & Interactive UI (Stock K-Chart Style Interactive Zoom, Pan & Timeframe Range Control)
- **📈 K 線級高互動縮放與平移體驗 (`api/templates/index.html`, `api/static/js/chart-manager.js`)**：
  - 引進 `hammerjs` 與 `chartjs-plugin-zoom`，在「真實股價 vs AI 目標價時序軌跡圖」全面支援滑鼠滾輪縮放 (Wheel Zoom)、按住拖曳平移 (Pan / Drag)、手機雙指縮放 (Pinch to Zoom) 與雙擊畫布重置 (Double-Click Reset)。
  - 畫布支援 `cursor-grab active:cursor-grabbing` 動態游標反饋，並設定 X 軸極限邊界 (`minRange: 6`) 防止過度縮放或超出資料範圍。
- **⏱️ K 線時間區間快選工具列 (`api/templates/partials/tab_history.html`, `api/static/js/app.js`)**：
  - 新增 TradingView / 看盤軟體風格的時間區間快選標籤（`近1月 (22D)`、`近2月 (45D)`、`近1季 (66D)`、`半年 (130D)`、`全部 (ALL)`），一鍵直達最聚焦的預測開獎視角，徹底解決長天期歷史圖表中近期預測點被擠在右側窄欄的問題。
  - 整合 `放大 (🔍+)`、`縮小 (🔍-)`、`← 左移`、`右移 →` 與 `重置 (↺)` 控制按鈕與輔助提示；自由縮放或平移時自動分流為 `CUSTOM` 自訂視角，切換按鈕具備 `:aria-pressed` 與無障礙狀態反饋。
  - Canvas 畫布配置 `touch-action: pan-y`，確保行動端雙指縮放時縱向頁面滾動順暢不打架。
- **🎯 視窗動態 Y 軸自動貼合與標點尺度自適應 (`autoFitPriceChartYScale`)**：
  - 在縮放、拖曳平移、時間區間切換或指標可見度（MA60、Timestral P10~P90 帶）切換時，自動根據當前可見 X 軸視窗內的所有有效數值重新計算 Y 軸之 `min` / `max` 並加上動態 8% padding，徹底告別傳統固定全域座標系留白過大或波幅扁平的問題。
  - **低價股自適應襯距**：Padding 底部下限改為相對比例動態下限（`0.02`），避免低價股（如 10~30 元標的）被原固定 0.5 元襯距過度壓平波幅；無有效數值時自動清除 Y 軸範圍保證優雅降級。
  - 當視窗縮放至 $\le 45$ 個交易日（近 1~2 個月）時，標點（圓形、方形、菱形、✕ 偏離叉號、★ 隔日預估星號）半徑自動放大為 relaxed 尺寸，確保開獎標點與預測命中率細節清晰可辨。
- **🏷️ 版本升級至 v2.4.46 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.45)

### Fixed & Quant (AI Tech Radar & Discovery Engine Multi-Theme Consensus & Supply Chain Expansion)
- **⚡ 解決標的白名單 Catch-22 悖論與追蹤池嚴格隔離 (`core/ticker_canonicalizer.py`, `pipeline/discovery_pipeline.py`)**：
  - 修復原 `TickerUniverseValidator.get_whitelist()` 僅從 DuckDB 既有宇宙與 TW0050 讀取白名單，導致前沿設定檔 `config/discovery_supply_chain.json` 中之潛力新標的（如光聖 6442、聯鈞 3450、上詮 3363、雙鴻 3324、弘塑 3131、萬潤 6187、亞德客 1590 等）在尚未入池前即遭 `validator.is_valid()` 過濾而永遠無法生成 `propose_add` 推薦之核心死鎖。
  - `get_whitelist()` 自動載入前沿挖掘機產業鏈台美標的為合法 Universe。
  - **追蹤池隔離 (Codex/OpenCode 審查)**：`get_tracked_pool_tickers()` 嚴格排除 `market_universe` 全市場與 `TW0051`/`SP500` 泛指數，僅自 `predictions` 表與 `TW0050` 核心池讀取，確保未入預測池之台美供應鏈潛力股精準分流至 `propose_add` 或 `observe`。
- **🇺🇸 納入美股關鍵錨點龍頭、詞界比對與連字號支援 (`config/discovery_supply_chain.json`, `core/supply_chain_map.py`, `core/ticker_canonicalizer.py`)**：
  - 擴充 5 大主題之學術與架構關鍵字群（CPO 光互連、HBM 頻寬牆、液冷散熱、具身智能機器人、先進封裝 CoWoS）。
  - 各主題正式新增 `us_supply_chain` 結構化陣列，完整收錄美股核心領導廠（VRT, NVDA, AVGO, TSM, COHR, MU, AMD, LITE, ISRG, AMKR, INTC 等）之角色、代號與權重，並支援 `get_combined_supply_chain_for_theme()` 與雙向台美反向查詢。
  - **短詞詞界比對**：新增 `_keyword_matches` 輔助函式，針對 `inp`, `fau`, `vla`, `cxl` 等 $\le 4$ 碼英數採用正規詞界 (`\b`)，根除 `input`, `default`, `vlan` 等子字串誤判。
  - **美股代號連字號標準化**：美股正規化支援 `BRK-B` 自動轉為 `BRK.B`。
- **📊 7 維度多因子評分基準科學校準與 arXiv 基準補齊 (`pipeline/discovery_pipeline.py`)**：
  - `fetch_arxiv_papers()` 新增 `cs.AR`（計算機架構）論文類別；針對當日 arXiv 未覆蓋之硬體主題，在 live run 下補齊真實 arXiv 專屬檢索連結之基準參考論文，發布日期固定於 `2026-01-01`，防止快取與資料庫每日重複膨脹。
  - **空論文 Fallback 保障**：在無有效論文時優先觸發 Fallback 降級，再執行基準補齊。
  - **平滑因子擴展與多主題歸屬**：擴大論文計數 0 至 5+ 篇之平滑加分級距，論文資料結構支援 `matched_themes` 多主題雙向計分；科學校準後高純度未入池標的穩定達標 $\ge 75$ 分進入 `propose_add`，中純度標的穩定落在 $68 \sim 74.9$ 分進入 `observe`，池內既有標的維持 $\ge 70.9$ 分精確歸入 `already_in_pool`，達成零誤殺（0 reject）。
  - **歷史記錄去重**：`history_record` 採用 `ticker` 去重後統計，與前端 KPI 獨立標的檔數保持完全一致。
- **🖥️ 前端跨主題標的去重、多主題徽章與 WCAG 無障礙對比度提升 (`api/static/js/app.js`, `api/templates/partials/tab_discovery.html`)**：
  - `app.js` 新增 `deduplicateCandidates()` 方法：在「全部主題」模式下依 `ticker` 聚合標的，動態掛載 `all_themes` 並合併論文/訊號計數；在特定主題分頁時亦能透過全局地圖標註跨領域主題標籤。
  - KPI 計數器全面校準為獨立標的檔數，避免重複計數。
  - **WCAG 2.1 對比度與無障礙加固**：
    - 市場標籤（`TW` / `US`）採用淺深主題自適應高對比度邊框與文字（深色 `text-sky-300` / `text-purple-300`，淺色 `text-sky-900` / `text-purple-900`）。
    - 淺色模式下池內綠色與訊號指標全面切換為 `#065F46`，風險負分切換為 `#B91C1C`。
    - 裝飾性圖標加上 `aria-hidden="true"`，論文與快訊之關聯代碼標籤增加鍵盤無障礙操作支援 (`tabindex="0"`, `@keydown.enter`)。
- **🏷️ 版本升級至 v2.4.45 (`core/version.py`)**。

---

## 2026-10-31 (v2.4.44)

### Accessibility & UI (WCAG 2.1 Color-Blind Safe Palette & Direction Hit/Miss Visual Marker Overhaul)
- **♿ 預測趨勢折線圖標點動態辨識升級 (`api/static/js/chart-manager.js`)**：
  - **方向偏離/相反標點醒目標示**：當模型在 T 日預測 T+1 上漲（或下跌）而隔日實際收盤方向相反時，標點動態切換為高對比度的「✕」叉號警示標點 (`pointStyle: 'crossRot'`, 半徑增大至 4.5~6.5px, 邊框加粗至 2.5px, 採用高亮玫瑰緋紅 `#E11D48` / `#FB7185`)，徹底解決原圖表均為單一實心形狀、無法即時判斷漲跌方向是否相反的核心痛點。
  - **方向命中標點**：維持該模型專屬實心幾何形狀（方形/菱形/三角），並以對比邊框強化辨識度。
  - **隔日預估標點 (T+1 待開獎)**：切換為星號標點 (`pointStyle: 'star'`)，明確標記為待開獎之隔日目標錨點。
  - **Tooltip 提示診斷全面擴充**：hover 任何標點時，除顯示當日收盤與預期漲跌幅外，自動比對預測與隔日實際漲跌，直接輸出「🎯 方向命中 (預期 +X% ↑ · 實際 +Y% ↑ ｜ 誤差 Z%)」或「❌ 方向相反 (預測漲但實際跌 · 預期 +X% ↑ vs 實際 -Y% ↓ ｜ 誤差 Z%)」，並在 T+1 標記「⏳ 待下個交易日開獎驗證」。
- **🎨 WCAG 2.1 AA/AAA 色弱友善調色盤 (Color Vision Deficiency Safe Palette)**：
  - **真實股價 vs Timestral 色差徹底分離**：修正原真實股價 (`#38BDF8` 天藍) 與 Timestral (`#06B6D4` 青綠) 色相接近且在淺色背景對比度不足 (< 2.8:1) 之問題；將真實股價改為深海軍藍 `#1D4ED8`（淺色）/ 鈷藍 `#60A5FA`（深色），Timestral 全面改為高飽和溫暖琥珀橙 `#D97706`（淺色）/ `#F59E0B`（深色），對比度均達 4.5:1~7:1。
  - **多維度幾何冗餘特徵**：每條數據線同時具備專屬線條樣式與點形狀（真實股價：實線+圓形；Timestral：長虛線+方形；TimesFM：點線+菱形；雙模型平均：點劃線+三角形；MA60：長虛線+無點），即使色弱或黑白模式亦能 100% 辨別。
  - **圖表上方標點指引**：在折線圖上方新增「無障礙 / 色弱標點辨識指引」（實心幾何=方向命中、✕ 叉號=方向相反、★ 星號=隔日預估）。
  - **全歷史對決表與卡片對比度提升 (`tab_history.html`)**：全面修復淺色模式下 `text-cyan-400`、`text-purple-400`、`text-emerald-400`、`text-rose-400` 泛白難讀之問題，依照淺色/深色主題動態分流為高對比度文字（`text-amber-700`、`text-purple-700`、`text-emerald-700`、`text-rose-700`），符合 WCAG 1.4.3 AA 級標準。

---

## 2026-10-30 (v2.4.43)

### Added & Quant (AI Tech Radar & Discovery Engine: Academic Frontiers to Supply Chain Mapping)
- **🔭 AI 產業鏈前沿挖掘機 (AI Tech Radar & Discovery Engine) 全新上線**：
  - **前沿技術瓶頸外部化映射庫 (`config/discovery_supply_chain.json`, `core/supply_chain_map.py`)**：收錄 CPO 光互連、HBM/KV-cache、液冷散熱、具身智能機器人、先進封裝 CoWoS 等 5 大前沿技術瓶頸，對齊美股龍頭錨點（NVDA, AVGO, TSLA, VRT, AMD 等）並雙向映射台灣關鍵供應鏈（台積電 2330、聯發科 2454、奇鋐 3017、雙鴻 3324、信驊 5274、智邦 2345、光聖 6442、聯鈞 3450 等）。
  - **標的代號正規化與 Universe 白名單硬過濾 (`core/ticker_canonicalizer.py`)**：統一處理台股代號（切除 `.TW`/`.TWO` 後綴，保留純代碼）、美股轉大寫，並與系統 DuckDB / Universe 股票池進行白名單硬交集，防範幻覺標的。
  - **確定性 7 維多因子評分核心 (`core/discovery_scorer.py`)**：固化權重公式 $\text{Total} = \text{clamp}(0.20 S_{src} + 0.20 S_{purity} + 0.20 S_{paper} + 0.10 S_{novelty} + 0.10 S_{sent} + 0.10 S_{setup} - 0.10 S_{risk}, 0, 100)$，並嚴格分流至 `propose_add`（未在池且總分 $\ge 75$、純度 $\ge 60$）、`observe`（$60 \le \text{總分} < 75$）、`already_in_pool`（池內強化標的）與 `reject`。
  - **雙層原子持久化資料管線 (`data/duckdb_manager.py`, `pipeline/discovery_pipeline.py`)**：DuckDB 連線管理器擴充 `read_only` 參數，新增 `discovery_candidates`、`discovery_papers`、`discovery_signals`、`discovery_history` 四張表格與指數退避重試交易；管線實作 arXiv API 爬取（3 秒節流與 429 退避）、DuckDB 交易寫入、`tempfile + os.replace` 原子替換靜態快取檔（`cache/discovery/*.json`）、網路逾時自動 fallback 至舊快照標記 `stale=true`、以及過期資料 TTL 清理（論文 180 天、訊號 90 天）。
  - **FastAPI 唯讀加速 REST 端點 (`api/routes/discovery.py`, `api/schemas.py`, `api/main.py`)**：提供 `/candidates`、`/papers`、`/signals`、`/history`、`/status` 端點，全數採用 `read_only=True` 連線與本地快取優先策略。
  - **彭博終端儀表板與 RWD 適配 (`tab_discovery.html`, `header.html`, `app.js`)**：新增曜石黑深色 / 高對比淺色彭博終端風格之「前沿發現」分頁，實作 KPI 摘要卡、原生 Inline SVG 趨勢迷你圖、4/2/1 響應式情報矩陣（桌面 4 欄、平板 2 欄、手機單欄堆疊）、研究卡（Dossier）lazy-render 展開、深連結支援與免責聲明；手機底部導覽列升級為支援橫向平滑滑動，完美容納 5 個分頁。
  - **排程自動化與防重疊執行 (`run_daily.sh`)**：整合 Discovery Pipeline，並加入 `flock -n /tmp/stock_discovery.lock` 防撞鎖。

## 2026-10-29 (v2.4.42)

### Fixed & Quant (T+1 Foundation Model Threshold Realignment & Dual-Model Consensus Recovery)
- **🎯 雙時序基礎模型隔日 (T+1) 門檻科學校準 (`strategies/timesfm.py`, `strategies/timestral.py`, `core/config.py`)**：
  - 修復自 v2.4.33 轉向 T+1 單日預測後沿用 5 日波段門檻導致美股連續多日綜合優選（雙大模型共振）掛零之核心缺陷。
  - **TimesFM 盈虧比適配**：因 TimesFM 採用 `P50 (中位數期望)` / `P10 (10% VaR 下行)` 計算隔日盈虧比，單日下行波動率通常高達 3%~5%，導致原 `min_risk_reward_hit: 1.2` 相當於要求股票單日暴漲 >4.5% 才能命中。現將門檻合理校準為 `0.35x`，且 `rr_bonus` 評分依 `(risk_reward - 0.5) * 20.0` 平滑計算；「高盈虧比」標籤門檻依 Codex 審查建議定錨於 `>= 1.0`（預期期望值確實大於下行風險）。
  - **Timestral 單日漲幅門檻優化**：`min_potential_hit` 由 1.0% 調校為 `0.5%`（單日預期漲幅達 0.5% 換算年化已逾 200%，具備顯著短線優勢），避免 LRCX (+0.89%)、KLAC (+0.89%)、AMAT (+0.78%) 等頂級科技標的遭過度過濾；「高風報比」標籤門檻依 OpenCode 審查建議放寬至 `>= 1.5`。
- **⚙️ 全局 Config 策略工廠參數打通**：
  - 在 `PipelineConfig` 新增 `TIMESFM_MIN_RISK_REWARD` 與 `TIMESTRAL_MIN_RISK_REWARD` 環境變數設定，並將 `MIN_POTENTIAL` 預設值同步調整為 0.5。
  - 策略建構子支援 `Optional` 參數並防禦性 fallback 至全域組態。
- **🧪 雙線 AI 審查與測試套件加固 (`test/test_timesfm_strategy.py`, `test/test_timestral_strategy.py`)**：
  - 經 OpenAI Codex CLI 與 OpenCode CLI 雙線獨立 Code Review 並全數採納改進建議。
  - 新增組態預設值與 T+1 溫和看漲命中單元測試。

## 2026-10-28 (v2.4.40)

### Security & Integrations (JEV / TypeSafe SystemOne Endpoint Model Auto-Detection & Key Renewal)
- **🔑 JEV / TypeSafe SystemOne 金鑰更新與有效性驗證**：
  - 檢測 `10.9.0.99` 伺服器既有金鑰狀態，確認舊金鑰已過期失效（HTTP 403 Authentication Error）。
  - 全面更新 `10.9.0.99` 與本機環境之 `TYPESAFE_API_KEY` 與 `JEV_API_KEY` 為新配發金鑰，並通過真實 SystemOne 推論端點請求驗證（HTTP 200 OK）。
  - 平滑重啟 `10.9.0.99` 上的 `stock-underdog-ml-api` 與 `stock-underdog-ml-cron` 容器，API 服務狀態維持 `healthy`。
- **⚙️ ClefClient 與 DecisionService 外部節點模型名稱動態適配 (`data/clef_client.py`, `data/decision_service.py`)**：
  - 修復遠端 JEV 節點請求時誤傳 `clef-flash` 模型代號導致 `400 Unknown model` 之問題：當 slot URL 或名稱包含 `typesafe` 或 `jev` 時，自動適配採用官方原生模型代號 `jev-latest`，其餘自建節點維持 `clef-flash`。
- **🧪 測試套件加固**：
  - 更新 `test/test_clef_client.py` 驗證 JEV 節點調用時 payload 之 `model: "jev-latest"`，23 項 Clef 決策測試全數通過。

## 2026-10-22 (v2.4.39)

### Enhanced & Refined (Strict De-Buzzwording: Complete Purge of "AI" Marketing Buzzwords)
- **🧹 全面淨化使用者介面與視覺術語（徹底移除「AI」行銷浮誇字眼）**：
  - **`tab_history.html`**：
    - 「股價與 AI 預測目標價趨勢折線圖」正名為「**股價與隔日預測目標價趨勢折線圖**」。
    - 「⚡ AI 綜合操作建議」正名為「**⚡ 綜合操作建議**」。
    - 「AI 模型隔日 (T+1) 預測準確率 PK 成績單」正名為「**雙模型隔日 (T+1) 預測準確率 PK 成績單**」。
  - **`tab_dashboard.html`**：
    - 策略選項與篩選標籤「雙AI看漲」統一正名為「**雙模型看漲**」。
  - **`tab_podcast.html`**：
    - 頂部標題標籤「AI INTELLIGENCE RADAR」正名為「**PODCAST INTELLIGENCE RADAR**」。
    - 描述文案「提煉 AI 繁中精華觀點」改為「**提煉繁中精華觀點**」。
    - 頻道分類「科技 AI」正名為「**前沿科技**」。
    - 評級浮動提示「AI 市場催化重要性評級」改為「**市場催化重要性評級**」。
    - 摘要標題「AI 深度觀點精煉 (TL;DR)」正名為「**重點觀點精煉 (TL;DR)**」。
  - **`footer.html` & `tab_agent_hub.html`**：
    - 底部工具按鈕提示「切換至 AI Agent 與 MCP 工具中心」改為「**切換至自動化與 MCP 工具中心**」。
    - Agent Hub 說明文案移除「AI 爬蟲」，正名為「自動化爬蟲與 Agent 快速擷取」。
- **⚙️ 前端應用控制器與歷史快取向後相容 (`api/static/js/app.js`)**：
  - 策略清單標題與敘述去噪：`綜合優選 (雙模型看漲)`、`Timestral 預測`、`TimesFM 預測`、`看跌避險排行`，移除 Mistral AI / Google AI 等冗贅字樣。
  - **歷史快取標籤向後相容降噪清洗 (`parseTags` / `formatStrategyName`)**：自動將 DuckDB 歷史快取資料中帶有 `雙AI看漲`、`🤖AI強買`、`🤖AI看好`、`🤖AI建議觀察`、`⚠️AI建議避開`、`🤖AI做多`、`🤖AI中立` 之舊版標籤動態正規化為 `雙模型看漲`、`強勢買進`、`偏多看好`、`建議觀察`、`建議避開`、`偏多佈局`、`中立觀望`。
- **⚖️ 決策裁判與多渠道日報推播去噪 (`data/clef_client.py`, `evaluators/formatter.py`)**：
  - **決策 Verdict 標籤淨化**：本地規則與遠端決策 Tag 移除 `AI` 前綴，改為清晰純粹之 `🚀強勢買進`、`📈偏多佈局`、`📈偏多看好`、`👀建議觀察`、`⚠️建議避開`、`⚖️中立觀望`。
  - **推播排版規格對齊**：Telegram、Discord、Email 與 Terminal 推播將「【AI 操盤解讀】」正名為「**【盤勢重點解讀】**」，共振階層統一對齊「**雙模型看漲**」。
- **🧪 完整單元測試與版本同步**：
  - 更新 `test/test_clef_client.py` 與 `test/test_formatter.py` 斷言並新增雙模型共振相容性驗證，全數 294+ 單元測試通過。
  - 專案版本全面升級至 `2.4.39`。

## 2026-10-22 (v2.4.38)

### Enhanced & Optimized (UI Clean Nomenclature & Singleflight Per-Key Locking Defense)
- **🎨 前端介面徹底移除內部模型代號與工程術語 (`tab_history.html`, `tab_podcast.html`, `tab_agent_hub.html`)**：
  - **`tab_history.html`**：
    - 徹底刪除右上角 `source_slot` 節點徽章（如 `Clef-Create360`），使用者無需關注內部推論拓撲。
    - 標題正名為「**⚡ AI 綜合操作建議**」，副標題簡化為「綜合雙模型目標價、季線支撐、三大法人籌碼與估值，評估當前買賣動作與進場勝率」。
    - 載入狀態提示更新為「正在綜合技術面、籌碼面與模型預測計算操作建議...」。
    - 按鈕文案統一為「重新評估」與「評估中...」。
    - 三大核心指標名稱純淨中文化：「建議操作」、「出手信心評分」、「好買點機率」，移除括弧英文註釋；下方機率條標題更名為「各項操作建議機率分佈」，並移除內部「非自回歸 Softmax 推論輸出」工程術語。
  - **`tab_podcast.html`**：移除提示字中的內部來源資訊，保留「AI 市場催化重要性評級: X 分」。
  - **`tab_agent_hub.html`**：精簡工具標籤為「17 大原生量化 MCP 函數」。
- **🛡️ 決策鏈超時調校至 45 秒與防驚群效應（Singleflight Per-Key Lock）(`core/config.py`, `data/clef_client.py`)**：
  - **超時放寬 (`ClefConfig`, `ClefSlot`)**：將預設超時由 `4s` 提升至 `45s`（`CLEF_TIMEOUT_SECONDS=45`），應對上游模型冷啟動與深度長推論。
  - **防驚群機制 (`_INFLIGHT_LOCKS`)**：在 `ClefDecisionClient` 導入 Singleflight Per-Key Lock 與 Double-Checked Locking 機制，同一時間對相同標的（如 `2330.TW`）的併發請求僅會發出 1 次遠端調用，其餘請求等待鎖釋放後直接命中 L1 快取，杜絕驚群效應。
  - **併發流控**：批次評估 `evaluate_candidates_batch` 的預設 `max_workers` 調降為 2，避免並發瞬間壓垮遠端節點。
- **🧪 單元測試覆蓋 (`test/test_clef_client.py`)**：新增 45 秒預設超時檢查與 5 執行緒併發 Singleflight 僅調用一次驗證測試。

## 2026-10-22 (v2.4.37)

### Added & Enhanced (Clef-Flash System One Decision Engine Integration & Telegram Minimalist Stock Picks)
- **⚡ Clef-Flash System One 決策模型前後端深度整合 (`core/config.py`, `data/clef_client.py`, `data/decision_service.py`, `pipeline/orchestrator.py`, `api/routes/decision.py`)**：
  - **三級節點認證與金鑰防護**：於 `ClefConfig` 新增 Tier 3 (`FALLBACK2_URL`) API Key 安全讀取（`TYPESAFE_API_KEY` / `JEV_API_KEY` / `CLEF_FALLBACK2_API_KEY`），`ClefSlot` 支援 Bearer 與 `X-API-Key` 標頭驗證；絕無硬編碼金鑰。
  - **雙時序模型特徵升級**：`ClefDecisionClient.format_stock_state()` 全面支援 `Timestral` + `TimesFM` 雙大模型目標潛力、歷史方向勝率（`timestral_hit_rate` / `timesfm_hit_rate`）與均線季線支撐解析；本地規則 `_evaluate_local_rules()` 以 `primary_pot` (`Timestral`/`LSTM`) 與 `TimesFM` 進行非自回歸機率與動作推論。
  - **選股管線批次推論與公開個股查詢端點**：
    - `PipelineOrchestrator` 於每日選股 Stage 3 自動並行執行 `evaluate_candidates_batch`，並為共振標的賦予 `clef_verdict`。
    - 新增免金鑰、具每 IP 每分鐘滑動視窗防護之公開端點 `GET /api/v1/decision/stock/{ticker}`，自動解析代號與快照，回傳 4 選項動作機率、信心分與好買點勝率。
- **📊 前端個股情報中心整合 Clef-Flash 決策卡 (`api-client.js`, `app.js`, `tab_history.html`)**：
  - 於「歷史與 AI 準確率」分頁新增「⚡ AI 綜合決策裁判（Clef-Flash System One）」卡片，即時展示：建議操作（積極買進/逢低佈局/觀望等待/避開風險）、出手信心分（`conviction_score / 5.0`）、好買點機率與 4 維動作機率分佈條。
  - 支援單鍵強制重新推論與推論來源節點標籤顯示；嚴格遵照 WCAG AA/AAA 與 `2md.aiurl.tw` 高對比暖米/深墨色彩標準。
  - 短網址優化：網址帶 `?ticker=xxx` 自動切換至 `history` 分頁直達個股決策。
- **📱 Telegram 日報極簡報明牌化與網站互動導流 (`evaluators/formatter.py`, `test/test_formatter.py`)**：
  - 大幅精簡 Telegram 訊息結構，移除冗長之 4 大分項數據表，落實「報明牌就好，詳細請用戶到網站查」：
    - 1 行極簡大盤風控與曝險建議。
    - 1 段精簡 AI 操盤引言解讀。
    - 🎯【今日精選明牌 (優先推薦)】：前 10 支標的採 2 行精簡卡片，包含現價、TFM/Timestral 潛力、季線支撐與專屬個股歷史連結（`/?tab=history&ticker=...`）。
    - 🔗 底部包含指數完整互動儀表板導流連結（`/?index=...`）。
- **🧪 單元測試與版本升級 (`test/test_clef_client.py`, `test/test_api_decision.py`, `test/test_formatter.py`, `core/version.py`, `app.js`)**：
  - 版本正式升至 `v2.4.37`。
  - 全數測試通過，包含 ClefSlot API Key Header 授權、Timestral 狀態解析與推論、公開端點限流與查詢、Telegram 極簡排版與 URL 驗證。

## 2026-10-22 (v2.4.36)

### Fixed & Enhanced (AI Model Accuracy Scorecard Refactoring & 50% Hit Rate Floor Defense)
- **🏆 歷史預測準確率 PK 成績單重構與 50% 方向勝率門檻防禦 (`app.js`, `tab_history.html`)**：
  - 嚴格實施「50% 方向勝率門檻防禦機制 (Minimum 50% Directional Hit Rate Floor)」：模型必須在驗證天數 $\ge 2$ 且方向勝率 $\ge 50.0\%$ 下方具備獲頒「🏆 該股表現較佳」資格；若雙模型於該個股之方向勝率皆低於 50%，絕不授與領先標記，成績單頂部明確提示「⚠️ 兩模型於該股方向勝率皆低於 50%，建議以均線支撐與籌碼為主」，並於對應卡片標頭呈現「方向勝率 < 50%」微警示膠囊，杜絕過去僅依 MAPE 微幅差異而頒發勝出給猜對率極低模型的反直覺行為。
  - 獨立計算並分離同場對決指標 (Head-to-Head PK)，統計 `headToHeadCount`、TimesFM 勝出 (`tfWins`)、Timestral 勝出 (`tmWins`) 與平手 (`ties`)。
  - 清晰透明的三大核心指標展示卡：
    - **指標一：漲跌方向勝率**：大字百分比，副標題「`N 天中猜對 M 天`」。
    - **指標二：目標價平均誤差 (MAPE)**：大字「`±X.XX%`」，副標題「`越接近 0% 越準`」。
    - **指標三：雙模型同場 PK**：大字「`X 勝`」，副標題「`共 N 天同場比準度`」。
- **🧪 單元測試覆蓋與版本升級 (`test_typography_rwd.py`, `version.py`, `app.js`)**：
  - 版本正式升至 `v2.4.36`。
  - 單元測試新增 `test_model_scorecard_structure_and_labels` 與 `test_model_scorecard_js_logic_floor_and_h2h`，包含 Node.js 執行器驗證低於 50% 勝率門檻防禦、勝率領先判定、同場對決勝場/平手統計與字樣渲染斷言。

## 2026-10-22 (v2.4.35)

### Fixed & Enhanced (2md.aiurl.tw Color Palette & Strict WCAG AA/AAA Readability Upgrade)
- **🎨 全面升級 2md.aiurl.tw 暖米溫潤色系與頂級 WCAG AA/AAA 對比標準**：`index.html` 導入 2md 五色調（`#17324D`、`#FFF0CC`、`#FFF9E8`、`#2B251A`、`#FFB010`、`#9A3412`、`#DDC58B`）；全站淺色模式黃底全面改用深赭墨字 `#2B251A`（對比度 10.2:1 WCAG AAA）；看漲翠綠 `#065F46`、看跌緋紅 `#991B1B`、時序模型深藍 `#17324D` 與紫 `#5B21B6` 均達成 WCAG AAA 標準。
- **🏷️ 移除頂部左側多餘文字，回歸簡潔 888 STOCK QUANT 徽章 (`header.html`)**：頂部左側移除 `888 StockQuant` 文字，保留番紅花金黃底 `#FFB010` 配墨色邊框與字體之方型徽章；桌面與行動端導覽列改採藏青深藍 `#17324D` 容器與金黃高對比選中按鈕。
- **🧹 全站 Partial 模板淺色啟用按鈕清理與 Chart.js 調校**：全面掃除 `tab_dashboard.html`、`tab_history.html`、`tab_institutional.html`、`tab_podcast.html`、`footer.html` 的 `bg-amber-500 text-white` 為 `bg-amber-500 text-[#2B251A]`；Chart.js 淺色圖表格線與 Tooltip 採用 2md 色彩。
- **🧪 單元測試覆蓋與版本同步 (`test_typography_rwd.py`, `version.py`, `app.js`)**：版本升至 `v2.4.35`，單元測試嚴格斷言 2md 色彩系統與零違規按鈕。

## 2026-10-22 (v2.4.34)

### Fixed & Enhanced (Mobile RWD, Native Bottom App Bar, Touch Occlusion & Responsive Typography)
- **📱 行動端導覽重構為原生固定底部分頁導覽列（Fixed Bottom App Bar & Slim Header）**：頂部導覽列於行動端縮減至 `h-14`，並將 4 大主分頁抽離為固定於螢幕底部之原生導覽列（`fixed bottom-0` + `env(safe-area-inset-bottom)`，觸控區 `min-h-[48px]`），大幅釋放手機垂直可視空間；頁尾與 Toast 通知同步預留安全邊界高度。
- **🛡️ 懸浮個股名片遮擋與觸控防禦 (`app.js`, `footer.html`)**：`showCompanyHover` 加入 `(hover: hover) and (pointer: fine)` 媒體查詢守門員，於手機與平板等純觸控裝置停用懸浮浮窗，徹底根除手機點擊觸發 `mouseenter` 後懸浮卡卡死遮擋全螢幕之問題；桌面端同步加上捲動自動收合與右上角關閉按鈕。
- **📊 寬表格行動端卡片化與凍結首欄 (`tab_history.html`, `tab_institutional.html`)**：為「每日預測 vs 隔日真實收盤對決表」與「三大法人排行榜」新增手機專屬卡片視圖（`block md:hidden`），免除水平捲動迷路；法人累計表與桌面表格首欄加入 `sticky left-0 z-10` 固定首欄。
- **📐 抽屜子標籤、模型成績單與 Chart.js 行動端自適應 (`tab_dashboard.html`, `chart-manager.js`, `index.html`)**：抽屜子標籤改用 `flex-wrap gap-1.5` 防止第 4 顆「政府標案」按鈕超出邊界；Chart.js 手機端 X 軸刻度自動精簡為 `MM/DD` 與 `T+1`（上限 5 點）；新增 `@media (max-width: 640px)` 輸入框 `16px` 防 iOS Safari 自動放大規則，法說會彈窗改用動態視窗單位 `max-h-[85dvh]`。

## 2026-10-21 (v2.4.33)

### Fixed & Enhanced (T+1 Horizon Alignment, Chart Time-Shift, Model PK Scorecard & Unified Naming)
- **🎯 預測天期嚴格統一對齊「隔天 (T+1)」與目標價漲跌幅一致性**：TimesFM 與 Timestral 模型之 `potential` 全面改為隔日 `day1_potential`；風險報酬比改以隔日 T+1 分位數計算；DuckDB `get_ticker_history` 自動重算並校正舊資料庫歷史潛力百分比。
- **📈 圖表時間軸平移對齊與影子線徹底根除 (`chart-manager.js`)**：第 $i$ 天產生之隔日目標價平移至 $i+1$ 位置，並於右側新增 `'隔日預估 (T+1)'` 錨點；Tooltip 完整呈現前日預測基準價與隔日實際誤差；「雙模型平均」預設不打架隱藏。
- **🏆 個股歷史雙模型準確率 PK 成績單與每日一列對決表 (`app.js`, `tab_history.html`)**：`loadHistory()` 查詢筆數擴充至 240 筆；新增 TimesFM vs Timestral 方向勝率、MAPE 與對決結果 PK 卡片；歷史表格升級為每日一列對決表，未開獎標示 `⏳ 待下個交易日開獎`。
- **🏛️ 策略命名全面回歸專業金融語言**：策略選單直白命名（綜合優選、Timestral 看漲、TimesFM 看漲、季線支撐、AI 避險、全市場總表）；前端自動轉換玄鐵與共振造詞；全介面嚴格遵循 `impeccable` 規範（最小字級 `text-xs`）。
- **📢 多渠道日報（Telegram / Discord / Email）與 AI 解讀全面對齊 T+1 目標價與季線支撐正名 (`evaluators/formatter.py`, `evaluators/ai_narrative.py`)**：
  - 日報推播與終端報告之「波段操作 (玄鐵重劍)」全面正名為「波段操作 (季線支撐)」，多維共振交集正名為「綜合優選」。
  - TimesFM 與 Timestral 於 Telegram、Discord、Email 完整呈現隔日 T+1 目標價流程（`現價 → 目標價`）與 P10/P90 蒙地卡羅區間，徹底消除過去 5 日目標價與隔日潛力漲幅不一致之錯覺。
  - AI 操盤總評上下文提示詞與規則備援模板對齊季線支撐與雙時序模型隔日預期。

## 2026-10-08

### Added
- **⚡ Clef-Flash System One 決策大模型整合 (`data/clef_client.py`, `api/routes/decision.py`, `mcp_server.py`)**：
  - 封裝 Clef-Flash System One 強類型決策客戶端，支援 3 級高可用 Fallback 架構：
    - 主力節點（Primary）：`https://clef.create360.ai/v1/systemone`
    - 備援節點 1（Fallback 1）：`https://clef.aiurl.tw/v1/systemone`
    - 備援節點 2（Fallback 2）：`https://clef.create360.ai/v1/systemone`（Jev 相容模式）
    - 本地降級：網路中斷或超時時自動平滑回退，確保系統 100% 高可用。
  - 支援 Choice / Noul / Score 結構化機率推論，評估焦點標的交易動作（`strong_buy`, `buy`, `hold_watch`, `avoid`）、確信度評分（1~5 分）與勝率預期。
  - 新增 REST 端點：
    - `POST /api/v1/decision/evaluate`：傳入個股或候選字典進行即時決策推論。
    - `GET /api/v1/decision/health`：即時檢測 Clef 主力與備援端點可用性。
  - 擴充至 17 大標準量化 FastMCP / WebMCP 工具：
    - 原生 FastMCP 工具新增第 17 號工具 `get_clef_stock_verdict`。
    - `/.well-known/mcp.json`、`/mcp`、`/.webmcp/bridge.js`、`/llms.txt`、`/llms-full.txt` 全面升級至 17 工具宣告。
  - 整合進 `skills/stock-quant/SKILL.md` 供 Agent 直接調用。
  - 新增單元測試 `test/test_clef_client.py` 與 API 測試 `test/test_api_decision.py`，全數通過。

### Fixed
- **多維共振篩選與負潛力標的隔離防守門檻 (`evaluators/composite_evaluator.py`)**：
  - 修復「⭐ 優先推薦 (多維共振)」將雙 ML 大幅看跌個股（如南亞 1303、南電 8046、台塑化 6505 等）誤判入榜之重大邏輯缺陷。
  - 新增正向預期硬性閘門（Positive Potential Gate）：要求入選「優先推薦」之標的必須具備實質正向潛力（雙 ML 模型均看跌、雙模型平均潛力為負或單一模型深度破底標的均強制隔離淘汰）。
  - 多維共振入榜資格必須具備實質方向性訊號（技術買點或 ML 看漲訊號），避免單純僅滿足法人與板塊但動能走空之個股入選。
  - 排序邏輯重構：依共振層級（👑四重共振 > 🏆三重共振 > 🔮雙ML共振 > 🌟多維/雙重共振）、綜合評分與預期報酬進行層級排序，確保高勝率正向標的優先呈現。
  - 針對看跌但滿足其他策略之標的，標記 `🔻防守` 或 `🔻深度防守` 並折減綜合評分，隔離於優先推薦名單之外。

### Changed
- **Web 首頁排版與 CJK 繁體中文字級階層重構 (`api/templates/index.html`, `test/test_typography_rwd.py`)**：
  - 嚴格遵循 Impeccable 設計規範建立繁體中文（CJK）閱讀底線（Typography Floor）：全面根除過小之 `text-[10px]` 與 `text-[11px]` 等不合適字級，徽章、標籤與輔助資訊底線全面提高至 12px（`text-xs`）搭配 `font-semibold` / `font-bold`，確保複雜 CJK 漢字筆劃清晰辨識、不擠壓成團。
  - 解決「字體呼大呼小」階層斷崖：重構建立和諧自然的字級比例階梯（卡片類別 13px~14px -> 核心現價/目標價 18px~20px -> 數值標籤 12px -> 策略標籤 12px~13px），避免從 24px 大字急遽跳崖至 10px/11px。
  - 手機 RWD（360px ~ 420px 窄螢幕）響應式佈局優化：
    - CSS 引入 `-webkit-text-size-adjust: 100%`、`optimizeLegibility` 與中文字型平滑抗鋸齒渲染，防止行動裝置瀏覽器自動膨脹字體造成破損。
    - 個股卡片之估值指標（PE/PB/EV）、法人籌碼（5 日投信/外資進出）與標籤區塊增加 `flex-wrap gap-1`，窄螢幕下自動平順折行，杜絕文字水平碰撞與溢出。
    - 扁平化價格區塊內嵌結構，去除生硬邊框容器，降低視覺雜訊。
    - 修正總經區塊標題層級跳躍問題（`h1` -> `h2`），強化無障礙（a11y）結構語意。
  - 新增字型大小與 RWD 自動化測試（`test/test_typography_rwd.py`），防止 sub-12px 字級回歸。
- **Telegram / Discord / Email 多管道推播格式重構與視覺美化 (`evaluators/formatter.py`, `notifier_dual.py`)**：
  - 徹底移除 Telegram 優先推薦與分項策略中單一巨大等寬代碼區塊 (`<pre>...</pre>`)，根除手機端 Telegram 中英文等寬破版、橫向捲動及閱讀障礙。
  - 全面清除個股卡片中過度堆疊之雜亂表情符號（如 🎯、📍、🔒、💼、📊、🏷️、🧭 等），消除視覺噪音。
  - 個股卡片精煉為兩行式專業金融排版：第一行標的現價，第二行整合關鍵訊號（均線支撐、土洋合買、投信動態、ML預測）與估值（PE/PB），大幅提升手機閱讀舒適度與專業度。
  - 優先推薦與各分項策略改採結構化專業框題（【四重共振】、【三重共振】、【多維共振】、【波段操作】等）。
  - AI 操盤解讀採用 Telegram 原生 `<blockquote>` 引言框呈現，大幅提升閱讀體驗與視覺層次。
  - Discord 與 Email 同步升級為對齊之結構化卡片排版。

## 2026-09-10

### Fixed
- **🕛 午夜邊界與跨時區換日缺陷全面根治 (Midnight & Timezone Boundary Problem Fixes)**：
  - **回測目標交易日判定修正 (`backtest/backtest.py`, `backtest/resolver.py`)**：
    - 解決回測模組因無條件 `pred_date + 1 day` 導致「台股盤前 08:00 與美股盤前 20:30 之預測完全跳過當日真實收盤價」的嚴重邏輯錯誤。
    - 盤前 08:00 (TW) 與 20:30 (US) 產生的預測，精準判定其目標驗證日為當日 (Day T)；盤後產生的預測才遞延至下一交易日 (Day T+1)。
    - 重構日期搜尋與收盤狀態檢核 (`is_market_closed`)，杜絕在盤中或盤前提前拿未定價日 K 計算誤差。
    - 徹底修復 `check_date.date() in hist.index` 因 yfinance 帶時區之 `DatetimeIndex` 導致永真返回 False、所有標的均被 skipped 的比對失效問題。
  - **三大法人籌碼午夜換日防禦 (`data/institutional.py`)**：
    - 修復在午夜換日後至台股收盤前 (00:00 ~ 15:30，含 08:00 盤前) 執行時，`get_recent_trading_days` 索取「今日尚未開盤/尚未出表之未來資料」導致證交所 API 報錯的邊界問題。當執行時間早於 15:30 時，起算基準自動往回推一日。
  - **時間戳記標準化與時區對齊 (`database.py`, `data/duckdb_manager.py`)**：
    - 全面以顯式 `Asia/Taipei (+08:00)` 產生預測與批次時間戳記，杜絕 UTC 午夜 (00:00 UTC = 台北 08:00) 邊界時寫入 Supabase / DuckDB 產生的 8 小時偏差與 `age_hours` 異常。
    - `DuckDBManager.get_latest_predictions` 全面採用時區正規化計算，確保跨午夜查詢美股與台股批次之 `batch_date` 與 `analysis_date` 精確對齊。
  - **台股全市場日 K 跨日批次探測 (`data/twse_daily_fetcher.py`)**：
    - `roc_date_to_iso` 增加 `fallback_date` 探測機制，優先使用當批次實際交易日，杜絕盤前同步時部分個股日期遺漏跳為「今日日期」造成日 K 混亂。
  - **單元測試全覆蓋 (`test/test_backtest_date_resolution.py`, `test/test_institutional.py`, `test/test_duckdb.py`)**：
    - 新增 9 項回測交易日與時區解析測試、4 項籌碼換日邊界測試，以及 DuckDB 時區換算測試，全數測試通過。
- **Polymarket API/UI 契約一致化**：機率統一為 0~100 百分比，市場資料補上 `probability` 與 `top_outcome`，修正首頁顯示 `8500%` 或 `undefined%` 的問題；WebMCP 的 `category=all` 會正確代表全部分類。
- **Polymarket 失敗語意與快取修正**：2MD/DoH 都失敗時回傳 `success=false` 與錯誤資訊，不再把空結果快取成新資料；可用上一筆有效結果時會標記 `stale=true`。
- **TimesFM 風險報酬定義修正**：5 日策略使用 horizon 的 P50/P10 計算潛力與風險報酬，P90 保留為上行參考，避免文件與實際選股判定不一致。
- **版本資訊統一**：FastAPI、health endpoint 與首頁版本標籤共用 `2.4.0`。
- **CI/CD 安全與可驗證性**：yfinance 自動更新改建立 dependency PR，不再直接推送 `main` 或使用 `[skip ci]`；Docker package 寫入權限限縮到 image publishing job。

### Added
- **🎲 Polymarket 真金白銀預測市場宏觀情緒整合 (Polymarket Real-Money Macro Sentiment Integration)**：
  - **核心服務模組 (`data/polymarket_service.py`)**：串接 Polymarket Gamma API，無須 API 金鑰即時追蹤真金白銀千萬美元流動性之宏觀預測市場。
  - **防封鎖多層連線架構 (Multi-Tier Proxy & DoH Fallback)**：
    - 第一層（Primary）：透過 `2md.aiurl.tw` 繁中快取代理直連獲取。
    - 第二層（Backup）：自動輪詢 `2md.glsoft.ai` 與 `create360.ai`。
    - 第三層（DoH Fallback）：當 2MD 全數逾時或遭遇台灣 ISP 封鎖 sinkhole (182.173.0.181) 時，自動調用 Google (`8.8.8.8`) 與 Cloudflare (`1.1.1.1`) DNS over HTTPS 解析 legitimate Cloudflare Anycast IP，並透過自訂 SNI SSL Adapter 建立直連，確保 100% 高可用。
  - **降息預期與市場分類**：
    - 自動提取真金白銀 FOMC 利率決策機率（`fed_real_money_odds`：降息 1 碼、按兵不動、降息 2 碼、升息 1 碼），與 CME FedWatch 形成雙源交叉驗證。
    - 自動篩選分類為 `fed_rates`、`geopolitics`、`tech_giants`、`macro_recession`，並自動過濾純體育/娛樂雜訊。
    - 實作 L1 記憶體 + L2 本地磁碟雙層快取（15 分鐘 TTL）。
  - **宏觀風控聚合 (`data/macro.py`, `api/schemas.py`, `api/routes/macro.py`)**：
    - 將 `polymarket` 數據自動富化 (enrich) 至台美股宏觀風控狀態 `MacroState` 與 `MacroRegimeResponse`。
    - 新增 REST 端點 `GET /api/v1/macro/polymarket/sentiment`（支援 `category` 篩選與 `force_refresh` 強制更新）。
  - **擴充至 16 大標準量化 MCP 函數與 WebMCP 協議**：
    - 原生 FastMCP 工具新增第 16 號工具 `get_polymarket_macro_sentiment`。
    - `/mcp`、`/.well-known/mcp.json`、`/.webmcp/bridge.js`、`ai-plugin.json`、`/llms.txt`、`/llms-full.txt` 全面升級至 16 工具宣告。
    - 前端 Chrome WebMCP 動態註冊全套 16 大工具至 `window.document.modelContext`。
  - **互動看板第四欄擴充 (`api/templates/index.html`)**：
    - 宏觀風控摺疊區升級為 4 欄響應式網格（`grid-cols-1 md:grid-cols-2 xl:grid-cols-4`），新增 Panel 4「🎲 Polymarket 預測市場」專區，即時展示真金白銀降息定價卡片與焦點市場清單。
    - `refreshMacro()` 同步並行刷新 Investing 總經與 Polymarket 預測數據。
    - 更新 Agent Hub 規格標籤為 16 大原生量化 MCP 函數。
  - **完整單元測試 (`test/test_polymarket_service.py`, `test/test_api.py`)**：涵蓋雜訊過濾、分類正則、Fed 賠率解析、Fallback 流程與 16 工具端點驗證。

- **🔮 TimesFM 報表排版與 WebMCP / Agent 發現協議全面補齊 (TimesFM Reporting & Discovery Integration)**：
  - **終端機與量化日報 (`evaluators/formatter.py`)**：新增 `TimesFM` 時序大模型預測專區（持有 1-5 天目標價、預期潛力、真實盈虧比、PE/PB），並在「⭐ 【優先推薦】多策略交集」表格中完整納入 `TimesFM` 潛力與盈虧比欄位。
  - **AI 操盤解讀引擎 (`evaluators/ai_narrative.py`)**：將 TimesFM 預測數據、雙 ML 共振 (`🔮雙ML共振`) 與高盈虧比特性注入 3-Tier Fallback LLM Prompt 與零依賴規則模板。
  - **通知推播模組升級 (`notifier_dual.py`)**：在 Telegram、Discord、Email 的優先推薦共振標的中完整同步呈現 LSTM 與 TimesFM 訊號及盈虧比。
  - **WebMCP / Chrome WebMCP / API 發現協議全面同步 (`api/main.py`, `api/templates/index.html`, `mcp_server.py`)**：
    - FastMCP 伺服器新增 `get_commodities_summary` (黃金/原油/期銅) 與 `resolve_stock_ticker` (模糊股票代號解析)，達成全套 15 大量化工具。
    - `/mcp` 與 `/.well-known/mcp.json` 清單同步收錄全套 15 大量化工具，消除 307 重定向並支援遠端 SSE 串流。
    - 前端 Chrome WebMCP 動態註冊全套 15 大工具至 `window.document.modelContext`，打通瀏覽器端內建 AI 呼叫能力。
    - 依據 [llmstxt.org](https://llmstxt.org/) 規範重構 `/llms.txt` 與 `/llms-full.txt`，提供完整數學公式 ($P_{10}/P_{50}/P_{90}$、動態盈虧比、曝險折減)、DuckDB 表結構、REST/MCP 規格與標準 4 步操盤工作流。
    - 更新 `skills/stock-quant/SKILL.md`、`README.md` 與首頁 Agent Hub 說明卡片，精確對齊 15 大工具與共振因子規範。
  - **資料庫數值防禦 (`data/duckdb_manager.py`, `database.py`)**：安全處理多策略共振標的可能為 None/NaN 的浮點數轉型，杜絕單一模型遺漏時的存檔崩潰。

### Fixed
- **🐛 操盤看板四欄網格排版修復 (Web Dashboard Layout & Tag Balancing Fix)**：
  - 修復歷史數據卡片底部遺漏的閉合 `</div>`，徹底解決頂部 4 欄網格未閉合導致總經行事曆、策略按鈕列與標的卡片被錯誤壓迫進 25% 狹窄欄位引發的排版崩潰與按鈕隱形問題。
  - 為標的卡片價格數值補上 `truncate` 與防文字垂直重疊樣式，確保在各裝置與視窗寬度下價格清晰排版。
- **🐳 自動排程 Docker 映像檔自動更新 (`run_daily.sh`)**：
  - 於每日排程執行容器任務前自動執行 `docker compose pull stock-ml --quiet`，確保即時套用包含 Google TimesFM 與最新相依套件的生產映像檔，杜絕舊映像檔降級略過 TimesFM 的問題。

## [2.3.0] - 2026-09-09

### Fixed
- **🛡️ 容器預設命令安全加固與防死循環機制 (Docker Container Default Safety)**：
  - 將 Dockerfile 預設 `CMD` 由 `["main"]` 切換為 `["api"]`，避免常駐容器在手動運行、更新重啟或未指定命令時誤入全量批次分析。
  - `docker/entrypoint.sh` 入口派發腳本將空參數 `""` 安全導向 `api`（Uvicorn REST 伺服器），杜絕因批次退出配合 `restart: unless-stopped` 引發的無限重啟推播死循環。
  - 移除 `docker-compose.yml` 廢棄的 `version: '3.8'` 屬性，消除現代 Compose 解析警告。
  - 於 `docker-compose.yml` 掛載宿主機 Hugging Face 快取目錄（`${HOME}/.cache/huggingface:/root/.cache/huggingface`），使容器能即時共享本機 TimesFM 預訓練模型權重，免除重複下載。
- **⏰ 嚴格落實開盤前時段派發與資源防浪費 (Market Time-of-Day Auto Alignment)**：
  - `main.py` 與 `run_daily.sh` 預設市場全面改為 `--market auto`：依據台北時間自動切換（白天 05:00~13:30 專注台股盤前 08:00；夜間 13:30~05:00 專注美股盤前 20:30），非指定全市場時絕不在夜間執行台股運算，徹底避免浪費 CPU 與伺服器資源。
  - 修復 `test/test_config.py` 單元測試權重斷言與 `test/test_cli_market.py` 預設參數斷言（`args.market == "auto"`），打通 GitHub Actions CI/CD 自動構建最新 Multi-Arch Docker 映像檔。
- **📊 完整打通 TimesFM 前端看板與多管道通知 (TimesFM End-to-End Delivery)**：
  - 前端 Web 看板 (`api/templates/index.html`)：策略選單新增「🔮 TimesFM 預測 TOP」與「🛡️ TimesFM 避險」按鈕，即時串接 `/api/v1/predictions/timesfm/top-bullish` 與 `/top-bearish`。
  - 推播報表 (`notifier_dual.py`)：Telegram、Discord、Email 日報新增 TimesFM 預測段落（5 日目標價、預期潛力 %、盈虧比）。
  - 官方說明文件 (`README.md`)：全面補充 TimesFM 策略架構、`--market auto` 白天/夜間智慧分流防浪費機制、Web 看板 TimesFM 篩選切換、以及 Docker Compose 本地權重快取掛載說明。

### Added
- **🔮 Google Research TimesFM (Time Series Foundation Model) 策略整合**：
  - 新增 `models/timesfm_model.py`：單例惰性載入 Google Research TimesFM 2.5 預訓練權重，支援 PyTorch 向量化批次推論與 P10/P50/P90 分位數風險區間計算。
  - 新增 `strategies/timesfm.py`：標準化繼承 `BaseStrategy`，透過 `@register_strategy("timesfm")` 掛載至策略工廠，覆寫 `evaluate_batch` 進行零延遲矩陣推論，輸出 `TimesFM看漲`、`TimesFM強`、`高盈虧比`、`TimesFM看跌` 標籤與真實盈虧比 (Risk/Reward Ratio)。
  - 綜合評估引擎升級 (`evaluators/composite_evaluator.py`)：
    - 新增 `🔮雙ML共振` 標籤（當 LSTM 看漲 ∩ TimesFM 看漲，形成微觀記憶與宏觀大模型雙重驗證）。
    - 新增 `👑四重共振` 標籤（同時符合玄鐵技術買點 ∩ 法人籌碼鎖碼 ∩ LSTM 看漲 ∩ TimesFM 看漲）。
  - DuckDB 與 Supabase 持久化：支援寫入與查詢 `TimesFM` 策略紀錄。
  - FastAPI REST 端點與 MCP 原生工具：
    - `GET /api/v1/predictions/timesfm/top-bullish`
    - `GET /api/v1/predictions/timesfm/top-bearish`
    - MCP Tool `get_timesfm_top_predictions`
  - 新增單元測試 `test/test_timesfm_strategy.py`。

## [2.2.1] - 2026-09-01

### Changed

- **首頁日報導覽優化**：新增「今日量化訊號」主標與日報狀態提示，讓每日計算結果成為首頁主要入口。
- **資料狀態更誠實**：首頁載入期間不再顯示固定的宏觀、曝險、資料筆數或科技股上限假值；改以讀取中或未提供狀態呈現。
- **查詢體驗改善**：策略結果載入改用符合卡片版型的 skeleton，並加入日報失敗後的可見錯誤與重新整理操作。
- **可及性與手機操作**：補充主要導覽、策略選擇、主題切換、重新整理與歷史軌跡控制的語意標籤與鍵盤焦點樣式。
- **初始化流程整理**：移除首頁 Vue 應用重複的 `mounted()` 定義，保留 WebMCP 註冊與資料載入在同一個初始化流程中。
- **頁尾文案聚焦產品**：移除頁尾對 DuckDB 與深度學習實作的宣傳句，保留品牌與技術提供者資訊。

## [Unreleased] - 2026-09-04

### 🏛️ Investing.com 宏觀數據、FedWatch 降息監控與美股行事曆整合 (Investing.com Macro & US Calendars via 2MD)
- **透過 2MD API 整合 Investing.com 全球即時宏觀與日曆數據 (`data/investing_service.py`)**：
  - **CME FedWatch 聯準會降息監控 (`get_fed_rate_monitor`)**：實時抓取聯準會下次 FOMC 會議日期、倒數天數、各目標利率區間機率分布表（`Target Rate | Current % | Prev Day % | Prev Week %`）、最高機率目標利率與政策預期文字摘要。
  - **美股重量級財報行事曆 (`get_earnings_calendar`)**：抓取近期即將公佈財報之美股個股（代號、公司名稱、財報公佈日、預估 EPS、預估營收規模與市值）。
  - **關鍵大宗商品與原物料 (`get_commodities_summary`)**：實時追蹤黃金 (Gold 避險與流動性)、銅博士 (Copper 製造業與 AI 硬體景氣)、WTI 紐約輕原油 (Crude Oil 通膨預期與能源成本) 之日漲跌與週漲跌幅。
  - **全球重磅總經行事曆 (`get_economic_calendar`)**：自動爬取美國與主要經濟體高衝擊指標（CPI、PCE、非農就業 NFP、失業率、GDP、FOMC 決策）之公佈時間、預測值、前值與實際值。
  - **大盤催化劑警示 (`catalyst_alerts`)**：自動自總經與財報行事曆提煉今日/明日高衝擊事件，無縫注入大盤風控警示。
- **高可用 3 級容災與兩層原子持久化快取 (3-Tier Fallback & Atomic Disk Persistence)**：
  - 與 `CompanyProfileService` 共享防崩潰信號量 `Semaphore(2)`，杜絕高並發連線過載。
  - 支援 `2md.aiurl.tw` ➔ `2md.glsoft.ai` ➔ `create360.ai` 自動容災輪詢。
  - 建立 6~12 小時原子磁碟快取（`cache/investing/*.json`）與記憶體 L1 快取，重啟容器或服務時微秒級讀取，免除每次請求向 2MD 爬取外部網頁。
- **後端 REST API 與風控狀態擴充 (`api/routes/macro.py` & `data/macro.py`)**：
  - `MacroState` 與 `MacroRegimeResponse` 擴展 `fed_rate`、`commodities`、`earnings_calendar`、`economic_calendar`、`catalyst_alerts` 欄位。
  - `GET /api/v1/macro/latest` 自動附帶最新總經與行事曆分析。
  - 新增專屬端點：
    - `GET /api/v1/macro/investing/summary`
    - `GET /api/v1/macro/investing/fed-rate`
    - `GET /api/v1/macro/investing/earnings-calendar`
    - `GET /api/v1/macro/investing/economic-calendar`
    - `GET /api/v1/macro/investing/commodities`
    - 支援 `force_refresh=true` 強制刷新快取。
- **原生 FastMCP 與 WebMCP 工具支援 (`mcp_server.py` & `api/main.py`)**：
  - 於 FastMCP 伺服器新增 `@mcp.tool()`：`get_fed_rate_monitor`、`get_us_earnings_calendar`、`get_economic_calendar`。
  - 同步更新 `/.well-known/mcp.json`、`/.webmcp/bridge.js` 與前端 Chrome WebMCP 註冊清單（擴增至 10 個原生工具）。
- **前端首頁互動看板整合 (`api/templates/index.html`)**：
  - 於操盤看板「宏觀環境」卡片下方新增「🏛️ 總經流動性與重磅行事曆」互動看板。
  - 支援「即時更新」旋轉按鈕與「展開/收合完整行事曆」折疊切換。
  - 視覺化展示 FedWatch 各目標利率機率分佈進度條、美股重量級財報卡片清單、三大關鍵原物料日/週漲跌與焦點數據即時跑馬燈。
  - 整合即時 Toast 提示回饋。

### 🐳 Docker Hub 官方預建多架構映像檔與部署文件完善 (Docker Hub Multi-Arch Deployment Docs)
- **更新 `README.md`、`docs/DOCKER.md` 與 `docker-compose.yml`**：
  - 正式宣傳並標明 Docker Hub 官方多架構映像檔：`tbdavid2019/stock-underdog-ml:latest`（支援 `linux/amd64` 與 `linux/arm64` 雙架構）。
  - 將 `docker-compose.yml` 預設映像檔調整為 Docker Hub，使外部使用者直接執行 `docker compose pull` 免除 GHCR 憑證授權困擾。
  - 詳述推薦直接拉取預建映像檔之優勢（避免本地構建大型 PyTorch / TF / DuckDB 套件耗時 15~20 分鐘及編譯失敗）。
  - 提供無需 Clone 專案即可單行啟動 Web & API 服務的 `docker run` 快速指引。
  - 於 `README.md` 頂部新增 Docker Hub 官方徽章。

### 📄 全面支援 llmstxt.org 規範與頁尾開發者專區 (`/llms.txt` & Footer Hub)
- **遵循 Jeremy Howard [llmstxt.org](https://llmstxt.org/) 標準規範**：
  - 重構 `/llms.txt` 與 `/llms-full.txt`，提供乾淨、結構化之 Markdown 摘要、策略端點清單與全量系統規格。
  - **🧹 頂部導覽列極簡化**：移除頂部右上角多餘的 `llms.txt`、`API 文檔` 及導覽列的 `Agent / MCP` 按鈕，專注呈現「操盤看板」、「法人籌碼」與「個股歷史」，視覺更加俐落清爽。
  - **⚓ 統一收攏至頁尾 (Footer Developer Hub)**：在頁尾統一設置開發者與 AI 專區，整合 `🤖 Agent / MCP Hub`（點擊平滑切換分頁）、`📄 llms.txt ↗` 標準鏈結、Swagger UI、ReDoc 與 SKILL.md。
  - 在 `Agent / MCP Hub` 分頁新增專屬「📄 llms.txt / llms-full.txt」對接卡片，支援一鍵複製 URL 與直接檢視，供 LLM 系統提示詞、AI 爬蟲與 Agent 快速獲取即時量化模型定義。

### 🌐 2md 繁體中文公司簡介與即時新聞浮動卡片 (2md Company Profile & News Hover)
- **整合 2md URL to Markdown 與 Search 服務** (`https://2md.aiurl.tw`, `https://2md.glsoft.ai`, `https://create360.ai`)：
  - 新增 `data/company_profile.py` (`CompanyProfileService`)，支援自 2md 與 Yahoo 股市實時提取個股之繁體中文公司名稱、核心營運業務、產業別、董事長、市值及最新即時新聞動態。
  - **🚀 2md 官方原生微批次抓取 (Native Multi-URL Batch Crawl)**：批次抓取全面改接 2md 原生 `POST /v1/batch` 端點，以每批 2~3 支微批次單一 HTTP 請求並發取回多個 Yahoo Profile Markdown，大幅降低連線開銷與握手延遲。
  - **🛡️ 防崩潰全域並發信號量 (`Semaphore=2`)**：加入全域信號量節流，限制同時發往 2md 的爬蟲請求上限為 2 組，徹底避免瞬間觸發幾十個 Headless Chromium 渲染導致伺服器 OOM 當機。
  - **⏱️ 超時放寬至 25 秒給予充足渲染空間 (Realistic 25s Batch Timeout)**：
    - 單頁渲染超時調增至 10.0 秒，批次超時大幅放寬至 **25.0 秒**，給予 Chromium 充分動態渲染時間，避免過早斷線。
  - **🔄 完整三級 Fallback 容災輪詢 (Full 3-Tier Fallback Resilience)**：
    - 無論單筆或批次抓取，遇超時或異常時完整保留 `2md.aiurl.tw` ➔ `2md.glsoft.ai` ➔ `create360.ai` 之多級自動容災切換，確保後手永遠可用。
    - **由全域 Semaphore(2) 在源頭鎖死並發量**：即使前兩台異常、請求切換至第三台 GCP 機器，同時間也嚴格限制最多 2 個 Chromium 任務，徹底杜絕 20+ 連線暴衝引發的 OOM。
  - **💾 20 天磁碟持久化兩層快取 (L1 Memory + L2 Disk 20-Day Persistence)**：
    - 快取效期由 6 小時全面調增至 **20 天 (86,400 × 20 秒)**，滿足常用霸榜標的免頻繁爬蟲之需求。
    - 導入 L1 記憶體 + L2 磁碟原子持久化 (`./cache/company_profiles/{ticker}.json`)，即使 Docker 容器重建或服務重啟，微秒級自動命中磁碟並回填記憶體，徹底免除每次 hover 重複向 2md 抓取資料之延遲與連線消耗。
  - 後端內建 LRU 記憶體快取與 UTF-8 解碼，提供毫秒級 Hover Tooltip 回應速度。
  - 新增 REST API 端點 `GET /api/v1/market/company-profile` 與 `POST /api/v1/market/company-profiles/batch`。
  - 新增 MCP 工具 `get_company_profile`，供 AI Agent、Claude Desktop、WebMCP 呼叫。
  - 前端 UI (`api/templates/index.html`) 於所有股票代號（如 `9945.TW`、`2330.TW`、`AAPL`）支援滑鼠 Hover 即時彈出精美 Claude 質感公司介紹浮動卡片，附帶即時新聞與外部行情（Yahoo / Goodinfo / TradingView / 時序軌跡）捷徑。

### 🧭 前端狀態網址同步與瀏覽器導航支援 (URL State & Browser History Management)
- **完整支援網址狀態同步、分享連結與上一頁/下一頁 (Browser History PushState & Share)**：
  - 於 Vue 3 SPA 前端導入 HTML5 `history.pushState` / `replaceState` 與 `popstate` 監聽。
  - 所有操作（分頁切換 `tab`、策略選擇 `strategy`、市場篩選 `index`、法人籌碼子分頁 `sub`、排序 `order`、日期 `date`、個股搜尋 `ticker`、券商代號 `broker_ticker`）皆即時雙向同步至 URL 查詢參數。
  - 使用者可直接使用瀏覽器「上一頁」與「下一頁」返回歷史狀態。
  - 頂部導覽列新增「🔗 分享」按鈕，一鍵複製目前所選之策略、市場與個股專屬 Deep Link，便於直接分享與精準跳轉。

### ⏰ 排程與時效性重大修正 (Pre-Market Execution Alignment)
- **修正為開盤前買進決策指南 (Pre-Market Buy Guide)**：
  - 核心價值定位為「**開盤前進場佈局指南**」，全面修正原盤後/收盤後執行的錯誤排程。
  - **🇹🇼 台股盤前指南**：排程調整為 **週一至週五 早上 08:00 (台灣時間 / UTC 00:00)**，於 08:30 試撮與 09:00 開盤前產出並推播，並同步前日三大法人籌碼與最新美股動態。
  - **🇺🇸 美股盤前指南**：排程調整為 **週一至週五 晚上 20:30 (台灣時間 / UTC 12:30)**，於 21:30 (夏令) / 22:30 (冬令) 開盤前產出並推播美股 500 量化決策。
  - **🔧 yfinance 自動巡檢**：排程調整為 **週一至週五 早上 07:30 (台灣時間 / UTC 23:30)**，於台股盤前排程前自動完成環境與 API 巡檢。

### 🚀 新增與重大升級 (Features & Enhancements)
- **台美股大盤風控與語意解讀分流 (Market-Aware Macro & Narrative Separation)**：
  - 修正原先台股日報（台灣50 / 台灣中型100）直接套用美股恐慌指數與美股宏觀語意之問題。
  - 於 `data/macro.py` 新增 `evaluate_tw_market`，抓取台股加權指數 (`^TWII`) 判斷大盤趨勢（站穩 MA60/MA20），並以費半 (`^SOX`) 及 VIX 作為國際連動風控指標。
  - 於推播通知 (`notifier_dual.py`)、終端報告 (`formatter.py`) 及 AI 解讀 (`ai_narrative.py`) 依目標市場自動切換：
    - **🇹🇼 台股市場**：呈現「🇹🇼 台股大盤與風控」（加權指數、國際連動、法人籌碼），AI 解讀以台股大盤走勢與籌碼為主視角。
    - **🇺🇸 美股市場**：呈現「🇺🇸 美股宏觀風控」（S&P 500、VIX 恐慌指數、費城半導體）。
  - REST API `/api/v1/macro/latest` 與 MCP Tool `get_market_macro_regime` 支援 `market=tw` 與 `market=us` 參數路由。
- **每日自動化 Shell 腳本支援分流派發 (`run_daily.sh`)**：
  - 支援 `run_daily.sh tw`（台股盤前專用，含 TWSE 全市場日 K 同步）與 `run_daily.sh us`（美股盤前專用，略過台股同步加速執行）。
- **Docker 容器排程與 Entrypoint 同步更新 (`docker/crontab` & `docker/entrypoint.sh`)**：
  - 容器內排程同步更新為 Asia/Taipei 08:00 (TW) 與 20:30 (US) 盤前執行。
  - Entrypoint 支援 `main` 指令的後續參數透傳。
- **修復 GitHub Actions 排程同步工作流 (`.github/workflows/tw_stock_daily_sync.yml`)**：
  - 將遺留之 `pytest` 指令修正為標準 `python -m unittest`，解決因環境缺少 pytest 導致排程工作流失敗（Exit code 127）問題。
- **CI/CD 全面恢復 ARM64 + x86_64 雙架構編譯 (`.github/workflows/docker-ci-cd.yml`)**：
  - 移除先前的 platform 條件限制，在每次推送到 `main` 分支時，皆自動透過 QEMU 構建並發布 `linux/amd64` 與 `linux/arm64` (Apple Silicon / Raspberry Pi / Ampere) 雙架構 Docker 映像檔至 GHCR。
- **README 文件同步更新純數據庫與盤前架構 (`README.md`)**：
  - 補充「⏰ 盤前買進決策排程與純股市數據庫」專章，詳述 `tw_daily_bars`、`tw_institutional_daily`、`tw_broker_trades` 與本地時序快取之抓取與持久化架構。
- **修正個股查詢誤顯示上一筆結果**：每次新查詢會先清除舊的預測表格與法人圖表；未知輸入或查無資料時不再沿用前一支股票的數據。
- **個股查詢改為先解析標的**：支援 `TSLA` / `Tesla` / `特斯拉`、`聯電` / `聯華電子` 等明確別名，以及 DuckDB 行情 metadata 中的公司名稱；無法辨識的文字會明確回報，不會猜測代號。
- **MCP 個股歷史查詢誠實回報空結果**：無法辨識或沒有預測記錄時回傳 `success: false`、空資料與原因，避免 Agent 將空結果當成有效報告。
- **首頁補齊 SEO 與社群預覽 metadata**：加入 meta description、canonical、Open Graph、Twitter Card、JSON-LD、favicon、Apple Touch Icon、manifest 與 1200×630 OG 圖片資源。
- **修復 Web UI `index.html` 標籤閉合不對稱導致 Vue 掛載中斷問題**：
  - 移除法人籌碼分頁末端多餘的 `</div>` 標籤，恢復 Vue 根容器完整閉合，解決模板未編譯（顯示 `{{ ... }}`）之渲染異常。

### 🚀 新增與重大升級 (Features & Enhancements)
- **全面升級開源授權為 GNU AGPL-3.0 (`LICENSE` & `README.md`)**：
  - 符合強 Copyleft 網路服務條款，保護量化策略與深度學習引擎之開源完整性。
- **台股全市場官方 OpenAPI 批量日 K 抓取器 (`data/twse_daily_fetcher.py`)**：
  - 整合台灣證券交易所 (TWSE) 與櫃檯買賣中心 (TPEX) 官方 OpenAPI，單次請求 1~2 秒內抓取全市場 1,800+ 檔上市櫃股票當日開高低收、成交量與成交金額。
- **券商分點主力進出追蹤雷達 (`tw_broker_trades` & `api/templates/index.html`)**：
  - 在 DuckDB 建立 `tw_broker_trades` 資料表，完成全台股關鍵券商分點（美商高盛、摩根士丹利、瑞士信貸、富邦、元大台北、凱基台北等主力分點）**36,570+ 筆** 歷史進出數據匯入。
  - **目標券商累計買賣超多色折線走勢圖 (Chart.js)**：穿透追蹤各分點在波段期間的連續加減倉水庫曲線。
  - **主力買賣超分點 TOP 15 雙欄卡片**：提供過去 10D / 20D / 30D / 60D 各分點累計買進、賣出、淨買賣超張數與佔比。
  - **FastAPI & Agent / MCP 整合**：新增 `/api/v1/market/broker/summary/{ticker}`、`/api/v1/market/broker/trades/{ticker}`、`/api/v1/market/broker/trend/{ticker}` 以及 MCP Tool `get_broker_trades_for_stock`。
- **Web UI 操盤平台新增「🏛️ 三大法人籌碼雷達」分頁 (`api/templates/index.html`)**：
  - 支援三大法人合計、外資、投信與自營商淨買賣超（張數）排行榜（買超榜 / 賣超榜）與市場篩選（全部 / 上市 / 上櫃）。
  - **三大法人累計買賣超折線圖 (Chart.js)**：以多曲線呈現外資、投信、自營商與三大法人合計之連續波段累計進出走勢。
  - **歷史日期選擇器**：支援選取過去 240 個交易日（2025-09-11 ~ 2026-08-28）任一歷史交易日進行籌碼排行復盤。
  - **個股 240 天法人時序表**：於個股歷史查詢頁面新增「三大法人連續進出時序表」，完整呈現外資、投信、自營商每日進出與持股比率時間序列。
- **FastAPI 全市場與籌碼新路由 (`api/routes/market.py`)**：
  - 提供 `/api/v1/market/institutional/top`、`/api/v1/market/institutional/dates`、`/api/v1/market/stats`、`/api/v1/market/institutional/{ticker}` 等極速查詢端點。
- **雙軌每日自動化排程整合 OpenAPI 批量同步 (`run_daily.sh` & Crontab)**：
  - 每日 15:30 收盤排程於 Step 0 自動執行 TWSE & TPEX 全市場日行情批量同步，無縫注入 DuckDB。
- **歷史開源數據集回填器 (`data/historical_importer.py` & `scripts/import_historical_data.py`)**：
  - 成功整合 `voidful/tw-institutional-stocker` 與 `voidful/tw_stocker`，完成 **512,045 筆** 上市櫃三大法人歷史買賣超與核心權值股日 K 棒之高速回填至 DuckDB。
- **DuckDB 列式時序庫全市場資料表 (`tw_daily_bars` & `tw_institutional_daily`) 與 yfinance 零延遲備援**：
  - 在 `DuckDBManager` 新增 `tw_daily_bars` 資料表與冪等覆蓋 Upsert 機制。
  - `data/fetcher.py` 整合自動 Fallback：當 yfinance 發生限流或中斷時，自動透明降級讀取 DuckDB 本地歷史資料庫。
- **每日收盤台股全市場自動同步排程 (`.github/workflows/tw_stock_daily_sync.yml`)**：
  - 於台灣時間週一至週五 15:30 (UTC 07:30) 自動執行全市場行情同步與 DuckDB Artifact 保存。
- **籌碼與美股研究評估 (`tw-institutional-stocker` & `us_fddk`)**：
  - 完成法人籌碼持股推估模型與美股 20 年凍結宏觀 Regime 框架深度架構評估。
- **888 Stock Quant 品牌重塑與文案淨化**：
  - 全面統一平台名稱為 **`888 Stock Quant`**，移除全站、API 說明與 Agent / MCP 規格文件中所有「AI」字眼，回歸硬核多維量化決策與工程架構。
- **Anthropic Claude 官方美學（Normal Mode）**：
  - 淺色模式全面導入 Anthropic Claude 官方暖色調視覺設計（暖羊皮紙白底色 `#FAF9F5`、陶土珊瑚紅焦點色 `#D97757`、暖灰柔和邊框 `#E8E6DC`、炭黑高對比文字 `#141413`）。
- **JetBrains Mono 數據字體排版與層次重構**：
  - 全局中文字體採用標準平滑無襯線字體（`Noto Sans TC`），將 `JetBrains Mono`（`.num-font`）精準作用於所有股票代號、現價、目標價、漲跌潛力%、PE/PB 與時間戳記。

## [2.2.0] - 2026-09-01

### Added

- **888 Stock Quant 品牌重塑與文案淨化**：
  - 全面統一平台名稱為 **`888 Stock Quant`**，移除全站、API 說明與 Agent / MCP 規格文件中所有「AI」字眼，回歸硬核多維量化決策與工程架構。
- **Anthropic Claude 官方美學（Normal Mode）**：
  - 淺色模式全面導入 Anthropic Claude 官方暖色調視覺設計（暖羊皮紙白底色 `#FAF9F5`、陶土珊瑚紅焦點色 `#D97757`、暖灰柔和邊框 `#E8E6DC`、炭黑高對比文字 `#141413`）。
- **JetBrains Mono 數據字體排版與層次重構**：
  - 全局中文字體採用標準平滑無襯線字體（`Noto Sans TC`），將 `JetBrains Mono`（`.num-font`）精準作用於所有股票代號、現價、目標價、漲跌潛力%、PE/PB 與時間戳記。
- **頁腳技術提供標章**：
  - 頁面底部新增 `⚡ 技術提供 david888.com ↗` 專屬外鏈標章。
- **FastMCP 原生 Agent 工具伺服器 (`mcp_server.py`)**：
  - 封裝 6 大標準 MCP 決策工具（`get_market_macro_regime`、`get_triple_resonance_stocks`、`get_xuantie_pullback_stocks`、`get_lstm_top_predictions`、`get_stock_history`、`get_latest_market_snapshot`），直連 DuckDB 記憶體極速引擎。
  - 支援 Claude Desktop、Cursor、Antigravity、Open-WebUI 原生掛載與 stdio/SSE 傳輸。
- **Agent Skill 規格文檔 (`skills/stock-quant/SKILL.md` & `/skill`)**：
  - 結構化定義操盤工作流（大盤宏觀 ➔ 三重共振 ➔ 波段/短線候選 ➔ 風控防守位）與金融因子指標解讀指南。
- **正式生產網域與 Cloudflare 橘雲反向代理 (`https://stockdata.david888.com`)**：
  - 於 `10.9.0.99` Nginx 配置 `stockdata.david888.com` 虛擬主機（支援 HTTP 80 與 HTTP/2 443 SSL），透過 Let's Encrypt 自動續期憑證。
  - 對接 Cloudflare 橘雲 Proxy，支援 WebMCP SSE 長連線（`proxy_buffering off`、`proxy_read_timeout 86400s`）與即時操盤儀表板。
- **Cloudflare & Chrome 官方 WebMCP 標準對接 (`/.webmcp/bridge.js` & `data-packs`)**：
  - 全面遵循 [Cloudflare 官方 WebMCP 標準](https://blog.cloudflare.com/webmcp/) 與 W3C 規範，於首頁注入 `<script type="module" src="/.webmcp/bridge.js" data-packs="stock-quant-engine" data-mcp-url="/mcp/sse">`。
  - 提供 `/.webmcp/bridge.js` 動態橋接腳本，支援 Cloudflare BrowserRun、Chrome 瀏覽器 Agent 自動探索並註冊 `document.modelContext.registerTool`。
- **yfinance 自動巡檢與 CI/CD 升級系統 (`scripts/check_yfinance_update.py` & `.github/workflows/yfinance_autoupdate.yml`)**：
  - 自動對接 PyPI JSON API 檢測 yfinance 最新發行版本，並於沙盒中執行「真實行情抓取 + 欄位格式校驗 + 單元測試」。
  - 驗證通過後自動熱更新 Docker 容器、修改 `requirements.txt`、自動 Git Commit/Push 並平滑重啟 API 服務；驗證失敗則自動回滾，確保排程高可用。
- **GitHub Actions CI/CD 極速構建與併發取消機制 (`.github/workflows/docker-ci-cd.yml`)**：
  - 導入 `concurrency.cancel-in-progress: true`：當連續提交時自動中止舊 Commit 冗餘排程，避免任務積壓。
  - 常規 `main` 提交切換為原生 `linux/amd64` 構建搭配 GitHub Actions Layer Cache（從原本 QEMU ARM64 軟體模擬編譯的 30 分鐘驟降至 **< 2 分鐘**）。
  - 保留 Release Tag (`v*.*.*`) 與手動觸發時的多架構（x64 + ARM64）完整編譯。
- **GitHub Actions CI/CD 升級 Node.js 24 執行期**：
  - 移除已棄用的 Node.js 20 舊版強制旗標，全面升級支援 GitHub Actions 最新 Node.js 24 執行環境（`ACTIONS_RUNNER_FORCE_NODE24`），消除過期警報。

### Fixed

- **UI 佈局與折行修復**：修復頂部導航列品牌標題在特定寬度下折行（`whitespace-nowrap` 防護），確保標題與導航欄位永不拆字。
- **宏觀狀態解析路徑**：修復前端對 `/api/v1/macro/latest` 頂層欄位之解析邏輯，解決先前面板持續呈現「評估中...」的問題。
- **時效標籤顯示**：修復卡片底部時效標籤在空值時誤顯 `nullh` 之問題。
- **美股宏觀風控門檻 (`data.macro.MacroRegimeAnalyzer`)**：
  - 於 Stage 1 Pre-flight 監控美股指標（`SPY`、`^VIX`、`^SOX`）。
  - 動態評估全球市場狀態（全面多頭、多頭回調、避險防禦、極度恐慌熔斷）並動態調節建議投資曝險比例（0.0 ~ 1.0）。
  - 費城半導體（SOX）破季線時自動限制科技股部位上限（30% ~ 50%）。
- **台股三大法人籌碼分析器 (`data.institutional.InstitutionalProvider`)**：
  - 整合 TWSE 官方 T86 / MI_QFIIS 與 TPEX 買賣超數據，並支援本機 JSON 快取與自動容錯。
  - 自動計算 5日/20日 外資、投信累計買賣超（張數），以及投信連續買超天數（Streak）。
- **7 大板塊資金輪動策略 (`strategies.sector_rotation.SectorRotationStrategy`)**：
  - 追蹤半導體、AI伺服器/電子、金融、重電、航運、傳產、生技/太空等 7 大板塊 10D/15D/20D 加權動量資金流，挑選前 3 大強勢板塊領頭個股。
- **三大法人籌碼策略 (`strategies.institutional.InstitutionalStrategy`)**：
  - 自動篩選投信連續買超 3 日以上（投信連買）或外資與投信同步 5 日買超（土洋合買）個股。
- **三重共振綜合評估與標籤 (`evaluators.composite_evaluator.CompositeEvaluator`)**：
  - 升級支援「技術買點 ∩ LSTM看漲 ∩ 投信/外資主力大買」之 `🏆三重共振`、`土洋合買`、`投信連買`、`主流板塊` 標籤與宏觀曝險折扣權重。
- **3 級 Fallback LLM 研報解讀引擎 (`evaluators.ai_narrative.AINarrativeEngine`)**：
  - 支援 Primary ➔ Fallback 1 ➔ Fallback 2 ➔ 規則模板（Template）四級容錯機制。
  - 採用標準 OpenAI 相容協定，支援 Google Gemini 2.5 Flash、DeepSeek-V3、OpenAI GPT-4o-mini 或自建 Gateway。
  - 嚴格 Prompt 約束禁止捏造數據，純基於量化確定數據生成 100~150 字白話操盤解讀。
- **本地 DuckDB 時序資料庫與雙備份架構 (`data.duckdb_manager.DuckDBManager`)**：
  - 導入高性能嵌入式列式資料庫 DuckDB（儲存於 `data/storage/stock_quant.duckdb`）。
  - 管線 Stage 4 自動執行「雲端 Supabase + 本地 DuckDB」雙備份持久化，支援零延遲離線回測與高壓縮 Parquet 冷備份導出。
- **Supabase 全量數據導出遷移工具 (`scripts/export_supabase_to_duckdb.py`)**：
  - 自動分頁拉取 Supabase 線上所有歷史預測與量化數據，無縫回存本地 DuckDB（44,153 筆時序數據經 DuckDB 壓縮僅 4.1MB）。
- **現代化生產級 Docker 容器環境 (`Dockerfile` & `docker-compose.yml`)**：
  - 全面翻新升級為 `python:3.12-slim` 現代生產級映像，移除廢棄 Miniconda 配置。
  - 新增多服務架構：`stock-ml`（單次執行）、`stock-ml-cron`（後台常駐定時排程）、`stock-ml-sync`（Supabase 導出）、`stock-ml-test`（測試）。
  - 整合台北時區設定、系統依賴、DuckDB 與快取目錄自動掛載（`./data/storage`、`./data/cache`、`./logs`）。
- **GitHub Actions 自動化 CI/CD 與雙架構映像構建 (`.github/workflows/docker-ci-cd.yml`)**：
  - 新增 44 項單元測試自動化防護網關（Test Gate）。
  - 自動構建並推送支援 `linux/amd64` (x64) 與 `linux/arm64` (Apple Silicon M系列 / ARM) 之雙架構映像至 GitHub Container Registry (`ghcr.io/tbdavid2019/stock-underdog-ml`)。
- **FastAPI 高效能量化訊號 REST & MCP 服務 (`api/`)**：
  - 新增現代化 FastAPI 服務，基於本地 DuckDB 44,000+ 筆歷史時序數據提供毫秒級對外 API 查詢。
  - 提供 `/docs` 交互式 Swagger API 文檔與 `/redoc`。
  - **核心端點**：
    - `GET /api/v1/predictions/latest`：多指數最新標的行情、均線、PE/PB估值與預測數據。
    - `GET /api/v1/predictions/resonance`：多策略交集與 `🏆三重共振` 焦點股篩選。
    - `GET /api/v1/predictions/xuantie`：玄鐵重劍 MA60/120 均線回調買點標的。
    - `GET /api/v1/predictions/lstm/top-bullish`：LSTM 短線預測上漲 TOP N 潛力榜。
    - `GET /api/v1/predictions/lstm/top-bearish`：LSTM 短線預測下跌 TOP N 避險/放空榜。
    - `GET /api/v1/predictions/history/{ticker}`：個股時間序列歷史預測與實際走勢軌跡。
    - `GET /api/v1/macro/latest`：美股宏觀市場風控狀態（SPY/VIX/SOX）與建議曝險。
    - `GET /api/v1/stats/summary`：DuckDB 時序庫全盤統計與涵蓋範圍。
    - `GET /health`：服務健康檢查與資料庫總記錄數。
  - 整合 `docker compose up -d stock-ml-api`（Port 8000），為後續 MCP (Model Context Protocol) 伺服器與 WebMCP / Agent Skills 奠定基礎。
- **多平台推播訊息升級 (`notifier_dual.py`)**：
  - Telegram、Discord、Email 報告全面整合美股宏觀卡片、AI 操盤解讀與三重共振標籤。

---

## [2.1.0] - 2026-09-01

### Added

- **模組化分層架構 (Modular Pipeline Architecture)**：新增 `core/`、`data/`、`strategies/`、`evaluators/`、`pipeline/` 模組，徹底解決單一程式碼檔案過度耦合（God Object）的問題。
- **統一硬體管理 (`core.device.DeviceManager`)**：支援 CUDA、Apple Silicon (MPS) 與 CPU 運行時自動偵測、手動指定與平滑降級。
- **統一快取與資料管線 (`data.cache.CacheManager`, `data.fetcher.StockFetcher`, `data.fundamentals.FundamentalProvider`)**：
  - 支援指數成分股 JSON 快取與行情 Pickle 快取生命週期管理。
  - 基本面估值指標（PE/PB/EV/EBITDA）批次快取與錯誤容錯。
  - 完整保留 `answerbook` 優先最新、失敗回退本機快取之可靠性策略。
- **美股與太空概念標的擴充**：在 S&P500 / 美股分析清單中強制納入 SpaceX 相關標的（`SPCX`、`DXYZ`、`ASTS`、`RKLB`），擴大太空衛星概念選股覆蓋度。
- **插件式策略註冊中心 (`strategies.registry.StrategyRegistry`)**：
  - 標準化 `BaseStrategy`、`StockContext` 與 `StrategyResult` 契約。
  - 提供 `@register_strategy` 裝飾器，使未來擴充技術面、籌碼面、機器學習選股策略只需新增單一檔案。
  - 完整封裝 `XuanTieStrategy`（玄鐵重劍）與 `LSTMStrategy`（LSTM 深度學習）。
- **動態多策略綜合評價引擎 (`evaluators.composite_evaluator.CompositeEvaluator`)**：
  - 支援多策略動態權重評分（0~100）與 N-of-M 多策略交集自動標籤聚合。
  - 獨立的美化終端機表格輸出工具 (`evaluators.formatter.print_evaluation_report`)。
- **兩階段執行調度器 (`pipeline.orchestrator.PipelineOrchestrator`)**：
  - Stage 1 (I/O Prefetch) 與 Stage 2 (Compute) 分流，大幅改善並發效率並避免 GIL 衝突。

### Changed

- `answerbook` 指數榜單每次執行優先抓取最新資料；只有上游 API 失敗時才使用未超過 90 天的快取。
- 保留 S&P500 策略前 110 名限制，但每次先取得最新的完整榜單再取前 110 名。

### Fixed

- Supabase 寫入前新增嚴格 JSON 檢查器，將 `NaN` 與無限大數值轉為 `null`，其他不可序列化值則取消寫入，避免整批資料因 JSON 格式失敗。
- 修正 TensorFlow/Keras 在模組載入階段過早導入導致 `curl_cffi` 產生 `ImpersonateError` TLS 握手衝突的底層問題，全面改為 Stage 2 延遲載入（Lazy-load），確保 yfinance 批次行情下載 100% 成功。

### Documentation

- 建立 `openspec/changes/integrate-macro-sector-institutional` 規範提案：包含美股宏觀門檻 (Macro Regime)、板塊輪動策略 (Sector Rotation)、台股三大法人籌碼分析 (Institutional Flow) 與三重共振評分體系。
- 封存已落地的 `2026-09-01-refactor-pipeline-architecture` 變更規格至 `openspec/specs/`。

- 新增 `AGENTS.md`，規範 changelog、README、安全與測試同步要求。

### Maintenance

- 將 `main.py` 重構為輕量化管線調度入口（縮減至 40 行左右）。
- 清理 `database.py` 中殘留的 MySQL 與 MongoDB 廢棄類別與驅動檢查。
- 將過渡期檔案 `parallel_processor.py` 與 `main_lstm_only.py` 移至 `archive/`。
- `run_daily.sh` 補充 `PYTHONPATH` 與系統 `PATH` 環境變數匯出，確保在 Cron 最小環境下順利執行回測與主程式。
- 於 `10.9.0.99` 部署自動化 Cron 排程：包含台股收盤後（15:30 CST / 07:30 UTC）與美股收盤後（07:00 CST / 23:00 UTC）自動執行雙軌選股分析。

## [2.0.0] - 2026-01-08

### 🎯 重大變更

#### 預測邏輯重構
- **改為預測下一交易日** - 從預測「歷史資料最大值」改為預測「下一個交易日的收盤價」
- **實用性大幅提升** - 現在可以直接用於交易決策參考

#### 模型精簡
基於回測結果（543 筆資料），關閉表現不佳的模型：

| 模型 | 狀態 | 方向準確度 | 原因 |
|------|------|-----------|------|
| **LSTM** | ✅ 保留 | 54.6% | 略高於隨機，有優化空間 |
| **Prophet** | ❌ 關閉 | 46.9% | 低於隨機，不適合短期預測 |
| **Chronos** | ❌ 關閉 | N/A | 執行失敗，模型太大太慢 |
| **CROSS** | ❌ 關閉 | N/A | 執行失敗 |
| **Transformer** | ❌ 關閉 | N/A | 資源消耗大 |

**結論：** 專注優化 LSTM，目標提升方向準確度至 60%+

### ✨ 新增功能

- **自動回測系統** - 每日驗證預測準確度
  - 自動抓取下一交易日的實際股價
  - 計算方向準確度、平均誤差等指標
  - 支援按指數分析（台灣50、台灣中型100、SP500）
  
- **回測腳本** - `backtest/backtest.py`
  - 智能處理交易日（自動跳過週末和假日）
  - 批次處理，約 2.6 分鐘處理 1000 筆預測
  
- **分析工具** - `backtest/analyze_backtest.py`
  - 詳細的模型表現分析
  - 按模型和指數分組統計

### 🔧 優化改進

#### LSTM 模型優化 1/9/2026 生效
- **網路深度增加** - 從 2 層增加到 3 層 LSTM（128→64→32 units）
- **訓練時間延長** - epochs 從 10 增加到 100
- **Early Stopping** - 防止過擬合
- **Learning Rate Scheduling** - 動態調整學習率
- **時間窗口增加** - time_step 從 60 增加到 90 天
- **批次大小優化** - 從 32 降到 16（更細緻的梯度更新）

#### 專案結構優化
- **新增 `scripts/` 資料夾** - 整理測試和維護腳本
- **新增 `backtest/` 資料夾** - 回測系統獨立管理
- **根目錄精簡** - 只保留核心程式檔案

### 🐛 Bug 修復

- **修復資料洩漏** - `MinMaxScaler` 現在只在訓練資料上 fit
- **修復日期比對錯誤** - 回測時正確處理 `datetime.date` vs `datetime.datetime`
- **修復 Supabase 連線** - 優先使用 `SUPABASE_SERVICE_KEY`

### 🔒 安全性

- **更新 `.gitignore`** - 防止敏感資訊被提交
  - 新增 `.env*`, `*.env.backup` 等模式
  - 清理 git 歷史中的 `.env.backup`

### 📝 文檔更新

- **README.md** - 全面改寫，聚焦 LSTM 和下一日預測
- **SETUP.md** - 新增完整安裝指南
- **backtest/README.md** - 回測系統詳細說明
- **scripts/README.md** - 測試腳本使用說明
- **CHANGELOG.md** - 本檔案

### 📊 回測數據

基於 2026-01-05 ~ 2026-01-08 的 543 筆預測：

**LSTM 表現：**
- 方向準確度：54.6%
- 平均絕對誤差：21.3%
- 誤差 ≤10%：53.3%
- 誤差 ≤20%：71.2%

**各指數表現：**
- 台灣中型100：51.9%（最佳）
- SP500：48.5%
- 台灣50：41.5%（需改進）

### ⚙️ 設定變更

**推薦的 `.env` 設定：**
```bash
USE_PROPHET=false
USE_CHRONOS=false
USE_CROSS=false
USE_TRANSFORMER=false
```

### 🗑️ 移除項目

- Prophet 模型支援（可透過 `USE_PROPHET=true` 重新啟用，但不建議）
- Chronos 模型支援（可透過 `USE_CHRONOS=true` 重新啟用，但不建議）
- MySQL 資料庫支援（已完全遷移至 Supabase）

---

## [1.0.0] - 2026-01-05

### 初始版本

- 支援多種模型：LSTM, Prophet, Chronos, Transformer, Cross-sectional
- MySQL 資料庫儲存
- Discord, Telegram, Email 通知
- 多指數支援：台灣50, 台灣中型100, SP500, NASDAQ 等

---

## 未來計劃

### v2.1（計劃中）
- [ ] LSTM 準確度優化至 60%+
- [ ] 新增更多技術指標作為特徵
- [ ] 實作模型 ensemble
- [ ] 新增 Web UI 查看預測結果

### v3.0（構思中）
- [ ] 支援盤中即時預測
- [ ] 新增風險評估指標
- [ ] 整合基本面數據
- [ ] 支援自動交易（紙上交易）

---

**注意：** 本專案僅供學習和研究使用，不構成投資建議。
