# Proposal

## Why

目前 `stock-underdog-ml` 已具備 T+1 單股預測開獎、開盤撮合原語（`backtest/simulation.py`）、交易前風控（`backtest/risk.py`）、非對稱換手率 ADMM 優化器（`backtest/turnover_optimizer.py`）、統計顯著性檢定（`backtest/statistical_validation.py`）、跨市場總經協變量庫（`data/covariates.py`）與模擬帳本（`backtest/paper.py`），但仍面臨四大核心斷點，無法產出可受量化審核檢驗的 Alpha 與 Sharpe 證明：

1. **缺乏多年期雙軌歷史資料與免費 PIT 訊號整合**：本地 DuckDB 歷史日 K 覆蓋不足、既有 `tw_daily_bars` 缺主鍵與雙軌價格口徑；既有 `CovariateStore` 總經序列（FRED `UST_2Y`/`UST_10Y`/`VIX`/`USD_TWD`）尚未補齊 `EFFR`/`DXY`/`HYG-IEF`/大宗物資並接進回測宏觀風控閘門，也尚未整合官方免費的 **SEC EDGAR（XBRL 財報 + 8-K 重大事件）** 與台股 **MOPS**。
2. **缺乏可調參數之訊號引擎與防作弊對抗護欄**：既有 `predictions` 表缺少 `available_at`/`created_at` 無法防事後回填，且無法動態調整因子參數重跑 3～5 年多空週期；亦缺少針對時序基礎模型（TimesFM / Timestral / MOIRAI-2）預訓練截止日的區段污染隔離、Purged + Embargoed Walk-Forward、多重檢定校正與倖存者偏差分級揭露。
3. **缺乏統計穩健的 4 大基金審核證明指標**：需要扣除 Beta 後具 **Newey-West HAC 標準誤**之 OLS CAPM 年化 Jensen's Alpha（含 t-stat / p-value / IR）、與無風險利率口徑一致之 Sharpe 95% Bootstrap CI、標準化 MDD／Calmar／水下交易日、參數穩定度分布與多資金規模容量壓力掃描。
4. **回測與模擬盤 (`PaperLedger`) 介面尚未對齊與閉環**：缺乏持久化的 4 重出場與單一權威 Kill-Switch 狀態、ADMM 強制零權重與權重轉整張股數規則，以及支援崩潰恢復冪等的每日模擬調倉與唯讀查詢 API。

考量本系統定位為**台股＋美股多市場日線開盤前決策平台**，引入 Rust/Event-Bus 架構的 NautilusTrader 維運與台股規則適配成本過高；本變更以純 Python + DuckDB 擴充現有積木，在不引入重型外部引擎的前提下，完成嚴謹防作弊、可調參數、整合免費 PIT 總經與 SEC/MOPS 訊號的「投組回測證明 ↔ 模擬盤閉環」。

## What Changes

- **台／美雙市場 3～5 年雙軌 PIT 資料回補與免費訊號整合 (`scripts/backfill_backtest_bars.py`、`data/covariates.py`、`data/sec_edgar_pit.py`)**：
  - 建立專用 append-only 版本化 `backtest_daily_bars` 表（主鍵 `(market, ticker, date, vintage_id)`），嚴格區分**未還原可成交價 (`tradable_*` + `volume_shares` 強制以股計)** 與 **還原總報酬因子 (`adj_factor` / `total_return_*`)**，杜絕成交價失真、歷史覆寫與股息雙計。
  - 擴充既有 `data/covariates.py` / `CovariateStore`（含 `LiveSourceProvider` 白名單與 PIT `ingested_at` 查詢），整合 FRED `UST_2Y`/`UST_10Y`/`UST_10Y_2Y`/`EFFR`（FRED `DFF`）/`BROAD_USD`（FRED `DTWEXBGS`）、`VIX`、`HYG_IEF_PRICE_RATIO`（信用風險偏好代理）與大宗物資 ETF 代理（`GLD`/`USO`/`CPER`）作為 PIT 宏觀 Regime 曝險開關與無風險利率來源（明定百分比轉日小數 `percent / 100 / 252`）。
  - 建立專屬 append-only PIT 儲存表（`sec_edgar_pit_facts`、`sec_edgar_pit_events`、`mops_pit_revenue`、`mops_pit_events`，附 `revision` 與 `ingested_at`），整合官方免費 **SEC EDGAR（`companyfacts` XBRL 財報 + `submissions` 8-K 重大黑天鵝事件）** 與台股 **MOPS（月營收次日可用／明文重訊條款白名單）**。
- **參數化訊號引擎、時序模型同台擂台與六道防作弊守衛 (`backtest/signal_engine.py`)**：
  - 定義可完整雜湊（`config_sha256`）之 `StrategySpec`，支援動態量化因子（均線回調、多期動能、低波動、台股籌碼 ADV 正規化、SEC/MOPS 基本面與 8-K 黑天鵝濾網）與時序基礎模型（只讀具時區時間戳之 `forecast_records`，排除無時間戳之舊 `predictions`）同台公平比較。
  - 強制嚴格時間戳防前視（`available_at <= decision_at AND ingested_at <= decision_at`，含台／美交易所時區與收盤日曆）。
  - 拆解四個正交防作弊旗標（`no_pretraining_contamination`、`no_oos_parameter_selection`、`no_survivorship_bias`、`no_lookahead_verified`），支援跨預訓練截止日之逐區段分割統計（`backtest_run_segments`），並對免費現存名單回測誠實標示 `report_tier: "exploratory_survivorship_biased_replay"`。
- **統計穩健 4 大證明報表、Purged+Embargoed Walk-Forward 與誠實容量掃描 (`backtest/metrics.py`、`backtest/portfolio_backtest.py`、`backtest/exit_rules.py`)**：
  - **Alpha 證明**：以 PIT 無風險利率與同幣別基準計算 OLS CAPM 年化 Jensen's Alpha、Beta、**Newey-West HAC 標準誤 t-stat / 雙尾 p-value** 與 Information Ratio（IR）。
  - **Sharpe 與統計證明**：擴充 `statistical_validation.py` 支援統一超額報酬（`r_p - r_f`）Bootstrap 95% CI、明示單尾 Rademacher 檢定、拒絕靜默丟棄非有限值，並輸出 Sortino（明定 MAR）、非負 MDD、Calmar 與交易日水下天數（含右設限標記）。
  - **Purged + Embargoed Walk-Forward 與多重檢定校正**：擴充 `simulation.py::walk_forward_windows()` 支援 `purge_sessions >= max(horizon, max_holding_days)`、`embargo_sessions`（明定自下一 fold 訓練期扣除）與 `test >= 30` 硬門檻（預設 `60` sessions），記錄逐 fold 選參、總試驗數 `trials_tested` 與明定檢定家族之 Bonferroni/FDR 校正 p-value。
  - **統一 Optimizer → Risk → Sizing → Exit 契約**：`turnover_optimizer.py` 新增原生 `forced_zero_tickers`（涵蓋所有早退路徑）；`simulation.py::execute_open()` 新增經驗證之 `capacity_mode="adv_proxy"`（採 20 日中位數、split 正規化股數、預設保守 `0.05%`）並於成交與拒單均輸出 `capacity_basis`；`exit_rules.py` 整合為單一權威 Kill-Switch、零股殘倉賣出豁免與未成交強制出場重排機制。
- **凍結參數綁定、崩潰恢復冪等模擬調倉與唯讀 API (`backtest/paper_rebalancer.py`、`api/routes/paper.py`)**：
  - 新增 `paper_account_bindings`（讀取／執行時以確定性 canonical JSON 驗算 `config_sha256` 防竄改）、`paper_position_risk_state`、`paper_account_risk_state` 與 `paper_rebalance_intents`（凍結訂單、風控決策與成交預期，搭配由事件衍生的冪等狀態更新，確保任意崩潰點重跑完全等價）。
  - 新增 `api/routes/paper.py` 唯讀端點（帳戶總覽、交易、淨值曲線、分頁回測清單與詳情），對齊既有 `fastapi-rest-service` 狀態碼順序（`429 → 422 → 401 → 404 → 503`）與公開白名單／預設 Fail-Closed 邊界。
- **唯讀前端分頁「回測證明 & 模擬盤」(`api/templates/partials/tab_backtest_paper.html`、`api/static/js/backtest-paper.js`)**：
  - 於主站新增唯讀分頁，視覺化呈現四大證明 KPI 卡（CAPM 年化 Alpha 含 HAC t-stat、超額 Sharpe 含 95% CI、Max Drawdown／水下天數、Beta／IR）、4 顆正交防作弊稽核燈號、Chart.js 淨值曲線 vs 大盤（`0050.TW`/`SPY`）折線圖、多資金容量衰退表、動態因子 vs 時序基礎模型同台 PK 表，以及多策略模擬帳戶（`account_id`）持倉、現金、Kill-Switch 狀態與分頁歷史交易表。
  - 嚴格唯讀無任何建立／重設／下單按鈕；支援使用者本機輸入 API Key（`sessionStorage`，不硬編碼）與公開白名單帳戶，對 `401`/`404`/`503` 與空資料提供優雅降級畫面。
- **非目標（Non-Goals）**：
  - 不引入 NautilusTrader、VectorBT、CVXPY、PostgreSQL 或 Redis。
  - 不串接任何真實券商實盤下單 API；不在此變更實作多使用者註冊登入（User Auth / JWT，留待 Phase 2）。

## Capabilities

### New Capabilities

（無新增頂層 capability，直接擴充既有規格邊界以保持文件收斂。）

### Modified Capabilities

- `historical-trading-simulation`: 擴充台／美雙軌 PIT 資料回補、免費總經／SEC EDGAR／MOPS 訊號整合、參數化因子與基礎模型同台比較、正交防作弊旗標與區段污染隔離、Newey-West HAC CAPM Alpha、統一超額報酬 Sharpe CI、Purged+Embargoed Walk-Forward、強制零權重／四重出場與誠實多資金容量掃描。
- `paper-trading`: 擴充凍結設定防竄改綁定、持久化持倉／帳戶風控狀態、崩潰恢復冪等之每日調倉協調，以及對齊既有認證與分頁邊界之唯讀查詢 API。
- `web-dashboard-ui`: 新增唯讀「回測證明 & 模擬盤」分頁，視覺化呈現四大證明指標、正交防作弊燈號、淨值曲線 vs 大盤、容量衰退、多策略同台 PK 與模擬帳戶持倉／交易。

## Impact

- **新增檔案**：
  - `scripts/backfill_backtest_bars.py`、`data/sec_edgar_pit.py`
  - `backtest/signal_engine.py`、`backtest/exit_rules.py`、`backtest/metrics.py`、`backtest/portfolio_backtest.py`、`backtest/paper_rebalancer.py`
  - `scripts/run_portfolio_backtest.py`、`scripts/run_paper_rebalance.py`
  - `api/routes/paper.py`、`api/templates/partials/tab_backtest_paper.html`、`api/static/js/backtest-paper.js`
- **修改檔案**：
  - `data/covariates.py`（補齊 `EFFR`、`BROAD_USD`、`HYG`、`IEF`、衍生 `HYG_IEF_PRICE_RATIO` 與大宗物資 ETF 代理之 PIT 註冊）
  - `data/duckdb_manager.py`（新增 `backtest_daily_bars`、`backtest_runs`、`backtest_run_segments`、`paper_account_bindings`、`paper_position_risk_state`、`paper_account_risk_state`、`paper_rebalance_intents` schema 與嚴格 `as_of` 查詢）
  - `data/forecast_store.py`（補齊 `query_records` 針對尚無 actual 記錄之 `issued_at`/`created_at <= as_of` 過濾）
  - `backtest/simulation.py`（擴充 `execute_open` 之 `capacity_mode`/`capacity_basis` 與 `walk_forward_windows` 之 `purge_sessions`/`embargo_sessions`）
  - `backtest/turnover_optimizer.py`（新增 `forced_zero_tickers` 原生硬零約束）
  - `backtest/statistical_validation.py`（支援 `risk_free_returns`、`block_length` 與嚴格非有限值拒絕模式）
  - `api/main.py`、`api/templates/index.html`、`api/templates/partials/header.html`、`api/static/js/app.js`、`api/static/css/app.css`、`docs/CHANGELOG.md`、`README.md`、`backtest/README.md`
- **相依套件**：零新增重型第三方套件（純 Python + NumPy + Pandas + DuckDB + FastAPI）。
