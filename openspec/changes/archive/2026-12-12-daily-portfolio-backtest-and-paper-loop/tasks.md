# Tasks

## 1. Dual-Track PIT Bars, Free Macro Covariates & SEC/MOPS Ingestion

- [x] 1.1 在 `data/duckdb_manager.py` 新增 append-only 表 `backtest_daily_bars`（主鍵 `(market, ticker, date, vintage_id)`，同鍵不同內容 fail-closed）、`sec_edgar_pit_facts`、`sec_edgar_pit_events`、`mops_pit_revenue`、`mops_pit_events`、`backtest_runs`、`backtest_run_segments`、`paper_account_bindings`、`paper_position_risk_state`、`paper_account_risk_state`、`paper_rebalance_intents` schema 與雙模式 PIT 查詢（`replay_vintage_id` vs `live_pit` 同時濾 `available_at` 與 `ingested_at`）；新增單元測試驗證 append-only 防覆寫與雙模式 PIT 查詢（今日回補列在回放模式可見、即時模式不可見）。
- [x] 1.2 建立 `scripts/backfill_backtest_bars.py`，支援台股（含 `0050.TW` 總報酬基準與 `^TWII`）與美股（含 `SPY`）3～5 年雙軌歷史日線回補（強制台股張數轉股數、記錄 `vintage_id`、絕不靜默 REPLACE 舊 vintage）；新增 `test/test_backfill_backtest_bars.py` 驗證 append-only 冪等寫入、雙軌價格不混用與缺漏揭露，執行全綠。
- [x] 1.3 擴充 `data/covariates.py`（含 `LiveSourceProvider` FRED 白名單）與 `data/covariate_store.py`（修補 `get_observations` 與 `vintage_verified` 之即時 `ingested_at` 檢查），補齊 `EFFR`（FRED `DFF`）、`BROAD_USD`（FRED `DTWEXBGS`）、`HYG`、`IEF`（衍生 `HYG_IEF_PRICE_RATIO`）與大宗物資 ETF 代理；建立 `data/sec_edgar_pit.py` 寫入 `sec_edgar_pit_facts`/`sec_edgar_pit_events`（支援 10-K/A 選值與 8-K/A 歸檔）並建立 MOPS append-only 次日可用寫入與黑天鵝條款白名單；新增 `test/test_pit_macro_and_sec_signals.py`（離線 fixture）驗證 PIT 時間戳、次日可用與修訂版本選值，執行全綠。

## 2. Execution Capacity, Walk-Forward Windows, Forced-Zero ADMM & Exit State

- [x] 2.1 修改 `backtest/simulation.py`：（a）`execute_open()` 新增經驗證之 `capacity_mode`（預設 `"strict_open_volume"`，支援 `"adv_proxy"` 預設 `0.0005` 且 `0 < rate <= 0.10`，採 `available_at <= issued_at` 之 20 日 split 正規化股數**中位數**與重複日去歧義），於成交與全部拒單均輸出 `capacity_basis`；（b）`walk_forward_windows()` 新增 `purge_sessions` 與 `embargo_sessions`（回傳 `train/purged/test/embargo` 且自下一 fold `train` 排除 `embargo` 索引，保持舊呼叫向後相容）；更新 `test/test_trading_simulation.py` 執行全綠。
- [x] 2.2 修改 `backtest/turnover_optimizer.py` 新增原生 `forced_zero_tickers` 硬零約束，涵蓋主路徑與所有早退 fallback 路徑（empty / non-finite / insufficient history）並揭露 `solver_status`；更新 `test/test_turnover_optimizer.py` 驗證主路徑與早退路徑強制零權重皆精確為 `0.0`，執行全綠。
- [x] 2.3 建立純函式與狀態機模組 `backtest/exit_rules.py`（`ExitPolicy`、還原價 Wilder ATR、`peak_adj_close` 移動停損、由 `entry_session` + 交易日曆冪等計算 `holding_sessions`、缺訊號不誤判 `alpha_decay`、SEC 8-K/MOPS 條款白名單黑天鵝硬出場、單一權威 `kill_switch_drawdown`、拆股同步縮放與未成交重排 `pending_mandatory_exit`）；新增 `test/test_exit_rules.py` 驗證跌停未成交次日續排、無盤中 high 前視、缺訊號保護與 Kill-Switch 狀態機，執行全綠。

## 3. Statistically Robust Proof Metrics (HAC CAPM Alpha & Excess Sharpe CI)

- [x] 3.1 修改 `backtest/statistical_validation.py` 支援可選 `risk_free_returns`（驗證長度一致）、`block_length` 與 `strict_finite=False`（預設向後相容既有呼叫端，傳 `True` 時對 `None`/`NaN`/`Inf` fail-closed），輸出 `p_value_return_one_sided_rademacher` 並保留 `p_value_return` 相容別名；更新 `test/test_statistical_validation.py` 執行全綠。
- [x] 3.2 建立 `backtest/metrics.py`（純 NumPy OLS CAPM 年化 Jensen's Alpha、Beta、有界 lag `L < N - 2` 之 **Newey-West HAC 標準誤**雙尾 `alpha_t_stat_hac`/`alpha_p_value_hac`、Information Ratio 含零分母守衛、RF 單位換算 `percent / 100 / 252` 並揭露 `risk_free_basis`、統一超額報酬 Sharpe/Sortino、非負 MDD、Calmar、交易日 `max_underwater_sessions` 含右設限標記、年度／月度矩陣、同 `sweep_id` 家族 Bonferroni/FDR 多重檢定校正）；新增 `test/test_backtest_metrics.py` 驗證 RF 百分比換算、已知正自相關 fixture 之 NW HAC 解析解、高 Beta 負 Alpha 辨識與 `allow_nan=False`，執行全綠。

## 4. Strict PIT Signal Engine & Foundation-Model Arena

- [x] 4.1 修改 `data/forecast_store.py::query_records(as_of)` 對所有列（含尚無 actual 與已有 actual）先驗證 `issued_at <= as_of AND created_at <= as_of` 並拒絕無時區（naive）時間戳；建立 `backtest/signal_engine.py`，定義完整經濟設定 `StrategySpec` 與確定性 canonical JSON 雜湊（`config_sha256`），實作：（a）動態量化因子引擎（逐日橫截面 Z-score winsorize `[-3,3]`、最小檔數與零變異守衛、缺值不補零、台股籌碼 split 正規化 20D ADV、SEC/MOPS PIT 因子與黑天鵝濾網、總經 Regime 曝險開關）；（b）不可變 `forecast_records` 基礎模型配接器（明定分數轉 `mu_daily` 與逐日 `model_weight_cutoff_date` 檢查，禁止讀取舊無時間戳 `predictions` 與無時間戳 `load_local_close_series`）。
- [x] 4.2 新增 `test/test_signal_engine.py` 驗證：（a）事後回填預測（`created_at > decision_at`）、無時區時間戳與跨時區 DST／假日前夕尚未收盤之美股資料均被嚴格排除；（b）跨預訓練截止日正確拆出污染與乾淨區段且未知截止日標記污染；（c）竄改決策後行情不改變前期訊號；（d）canonical `config_sha256` 跨行程穩定且變更參數即變更雜湊；執行全綠。

## 5. Portfolio Backtest Engine, Walk-Forward, Stability, Capacity & Arena

- [x] 5.1 建立 `backtest/portfolio_backtest.py`，整合雙軌價格（未還原撮合 + 公司行動單計 + 還原訊號／ATR + 含息總報酬基準）、`signal_engine`、`exit_rules`、`turnover_optimizer`（含全路徑 `forced_zero_tickers`）、`t-1` 收盤整張定價＋現金緩衝＋跳空現金縮量＋清倉零股豁免、`risk.py`、`simulation.py` 與 `metrics.py`，實作：（a）單次回測與 `backtest_runs`/`backtest_run_segments` 嚴格 JSON 持久化（4 項正交旗標 + `report_tier` + `data_snapshot_sha256`）；（b）Purged + Embargoed Walk-Forward（`test >= 30` 硬門檻預設 `60`、每 fold 重置本金、IS 選參、禁止無聲拼接）；（c）參數網格穩定度（`trials_tested`/`sweep_id`/家族 FDR）；（d）多資金容量壓力掃描（輸出雙口徑受限比例、`avg_cash_weight` 與 `filled_avg_slippage_bps`）；（e）同台比較（揭露共同窗與 `signal_coverage_ratio`）。
- [x] 5.2 新增 `test/test_portfolio_backtest.py` 涵蓋雙價格基準股息不雙計、下市結算／連跌停／停牌與 stale NAV、拆股殘倉零股清倉、跳空現金不足整張縮量、Purged+Embargoed fold 隔離、多資金容量曲線、基礎模型區段污染隔離與重播位元級一致；執行全綠。
- [x] 5.3 建立 CLI `scripts/run_portfolio_backtest.py` 並更新 `backtest/README.md`，驗證以離線測試 DB 執行單次回測、Walk-Forward、容量掃描與同台比較皆可產出嚴格 JSON 報表並寫入 DuckDB。

## 6. Crash-Recovery Paper Rebalancer & Read-Only REST API

- [x] 6.1 建立 `backtest/paper_rebalancer.py` 與 `scripts/run_paper_rebalance.py`，實作：（a）凍結 `StrategySpec` 綁定至 `paper_account_bindings` 與讀取／調倉前 canonical `config_sha256` 防竄改驗算；（b）先落盤 `paper_rebalance_intents`（凍結 `vintage_id`、成本版本、確定性 `order_id`、`risk_decision` 與預計 `fill`）；（c）崩潰恢復直接復用凍結意圖並冪等同步 `paper_position_risk_state`／`paper_account_risk_state`（`holding_sessions` 由日曆衍生）；（d）台股 TWD／美股 USD 多帳戶隔離調倉；新增 `test/test_paper_rebalancer.py` 驗證綁定竄改 fail-closed、「第 2 筆成交後、狀態更新前」崩潰恢復完全等價、重啟保留 ATR／Kill-Switch 與多幣別隔離，執行全綠。
- [x] 6.2 建立 `api/routes/paper.py` 並掛載至 `api/main.py`（`/api/v1`）：提供 `GET /paper/accounts/{account_id}/summary|trades|equity-curve` 與 `GET /backtest/runs`（分頁 `limit 1..100` 不含大型 JSON）、`GET /backtest/runs/{run_id}`（`run_id` 正則驗證），強制 `read_only=True`、回測端點預設 Fail-Closed、狀態碼優先順序 `429 -> 422 -> 401 -> 404 -> 503`（攔截 `DuckDBBusyError` 與唯讀鎖衝突 `duckdb.IOException`）；新增 `test/test_api_paper_and_backtest.py` 驗證全狀態碼順序、分頁上限、表未初始化 404、無 `NaN` 與唯讀邊界，執行全綠。

## 7. Read-Only Backtest Proof & Paper Portfolio Frontend UI

- [x] 7.1 建立 `api/static/js/backtest-paper.js` 與 `api/templates/partials/tab_backtest_paper.html`，掛載至 `api/templates/index.html`（含 importmap）與 `api/templates/partials/header.html`（桌面與行動導覽）並於 `api/static/js/app.js` 補齊繁中／英文 i18n；實作四大證明 KPI 卡、4 顆正交防作弊稽核燈號、Chart.js 淨值 vs 大盤折線圖、容量掃描表、同台 PK 表、模擬帳戶持倉／Kill-Switch／分頁交易表與 `401`/`404`/`503` 優雅降級（嚴格唯讀無寫入按鈕），執行 `bash scripts/build_css.sh` 重編 Tailwind CSS。
- [x] 7.2 新增 `test/test_backtest_paper_ui.py` 驗證首頁 SSR 渲染包含新分頁模板、importmap 掛載 `/static/js/backtest-paper.js`、頁面無硬編碼密鑰且無寫入／下單控制項，以及深淺主題與 i18n 鍵值完整；執行 `pytest test/test_backtest_paper_ui.py` 全綠。

## 8. Integration Verification & Documentation Sync

- [x] 8.1 執行完整量化、資料、API 與前端測試套件（`pytest test/test_backfill_backtest_bars.py test/test_pit_macro_and_sec_signals.py test/test_trading_simulation.py test/test_turnover_optimizer.py test/test_exit_rules.py test/test_statistical_validation.py test/test_backtest_metrics.py test/test_signal_engine.py test/test_portfolio_backtest.py test/test_paper_rebalancer.py test/test_api_paper_and_backtest.py test/test_backtest_paper_ui.py test/test_paper_trading.py test/test_portfolio_risk.py`）確認全綠無迴歸。
- [x] 8.2 更新 `docs/CHANGELOG.md` 與 `README.md`，記錄雙軌 PIT 回測、免費總經／SEC EDGAR／MOPS 訊號、四項正交防作弊旗標、HAC CAPM Alpha、多資金容量掃描、崩潰恢復冪等模擬盤與唯讀「回測證明 & 模擬盤」前端分頁之行為與限制。

## Workflow follow-up

- Re-run `opencode` and `omp` adversarial reviews after revising artifacts to confirm all Critical/Major gaps are closed.
- Archive the change via `openspec-archive-change` after all tracked tasks and reviews pass.
