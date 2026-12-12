# Agent 開發鐵律與機構級量化基金平台憲章

## 1. 專案終極目標與架構北極星（Institutional Quant Fund & Multi-Factor Platform）

本專案的長期目標不是零售單股喊單工具，而是建構一套**機構級多策略／多因子量化對沖基金與多因子 ETF 系統（Systematic Multi-Strategy / Multi-Factor Platform）**，涵蓋以下五大核心支柱：

1. **嚴格 Point-in-Time (PIT) 多源資料倉儲**
   - 嚴格分離雙軌價格口徑：撮合、帳本淨值、稅費與現金股息單計一律使用未還原價（`raw_open` / `raw_close`）；因子運算、ATR 與基準總報酬一律使用還原口徑（`adj_close` / `adj_factor`）。
   - 跨市場資料統一納入 PIT 時間軸（`available_at <= decision_at AND ingested_at <= decision_at`）：包含台美日日線行情、FRED 總經協變量、SEC EDGAR（XBRL + 8-K）、台股 MOPS（月營收與重大訊息）、三大法人與券商分點籌碼、產業價值鏈、以及具嚴格時區時間戳之時序基礎模型預測紀錄（`ForecastStore`）。
2. **可研究、可檢驗的 Alpha 因子庫與多策略袖套（Multi-Alpha & Regime Meta-Allocation）**
   - 任何新進策略或 Alpha 訊號必須具備明確經濟或統計假說（動能、均線趨勢回調 `ma_pullback`、低波動／品質、價值／財報動能、籌碼微結構、產業輪動、時序大模型共識等），不得僅依賴硬編碼單一固定權重長期不變。
   - 朝向「**底層正交 Alpha 袖套（Strategy Sleeves）＋ 上層市場 Regime 切換與動態配權器（Meta-Allocator）**」演進：依據市場波動／信用／趨勢 Regime 以及各袖套滾動樣本外 IC / RankIC / Sharpe 動態配置權重與總曝險。
   - 進階因子研究須支援單因子 IC / RankIC、分層（Quintile）收益、換手衰減檢驗與產業／Beta 中性化，避免無意識暴露於單一風格或產業。
3. **防作弊投組優化與統計審核證明**
   - 投組建構透過非對稱換手懲罰凸優化器（`backtest/turnover_optimizer.py` ADMM）納入真實交易摩擦（手續費、台股賣出 0.3% 證交稅、滑價、衝擊成本）、單股／產業／相關性群組／流動性（開盤量或 `adv_proxy`）上限。
   - 任何績效宣稱必須通過四大統計證明與正交防作弊檢驗（`backtest/metrics.py`、`backtest/portfolio_backtest.py`）：
     - **CAPM 年化 Jensen's Alpha**（含 Newey-West HAC 標準誤、t-stat、p-value、IR）
     - **統一超額報酬 Sharpe / Sortino**（Circular Block Bootstrap 95% CI 與單尾 Rademacher 檢定）
     - **Max Drawdown / Calmar / 水下交易日**
     - **Purged + Embargoed Walk-Forward 與多重檢定校正**（Bonferroni / BH-FDR）
   - 誠實揭露四項防作弊旗標（`no_pretraining_contamination`、`no_oos_parameter_selection`、`no_survivorship_bias`、`no_lookahead_verified`）；基礎模型跨訓練截止日必須切段統計（`backtest_run_segments`），免費現存名單回測必須誠實標記 `exploratory_survivorship_biased_replay`。
4. **回測 ↔ 模擬盤 ↔ 每日決策同源閉環**
   - 歷史回測（`backtest/portfolio_backtest.py`）與每日模擬調倉（`backtest/paper_rebalancer.py`）必須共用 `backtest/rebalance_core.py` 單一確定性合約（凍結 `StrategySpec` 雜湊驗算、四重出場、單一權威 Kill-Switch、整張股數與零股殘倉規則、崩潰恢復冪等）。
   - Web 對外審計介面（`api/routes/paper.py`）嚴守唯讀邊界與認證隔離；若未來新增研究工作台觸發端點，必須有嚴格權限控管、非同步背景排程與寫入鎖保護。
5. **專業金融語言與統一命名規範**
   - 所有程式碼、策略代號、API 端點、MCP 工具、前端介面、文件與測試一律使用嚴謹的金融工程與量化術語（例如：`ma_pullback` / `季線支撐`、`multi_factor_composite`、`regime_allocator`）。
   - **嚴禁任何武俠、戲謔、中二或非專業造詞**（所有策略代號、標籤與說明均須採用中性專業的金融詞彙）。

---

## 2. 量化資料與工程紀律（Quant Integrity Rules）

- **禁止 Lookahead Bias**：回測與訊號引擎嚴禁讀取無發行時間戳的資料表（例如回測基礎模型訊號只能讀 `ForecastStore` 的 `forecast_records`，嚴禁讀取舊 `predictions` 表）。
- **禁止口徑混用**：禁止將還原價用於撮合／稅費／帳本淨值，或將未還原價直接用於跨除權息技術指標與總報酬基準比較。
- **嚴格 JSON 與可重現性**：持久化到 DuckDB（`backtest_runs` / `backtest_run_segments`）與 Supabase 的資料必須通過 `allow_nan=False` 驗證，禁止寫入 `NaN` / `Infinity`，並保留 `config_sha256` 與 `data_snapshot_sha256`。
- **DuckDB 並發保護**：寫入操作必須經由 `core/duckdb_lock.py` 跨進程寫入鎖序列化；API 查詢端維持 `read_only=True` 連線。

---

## 3. 文件同步

- 每次功能、修正或行為變更都必須更新 `docs/CHANGELOG.md`。
- 重大功能、資料流程、部署方式或使用方式變更，必須同步更新 `README.md`。
- 文件要說明使用者可觀察到的行為與重要限制，不要只記錄實作細節。

---

## 4. 安全

- 絕不提交或輸出 `.env`、API token、密碼、SSH 私鑰、access key 或含憑證的 remote URL。
- 修改遠端環境前先做唯讀盤點，並保留可回滾點。
- Log、錯誤訊息與測試輸出不得包含 secrets。

---

## 5. 開發與驗證

- 修 bug 或改變行為前，先新增會重現問題的測試。
- 保持每次變更小而可回滾；完成一個切片就測試與提交。
- **三方強制 Code Review 閘門（Push 前必做）**：每次準備 `git push` 至遠端前，必須分別執行 **`codex`（`codex review`）**、**`opencode`（`opencode run`）** 與 **`omp`（`omp -p --no-session`）** 三個獨立 Code Review 檢查所有變動（對比 `origin/main` 與工作樹）；**必須將所有 P0 與 P1 問題修正並重新驗證至零 P0、零 P1 為止**，才允許推上遠端。
- 每次 `git push` 後**必須主動確認 GitHub Actions（如 `gh run list` / `gh run watch`）執行結果為成功（綠燈）**；禁止未確認 CI 狀態即視為完成，若有任何 job 失敗必須立即查看失敗日誌並修復至全數通過。
- Supabase 寫入前必須通過嚴格 JSON 驗證。
- `answerbook` 榜單每次執行優先抓最新資料；只有上游抓取失敗時才使用快取。
