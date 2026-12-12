# Design: Daily Portfolio Backtest, Anti-Cheating Proof & Paper Trading Loop

## Context

詳見 `proposal.md` 的背景與動機。本設計基於現有程式碼庫（`backtest/simulation.py`、`backtest/risk.py`、`backtest/paper.py`、`backtest/turnover_optimizer.py`、`backtest/statistical_validation.py`、`data/covariates.py`、`data/forecast_store.py`、`data/duckdb_manager.py`、`api/routes/risk.py`），並已吸收兩輪對抗式技術審查（`omp` + `opencode`）抓出的所有關鍵契約衝突與防作弊缺口：
1. `backtest/simulation.py` 明確要求未還原成交價，且 `backtest/paper.py` 具備獨立公司行動帳務，因此**禁止混用還原價與未還原撮合**。
2. 既有 `tw_daily_bars` 無主鍵、`predictions` 無 `created_at`/`available_at` 時間戳，因此回測必須使用**專屬具主鍵之雙軌 PIT 行情表**與**帶時間戳之 `forecast_records`**。
3. 既有 `data/covariates.py` 已有 FRED `UST_2Y`、`UST_10Y`、`UST_10Y_2Y`、`USD_TWD`、`USD_JPY`、`VIX`、`SOX`、`SPY` 與板塊 ETF，本變更直接擴充並接入 `EFFR`、`DXY`、`HYG/IEF` 與大宗物資代理，搭配官方免費 `SEC EDGAR`（XBRL + 8-K）與台股 `MOPS`。

---

## Goals / Non-Goals

**Goals:**
1. 建立雙軌價格口徑（`tradable_*` 未還原撮合 ＋ `adj_factor` 訊號／ATR／基準總報酬）之台美 3～5 年 PIT 歷史回補，杜絕成交價失真與股息雙計。
2. 整合免費 PIT 外部訊號（總經利率／匯率／VIX／信用利差／大宗物資 Regime 開關 + SEC EDGAR XBRL/8-K + 台股 MOPS），並以嚴格時區時間戳（`available_at <= decision_at AND ingested_at <= decision_at`）杜絕前視與事後回填。
3. 提供可調參數之動態因子引擎與時序基礎模型（TimesFM / Timestral / MOIRAI-2）同台擂台，並以 **4 個正交防作弊旗標**與**區段級污染表 (`backtest_run_segments`)** 誠實稽核。
4. 以統計穩健方法輸出 4 大審核證明：**Newey-West HAC** CAPM Alpha、統一超額報酬口徑之 Sharpe 95% Bootstrap CI、Purged + Embargoed Walk-Forward、多重檢定校正與誠實多資金容量掃描。
5. 打通「凍結設定防竄改綁定 + 持久化出場／Kill-Switch 狀態 + 崩潰恢復冪等模擬調倉 + 狀態碼對齊唯讀 API」。

**Non-Goals:**
- 不引入 NautilusTrader、VectorBT、CVXPY、PostgreSQL、Redis。
- 不對接任何真實券商實盤下單 API；不在此變更實作多使用者註冊登入（Phase 2）。
- 不取得未經授權之付費商用新聞／已下市資料源；缺乏歷史已下市名單時，報告誠實分級為 `exploratory_survivorship_biased_replay`。

---

## Quant Principles & Anti-Cheating Architecture (量化原理與防作弊設計)

### 1. Alpha 與基金審核 4 大標準的嚴謹數學口徑

* **為何不採用 NautilusTrader（釐清 Rust/Event-Bus 的真實維運成本）**：
  不是硬體「跑不動」NautilusTrader，而是本系統為**台／美多市場日線開盤前決策**，NautilusTrader 為盤中 Tick／L2 OrderBook／TWAP 拆單與美股券商 WebSocket 設計；導入它需要另建 `ParquetDataCatalog`、台股整張 `1000` 股／漲跌停／`0.3%` 賣稅客製 Venue Adapter，對日頻研究而言工程與除錯複雜度遠大於收益。以純 Python + NumPy + DuckDB 串接既有模組可做到 100% 透明可測與共用合約。

* **四大審核指標統一數學定義（所有比率內部以小數 decimal 儲存，年化慣例統一明標為 `252` 交易 session／年）**：
  1. **Alpha 證明（OLS CAPM + Newey-West HAC）**：
     - 策略淨值（採未還原價 + 公司行動單計帳本之 NAV）與同幣別基準（強制採含息總報酬 `adj_close/total_return_*`，禁止誤用未還原基準導致股息墊高 Alpha）皆以 close-to-close 日報酬對齊於市場有效交易日交集（單一市場單一幣別，禁止跨幣別相加）。
     - 無風險日利率 $r_{f,t}$ 優先取自 PIT `CovariateStore`：美股取 FRED `EFFR`（`DFF`）或 `UST_2Y`（`DGS2`），因 FRED 單位為 `percent_per_annum`，強制執行 **`percent / 100.0 / 252.0`** 轉為日小數報酬；台股支援可設定 PIT 基準利率序列或顯式揭露常數，並於報表強制輸出 `risk_free_basis`（如 `"fred_dff_pit"` / `"constant_twd_0.015"` / `"zero"`）。
     - 超額序列 $y_t = r_{p,t} - r_{f,t}$、$x_t = r_{b,t} - r_{f,t}$；$N < 30$ 或 $\text{Var}(x) \le 10^{-12}$ 回傳 `status: "insufficient_samples"` 與 `null`。
     - OLS 估計 $\hat{\beta}$ 與 $\hat{\alpha}_{\text{daily}} = \bar{y} - \hat{\beta}\bar{x}$，同時輸出算術年化 `capm_alpha_annualized = alpha_daily * 252` 與幾何年化參考值。
     - **Newey-West HAC 標準誤**：以 Bartlett 核與有界滯後階數 $L = \min(N - 3, \max(\lfloor 4(N/100)^{2/9} \rfloor, \text{max\_holding\_days}))$（硬守衛 $L < N - 2$ 與矩陣奇異守衛）計算異質變異與序列相關穩健協方差矩陣，得出 `alpha_t_stat_hac` 與 Student-t（$df = N - 2$）雙尾 `alpha_p_value_hac`。
     - Information Ratio：$\text{IR} = \frac{\text{mean}(r_p - r_b)}{\text{std}(r_p - r_b, \text{ddof}=1)} \times \sqrt{252}$（分母 $\le 10^{-12}$ 時回傳 `null`）。
  2. **Sharpe 與統計顯著性證明（統一超額報酬口徑）**：
     - 擴充 `backtest/statistical_validation.py::validate_returns_significance()`：新增可選 `risk_free_returns`（長度須與 `daily_returns` 完全相等，否則 raise `ValueError`）、`block_length`（回測端強制傳入 $\ge \max(\lceil N^{1/3} \rceil, \text{max\_holding\_days})$）與 `strict_finite: bool = False`（**預設 `False` 確保既有呼叫端如 `evaluators/forecast_performance.py` 100% 向後相容；`backtest/metrics.py` 固定傳 `strict_finite=True`**，遇任何 `None`/`NaN`/`Inf`/非數值直接 fail-closed 回傳 `invalid_non_finite_input`）。
     - `sharpe_annualized` 與 Circular Block Bootstrap 95% CI 皆以同一超額序列 $e_t = r_{p,t} - r_{f,t}$ 計算：$\frac{\bar{e}}{\text{std}(e, \text{ddof}=1)} \times \sqrt{252}$。
     - 既有 Rademacher 符號翻轉檢定以簡單超額報酬（避免 `r_p - r_f <= -1` 使 `log1p` 無定義，或於原始報酬路徑維持 `log1p`）計算，輸出 `p_value_return_one_sided_rademacher` 並保留 `p_value_return` 相容別名（明標單尾與獨立對稱假設）。
     - Sortino Ratio：$\text{MAR}_t = r_{f,t}$，年化 $\frac{\bar{e}}{\sigma_{\text{down}}} \times \sqrt{252}$，下行偏差 $\sigma_{\text{down}} = \sqrt{\frac{1}{N}\sum \min(0, r_{p,t} - \text{MAR}_t)^2}$，$\sigma_{\text{down}} \le 10^{-12}$ 時回傳 `null` + `zero_downside_deviation`。
  3. **風控證明（統一非負小數口徑）**：
     - `max_drawdown` 統一以非負小數表示（`0.10` 代表 10% 回撤，與 `paper.py`、`statistical_validation.py` 一致）。
     - `calmar_ratio = cagr / max_drawdown`，其中 `cagr = (nav_end / nav_start) ** (252 / N_sessions) - 1`（當 `N_sessions < 252` 或 `max_drawdown <= 1e-12` 時設為 `null`；基準缺漏不影響 Calmar 計算）。
     - `max_underwater_sessions` 以該市場實際交易 session 計數，並附 `max_underwater_is_right_censored: bool`（若期末仍未創高）。
  4. **防過擬合與資金容量證明**：
     - **Purged + Embargoed Walk-Forward**：擴充 `simulation.py::walk_forward_windows()` 新增 `purge_sessions: int = 0`（預設回退 `horizon`，投組回測強制 `>= max(horizon, max_holding_days)`）與 `embargo_sessions: int = 0`，每個 fold 回傳 `{"train", "purged", "test", "embargo"}`；**`embargo` 位於該 fold `test` 之後，且嚴格自下一 fold 的 `train` 視窗中排除該重疊索引**；OOS fold 硬性下限為 `test >= 30`（預設 `60` sessions，對齊 CAPM 最小樣本，不破壞既有 `test=20` 的舊單元測試呼叫）；每 fold 重置本金為 `initial_cash` 且零期初持倉，逐 fold 記錄唯一 IS 選參規則與 OOS 指標，禁止無聲拼接不連續淨值。
     - **多重檢定校正（明定檢定家族）**：同一 `sweep_id` 下之全體候選參數組合構成單一檢定家族（分別針對雙尾 `alpha_p_value_hac` 家族與單尾 `p_value_return_one_sided_rademacher` 家族計算 **Bonferroni** 與 **Benjamini-Hochberg FDR** 校正 p-value，缺樣本或污染試驗單獨列出不混入有效檢定分母），同時持久化 `trials_tested` 與 median / IQR。
     - **誠實 Capacity Sweep**：輸出各本金規模（如 `1M / 10M / 50M / 100M`）之淨報酬、Alpha、Sharpe、MDD、`avg_cash_weight`、`order_constrained_ratio`（受限或拒單筆數 / 總嘗試訂單筆數）、`notional_constrained_ratio`（未成交名目金額 / 總嘗試名目金額）與 `filled_avg_slippage_bps`（已成交名目加權平均滑價；無成交時 `null`），不預設 Sharpe 單調下降。

### 2. 系統架構與雙軌 PIT 資料流

```mermaid
flowchart TD
    subgraph DATA["本地 DuckDB 雙軌 PIT 資料層 (replay_vintage_id 鎖定版本 / live_pit 嚴格 available_at & ingested_at <= decision_at)"]
        BARS["backtest_daily_bars (PK: market, ticker, date, vintage_id)<br/>tradable_* (未還原 OHLC + volume_shares 股數)<br/>adj_factor / total_return_* (append-only vintage)"]
        COV["CovariateStore (data/covariates.py)<br/>FRED UST 2Y/10Y/10Y-2Y/EFFR/BROAD_USD/FX<br/>VIX / HYG_IEF_PRICE_RATIO / 黃金原油銅 ETF"]
        FIL["SEC EDGAR PIT (XBRL + 8-K) & 台股 MOPS PIT<br/>(append-only revision + UTC 時間戳 + 條款白名單)"]
        INST["tw_institutional_daily<br/>(台股法人買賣超 / 20D ADV 正規化)"]
        FCAST["forecast_records (僅讀具 issued_at/created_at 之不可變快照)"]
    end

    subgraph SIG["訊號與防作弊層 (backtest/signal_engine.py)"]
        SPEC["StrategySpec (完整經濟設定 -> config_sha256)<br/>動態因子 Z-score (逐日 winsorize [-3,3])<br/>+ Regime 宏觀曝險閘門 + 8-K/MOPS 黑天鵝濾網"]
        FM["Foundation Model Adapter<br/>逐日對照 model_weight_cutoff_date<br/>切分 contaminated / post_cutoff 區段"]
        SPEC & FM -->|"統一轉日預期報酬 mu_daily + 強制黑天鵝清單"| CORE
    end

    subgraph CORE["共用交易與風控核心 (Backtest 與 Paper 共用 100% 同源合約)"]
        EXIT["1. Exit Rules (backtest/exit_rules.py)<br/>持有期(session) / 排名 / ATR(還原價, peak_close) / 單一權威 Kill-Switch / 8-K黑天鵝"]
        OPT["2. ADMM Optimizer (turnover_optimizer.py)<br/>原生 forced_zero_tickers + 台股 0.3% 賣稅懲罰 + 記錄 solver_status"]
        SIZE["3. Deterministic Lot Sizing & Risk Gate (backtest/risk.py)<br/>t-1 未還原收盤 + cash_buffer_bps + 整張 floor (TW 1000 / US 1)"]
        EXEC["4. Execution (backtest/simulation.py -> execute_open)<br/>未還原開盤價 + 漲跌停/停牌 + 現金跳空縮量 + 保守 adv_proxy(0.05%)"]
        EXIT -->|"forced_zero_tickers"| OPT --> SIZE --> EXEC
    end

    subgraph OUT["雙軌驗證與持久化"]
        BT["portfolio_backtest.py + metrics.py<br/>4 項正交防作弊旗標 + backtest_runs / backtest_run_segments<br/>HAC CAPM Alpha / Excess Sharpe CI / Walk-Forward / Capacity Sweep"]
        PAPER["paper_rebalancer.py -> PaperLedger<br/>paper_account_bindings (驗算 hash)<br/>paper_rebalance_intents (崩潰恢復冪等)<br/>paper_position_risk_state / paper_account_risk_state"]
        API["FastAPI 唯讀 API (api/routes/paper.py)<br/>429 -> 422 -> 401 -> 404 -> 503 + 分頁 + read_only=True"]
    end

    BARS & COV & FIL & INST --> SPEC
    FCAST --> FM
    EXEC --> BT
    EXEC --> PAPER
    BT & PAPER --> API
```

---

## Decisions

### Decision 1: 雙軌價格口徑、Append-Only Vintage 與公司行動單計合約
- **新增 append-only `backtest_daily_bars` 表**（不動舊 `tw_daily_bars` 與 `global_daily_bars`，並將 `vintage_id` 納入主鍵，同鍵不同內容 fail-closed 禁止靜默 REPLACE，確保歷史 `data_snapshot_sha256` 永久可重現）：
  ```sql
  CREATE TABLE IF NOT EXISTS backtest_daily_bars (
      market VARCHAR NOT NULL,            -- 'TW' | 'US'
      ticker VARCHAR NOT NULL,
      date DATE NOT NULL,
      vintage_id VARCHAR NOT NULL,        -- e.g. 'backfill-2026-12-08T10:00:00Z'
      raw_open DOUBLE NOT NULL,
      raw_high DOUBLE NOT NULL,
      raw_low DOUBLE NOT NULL,
      raw_close DOUBLE NOT NULL,
      adj_close DOUBLE NOT NULL,
      adj_factor DOUBLE NOT NULL,         -- adj_close / raw_close
      volume_shares BIGINT NOT NULL,      -- 強制統一以「股」計 (TW 張數已乘 1000)
      open_volume_shares BIGINT,          -- nullable
      split_ratio DOUBLE DEFAULT 1.0,
      cash_dividend DOUBLE DEFAULT 0.0,
      currency VARCHAR NOT NULL,          -- 'TWD' | 'USD'
      source VARCHAR NOT NULL,
      available_at TIMESTAMPTZ NOT NULL,
      ingested_at TIMESTAMPTZ NOT NULL,
      PRIMARY KEY (market, ticker, date, vintage_id)
  );
  ```
- **雙模式 PIT 查詢語意（解決「今日回補歷史資料的 `ingested_at > 歷史 decision_at`」矛盾）**：
  1. **歷史回放模式 (`replay_vintage_id`)**：鎖定指定 `vintage_id`（所有 bar 來自單一不可變快照），僅篩選 `available_at <= decision_at`；嚴禁混用 `duckdb_manager.load_local_close_series()`（無時間戳過濾）。
  2. **即時模擬／前瞻稽核模式 (`live_pit`)**：取可見版本中最新者，強制同時滿足 `available_at <= decision_at AND ingested_at <= decision_at`，且無時區（naive）時間戳一律 fail-closed 拒絕。同步修補 `data/covariate_store.py::get_observations()` 與 `data/covariates.py` 的 `vintage_verified` 繞過點，使即時模式嚴格檢查 `ingested_at`。
- **嚴格分工與公司行動同步**：
  - `execute_open()`、張數計算、手續費、證交稅（普通股 0.3%、ETF 0.1% 依 `CostSchedule` 版本區分）、帳本現金與持倉市值：**一律使用 `raw_open` / `raw_close`**，並在除權息／拆股日透過 `PaperLedger.apply_corporate_action()` 調整股數或現金股息**一次**。
  - 訊號因子、Wilder ATR、基準報酬與 `peak_adj_close`：**一律使用同一 `vintage_id` 內之 `adj_close` / `adj_factor`**，且拆股時同步依 `split_ratio` 正規化歷史 `volume_shares`（用於 ADV 容量計算）與即時風險狀態水位，避免停損假觸發或永不觸發。
  - **下市結算規則**：若資料含 `delisted_date` 與 `delist_return`，於下市日以 `last_raw_close * (1 + delist_return)` 現金結算殘倉（扣零費用或明示費用）並移除持倉；若無下市資料，報告誠實標為 `report_tier: "exploratory_survivorship_biased_replay"`。

### Decision 2: 免費 PIT 總經與 SEC EDGAR / MOPS 專屬儲存表
- **總經與跨資產協變量 (`data/covariates.py`)**：
  - 沿用既有 `UST_2Y`、`UST_10Y`、`UST_10Y_2Y`、`USD_TWD`、`VIX`、`SOX`、`SPY`、`TWII`。
  - 新增註冊並同步更新 `LiveSourceProvider` FRED 白名單：`EFFR`（FRED `DFF`，次營業日 08:00 ET 可用）、`BROAD_USD`（FRED `DTWEXBGS` 美元廣義指數，明標非 ICE DXY）、`HYG`、`IEF` 與衍生 **`HYG_IEF_PRICE_RATIO`**（以 `HYG_adj / IEF_adj` 計算之信用風險偏好代理，明標為價格比代理而非直接信用利差 bps；比值跌破 20 日均線視為信用風險升溫）、大宗物資 ETF 代理（`GLD`、`USO`、`CPER`）。
  - 進入方式：(1) 提供 PIT 無風險利率序列（`percent / 100.0 / 252.0`）；(2) 提供 **Macro Regime Exposure Gate**（可調參數動態調整 `macro_exposure` 傳入 `RiskPolicy`）。
- **SEC EDGAR & MOPS 專屬 Append-Only PIT 儲存表（禁止覆寫歷史與回測期即時上網）**：
  - `sec_edgar_pit_facts (ticker, cik, concept, fiscal_period, form, unit, value, filed_date, available_at TIMESTAMPTZ, ingested_at TIMESTAMPTZ, accession_no, PRIMARY KEY (ticker, concept, fiscal_period, accession_no))`：選值規則為針對每一 `(ticker, concept, fiscal_period)` 於可見集合（`available_at <= decision_at`，即時模式再加 `ingested_at <= decision_at`）中，嚴格依 **`(available_at DESC, filed_date DESC, accession_no DESC)`** 取最新一筆（以明確時間鍵排序，正確反映 10-K/A 修訂而不依賴 `accession_no` 字典序）。
  - `sec_edgar_pit_events (ticker, cik, accession_no, form, item_code, acceptance_ts_utc TIMESTAMPTZ, available_at TIMESTAMPTZ, ingested_at TIMESTAMPTZ, is_black_swan BOOLEAN, PRIMARY KEY (accession_no, item_code))`：涵蓋 8-K 與 8-K/A（分頁讀取歸檔），命中 `1.03`/`3.01`/`4.02` 自動觸發 `8k_black_swan_exit`。
  - `mops_pit_revenue (ticker, revenue_ym, revenue, yoy_pct, published_date, available_at TIMESTAMPTZ, ingested_at TIMESTAMPTZ, revision_seq INTEGER, PRIMARY KEY (ticker, revenue_ym, revision_seq))`：`available_at` 嚴格設為 `published_date` 之**次一台灣交易日開盤前（08:30 Asia/Taipei）**，不覆寫舊版，選值依 `(available_at DESC, revision_seq DESC)` 取可見最新版。
  - `mops_pit_events (ticker, event_id, revision_seq INTEGER, clause_code, headline, available_at TIMESTAMPTZ, ingested_at TIMESTAMPTZ, is_black_swan BOOLEAN, PRIMARY KEY (event_id, revision_seq))`：append-only 保留修訂版本，選值依 `(available_at DESC, revision_seq DESC)` 取可見最新版；黑天鵝強制出場**僅依明文台灣證交所重大訊息處理程序第 4 條款次白名單**觸發：`TWSE_ART4_C01`（第 1 款：存款不足退票／拒絕往來）、`TWSE_ART4_C02`（第 2 款：重大訴訟／行政處分／破產重整）、`TWSE_ART4_C03`（第 3 款：嚴重減產或全部／部分停工）、`TWSE_ART4_C32`（第 32 款：變更交易方法／停止買賣／終止上市）、`TWSE_ART4_C35`（第 35 款：財務報告重編或會計師出具否定／無法表示意見），不以模糊關鍵字誤觸。

### Decision 3: 正交防作弊旗標、時間戳合約與 Canonical Hash
- **嚴格時間戳防前視**：
  - 依 `core/market_calendar.py` 定義各市場 `decision_at`（含 DST 與假日／提早收盤）：台股為 `18:00 Asia/Taipei`，美股為 `17:00 America/New_York`。
  - `data/forecast_store.py::query_records(as_of)` 強制對所有列（含尚無 actual 與已有 actual）先驗證 `issued_at <= as_of AND created_at <= as_of`，且拒絕無時區（naive）時間戳。嚴格回測**禁止讀取舊 `predictions` 表**。
- **四個正交防作弊旗標**：`no_pretraining_contamination`、`no_oos_parameter_selection`、`no_survivorship_bias`、`no_lookahead_verified`；跨截止日時於 `backtest_run_segments` 拆成 `contaminated`（`<= cutoff`）與 `post_cutoff`（`> cutoff`）兩段統計；擂台比較強制揭露共同評估窗與各自 `signal_coverage_ratio`。
- **確定性 Canonical Hash (`config_sha256` & `data_snapshot_sha256`)**：
  - 統一序列化函式：`json.dumps(normalized_obj, sort_keys=True, separators=(",", ":"), allow_nan=False)`，其中 `set` 轉排序 `list`、`date`/`datetime` 轉 ISO-8601 UTC 字串、`float` 經 `round(x, 10)` 消除跨平台尾數漂移。
- **因子與分數轉日預期報酬 (`mu_daily`)**：
  - 明確指定橫截面 Z-score（每交易日僅於有效標的計算，最小有效檔數 `>= 5`、標準差 `<= 1e-12` 該因子歸零不除以零、winsorize `[-3, +3]`）、`missing_policy: Literal["exclude", "reweight_available"]`（嚴禁靜默補零）、台股法人買賣超以 `20D split-normalized ADV (shares)` 正規化、協方差視窗凍結入 `StrategySpec`（預設 60 日）。
  - 轉換為 `mu_daily = clip(z_score * daily_vol_scale, -0.02, +0.02)`；基礎模型取 `(predicted_price - current_price) / current_price / horizon` 同樣 clip 至 `[-0.02, +0.02]`。

### Decision 4: 統一 Optimizer → Risk → Sizing → Execution & 單一權威出場狀態
- **ADMM 原生強制零權重（涵蓋全路徑）**：在 `backtest/turnover_optimizer.py::optimize_portfolio_weights_admm()` 新增 `forced_zero_tickers: set[str] | None = None`，於 Dykstra 投影約束**及所有早退 fallback 路徑**（empty / non-finite / insufficient history）一律鎖死 $w_i = 0$，並於回測摘要彙總 `solver_status` 計數。
- **權重轉股數、跳空縮量與零股賣出豁免**：
  - 決策當下以 `raw_close_{t-1}` 與 `available_cash * (1 - cash_buffer_bps/10000)` 計算目標股數（台股 `lot_size = 1000`、美股 `lot_size = 1`）。
  - 執行協調層在呼叫 `execute_open()` 後檢查 `notional + commission + tax <= cash`，若隔日開盤跳空導致現金不足則按 `lot_size` 向下重算縮量；若不足 1 單位回傳 `insufficient_cash_at_open`（不觸發 `paper.py` 現金不足例外）。
  - 賣單為「全數清倉」且持股低於 `lot_size`（例如拆股殘倉）時，明確豁免整張倍數檢查，避免永久卡在 `pending_mandatory_exit`。
- **保守 `adv_proxy` 與時間戳邊界**：
  - `execute_open()` 新增 `capacity_mode: Literal["strict_open_volume", "adv_proxy"] = "strict_open_volume"` 與 `adv_participation_rate: float = 0.0005`（驗證 `0 < rate <= 0.10`）；於 `adv_proxy` 模式採用 `available_at <= issued_at` 之最近 20 日 split 正規化股數**中位數**（最少 10 日、沿用重複日去歧義），並與 `RiskPolicy.max_adv_participation` 取較小值；`reject()` 基底預設即帶入 `capacity_basis`。
- **單一權威 Kill-Switch 與缺訊號保護**：
  - `ExitPolicy.kill_switch_drawdown`（非負小數）直接覆寫 `RiskPolicy.max_drawdown`。
  - 當日某持股無訊號（資料缺漏）**不視為 `alpha_decay` 排名跌出**（維持持有並記錄缺訊號警告）；`holding_sessions` 由 `entry_session` 與市場交易日曆冪等計算（停牌日不計入有效可交易出場日）；`peak_adj_close` 嚴格僅用 `t-1` 收盤更新。

### Decision 5: 正規化 DuckDB Schema & 崩潰恢復冪等 Rebalancer
新增表（皆受 `core/duckdb_lock.py` 保護、JSON 強制 `allow_nan=False`）：
- `backtest_runs`（含 `parent_run_id`、`sweep_id`、`fold_id`、`trial_id`、`report_tier`、`status`、`data_snapshot_sha256`、`code_version`、`cost_schedule_version`、4 項正交防作弊旗標、`trials_tested`、`capacity_basis`、`risk_free_basis`、`config_sha256`、`config_json`、`summary_json`、`equity_curve_json`、`trades_json`）與 `backtest_run_segments`。
- `paper_account_bindings`：`(account_id PK, market, currency, strategy_name, config_sha256, source_run_id, frozen_config_json, bound_at)`——每次讀取／調倉前以 canonical JSON 重算 `config_sha256`，不符即 fail-closed。
- `paper_position_risk_state`：`(account_id, ticker, entry_session, peak_adj_close, atr_value, pending_mandatory_exit, updated_at, PRIMARY KEY (account_id, ticker))`（`holding_sessions` 改由 `entry_session` + 市場交易日曆冪等計算，絕不用遞增計數器）。
- `paper_account_risk_state`：`(account_id PK, peak_equity, kill_switch_active, trigger_reason, triggered_at, cooldown_until_session, manual_reset_by, manual_reset_at, updated_at)`（以 `PaperLedger` `paper_equity_snapshots` 歷史高點為權威來源冪等同步）。
- `paper_rebalance_intents`：`(intent_id PK, account_id, decision_session, config_sha256, vintage_id, cost_schedule_version, planned_executions_json, status, created_at, completed_at, UNIQUE(account_id, decision_session))`——**`planned_executions_json` 同時凍結每筆之確定性 `order_id`、`risk_decision` 與預計 `fill`**；崩潰重跑直接復用凍結意圖補齊未提交訂單，再冪等覆寫風險狀態與 `mark_to_market`，不重算訂單或重複遞增計數器。

### Decision 6: API 路由、分頁與狀態碼順序對齊
- 掛載 `api/routes/paper.py` 於 `/api/v1`（`read_only=True`）：
  - `GET /api/v1/paper/accounts/{account_id}/summary`
  - `GET /api/v1/paper/accounts/{account_id}/trades?limit=50&offset=0`（`1 <= limit <= 200`, `offset >= 0`）
  - `GET /api/v1/paper/accounts/{account_id}/equity-curve`
  - `GET /api/v1/backtest/runs?market=&run_type=&limit=20&offset=0`（`1 <= limit <= 100`, `offset >= 0`，僅回傳摘要與 4 項防作弊旗標，不含 `equity_curve_json`/`trades_json`）
  - `GET /api/v1/backtest/runs/{run_id}`（驗證 `run_id` 正則 `^[a-zA-Z0-9_-]{1,64}$`，回傳完整四大證明與 `segments`）
- 狀態碼優先順序嚴格對齊 `api/routes/risk.py` 既有實作慣例：
  1. `429`：`default_limiter.check(request)` 速率限制優先
  2. `422`：`account_id`/`run_id` 格式或 `limit`/`offset` 範圍驗證失敗
  3. `401`：回測端點預設一律 Fail-Closed；帳戶端點凡未列於 `PUBLIC_PAPER_ACCOUNT_IDS` 白名單者一律經 `verify_watchlist_write_access()` Fail-Closed（不洩漏存在與否）
  4. `404`：帳戶、`run_id` 或表格尚未初始化（捕捉 `duckdb.CatalogException`）
  5. `503`：同時攔截 `DuckDBBusyError` 與唯讀連線鎖衝突之 `duckdb.IOException`（避免跌入 500）

### Decision 7: 唯讀「回測證明 & 模擬盤」前端分頁設計
- **架構**：沿用現有 Vue 3 + Chart.js 4.6.1 + 預編譯 Tailwind CSS（`scripts/build_css.sh`），新增獨立模組 `api/static/js/backtest-paper.js`（掛入 `index.html` importmap）與模板 `api/templates/partials/tab_backtest_paper.html`，於 `header.html` 桌面與手機底部導覽加入分頁入口，並於 `app.js` 補齊繁中／英文 i18n 鍵值。
- **視圖分區**：
  1. **回測證明區**：分頁 Run 清單選擇器 → 4 大證明 KPI 卡 + 4 顆正交防作弊燈號（含 `report_tier` 橫幅提示）+ Chart.js 淨值 vs 大盤折線圖 + 容量掃描表 + 多策略同台 PK 表（清楚標示 `pretraining_contaminated` 與 `signal_coverage_ratio`）。
  2. **模擬盤投組區**：`account_id` 輸入／選擇器（含公開白名單快捷）→ `SIMULATED` 徽章、現金／持倉市值／回撤／Kill-Switch 狀態卡、凍結 `config_sha256`、淨值曲線圖與分頁歷史交易表。
- **授權與降級**：使用者可透過分頁內建之本地 API Key 設定欄（存入 `sessionStorage`，絕不硬編碼於原始碼）帶入 `X-API-Key` 標頭；遇 `401`、`404`、空清單或 `503` 均顯示結構化狀態卡，零寫入或下單控制項。

---

## Risks / Trade-offs

- **[Risk] 免費來源無歷史已下市美股／台股名單** → **Mitigation**：誠實將報告標記為 `report_tier: "exploratory_survivorship_biased_replay"` 與 `no_survivorship_bias: false`；`backtest_daily_bars` 與回測引擎已預留下市日結算邏輯，未來接入商用無倖存者資料源（如 Polygon/Tiingo/Sharadar）即可無縫升格。
- **[Risk] SEC EDGAR API 有每秒請求速率限制（10 req/s 且需合規 User-Agent）** → **Mitigation**：`data/sec_edgar_pit.py` 強制設定合規 `User-Agent`、內建節流與本地 DuckDB 快取，回補離線批次執行，不於 API 查詢或回測期間發起即時網路請求。
- **[Risk] Walk-Forward + 網格掃描計算量大** → **Mitigation**：預計算 3～5 年因子面板與還原 ATR 矩陣一次，每組參數僅重播日頻調倉；CLI 離線執行不阻塞 FastAPI。
- **[Risk] 大型 `trades_json` 造成 API 延遲** → **Mitigation**：列表端點不查詢也不回傳 `trades_json` / `equity_curve_json`，並支援分頁上限控制。

---

## Migration Plan & Next-Phase Roadmap

1. **本次變更（Phase 1）**：包含後端雙軌 PIT 回補、防作弊回測證明引擎、多策略模擬盤與唯讀前端「回測證明 & 模擬盤」分頁；全數新增表與可選參數皆完全向後相容，回滾僅需移除新檔案、路由掛載與分頁模板。
2. **Phase 2（獨立變更）**：多使用者獨立帳號認證（`users` + JWT/Session 取代共用 `WATCHLIST_API_KEY`，讓不同使用者各自管理獨立自選股、回測與模擬帳戶）。
3. **Phase 3（獨立變更）**：視 Phase 1 真實回測與前瞻模擬盤結果，引入 Purged Walk-Forward `LightGBM` / `Ridge` 截面排序模型同台 PK。
