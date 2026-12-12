# historical-trading-simulation Specification

## Purpose
以當時可取得的訊號逐日重播交易，納入可成交限制、手續費、稅與滑價，提供與預測準確率分開解讀的策略淨績效，並保留資料與設定以重現每次模擬。

## Requirements

### Requirement: Chronological walk-forward evaluation
系統 SHALL 依時間切分校準與測試區間，模型選擇、排名與權重只使用決策前可取得資料，依預測步長隔離重疊標籤；保存股票池、資料、模型版本與逐期選擇，揭露預訓練資料截止未知及現今股票池重播的限制。

#### Scenario: Future winner would improve historical trades
- **WHEN** 某模型在測試區間結束後才成為績效第一
- **THEN** 該模型不得因此回溯成為區間起點選用模型，報告列出逐期當時選擇

### Requirement: Executable fills and explicit costs
系統 SHALL 使用訊號可用後的下一可成交 session 開盤模擬買入，以設定持有期收盤退出；依市場、商品與生效日期套用費用、稅、最低費用、滑價及數量規則。停牌、缺行情、漲跌停或容量不足須保守拒絕或按明示規則遞延。

#### Scenario: Forecast from closing data
- **WHEN** 收盤後產生買入訊號
- **THEN** 模擬採其後可交易開盤，報告含毛報酬、逐筆成本、淨報酬與未成交原因

#### Scenario: Opening liquidity is insufficient
- **WHEN** 開盤下單量超過決策前已知的保守開盤容量
- **THEN** 僅按已宣告容量部分成交並取消剩餘量；缺可靠容量資料則拒單，當日全天成交量不得回填當時容量

### Requirement: Reproducible performance report
系統 SHALL 保存不可變 run ID、設定與資料快照，輸出淨值曲線、淨報酬、最大回撤、Sharpe、成交數、勝率、換手率、曝險與同幣別基準；資料不足的統計須標示 unavailable。

#### Scenario: Identical replay
- **WHEN** 使用相同快照、模型輸出與設定重播
- **THEN** 逐筆成交、現金與績效相同，且可識別每筆交易所依據預測與風控結果

### Requirement: Deterministic Statistical Validation and Zero-Variance Guard
系統必須（SHALL）提供與單筆撮合解耦之純函式統計顯著性檢定模組，以固定隨機種子（`random_seed`）對日報酬序列（`T >= 30`）執行對數報酬 Rademacher 符號翻轉檢定（`p_value_return`）與 Circular Block Bootstrap 年化 Sharpe 95% 信賴區間，並對已實現交易報酬序列（`M >= 10`）執行順序置換最大回撤檢定（`p_value_max_drawdown`）；當樣本標準差 `<= 1e-12` 或樣本不足時，必須（MUST）提前回傳 `degenerate_zero_variance` 或 `insufficient_samples` 且通過 `allow_nan=False`。

#### Scenario: Identical seed yields bit-identical p-values and confidence intervals
- **WHEN** 對同一組日報酬與交易損益序列以相同 `random_seed` 連續執行兩次統計檢定
- **THEN** 兩次輸出之 `p_value_return`、`p_value_max_drawdown`、`sharpe_ci_low` 與 `sharpe_ci_high` 完全一致，且隨機零均值雜訊路徑不會被系統性誤判為 `p < 0.05`

#### Scenario: Constant or all-zero return series avoids division by zero and NaN
- **WHEN** 傳入全零報酬序列或每筆報酬完全相同之零變異序列
- **THEN** 檢定模組不發生除以零或產生 `NaN`，回傳 `status: "degenerate_zero_variance"`、`p_value_return: 1.0` 與 `is_statistically_significant: false`

#### Scenario: Minimum sample guard prevents misleading significance claims
- **WHEN** 已完成交易筆數少於 10 筆或有效日報酬序列少於 30 個交易日
- **THEN** 對應檢定區塊回傳 `status: "insufficient_samples"`，將 `is_statistically_significant` 設為 `false` 且不填寫虛假 `p-value`

### Requirement: Dual-Track Append-Only Multi-Market PIT Historical Store
系統 SHALL 支援台股（TWD，預設含息總報酬基準 `0050.TW`；若選用價格指數 `^TWII` 須標記 `price_return_index`）與美股（USD，含息總報酬基準 `SPY`）至少 3 至 5 年之歷史資料回補至 append-only 版本化表（主鍵含 `vintage_id`，同鍵不同內容 fail-closed 禁止靜默覆寫）。兩條價格口徑嚴格分工：（1）`tradable_*`（未還原 OHLC 與統一以股計之 `volume_shares`）專供開盤撮合、整張定價、稅費與帳本估值；（2）`adj_factor`／`total_return_*` 專供訊號因子、ATR 與基準總報酬計算（基準強制採用總報酬口徑以避免股息墊高 Alpha），公司行動僅於帳本計入一次禁止雙計。單次回測限單一市場單一幣別。

#### Scenario: Unadjusted execution and total-return factor series never double-count dividends
- **WHEN** 持股於回測期間發生除息或股票分割事件
- **THEN** 撮合與帳本股數／現金按未還原價與公司行動事件調整一次，訊號因子與 ATR 按調整因子序列計算不產生假停損，且基準採含息總報酬對齊

#### Scenario: Missing delisted universe restricts report tier honestly
- **WHEN** 回測使用免費現存股票名單而無歷史成分股起迄區間與下市標的報酬
- **THEN** 報告分級標記為 `report_tier: "exploratory_survivorship_biased_replay"`、`no_survivorship_bias: false` 並揭露 `universe_snapshot_date`；若輸入含下市日與 `delist_return`，於下市日以「前一日未還原收盤 × `(1 + delist_return)`」結算現金殘倉

#### Scenario: Benchmark missing discloses unavailable Alpha without NaN
- **WHEN** 回測區間內同幣別基準行情缺漏或重疊交易 session 少於 30 日
- **THEN** 系統仍輸出策略淨值曲線與風險指標，並將 `benchmark_return`、`excess_return`、`capm_alpha_annualized`、`beta`、`alpha_t_stat_hac`、`alpha_p_value_hac` 與 `information_ratio` 設為 `null` 且揭露 `benchmark_unavailable`，無 `NaN`

### Requirement: Free PIT Macro Covariates and SEC/MOPS Filing Signals
系統 SHALL 支援接入官方免費 Point-in-Time 外部訊號：（a）總經協變量（`UST_2Y`、`UST_10Y`、`UST_10Y_2Y`、`EFFR`、`BROAD_USD`、`USD_TWD`、`VIX`、`HYG_IEF_PRICE_RATIO` 總報酬價格比代理與大宗物資 ETF 代理）作為 Regime 曝險開關與無風險利率來源（百分比年率轉日小數必須執行 `percent / 100 / 252`）；（b）專屬 append-only PIT 表保存美股 `SEC EDGAR`（XBRL 財報與 `8-K` 重大公告，附 `revision` 與 `ingested_at`）與台股 `MOPS`（月營收公告次日開盤前可用、明文重訊條款白名單），嚴禁於回測查詢期間發起即時網路請求。

#### Scenario: Backfilled historical PIT rows obey dual-mode timestamp contract
- **WHEN** 今日離線回補 3 至 5 年之行情、總經、SEC 或 MOPS 歷史資料
- **THEN** 於「歷史回放模式（鎖定 `vintage_id`）」中，凡 `available_at <= decision_at` 之歷史版本可見；於「即時模擬／前瞻稽核模式」中，強制同時滿足 `available_at <= decision_at AND ingested_at <= decision_at`，且無時區（naive）時間戳一律 fail-closed 拒絕

### Requirement: Strict Timestamp Signal Engine and Fair Model Arena
系統 SHALL 提供具確定性 canonical JSON 雜湊（`config_sha256`）之參數化策略規格，支援動態量化因子（逐日橫截面 Z-score winsorize `[-3, 3]`、缺值不補零、台股籌碼以 20 日均量股數正規化、SEC/MOPS 基本面與黑天鵝濾網、總經 Regime 開關）與時序基礎模型（僅讀取具時區 `issued_at`/`created_at` 之不可變 `forecast_records`，排除無時間戳舊 `predictions`）同台公平比較，強制揭露各策略之共同評估區間、`signal_coverage_ratio` 與四項獨立防作弊旗標。

#### Scenario: Retroactive forecast or unopened foreign close is rejected
- **WHEN** 預測記錄之 `created_at > decision_at`、時間戳缺時區，或美股前一日收盤時間在台北決策時點尚未到達
- **THEN** 該筆資料被嚴格排除，竄改決策時點之後的行情或事後回填預測均不改變當下訊號與成交

#### Scenario: Arena comparison separates contaminated and clean segments transparently
- **WHEN** 對動態因子策略與時序基礎模型執行同台比較
- **THEN** 報告並列各策略之共同區間與各自覆蓋率 `signal_coverage_ratio`，並將基礎模型受預訓練污染區段與純淨區段分開呈列，禁止污染段計入純淨 OOS 勝者排名

### Requirement: Orthogonal Anti-Cheating Guards and Model Cutoff Segmentation
系統 MUST 以四個正交布林旗標稽核每次回測：`no_pretraining_contamination`、`no_oos_parameter_selection`、`no_survivorship_bias`、`no_lookahead_verified`。時序基礎模型必須凍結版本、權重識別與 `model_weight_cutoff_date`，測試訊號日 `<= cutoff` 或截止日未知之區段於 `backtest_run_segments` 標記 `pretraining_contaminated: true`。

#### Scenario: Foundation model spanning cutoff produces segmented contamination audit
- **WHEN** 預訓練截止日為 `2025-06-30` 之基礎模型於 `2024-01-01` 至 `2026-06-30` 回測
- **THEN** 系統輸出 `<= 2025-06-30`（`pretraining_contaminated: true`）與 `> 2025-06-30`（`pretraining_contaminated: false`）兩段獨立區段報告

### Requirement: Purged Embargoed Walk-Forward and Multiple Testing Correction
系統 SHALL 支援 Purged + Embargoed Walk-Forward（`purge_sessions >= max(horizon, max_holding_days)`、自下一 fold 訓練期扣除 `embargo_sessions`、OOS fold 下限 `>= 30` sessions 預設 `60`、每 fold 重置本金、僅依 IS 唯一規則選參、禁止無聲拼接不連續淨值），並對網格掃描持久化 `sweep_id`、`trials_tested`、median/IQR 與同 `sweep_id` 家族 Bonferroni / BH-FDR 校正（雙尾 HAC Alpha p-value 與單尾 Rademacher p-value 分開校正）。

#### Scenario: Purged and embargoed walk-forward excludes embargo indices from subsequent train fold
- **WHEN** 以 `purge_sessions` 與 `embargo_sessions` 切分多組 Walk-Forward fold
- **THEN** 每個 fold 皆輸出 `train`、`purged`、`test` 與 `embargo` 索引，下一 fold 之 `train` 不包含前一 fold 之 `embargo` 重疊區間，且輸出分家族校正之多重檢定 p-value 與 median/IQR

### Requirement: Statistically Robust Four-Pillar Proof Metrics
系統 SHALL 對非有限輸入（`NaN`/`Infinity`/`Null`）fail-closed 並輸出嚴格 JSON（`allow_nan=False`）之指標：OLS CAPM 年化 Alpha（`252` session 慣例）含 Newey-West HAC（`L < N - 2`）與 IR；口徑一致超額報酬 Sharpe/Sortino（MAR=`r_f`、零下行守衛）、Bootstrap 95% CI（`block_length >= max(ceil(N^(1/3)), max_holding_days)`）與單尾 Rademacher 檢定（保留 `p_value_return` 別名）；非負 MDD/Calmar（`< 252` 日或零回撤回 `null`）、交易日水下天數（含右設限標記）與年／月報酬矩陣。

#### Scenario: Autocorrelated daily returns use bounded Newey-West HAC and aligned excess Sharpe CI
- **WHEN** 多日持有策略存在正序列相關日報酬並對比高相關基準進行 CAPM 與統計檢定
- **THEN** 系統以 `L < N - 2` 之 Newey-West HAC 計算雙尾 `alpha_t_stat_hac`/`alpha_p_value_hac`，且 Sharpe 與 Bootstrap 95% CI 採用完全一致之無風險利率超額報酬序列

### Requirement: Honest Multi-Capital Capacity Sweep
系統 SHALL 支援對同一策略以多組初始本金執行容量壓力掃描，輸出各規模之淨報酬、Alpha、Sharpe、MDD、`avg_cash_weight`、訂單數與名目金額雙口徑受限比例及含嘗試單之滑價統計，禁止預設假設 Sharpe 單調下降。

#### Scenario: Multi-capital capacity sweep reports cash idle weight and dual-basis constraints
- **WHEN** 對同一策略以多組本金（如 `1M`, `10M`, `50M`, `100M`）執行容量掃描
- **THEN** 系統輸出各規模之淨報酬、Alpha、Sharpe、`avg_cash_weight`、訂單與名目受限比例及滑價統計，不假設 Sharpe 必然單調下降

### Requirement: Unified Four-Layer Exit, Forced-Zero Optimization and Deterministic Sizing
系統 SHALL 在每日調倉前評估四重出場（持有 session 到期、排名跌出但缺訊號不誤判跌出、以 `t-1` 還原價最高收盤與 Wilder ATR 計算移動停損、單一權威 `kill_switch_drawdown`）與 SEC 8-K／MOPS 黑天鵝硬出場。

觸發單股出場之標的 MUST 作為原生硬零約束傳入權重優化器（涵蓋所有早退 fallback 路徑）；未成交強制出場單於次日開盤自動重排。買單股數以 `t-1` 未還原收盤價、現金緩衝與整張無條件捨去計算，開盤跳空現金不足時於執行協調層按整張縮量或以 `insufficient_cash_at_open` 拒單；拆股或公司行動產生之台股零股殘倉於「清倉賣出」時豁免整張倍數限制，不永久卡單。

#### Scenario: Forced-zero holds across ADMM fallback paths and odd-lot exits are not stuck
- **WHEN** 優化器遇歷史不足早退，或持股因拆股產生不足一張之台股殘倉並觸發強制出場
- **THEN** 強制零權重標的於早退路徑仍維持 `0.0`，且清倉賣單豁免整張限制順利送出，同時報告揭露 `solver_status`

### Requirement: Declared Conservative ADV Proxy Capacity Mode
缺乏開盤量（`open_volume_shares`）時，系統 SHALL 允許呼叫端明確啟用 `adv_proxy` 模式：以 `available_at <= decision_at` 且經 split-ratio 正規化至決策時點股本單位之最近 20 個交易日成交量**中位數**（至少 10 筆有效樣本、沿用重複日去歧義）乘以保守參與率（預設 `0.0005`，驗證 `0 < rate <= 0.10`，並與風控參與率取較小值）估計開盤容量；所有成交與拒單（含早期拒單）均強制輸出 `capacity_basis`；預設嚴格模式缺開盤量仍回傳 `capacity_unavailable`。

#### Scenario: ADV proxy uses split-normalized pre-decision median share volume
- **WHEN** 回測明確啟用 `adv_proxy` 且期間包含爆量日或股票分割
- **THEN** 系統以嚴格早於 `decision_at` 之 split 正規化股數中位數乘以保守參與率計算容量，所有成交與拒單均標記 `capacity_basis: "adv_proxy"`
