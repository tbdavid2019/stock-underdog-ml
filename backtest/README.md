# 回測系統

驗證**下一交易日預測**準確度的自動化系統。

📖 **返回主文檔**: [../README.md](../README.md)

---

## 📊 回測原理

### 預測與驗證流程

```
1/8 (三) 執行 main.py
   ↓
   預測 1/9 (四) 的收盤價
   記錄：current_price=100, predicted_price=105
   ↓
1/9 (四) 市場收盤
   ↓
1/9 (四) 晚上執行 backtest.py
   ↓
   抓取 1/9 實際收盤價 = 103
   計算誤差：(105-103)/103 = 1.94%
   更新資料庫
```

### 自動處理假日

系統使用 yfinance 自動判斷下一個交易日：
- ✅ 週末自動跳過
- ✅ 國定假日自動跳過
- ✅ 台股/美股假日自動區分

**範例：**
```
1/10 (五) 預測 → 下一交易日 = 1/13 (一)
1/19 (日，春節) 預測 → 下一交易日 = 1/29 (三)
```

---

## 📁 檔案說明

### SQL Schema
- `supabase_migration_safe.sql` - 安全的 schema 升級（已有資料庫時用）
- `supabase_schema_backtest.sql` - 完整 schema（舊版，已整合到主 schema）

### Python Scripts
- `backtest.py` - **主要回測腳本**，下載實際價格並計算準確度
- `analyze_backtest.py` - 分析回測結果，產生模型表現報告
- `risk_xray.py` - **組合風險 X 光 (Wave 2)**：純收盤價矩陣計算，支援雙口徑波動率（全組合含現金稀釋 vs 風險槽正規化）、支援負對沖（`PCV < 0`）之歐拉波動貢獻拆解、階梯式 95%/99% VaR/CVaR 與除權息異常跳空守衛。
- `statistical_validation.py` - **統計顯著性檢定 (Wave 2)**：Rademacher 符號翻轉檢定（`p_value_return`）、交易順序置換最大回撤檢定（`p_value_max_drawdown`）、Circular Block Bootstrap 年化 Sharpe 95% 信賴區間與零變異守衛。
- `turnover_optimizer.py` - **非對稱換手率優化器 (Wave 2)**：純 NumPy ADMM 算法，支援台股賣方 0.3% 證交稅（`gamma_sell > gamma_buy`）、Dykstra 凸多面體約束投影與確定性可行裁剪。
- `portfolio_backtest.py` - **多資產 PIT 投組回測引擎**：整合雙軌價格口徑（`raw_*` 撮合/帳本/現金股息單計 + `adj_*` 訊號/ATR/含息總報酬基準）、四重出場與強制零約束優化、Purged + Embargoed Walk-Forward、參數網格多重檢定校正（Bonferroni / BH-FDR）、多資金容量壓力掃描、基礎模型同台比較與 Multi-Sleeve 歸因／分 Regime 統計。
- `regime_allocator.py` - **Multi-Sleeve 與 PIT Regime 動態配置器**：實作 `AlphaSleeveSpec`、`RegimeAllocatorSpec`、`classify_pit_regime()`（五層 fail-safe 優先序）、`allocate_sleeve_weights()`（`s + H <= t` 結算邊界、RankIC Softmax 與單純形盒約束投影）及 `compute_regime_performance_breakdown()`。
- `rebalance_core.py` - **共用調倉與風控執行核心**：投組回測與模擬盤共用同源 `plan_rebalance_session` 與 `execute_planned_rebalance`。
- `factor_lab.py` - **PIT 橫截面因子研究引擎 (`Factor Lab`)**：實作 `open(t+1) -> close(t+H)` 前瞻報酬（含 `adj_open` 推導與 `delist_return` 下市結算）、平均秩 RankIC / Pearson IC、嚴格樣本門檻 HAC、跨家族不重複計數 BH-FDR、Jegadeesh-Titman `1/h` 重疊分層 Quintile、分市況 `ic_by_regime`、`rolling_60d_decay_windows`、多因子共線性與兩階段產業／Beta 殘差中性化。
- `metrics.py` - **量化投組審核四大支柱**：Newey-West HAC CAPM Alpha、單樣本均值 HAC（`compute_mean_hac_tstat`）、統一超額報酬口徑 Sharpe / Sortino / Circular Block Bootstrap 95% CI、非負回撤與 Calmar、多重檢定校正。
- `run_backtest.sh` - 自動化執行腳本（用於 cron）

---

## 🚀 使用方式

### 手動執行

```bash
cd /home/ec2-user/stock-underdog-ml
source myenv/bin/activate
python backtest/backtest.py
```

### 自動化（推薦）

```bash
# 編輯 crontab
crontab -e

# 每天早上 9 點執行（市場開盤後）
0 9 * * * /home/ec2-user/stock-underdog-ml/backtest/run_backtest.sh
```

### 查看分析結果

```bash
python backtest/analyze_backtest.py
```

---

## 📈 關鍵指標

### 1. 方向準確度（最重要）

預測漲跌方向的正確率：
- **>60%** - 優秀
- **50-60%** - 及格
- **<50%** - 需要改進

### 2. 平均絕對誤差

預測價格與實際價格的平均誤差：
- **<5%** - 非常準確
- **5-10%** - 可接受
- **>10%** - 需要優化

### 3. 誤差分布

- **誤差 ≤5%** - 高精度預測比例
- **誤差 ≤10%** - 中等精度預測比例

---

## 💾 資料庫查詢

### 查看模型整體表現

```sql
SELECT * FROM model_performance;
```

### 查看最近預測準確度

```sql
SELECT 
    ticker, 
    model_name,
    TO_CHAR(timestamp, 'YYYY-MM-DD') as pred_date,
    current_price,
    predicted_price,
    actual_price,
    percentage_error,
    CASE WHEN accuracy = 1.0 THEN '✅' ELSE '❌' END as direction
FROM predictions
WHERE actual_price IS NOT NULL
ORDER BY timestamp DESC
LIMIT 20;
```

### 查看待驗證預測

```sql
SELECT * FROM predictions_to_verify LIMIT 10;
```

---

## 🔧 進階設定

### 修改驗證頻率

編輯 `backtest.py` 第 65 行：
```python
max_search_days = 10  # 最多搜尋 10 天找下一交易日
```

### 過濾異常值

編輯 `analyze_backtest.py` 第 21 行：
```python
df = df[abs(df['percentage_error']) < 200]  # 過濾誤差 >200% 的異常值
```

---

## 📊 輸出範例

```
=== Next-Day Backtesting ===

1. Fetching predictions to verify...
Found 150 predictions without actual prices

2. Downloading next-day actual prices for 50 unique tickers...
  ✅ 2330.TW: Pred 1720.00, Actual 1715.00, Error 0.29%
  ✅ AAPL: Pred 195.00, Actual 196.50, Error -0.76%
  ❌ TSLA: Pred 250.00, Actual 240.00, Error 4.17%

✅ Updated 148 predictions
⏭️ Skipped 2 predictions (no next trading day data yet)

3. Model Performance Summary:

LSTM:
  Direction Accuracy: 58.5%
  Avg Absolute Error: 3.24%
  Total Verified: 148
```

---

## 🛡️ 多資產 PIT 投組回測引擎 (`portfolio_backtest.py`)

`backtest/portfolio_backtest.py` 與 `scripts/run_portfolio_backtest.py` 提供嚴格防作弊之日頻投組歷史回測與統計審核證明，與模擬盤共用 `backtest/rebalance_core.py` 同源撮合與風控合約。

### CLI 執行方式

```bash
# 單次回測 (TW 市場，使用保守 adv_proxy 容量模型)
python scripts/run_portfolio_backtest.py \
  --mode single --market TW --start 2024-01-02 --end 2026-06-30 \
  --cash 1000000 --benchmark 0050.TW --capacity-mode adv_proxy \
  --tickers 2330.TW 2317.TW 2454.TW 2308.TW 2881.TW

# Purged + Embargoed Walk-Forward (OOS fold >= 30, purge >= max(horizon, max_holding_days))
python scripts/run_portfolio_backtest.py \
  --mode walk_forward --market US --start 2022-01-03 --end 2026-06-30 \
  --cash 1000000 --benchmark SPY --capacity-mode adv_proxy \
  --calibration-sessions 120 --test-sessions 60 --embargo-sessions 5 \
  --tickers AAPL MSFT NVDA AMZN GOOGL META

# 參數穩定度網格掃描 / 多資金容量掃描 / 基礎模型同台比較
python scripts/run_portfolio_backtest.py --mode grid_sweep --market TW --start 2024-01-02 --end 2026-06-30 --tickers 2330.TW 2317.TW 2454.TW 2308.TW 2881.TW
python scripts/run_portfolio_backtest.py --mode capacity_sweep --market US --start 2024-01-02 --end 2026-06-30 --tickers AAPL MSFT NVDA AMZN GOOGL
python scripts/run_portfolio_backtest.py --mode arena_compare --market US --start 2024-01-02 --end 2026-06-30 --model-name moirai --model-cutoff 2025-06-30 --tickers AAPL MSFT NVDA AMZN GOOGL
```

### 防作弊與誠實揭露設計

1. **雙軌價格與公司行動單計**：撮合與帳本淨值一律使用未還原 `raw_open` / `raw_close`，除息現金與拆股僅於除權息日調整一次；訊號因子、Wilder ATR、與基準總報酬則採用 `adj_close` / `adj_factor`，嚴禁混用導致股息雙計或假停損。
2. **四項正交防作弊旗標**：
   - `no_pretraining_contamination`：基礎模型若測試訊號日 `<= model_weight_cutoff_date` 或截止日未知，於 `backtest_run_segments` 切分為 `pre_cutoff_contaminated` 與 `post_cutoff_clean` 兩段統計，且污染區段嚴禁列為純淨 OOS 冠軍。
   - `no_oos_parameter_selection`：Walk-Forward 僅於 IS 區間選參，OOS fold 獨立以初始現金與零持倉執行，禁止無聲拼接不連續淨值。
   - `no_survivorship_bias`：免費現存名單回測預設為 `false`，報告誠實標記為 `report_tier: "exploratory_survivorship_biased_replay"` 並揭露 `universe_snapshot_date`；若輸入含 `delisted_date` 與 `delist_return`，於下市日以 `last_raw_close * (1 + delist_return)` 現金結算殘倉。
   - `no_lookahead_verified`：所有行情、總經利率（`percent / 100 / 252`）、SEC EDGAR / MOPS 與 `forecast_records` 皆嚴格限制 `<= decision_at(t-1)`。
3. **嚴格 JSON 與確定性雜湊**：所有寫入 `backtest_runs` / `backtest_run_segments` 之資料皆通過 `allow_nan=False` 驗證，並持久化 `config_sha256` 與 `data_snapshot_sha256` 以確保位元級可重現性。

---

## 🧩 Multi-Sleeve 與 PIT Regime 動態配置器 (`regime_allocator.py`)

`backtest/regime_allocator.py`、`backtest/signal_engine.py`（`signal_source="multi_sleeve"`）、`backtest/portfolio_backtest.py` 與 `backtest/paper_rebalancer.py` 提供多策略 Alpha 袖套整合與無前視市場 Regime 動態配權閉環。

### CLI 執行範例

```bash
# 使用 --sleeves-json 與 --regime-config-json 執行多袖套回測（支援內嵌 JSON 或 @path/to/file.json）
python scripts/run_portfolio_backtest.py \
  --mode single --market US --start 2024-01-02 --end 2026-06-30 \
  --cash 1000000 --benchmark SPY --capacity-mode adv_proxy \
  --tickers AAPL MSFT NVDA AMZN GOOGL \
  --sleeves-json '[{"sleeve_id":"mom_20","sleeve_type":"momentum","base_weight":0.4,"eval_horizon":5},{"sleeve_id":"pb_20","sleeve_type":"ma_pullback","base_weight":0.35,"eval_horizon":5},{"sleeve_id":"lv_20","sleeve_type":"low_vol","base_weight":0.25,"eval_horizon":5}]' \
  --regime-config-json '{"mode":"regime_ic_hybrid","rolling_window_sessions":60,"min_settled_sessions":20,"weight_smoothing_alpha":0.30}'
```

傳入 `--sleeves-json` 或 `--regime-config-json` 時，CLI 會自動將 `--signal-source` 設為 `multi_sleeve`；於該模式下，`regime_allocator` 取代舊版 `use_macro_regime_gate` 規則以避免重複降倉。

### PIT Regime 判定優先序與交易日結算邊界

1. **嚴格 PIT 總經與基準過濾 (`classify_pit_regime`)**：僅採納具明確時區且 `available_at <= decision_at`（`live_pit` 另須 `ingested_at <= decision_at`）之觀測值，並依下列 fail-safe 優先序決定市場 Regime 與總曝險上限（`exposure_cap`）：
   - `credit_stress`（預設曝險 `0.35`）：`HYG_IEF_PRICE_RATIO < MA(hyg_ief_ma_window)` 且 `VIX >= vix_credit_threshold`
   - `high_vol_stress`（預設曝險 `0.50`）：`VIX >= vix_stress_threshold`
   - `insufficient_macro_data`（預設曝險 `0.50`）：`VIX`、`HYG_IEF_PRICE_RATIO` MA 或基準指數 MA 任一缺值時立即降級，絕不靜默放寬曝險
   - `choppy_neutral`（預設曝險 `0.75`）：基準 `adj_close < MA(benchmark_ma_window)` 或 `UST_10Y_2Y < 0`
   - `bull_low_vol`（預設曝險 `1.00`）：所有必要總經與趨勢指標完整且健康
   - 當總曝險上限下降（含 `0.0` 清倉）時，調倉核心會跨**全部持倉**（包含非調倉日與協方差宇宙外持倉）執行減倉或清倉，並於停牌／漲跌停鎖死時揭露 `unliquidated_halted_weight`。
2. **交易日索引結算邊界 (`s + H <= t`)**：在 0-based 交易日索引下，歷史決策日 `s`（於 `s` 日收盤後決策、於 `s + 1` 開盤進場）之 `eval_horizon = H` 袖套訊號，必須滿足 `s + H <= t`（已於 `t` 日前完成結算）方可納入滾動樣本外 Spearman RankIC 與 EMA 權重更新；模擬盤透過 `paper_sleeve_signal_history` 與 `paper_allocator_state`（含 `last_decision_session` 守衛）確保同日重試不重複套用 EMA。
3. **袖套歸因與分 Regime 績效 (`sleeve_attribution` / `by_regime`)**：
   - 輸出 `gross_return`、`cost_drag`、`net_return`（`gross_return - cost_drag == net_return`）、`cost_breakdown`、`top_bottom_tickers`（`top_5` / `bottom_5`）與 `sleeve_contributions`（滿足 `sum(sleeve_contributions) + interaction_and_cost_residual == net_return`）。
   - `by_regime` 嚴格以 `t - 1` 決策日判定之 `regime(t-1)` 對齊 `t` 日報酬，採同 Regime 連續段落內（within-episode）最大回撤；樣本數 `N < 20`（或報酬標準差為零）時，`annualized_return` 與 `excess_sharpe` 一律回傳 `null` 並標註 `insufficient_samples`（或 `zero_variance`）。

---

## 🧪 PIT 橫截面因子研究引擎 (`factor_lab.py` & `scripts/run_factor_lab.py`)

`backtest/factor_lab.py` 與 `scripts/run_factor_lab.py` 提供完全離線、嚴格 Point-in-Time (PIT) 的橫截面因子研究與統計檢驗管線，並將完整診斷報告寫入 DuckDB `factor_research_runs`。

### CLI 執行方式 (`scripts/run_factor_lab.py`)

```bash
# 離線 PIT 因子評測（replay_vintage_id 模式，Beta 中性化並持久化至 DuckDB）
python scripts/run_factor_lab.py \
  --market TW --start 2024-03-01 --end 2026-06-30 \
  --tickers 2330.TW 2317.TW 2454.TW 2308.TW 2881.TW 2882.TW \
  --benchmark 0050.TW \
  --factors momentum,ma_pullback,low_vol,institutional_flow,fundamental_pit \
  --horizons 1,5,10,20 \
  --neutralization beta \
  --research-family-id tw_core_alphas \
  --pit-mode replay_vintage_id --vintage-id v20260630 \
  --output /tmp/factor_lab_report.json

# 啟用產業 + Beta 雙因子中性化（dry-run 不寫入 DuckDB）
python scripts/run_factor_lab.py \
  --market US --start 2024-03-01 --end 2026-06-30 \
  --tickers AAPL MSFT NVDA AMZN GOOGL META JPM XOM \
  --benchmark SPY --factors momentum,ma_pullback,low_vol \
  --horizons 5,20 --neutralization sector_beta \
  --sector-map-json @sectors_us.json \
  --research-family-id us_core_alphas \
  --pit-mode live_pit --no-persist
```

### 核心方法論與防作弊設計

1. **前瞻報酬與 Jegadeesh-Titman `1/h` 重疊分層 (`_compute_jt_quintile_and_turnover`)**：
   - 以 0-based 交易日索引計算 `open(t+1) -> close(t+H)` 還原總報酬（優先採 `adj_open > 0`，缺漏則推導為 `raw_open * (adj_close / raw_close)`；停牌缺值不前向填補，計入 `forward_drop_rate`；下市標的依 `delist_return` 結算）。
   - 對 `h > 1` 採 Jegadeesh-Titman `1/h` 重疊 tranche 每日 mark-to-market 報酬複利，避免多日重疊視窗虛增 `~h` 倍年化報酬；當截面有效標的數 `< 2 * n_quantiles` 時自動降階並於報表揭露 `quantile_granularity`。
   - 同步輸出滯後 `1/5/10/20` 日排序自我相關半衰期、頂層分組換手率及多因子橫截面相關矩陣（標記 `|corr| >= 0.7` 冗餘因子對）。
2. **嚴格樣本門檻 HAC 與跨家族 BH-FDR (`compute_mean_hac_tstat` / `research_family_id`)**：
   - 針對前瞻步長 `H`，設 `max_lag = max(H - 1, int(4 * (N / 100)^(2/9)))`，並強制 **`N >= max(30, max_lag + 3)`**；不足時回傳 `status: "insufficient_samples"`、`t_stat: null`、`p_value: null` 與 `is_statistically_significant: false`。
   - DuckDB `factor_research_runs.run_pvalues_json` **僅儲存單次執行本身的原始 p-value 清單**；同一 `research_family_id` 再次執行時，CLI 透過 `DuckDBManager.get_family_run_pvalues()` 彙整歷史列即時重算全家族 Bonferroni 與 BH-FDR，遞增 `family_correction_version` 與 `family_trials_tested` 而不重複計數。
3. **分市況條件 IC 與失靈區間偵測 (`ic_by_regime` / `rolling_60d_decay_windows`)**：
   - 提供已填入觀測值之 `CovariateStore` 時，依決策日 `regime(t)` 統計 `summary["ic_by_regime"]`（`mean_rank_ic` 需 `N >= max(10, H)`、`ic_ir` 需 `N >= 20` 且標準差 `> 1e-12`，並揭露 `effective_independent_obs = round(N / H, 2)` 與 `overlapping_small_sample`）；未提供總經資料時誠實標記 `regime_diagnostics_status: "unavailable"`，不假造 `insufficient_macro_data`。
   - `decay_stats["rolling_60d_decay_windows"]` 偵測 `min_periods=60` 滾動 RankIC 連續 `>= 20` 交易日 `<= 0` 之失靈起迄日與主導市況。
4. **兩階段產業／Beta 殘差中性化 (`estimate_rolling_market_beta` / `neutralize_factor_cross_section`)**：
   - 滾動市場 Beta 嚴格僅使用 `< decision_session` 之重疊還原報酬（60 日視窗、至少 30 日重疊且基準變異數 `> 1e-12`）。
   - 支援 `none | sector | beta | sector_beta`：先執行硬排除（黑天鵝、停牌、非有限值與啟用 Beta 中性化時缺 Beta 之標的），再進行預 winsorize（`[-3, 3]`）、將樣本數 `< 2` 之孤立產業併入 `"_OTHER_"`、`np.linalg.lstsq(..., rcond=1e-8)` 殘差化與線性 Z-score，並以 `<= 1e-6` 正交性驗證 fail-closed；若採靜態產業快照（`current_static_snapshot`），強制標記 `no_lookahead_verified: false`、`no_oos_parameter_selection: false` 與 `no_survivorship_bias: false`。

---

## ❓ 常見問題

### Q: 為什麼有些預測沒有被驗證？

A: 可能原因：
1. 預測日期太近，下一交易日還沒到
2. 股票停牌或下市
3. 資料下載失敗

### Q: 方向準確度只有 55%，正常嗎？

A: 
- 55% 略高於隨機（50%），但還有改進空間
- 建議調整模型參數或增加特徵
- 參考 [../README.md](../README.md) 的模型優化章節

### Q: 可以改成預測 3 天後嗎？

A: 可以，修改 `models/lstm.py` 的 `predict_next_day()` 函數，
   但預測期間越長，準確度通常越低。

---

## 🔗 相關文檔

- [主要 README](../README.md) - 專案總覽
- [專案指南](../README.md) - 詳細安裝與使用說明
- [環境變數範本](../.env.example) - 設定參考

---

**💡 提示**: 建議每週檢視一次回測結果，持續優化模型參數。

