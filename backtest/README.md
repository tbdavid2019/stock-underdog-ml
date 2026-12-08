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
- `portfolio_backtest.py` - **多資產 PIT 投組回測引擎**：整合雙軌價格口徑（`raw_*` 撮合/帳本/現金股息單計 + `adj_*` 訊號/ATR/含息總報酬基準）、四重出場與強制零約束優化、Purged + Embargoed Walk-Forward、參數網格多重檢定校正（Bonferroni / BH-FDR）、多資金容量壓力掃描與基礎模型同台比較。
- `rebalance_core.py` - **共用調倉與風控執行核心**：投組回測與模擬盤共用同源 `plan_rebalance_session` 與 `execute_planned_rebalance`。
- `metrics.py` - **量化投組審核四大支柱**：Newey-West HAC CAPM Alpha、統一超額報酬口徑 Sharpe / Sortino / Circular Block Bootstrap 95% CI、非負回撤與 Calmar、多重檢定校正。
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

