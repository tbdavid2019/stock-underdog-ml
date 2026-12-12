# Spec Delta: multi-sleeve-allocation

## Purpose

定義多策略 Alpha 袖套統一輸出契約、嚴格交易日索引結算邊界之滾動樣本外動態配權、模型污染隔離現金降級保護，以及可對帳之袖套歸因稽核規格。

## ADDED Requirements

### Requirement: Pluggable Multi-Sleeve Signal Contract and Backward-Compatible Hashing
系統 SHALL 透過統一 `SleeveSignalResult` 契約在 `StrategySpec(signal_source="multi_sleeve")` 執行多組獨立 Alpha 袖套並合成 `mu_daily`。`StrategySpec`、`AlphaSleeveSpec` 與 `RegimeAllocatorSpec` 均 MUST 提供顯式 `to_dict()`／`from_dict()`，省略預設選填欄位（`None`／`"none"`）以確保舊版單策略與 Plan 1 多袖套 `config_sha256` 跨版本位元一致。

#### Scenario: Multi-sleeve configuration runs factor and foundation sleeves together
- **WHEN** `StrategySpec` 設定 `signal_source="multi_sleeve"` 並同時啟用 `momentum`、`ma_pullback` 與 `moirai` 袖套
- **THEN** 系統依統一 `SleeveSignalResult` 計算各袖套分數與覆蓋率，加權合成 `mu_daily` 並寫入共同 `config_sha256`

#### Scenario: Legacy single-source and Plan 1 specs preserve golden config hashes
- **WHEN** 以舊版單策略 `StrategySpec` 或未啟用中性化之多袖套 `StrategySpec` 呼叫 `to_dict()` 與 `from_dict()` 往返驗算
- **THEN** 省略之預設鍵不出現於 canonical JSON，`config_sha256` 與升級前黃金雜湊完全一致

### Requirement: Strict Trading-Session Settlement Rolling OOS Sleeve Allocation
動態配權器 MUST 以 `MarketCalendar` 0-based 交易日索引界定結算邊界：歷史訊號 `s` 僅以 `decision_at(s)` 可見資料重建，報酬 `(adj_close(s+H) / adj_open(s+1)) - 1`（缺 `adj_open` 時採 `raw_open * adj_close / raw_close`，停牌缺值剔除不前向填補，下市套用 `delist_return`）僅在 `s + H <= t` 且 `decision_at(t)` PIT 可見時納入 RankIC 配權。

#### Scenario: Late revisions between signal date and decision date never contaminate OOS RankIC
- **WHEN** 在 `t` 日評估歷史訊號 `s`（`s + H <= t`）之樣本外 RankIC，而該訊號之基本面或預測於 `s` 與 `t` 之間被事後修訂
- **THEN** 配權器僅以 `decision_at(s)` 當時可見資料重建歷史分數，不混入 `s` 日之後的修訂資料

#### Scenario: Warmup period falls back deterministically to regime prior weights
- **WHEN** 已結算有效樣本數少於 `min_settled_sessions`（預設 `20`）
- **THEN** 配權器直接輸出 `w_prior(regime)` 並標記 `allocator_mode_active: "regime_prior_warmup"`，不產生 `NaN`

### Requirement: Contamination Isolation and Complete Feasible Simplex Cash Fallback
系統 SHALL 對所有基礎模型袖套強制查閱凍結雜湊之 `(model_name, model_revision) -> cutoff_date` 對照表並逐日檢查 `signal_date <= cutoff_date`（未知 revision 或截止日視為污染）；預設 `zero_and_reweight` 同時自當日配重與未來滾動 OOS 視窗剔除受污染觀測。若乾淨袖套數 `k == 0` 則曝險歸零；否則以 `target_sum = min(1.0, sum(max_w_i))`、`min_eff_i = min(min_w_i, target_sum / k)` 投影至可行單純形，餘額留現金。

#### Scenario: Contaminated sleeve drops out and infeasible caps scale exposure to cash
- **WHEN** 三袖套中有二個基礎模型於 `t` 日受污染歸零，僅存 1 個上限 `max_w = 0.6` 之乾淨袖套
- **THEN** 該乾淨袖套權重為 `0.6`、`effective_max_total_weight` 等比縮放為 `0.6`（餘額留現金），且降倉訊號觸發全持倉縮減並獨立揭露因停牌跌停無法賣出之 `unliquidated_halted_weight`

#### Scenario: Exploratory allow_with_flag forces run-level contamination disclosure
- **WHEN** 研究設定顯式啟用 `contaminated_sleeve_policy="allow_with_flag"` 且任一受污染袖套有非零權重
- **THEN** 系統強制標記 `no_pretraining_contamination: false` 並於 `backtest_run_segments` 切分污染與乾淨區段
