# Spec Delta: pit-alpha-library

## Purpose

定義台股主力分點、跨市場產業價值鏈動能擴散與多模型預測共識三大領域 Alpha 模組的嚴格 PIT 存取介面、防污染隔離與誠實版本揭露合約。

## ADDED Requirements

### Requirement: Unified Offline Alpha Adapter Contract and Full Disclosure Propagation
系統 SHALL 使所有領域 Alpha 模組實作 Plan 1 之統一 `SleeveSignalResult` 介面，供 `signal_engine.py` 與 `factor_lab.py` 離線呼叫（零即時網路請求），並將 `provenance_digest`、`source_tiers` 與 `no_lookahead_verified` 同步傳播至 `backtest_runs` 與 `factor_research_runs`。

#### Scenario: Registered domain alpha propagates source tier and lookahead status to Factor Lab and Backtest
- **WHEN** 在無網路環境下分別由 `run_factor_lab.py` 與 `run_portfolio_backtest.py` 呼叫 `broker_concentration` 或 `supply_chain_momentum`
- **THEN** 兩者產出完全相同之橫截面分數、更新 `data_snapshot_sha256` 並同步記錄 `source_tiers` 與 `no_lookahead_verified`

### Requirement: Deterministic Snapshot Supply Chain Graph and Cross-Market Benchmark PIT
系統 SHALL 將正規化供應鏈邊存入 append-only `industry_chain_pit_snapshots` 並以不可變 `industry_chain_snapshot_commits` 密封（提交後禁追加列、讀取驗算 `row_count`/`batch_sha256`、`commit.available_at = max(row.available_at)`）。`live_pit` 僅選取 `effective_from <= decision_at AND available_at <= decision_at AND completed_at <= decision_at AND ingested_at <= decision_at` 之最新快照；鎖定重播放寬 `completed_at`/`ingested_at` 時必標 `no_lookahead_verified: false`。

#### Scenario: Taiwan target never leaks same-day US neighbor or SPY benchmark close
- **WHEN** 台股 `2330.TW` 關聯美股 `NVDA`，於台股 `t` 日（`18:00 Asia/Taipei`）計算 `supply_chain_momentum`
- **THEN** 系統依 UTC `available_at <= decision_at` 同時排除美股 `t` 日之 `NVDA` 與 `SPY` 收盤價，僅以已收盤歷史計算超額動能

#### Scenario: Newer graph snapshot removing an edge supersedes earlier snapshot cleanly
- **WHEN** 快照 A 含某供應鏈邊，而生效日更晚且 `<= decision_at` 之完整快照 B 移除該邊或設 `is_deleted=true`
- **THEN** 系統僅採用單一最新有效快照 B，不將快照 A 與 B 的邊重複合併或加總權重

### Requirement: Multi-Model Consensus with Frozen Revision-to-Cutoff Registry
系統 SHALL 提供 `model_consensus` Alpha，重用基礎模型資格檢查並強制查閱雜湊凍結之 `(model_name, model_revision) -> cutoff_date` 對照表（未知 revision 一律 fail-closed 視為污染），於乾淨模型集合上以 `mean(mu) / (1 + lambda * std(mu) / (|mean(mu)| + eps))` 合成預測，低於 `min_clean_models` 則標記缺失。

#### Scenario: Unknown model revision is rejected as contaminated while verified clean revisions form consensus
- **WHEN** `timesfm` 出現未登錄之新 `model_revision`，但 `moirai` 與 `timestral` 皆命中已驗證截止日且處於乾淨區段
- **THEN** 系統將未知 revision 視為污染排除，僅以已驗證之乾淨模型計算離散度調整分數並記錄於 `SleeveSignalResult`
