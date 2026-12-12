# Spec Delta: paper-trading

## ADDED Requirements

### Requirement: Tamper-Evident Frozen Strategy Binding and Persistent Risk State
系統 SHALL 允許將回測驗證通過之完整經濟規格凍結為不可變快照，以確定性 canonical JSON（排序鍵值、固定浮點與日期序列化）計算 `config_sha256` 並與獨立模擬帳戶（`account_id`）及來源回測識別碼建立原子綁定；每次讀取或執行調倉前 MUST 重新驗算雜湊，不符即 fail-closed 拒絕執行。

系統 SHALL 持久化持倉級與帳戶級風控狀態（`entry_session`、`peak_adj_close`、`atr_value`、`pending_mandatory_exit`、帳戶 `peak_equity`、`kill_switch_active`、觸發原因與冷卻／人工解除紀錄）；`holding_sessions` 由 `entry_session` 與市場交易日曆冪等推算而非遞增計數器，且公司行動發生時同步調整風控水位，確保重啟與重跑結果完全一致。

#### Scenario: Tampered frozen strategy config fails closed before rebalance
- **WHEN** 模擬帳戶綁定之 `frozen_config_json` 與儲存之 `config_sha256` 驗算不符
- **THEN** 系統立即中止調倉並回傳設定完整性錯誤，不送出任何模擬訂單

#### Scenario: Restarting service preserves ATR trailing stop and Kill-Switch state idempotently
- **WHEN** 模擬帳戶持有部位於重啟或重跑後執行次日調倉
- **THEN** 系統自持久化狀態表與交易日曆冪等還原持有 session 數、最高還原收盤價、ATR 與 Kill-Switch 狀態

### Requirement: Crash-Recovery Idempotent Shared-Contract Daily Rebalance
系統 SHALL 提供每日模擬調倉協調流程，與歷史投組回測共用同一套訊號、四重出場、原生強制零權重 ADMM、交易前風控、整張縮量與開盤撮合成本合約，支援台股（TWD）與美股（USD）多組獨立 `account_id` 隔離運作。

調倉執行前 MUST 先落盤不可變之 `paper_rebalance_intents` 快照，凍結當次行情 `vintage_id`、成本版本、每筆確定性 `order_id`、對應 `risk_decision` 與預計成交結果；若中途於「部分成交後」或「成交後、風控狀態更新前」任一處崩潰，重跑同一帳戶與 `decision_session` 時 MUST 直接復用已凍結意圖補齊未完成提交並以冪等覆寫同步狀態表，不重算新訂單且最終結果與一次順利完成完全等價。

#### Scenario: Crash between fill commit and risk-state update recovers idempotently
- **WHEN** 調倉規劃 5 筆訂單，在提交第 2 筆成交後、更新 `paper_position_risk_state` 前進程崩潰並重跑
- **THEN** 重跑直接讀取凍結意圖快照略過已提交之第 1、2 筆，補完第 3 至 5 筆並冪等重建持倉／帳戶風控狀態，現金、持倉、持有天數與高點淨值完全等同於一次順利完成

### Requirement: Read-Only Paper Portfolio and Backtest Proof Query API Alignment
系統 SHALL 提供受速率限制且強制 `read_only=True` 執行之唯讀查詢端點：`/api/v1/paper/accounts/{account_id}/summary|trades|equity-curve` 與 `/api/v1/backtest/runs`、`/api/v1/backtest/runs/{run_id}`。私有帳戶與全部回測端點採 Fail-Closed 認證（僅 `PUBLIC_PAPER_ACCOUNT_IDS` 白名單帳戶免驗證唯讀），強制 `429 → 422 → 401 → 404 → 503` 優先順序、嚴禁寫入或下單且通過嚴格 JSON 驗證。

#### Scenario: Paper and backtest pagination and payload bounds
- **WHEN** 客戶端呼叫 `GET /api/v1/paper/accounts/{account_id}/trades`（`limit` 1..200、`offset >= 0`）或 `GET /api/v1/backtest/runs`（`limit` 1..100、`offset >= 0`），或存取 `summary`、`equity-curve`、`runs/{run_id}`
- **THEN** 系統僅回傳受控分頁與嚴格 JSON 結果；未列入 `PUBLIC_PAPER_ACCOUNT_IDS` 之私有帳戶與全部回測端點預設強制認證，且清單不含大型曲線與交易明細 JSON

#### Scenario: Private account and backtest endpoints enforce 429 -> 422 -> 401 -> 404 -> 503 precedence
- **WHEN** 請求超限、帶畸形 `account_id`/`run_id` 或非法分頁參數、未帶憑證存取私有資源、授權後查無資料（含表未初始化）、或遇 `DuckDBBusyError` 與唯讀鎖衝突 `duckdb.IOException`
- **THEN** 系統依序精確回傳 HTTP 429、422、401（不洩漏資源存在）、404 與 503，且回傳無 `NaN`/`Infinity` 之嚴格 JSON
