# Spec Delta: fastapi-rest-service

## ADDED Requirements

### Requirement: Authenticated Workbench Route Inventory and Pre-Parse Status Precedence
系統 SHALL 維持 `api/routes/paper.py` 100% 唯讀，另掛載全需管理員認證之 `/api/v1/workbench/*` 端點（`POST /jobs/backtest`、`POST /jobs/factor-lab`、`GET /jobs`、`GET /jobs/{job_id}`、`POST /jobs/{job_id}/cancel`、`GET /runs/{run_id}/attribution`、`GET /factor-runs`、`GET /factor-runs/{run_id}`）。`POST` 提交端點 MUST 先跑 `IP 429 -> 認證 401 -> CSRF 403`，再讀取有界本文（`<= 64 KB`）執行手動 Pydantic 驗證（`422`）→ 佇列 `429` → `404`/`409` → `503`。

#### Scenario: Unauthenticated malformed JSON returns 401 before body parsing 422 or queue 429
- **WHEN** 未認證請求攜帶畸形無效 JSON 呼叫 `POST /api/v1/workbench/jobs/backtest` 且任務佇列已滿
- **THEN** 路由在未宣告自動解析 Body 的情況下先執行認證依賴並立即回傳 `401`，絕不提早回傳 `422` 或洩漏佇列飽和

#### Scenario: Attribution and Factor Lab read endpoints handle unmigrated columns and finite JSON
- **WHEN** 已認證管理員查詢 `GET /api/v1/workbench/runs/{run_id}/attribution` 與 `GET /api/v1/workbench/factor-runs/{run_id}`
- **THEN** 系統以 `read_only=True` 回傳通過 `allow_nan=False` 驗證之有限 JSON（遇舊 DB 缺欄或 `NULL` 歸因降級回空結構而非 `500`），不存在回 `404`
