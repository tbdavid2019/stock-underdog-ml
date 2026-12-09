"""
api/routes/auth.py - FIDO2 / WebAuthn Passkey registration & login endpoints.

Kept strictly separate from `api/routes/paper.py` so paper/backtest routes remain 100% GET-only.
"""
from __future__ import annotations

import logging
import os
import secrets
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

from core.config import config
from core.netlimiter import paper_limiter, verify_paper_read_access
from core.passkey import (
    ADMIN_SESSION_COOKIE_NAME,
    b64url_decode,
    b64url_encode,
    consume_challenge,
    delete_passkey,
    issue_admin_session_token,
    issue_challenge,
    list_passkeys,
    resolve_webauthn_rp,
    verify_admin_session_token,
    verify_and_store_registration,
    verify_assertion_and_update,
)

logger = logging.getLogger("stock_app.api.auth")

router = APIRouter(tags=["Passkey Auth"])


class RegisterOptionsRequest(BaseModel):
    label: str = Field(default="My Passkey", max_length=64)


class RegisterVerifyRequest(BaseModel):
    credential_id: str = Field(..., min_length=8, max_length=1024)
    client_data_json: str = Field(..., min_length=8, max_length=4096)
    attestation_object: str = Field(..., min_length=8, max_length=16384)
    label: str = Field(default="My Passkey", max_length=64)
    transports: List[str] = Field(default_factory=list, max_length=10)


class LoginVerifyRequest(BaseModel):
    credential_id: str = Field(..., min_length=8, max_length=1024)
    client_data_json: str = Field(..., min_length=8, max_length=4096)
    authenticator_data: str = Field(..., min_length=8, max_length=4096)
    signature: str = Field(..., min_length=8, max_length=2048)


def _is_https_request(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    if (request.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower() == "https":
        return True
    origin = (request.headers.get("Origin") or "").strip().lower()
    return origin.startswith("https://")


def _enforce_same_origin_for_cookie_writes(request: Request, x_api_key: Optional[str], authorization: Optional[str]) -> None:
    """Defense-in-depth CSRF guard when an action uses cookie auth instead of explicit X-API-Key."""
    has_header_key = bool((x_api_key and x_api_key.strip()) or (authorization and authorization.strip()))
    if has_header_key:
        return
    origin = (request.headers.get("Origin") or "").strip().rstrip("/")
    if not origin:
        return
    _, allowed = resolve_webauthn_rp(request.headers.get("Host"), origin)
    if origin not in allowed:
        raise HTTPException(status_code=403, detail="Cross-origin write rejected")


@router.get("/auth/passkey/status", summary="查詢管理員 Passkey 登入與裝置綁定狀態")
def get_passkey_status(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    paper_limiter.check(request)
    rp_id, _ = resolve_webauthn_rp(request.headers.get("Host"), request.headers.get("Origin"))
    expected_key = (os.getenv("WATCHLIST_API_KEY") or config.security.WATCHLIST_API_KEY or "").strip()

    auth_method = "none"
    authenticated = False
    if expected_key:
        raw_token = x_api_key.strip() if isinstance(x_api_key, str) and x_api_key.strip() else None
        if raw_token is None and isinstance(authorization, str) and authorization.startswith("Bearer "):
            raw_token = authorization[7:].strip()
        if raw_token and secrets.compare_digest(raw_token, expected_key):
            authenticated = True
            auth_method = "api_key"
        elif verify_admin_session_token(request.cookies.get(ADMIN_SESSION_COOKIE_NAME)):
            authenticated = True
            auth_method = "passkey"

    creds = list_passkeys(config.db.DUCKDB_PATH, rp_id=rp_id)
    return {
        "success": True,
        "server_key_configured": bool(expected_key),
        "authenticated": authenticated,
        "auth_method": auth_method,
        "rp_id": rp_id,
        "has_passkeys": len(creds) > 0,
        "passkey_count": len(creds),
        "passkeys": creds if authenticated else [],
    }


@router.post("/auth/passkey/register/options", summary="產生 WebAuthn Passkey 註冊挑戰")
def passkey_register_options(
    request: Request,
    payload: RegisterOptionsRequest = Body(default_factory=RegisterOptionsRequest),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    paper_limiter.check(request)
    verify_paper_read_access(request, x_api_key=x_api_key, authorization=authorization)
    _enforce_same_origin_for_cookie_writes(request, x_api_key, authorization)

    rp_id, allowed_origins = resolve_webauthn_rp(request.headers.get("Host"), request.headers.get("Origin"))
    challenge = issue_challenge("register", rp_id, allowed_origins)
    existing = list_passkeys(config.db.DUCKDB_PATH, rp_id=rp_id)
    user_id_b64 = b64url_encode(b"stockquant-admin")

    return {
        "success": True,
        "publicKey": {
            "rp": {"name": "888 StockQuant", "id": rp_id},
            "user": {
                "id": user_id_b64,
                "name": "admin",
                "displayName": "StockQuant Admin",
            },
            "challenge": challenge,
            "pubKeyCredParams": [
                {"type": "public-key", "alg": -7},   # ES256
                {"type": "public-key", "alg": -8},   # EdDSA
                {"type": "public-key", "alg": -257}, # RS256
            ],
            "timeout": 60000,
            "attestation": "none",
            "excludeCredentials": [
                {
                    "type": "public-key",
                    "id": item["credential_id"],
                    **({"transports": item["transports"]} if item.get("transports") else {}),
                }
                for item in existing
            ],
            "authenticatorSelection": {
                "residentKey": "preferred",
                "userVerification": "preferred",
            },
        },
        "label": (payload.label or "My Passkey").strip()[:64],
    }


@router.post("/auth/passkey/register/verify", summary="驗證並儲存 WebAuthn Passkey 公鑰")
def passkey_register_verify(
    request: Request,
    response: Response,
    payload: RegisterVerifyRequest,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    paper_limiter.check(request)
    verify_paper_read_access(request, x_api_key=x_api_key, authorization=authorization)
    _enforce_same_origin_for_cookie_writes(request, x_api_key, authorization)

    try:
        stored = verify_and_store_registration(
            config.db.DUCKDB_PATH,
            credential_id_b64=payload.credential_id,
            client_data_json_b64=payload.client_data_json,
            attestation_object_b64=payload.attestation_object,
            label=payload.label,
            transports=payload.transports,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    session_token = issue_admin_session_token(stored["credential_id"])
    response.set_cookie(
        key=ADMIN_SESSION_COOKIE_NAME,
        value=session_token,
        max_age=86400,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )
    return {
        "success": True,
        "authenticated": True,
        "credential": stored,
    }


@router.post("/auth/passkey/login/options", summary="產生 WebAuthn Passkey 登入挑戰")
def passkey_login_options(request: Request) -> Dict[str, Any]:
    paper_limiter.check(request)
    expected_key = (os.getenv("WATCHLIST_API_KEY") or config.security.WATCHLIST_API_KEY or "").strip()
    if not expected_key:
        raise HTTPException(status_code=401, detail="Unauthorized: WATCHLIST_API_KEY not configured on server")

    rp_id, allowed_origins = resolve_webauthn_rp(request.headers.get("Host"), request.headers.get("Origin"))
    creds = list_passkeys(config.db.DUCKDB_PATH, rp_id=rp_id)
    if not creds:
        raise HTTPException(status_code=404, detail="尚未註冊任何 Passkey，請先使用管理員 API Key 綁定裝置")

    challenge = issue_challenge("login", rp_id, allowed_origins)
    return {
        "success": True,
        "publicKey": {
            "challenge": challenge,
            "rpId": rp_id,
            "timeout": 60000,
            "userVerification": "preferred",
            "allowCredentials": [
                {
                    "type": "public-key",
                    "id": item["credential_id"],
                    **({"transports": item["transports"]} if item.get("transports") else {}),
                }
                for item in creds
            ],
        },
    }


@router.post("/auth/passkey/login/verify", summary="驗證 Passkey 簽章並簽發安全登入 Cookie")
def passkey_login_verify(
    request: Request,
    response: Response,
    payload: LoginVerifyRequest,
) -> Dict[str, Any]:
    paper_limiter.check(request)
    expected_key = (os.getenv("WATCHLIST_API_KEY") or config.security.WATCHLIST_API_KEY or "").strip()
    if not expected_key:
        raise HTTPException(status_code=401, detail="Unauthorized: WATCHLIST_API_KEY not configured on server")

    try:
        verified = verify_assertion_and_update(
            config.db.DUCKDB_PATH,
            credential_id_b64=payload.credential_id,
            client_data_json_b64=payload.client_data_json,
            authenticator_data_b64=payload.authenticator_data,
            signature_b64=payload.signature,
        )
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=f"Passkey 驗證失敗: {exc}") from exc

    session_token = issue_admin_session_token(verified["credential_id"])
    response.set_cookie(
        key=ADMIN_SESSION_COOKIE_NAME,
        value=session_token,
        max_age=86400,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )
    return {
        "success": True,
        "authenticated": True,
        "auth_method": "passkey",
        "credential": verified,
    }


@router.post("/auth/passkey/logout", summary="登出 Passkey 管理員工作階段")
def passkey_logout(request: Request, response: Response) -> Dict[str, Any]:
    paper_limiter.check(request)
    response.delete_cookie(key=ADMIN_SESSION_COOKIE_NAME, path="/")
    return {"success": True, "authenticated": False}


@router.delete("/auth/passkey/credentials/{credential_id}", summary="移除已註冊的 Passkey 裝置")
def passkey_delete_credential(
    credential_id: str,
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    paper_limiter.check(request)
    verify_paper_read_access(request, x_api_key=x_api_key, authorization=authorization)
    _enforce_same_origin_for_cookie_writes(request, x_api_key, authorization)

    deleted = delete_passkey(config.db.DUCKDB_PATH, credential_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Passkey credential not found")
    return {"success": True, "deleted": credential_id}
