"""
core/netlimiter.py - Unified client IP resolution, rate limiting, and fail-closed API key verification.
"""
from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from fastapi import Header, HTTPException, Request

from core.config import config

logger = logging.getLogger("stock_app.netlimiter")


def resolve_client_ip(request: Request) -> str:
    """
    Resolve client IP prioritizing edge headers:
    1. CF-Connecting-IP
    2. X-Real-IP
    3. client.host

    Proxy configuration (`TRUSTED_PROXY_IPS`):
    - If `TRUSTED_PROXY_IPS` env var is set (comma-separated IPs), forwarding headers
      (`CF-Connecting-IP`, `X-Real-IP`) are honored ONLY when `request.client.host`
      matches an IP in `TRUSTED_PROXY_IPS`.
    - If `TRUSTED_PROXY_IPS` is unset, `resolve_client_ip` preserves backward-compatible
      header resolution; use `enforce_trusted_proxy_ip(request)` when strict
      trusted-proxy-only header handling is desired.
    """
    trusted_env = os.getenv("TRUSTED_PROXY_IPS", "").strip()
    peer_ip = request.client.host if (request.client and request.client.host) else ""
    trust_headers = True
    if trusted_env:
        trusted_set = {p.strip() for p in trusted_env.split(",") if p.strip()}
        trust_headers = bool(peer_ip and peer_ip in trusted_set)

    if trust_headers:
        for header in ("CF-Connecting-IP", "X-Real-IP"):
            val = request.headers.get(header)
            if val and val.strip():
                return val.strip().split(",")[0].strip()

    if peer_ip:
        return peer_ip
    return "127.0.0.1"


def enforce_trusted_proxy_ip(request: Request) -> str:
    """
    Strictly resolve client IP, honoring forwarding headers ONLY when
    `TRUSTED_PROXY_IPS` is explicitly configured and the direct socket peer
    (`request.client.host`) is in that trusted proxy set.
    """
    trusted_env = os.getenv("TRUSTED_PROXY_IPS", "").strip()
    peer_ip = request.client.host if (request.client and request.client.host) else ""
    if trusted_env and peer_ip:
        trusted_set = {p.strip() for p in trusted_env.split(",") if p.strip()}
        if peer_ip in trusted_set:
            for header in ("CF-Connecting-IP", "X-Real-IP"):
                val = request.headers.get(header)
                if val and val.strip():
                    return val.strip().split(",")[0].strip()
    return peer_ip or "127.0.0.1"


class SlidingWindowRateLimiter:
    """In-memory sliding window rate limiter per client IP with bounded memory."""

    def __init__(
        self,
        default_limit: int = 60,
        window_seconds: int = 60,
        max_entries: int = 2000,
        strict_proxy: bool = False,
    ):
        self.default_limit = default_limit
        self.window_seconds = window_seconds
        self.max_entries = max_entries
        self.strict_proxy = strict_proxy
        self._lock = threading.Lock()
        self._store: Dict[str, List[float]] = defaultdict(list)

    def prune(self, now: float) -> None:
        with self._lock:
            self._prune_unlocked(now)

    def _prune_unlocked(self, now: float) -> None:
        if len(self._store) >= self.max_entries:
            for ip in list(self._store.keys()):
                history = self._store[ip]
                if not history or (now - history[-1] >= self.window_seconds):
                    self._store.pop(ip, None)

    def check(self, request: Request, limit: Optional[int] = None) -> None:
        client_ip = enforce_trusted_proxy_ip(request) if self.strict_proxy else resolve_client_ip(request)
        now = time.time()
        effective_limit = limit or self.default_limit

        with self._lock:
            self._prune_unlocked(now)
            if client_ip not in self._store and len(self._store) >= self.max_entries:
                oldest_ip = min(self._store.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)[0]
                self._store.pop(oldest_ip, None)

            history = self._store[client_ip]
            valid_history = [t for t in history if now - t < self.window_seconds]
            self._store[client_ip] = valid_history

            if len(valid_history) >= effective_limit:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded: maximum {effective_limit} requests per {self.window_seconds}s."
                )

            self._store[client_ip].append(now)


# Global instance
default_limiter = SlidingWindowRateLimiter()
paper_limiter = SlidingWindowRateLimiter(
    default_limit=60,
    window_seconds=60,
    max_entries=2000,
    strict_proxy=True,
)
sync_limiter = SlidingWindowRateLimiter(default_limit=6, window_seconds=60, max_entries=2000)


def enforce_sync_rate_limit(request: Request) -> bool:
    """Enforce rate limiting only (without OPS_API_KEY) on endpoints already protected by another auth dependency."""
    sync_limiter.check(request)
    return True


def verify_sync_rate_limit(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None)
) -> bool:
    """
    Rate limit heavy sync endpoints (6 req/min per IP) and enforce OPS_API_KEY if configured.
    """
    ops_key = os.getenv("OPS_API_KEY")
    if ops_key and ops_key.strip():
        token = None
        if x_api_key and x_api_key.strip():
            token = x_api_key.strip()
        elif authorization and authorization.startswith("Bearer "):
            token = authorization[7:].strip()
        if not token or not secrets.compare_digest(token, ops_key.strip()):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized: Missing or invalid OPS_API_KEY for sync operation"
            )
    sync_limiter.check(request)
    return True


def verify_watchlist_write_access(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None)
) -> bool:
    """
    Fail-closed authentication for watchlist / alerts write operations.
    1. In production (DEPLOYMENT_MODE == 'production'):
       - WATCHLIST_API_KEY is strictly required.
       - If WATCHLIST_API_KEY is not set or token does not match, raises HTTP 401.
    2. In non-production (DEPLOYMENT_MODE != 'production'):
       - If ALLOW_ANONYMOUS_LOCAL_WRITES=true is set, anonymous local write is allowed.
       - Otherwise, requires valid WATCHLIST_API_KEY or raises HTTP 401.
    """
    deployment_mode = (os.getenv("DEPLOYMENT_MODE") or config.security.DEPLOYMENT_MODE or "production").strip().lower()
    expected_key = os.getenv("WATCHLIST_API_KEY") or config.security.WATCHLIST_API_KEY
    allow_anonymous = (
        (os.getenv("ALLOW_ANONYMOUS_LOCAL_WRITES") or str(config.security.ALLOW_ANONYMOUS_LOCAL_WRITES)).strip().lower()
        in ("true", "1", "yes")
    )

    if deployment_mode in ("development", "local", "test") and allow_anonymous:
        return True

    # Extract provided token
    token = None
    if x_api_key and x_api_key.strip():
        token = x_api_key.strip()
    elif authorization and authorization.startswith("Bearer "):
        token = authorization[7:].strip()

    if not expected_key or not expected_key.strip():
        # Fail-closed: In production or without anonymous flag, missing server key locks writes
        logger.warning("🚨 [Fail-Closed] 寫入遭拒絕：伺服器未設定 WATCHLIST_API_KEY 且處於嚴格保護模式")
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: WATCHLIST_API_KEY is required and not configured on server"
        )

    if not token or not secrets.compare_digest(token, expected_key.strip()):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Missing or invalid API key for write operation"
        )

    return True


def _extract_api_token(
    request: Optional[Request],
    x_api_key: Optional[str] = None,
    authorization: Optional[str] = None,
) -> Optional[str]:
    raw_key = x_api_key if isinstance(x_api_key, str) else None
    raw_auth = authorization if isinstance(authorization, str) else None
    if raw_key is None and request is not None:
        raw_key = request.headers.get("X-API-Key")
    if raw_auth is None and request is not None:
        raw_auth = request.headers.get("Authorization")
    if raw_key and raw_key.strip():
        return raw_key.strip()
    if raw_auth and raw_auth.startswith("Bearer "):
        return raw_auth[7:].strip()
    return None


def verify_paper_read_access(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
) -> bool:
    """
    Strictly fail-closed authentication for private paper accounts and backtest proof endpoints.
    Always requires either a valid WATCHLIST_API_KEY or a valid Passkey-issued
    HMAC-signed `sq_admin_session` cookie (ignoring DEPLOYMENT_MODE and
    ALLOW_ANONYMOUS_LOCAL_WRITES).
    """
    expected_key = os.getenv("WATCHLIST_API_KEY") or config.security.WATCHLIST_API_KEY
    if not expected_key or not expected_key.strip():
        logger.warning("🚨 [Fail-Closed] 私有模擬盤/回測查詢遭拒絕：伺服器未設定 WATCHLIST_API_KEY")
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: WATCHLIST_API_KEY is required and not configured on server",
        )

    token = _extract_api_token(request, x_api_key=x_api_key, authorization=authorization)
    if token and secrets.compare_digest(token, expected_key.strip()):
        return True

    if request is not None:
        from core.passkey import ADMIN_SESSION_COOKIE_NAME, verify_admin_session_token
        session_cookie = request.cookies.get(ADMIN_SESSION_COOKIE_NAME)
        if verify_admin_session_token(session_cookie):
            return True

    raise HTTPException(
        status_code=401,
        detail="Unauthorized: Missing or invalid API key or Passkey session",
    )


def verify_profile_read_access(
    profile_id: str,
    request: Request,
    x_api_key: Optional[str] = None,
    authorization: Optional[str] = None
) -> bool:
    """
    Enforces profile privacy:
    - 'default' profile is publicly readable.
    - Non-default profiles require valid WATCHLIST_API_KEY to prevent enumeration.
    """
    pid = str(profile_id or "default").strip()
    if pid == "default":
        return True
    try:
        return verify_watchlist_write_access(request, x_api_key=x_api_key, authorization=authorization)
    except HTTPException:
        raise HTTPException(
            status_code=401,
            detail=f"Unauthorized: Access to private profile '{pid}' requires valid API key"
        )


def sanitize_health_data(raw_health: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitize health check output:
    1. Only output hostname / netloc instead of complete URLs (stripping query parameters, tokens, paths).
    2. Only output exception type names rather than full stack traces or strings.
    """
    sanitized: Dict[str, Any] = {}
    for slot_name, details in raw_health.items():
        if not isinstance(details, dict):
            sanitized[slot_name] = details
            continue

        item = dict(details)
        raw_url = item.get("url")
        if raw_url:
            parsed = urlparse(str(raw_url))
            item["host"] = parsed.netloc or parsed.path.split("/")[0]
            item.pop("url", None)

        if "error" in item:
            err = item["error"]
            if isinstance(err, Exception):
                item["error_type"] = type(err).__name__
            else:
                err_str = str(err)
                item["error_type"] = err_str.split(":")[0].strip() if ":" in err_str else "UnknownError"
            item.pop("error", None)

        sanitized[slot_name] = item
    return sanitized
