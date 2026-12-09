"""
core/passkey.py - Pure-Python FIDO2 / WebAuthn Passkey verification & signed session cookies.

Supports hardware/platform Passkeys (macOS Touch ID, iOS Face ID, Windows Hello,
security keys) using standard ES256 (P-256 ECDSA), EdDSA (Ed25519), and RS256
(RSA PKCS1v15 SHA-256) verification backed by `cryptography` and DuckDB storage.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import struct
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

import duckdb
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from core.config import config
from data.duckdb_manager import duckdb_write_lock

ADMIN_SESSION_COOKIE_NAME = "sq_admin_session"
_SESSION_TTL_SECONDS = 86400  # 24h
_CHALLENGE_TTL_SECONDS = 300  # 5m
_MAX_PENDING_CHALLENGES = 256

_DB_LOCK = threading.RLock()
_CHALLENGE_LOCK = threading.Lock()
_PENDING_CHALLENGES: Dict[str, Dict[str, Any]] = {}


def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(val: str) -> bytes:
    s = str(val or "").strip()
    pad = (-len(s)) % 4
    return base64.urlsafe_b64decode(s + ("=" * pad))


# ==================== Minimal RFC 8949 CBOR Decoder ====================

def _cbor_read_uint(buf: memoryview, pos: int, ai: int) -> Tuple[int, int]:
    if ai < 24:
        return ai, pos
    if ai == 24:
        return buf[pos], pos + 1
    if ai == 25:
        return int.from_bytes(buf[pos : pos + 2], "big"), pos + 2
    if ai == 26:
        return int.from_bytes(buf[pos : pos + 4], "big"), pos + 4
    if ai == 27:
        return int.from_bytes(buf[pos : pos + 8], "big"), pos + 8
    raise ValueError(f"Unsupported CBOR additional info: {ai}")


def _cbor_decode_item(buf: memoryview, pos: int) -> Tuple[Any, int]:
    if pos >= len(buf):
        raise ValueError("Truncated CBOR stream")
    initial = buf[pos]
    pos += 1
    mt = (initial >> 5) & 0x07
    ai = initial & 0x1F

    if mt == 0:  # unsigned int
        val, pos = _cbor_read_uint(buf, pos, ai)
        return val, pos
    if mt == 1:  # negative int (-1 - n)
        val, pos = _cbor_read_uint(buf, pos, ai)
        return -1 - val, pos
    if mt == 2:  # byte string
        length, pos = _cbor_read_uint(buf, pos, ai)
        end = pos + length
        if end > len(buf):
            raise ValueError("Truncated CBOR bytes")
        return bytes(buf[pos:end]), end
    if mt == 3:  # text string
        length, pos = _cbor_read_uint(buf, pos, ai)
        end = pos + length
        if end > len(buf):
            raise ValueError("Truncated CBOR text")
        return bytes(buf[pos:end]).decode("utf-8"), end
    if mt == 4:  # array
        count, pos = _cbor_read_uint(buf, pos, ai)
        items = []
        for _ in range(count):
            item, pos = _cbor_decode_item(buf, pos)
            items.append(item)
        return items, pos
    if mt == 5:  # map
        count, pos = _cbor_read_uint(buf, pos, ai)
        mapping: Dict[Any, Any] = {}
        for _ in range(count):
            k, pos = _cbor_decode_item(buf, pos)
            v, pos = _cbor_decode_item(buf, pos)
            mapping[k] = v
        return mapping, pos
    if mt == 7:
        if ai == 20:
            return False, pos
        if ai == 21:
            return True, pos
        if ai == 22:
            return None, pos
    raise ValueError(f"Unsupported CBOR major type {mt} / ai {ai}")


def cbor_decode(data: bytes) -> Tuple[Any, int]:
    """Decode one CBOR item from `data` and return `(value, bytes_consumed)`."""
    return _cbor_decode_item(memoryview(data), 0)


def _cose_to_public_key(cose: Mapping[Any, Any]) -> Tuple[int, Any]:
    """Convert a COSE_Key map to `(alg_id, cryptography public key object)`."""
    kty = cose.get(1)
    alg = cose.get(3)
    if kty == 2:  # EC2
        crv = cose.get(-1)
        x = cose.get(-2)
        y = cose.get(-3)
        if crv != 1 or not isinstance(x, bytes) or not isinstance(y, bytes):
            raise ValueError("Only P-256 (crv=1) EC2 keys are supported")
        numbers = ec.EllipticCurvePublicNumbers(
            int.from_bytes(x, "big"),
            int.from_bytes(y, "big"),
            ec.SECP256R1(),
        )
        return int(alg if alg is not None else -7), numbers.public_key()
    if kty == 1:  # OKP (Ed25519)
        crv = cose.get(-1)
        x = cose.get(-2)
        if crv != 6 or not isinstance(x, bytes):
            raise ValueError("Only Ed25519 (crv=6) OKP keys are supported")
        return int(alg if alg is not None else -8), ed25519.Ed25519PublicKey.from_public_bytes(x)
    if kty == 3:  # RSA
        n = cose.get(-1)
        e = cose.get(-2)
        if not isinstance(n, bytes) or not isinstance(e, bytes):
            raise ValueError("Invalid RSA COSE key parameters")
        numbers = rsa.RSAPublicNumbers(int.from_bytes(e, "big"), int.from_bytes(n, "big"))
        return int(alg if alg is not None else -257), numbers.public_key()
    raise ValueError(f"Unsupported COSE key type kty={kty!r}")


def _verify_cose_signature(cose: Mapping[Any, Any], signed_data: bytes, signature: bytes) -> None:
    alg, pub_key = _cose_to_public_key(cose)
    try:
        if alg == -7 and isinstance(pub_key, ec.EllipticCurvePublicKey):
            # WebAuthn ES256 signatures are ASN.1 DER encoded; accept raw 64-byte r||s fallback safely.
            der_sig = signature
            if len(signature) == 64 and signature[0] != 0x30:
                r = int.from_bytes(signature[:32], "big")
                s = int.from_bytes(signature[32:], "big")
                der_sig = encode_dss_signature(r, s)
            pub_key.verify(der_sig, signed_data, ec.ECDSA(hashes.SHA256()))
            return
        if alg == -8 and isinstance(pub_key, ed25519.Ed25519PublicKey):
            pub_key.verify(signature, signed_data)
            return
        if alg == -257 and isinstance(pub_key, rsa.RSAPublicKey):
            pub_key.verify(signature, signed_data, padding.PKCS1v15(), hashes.SHA256())
            return
    except InvalidSignature as exc:
        raise ValueError("Invalid WebAuthn assertion signature") from exc
    raise ValueError(f"Unsupported COSE signature algorithm alg={alg!r}")


# ==================== RP ID & Origin Resolution ====================

def resolve_webauthn_rp(request_host: Optional[str], origin_header: Optional[str] = None) -> Tuple[str, set[str]]:
    """Resolve expected WebAuthn `(rp_id, allowed_origins)` safely."""
    env_rp = os.getenv("WEBAUTHN_RP_ID", "").strip().lower()
    env_origins = {
        item.strip().rstrip("/")
        for item in os.getenv("WEBAUTHN_ALLOWED_ORIGINS", "").split(",")
        if item.strip()
    }

    host_clean = (request_host or "").split(",")[0].strip().lower()
    host_only = host_clean.split(":")[0].strip("[]")
    if env_rp:
        rp_id = env_rp
    elif host_only in {"localhost", "127.0.0.1", "testserver", "stockdata.david888.com"} or host_only.endswith(".david888.com"):
        rp_id = host_only
    else:
        rp_id = "stockdata.david888.com"

    allowed = set(env_origins)
    if rp_id in {"localhost", "127.0.0.1", "testserver"}:
        allowed.update({
            f"http://{rp_id}",
            f"https://{rp_id}",
            "http://localhost:8088",
            "http://127.0.0.1:8088",
        })
        if origin_header:
            parsed = urlparse(origin_header.strip())
            if parsed.hostname in {"localhost", "127.0.0.1"} and parsed.scheme in {"http", "https"}:
                allowed.add(origin_header.strip().rstrip("/"))
    else:
        allowed.add(f"https://{rp_id}")
        if host_clean and host_clean.split(":")[0] == rp_id:
            allowed.add(f"https://{host_clean}")
    return rp_id, allowed


# ==================== Challenge Store (Single-Use, Bounded) ====================

def issue_challenge(kind: str, rp_id: str, allowed_origins: set[str]) -> str:
    now = time.time()
    raw = secrets.token_bytes(32)
    challenge_b64 = b64url_encode(raw)
    with _CHALLENGE_LOCK:
        # Prune expired
        for k in [k for k, v in _PENDING_CHALLENGES.items() if now - float(v["created_at"]) > _CHALLENGE_TTL_SECONDS]:
            _PENDING_CHALLENGES.pop(k, None)
        while len(_PENDING_CHALLENGES) >= _MAX_PENDING_CHALLENGES:
            oldest_k = min(_PENDING_CHALLENGES.items(), key=lambda kv: kv[1]["created_at"])[0]
            _PENDING_CHALLENGES.pop(oldest_k, None)
        _PENDING_CHALLENGES[challenge_b64] = {
            "kind": kind,
            "rp_id": rp_id,
            "allowed_origins": set(allowed_origins),
            "created_at": now,
        }
    return challenge_b64


def consume_challenge(challenge_b64: str, expected_kind: str) -> Dict[str, Any]:
    with _CHALLENGE_LOCK:
        entry = _PENDING_CHALLENGES.pop(challenge_b64, None)
    if entry is None:
        raise ValueError("Unknown or expired WebAuthn challenge")
    if time.time() - float(entry["created_at"]) > _CHALLENGE_TTL_SECONDS:
        raise ValueError("WebAuthn challenge expired")
    if entry["kind"] != expected_kind:
        raise ValueError("WebAuthn challenge type mismatch")
    return entry


def clear_challenges() -> None:
    with _CHALLENGE_LOCK:
        _PENDING_CHALLENGES.clear()


# ==================== Signed Session Cookie ====================

def _session_signing_key() -> bytes:
    api_key = (os.getenv("WATCHLIST_API_KEY") or config.security.WATCHLIST_API_KEY or "").strip()
    if not api_key:
        raise ValueError("WATCHLIST_API_KEY is required for Passkey sessions")
    return hmac.new(api_key.encode("utf-8"), b"stockquant-passkey-session-v1", hashlib.sha256).digest()


def issue_admin_session_token(credential_id: str, ttl_seconds: int = _SESSION_TTL_SECONDS) -> str:
    signing_key = _session_signing_key()
    exp = int(time.time()) + int(ttl_seconds)
    nonce = b64url_encode(secrets.token_bytes(12))
    payload = f"{exp}.{nonce}.{b64url_encode(credential_id.encode('utf-8'))}"
    sig = b64url_encode(hmac.new(signing_key, payload.encode("ascii"), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def verify_admin_session_token(token: Optional[str]) -> bool:
    if not token or not isinstance(token, str):
        return False
    parts = token.strip().split(".")
    if len(parts) != 4:
        return False
    exp_s, nonce, cred_b64, sig_b64 = parts
    try:
        exp = int(exp_s)
        if exp < int(time.time()):
            return False
        signing_key = _session_signing_key()
    except (ValueError, TypeError):
        return False
    payload = f"{exp_s}.{nonce}.{cred_b64}"
    expected_sig = b64url_encode(hmac.new(signing_key, payload.encode("ascii"), hashlib.sha256).digest())
    return hmac.compare_digest(sig_b64, expected_sig)


# ==================== DuckDB Persistence ====================

def _ensure_passkeys_table(db_path: str | Path) -> None:
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    with _DB_LOCK, duckdb_write_lock(path_str), duckdb.connect(path_str, read_only=False) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS admin_passkeys (
                credential_id VARCHAR PRIMARY KEY,
                user_id VARCHAR NOT NULL,
                label VARCHAR NOT NULL,
                public_key_cose_b64 VARCHAR NOT NULL,
                alg INTEGER NOT NULL,
                sign_count BIGINT NOT NULL DEFAULT 0,
                rp_id VARCHAR NOT NULL,
                transports_json VARCHAR,
                created_at TIMESTAMPTZ NOT NULL,
                last_used_at TIMESTAMPTZ
            )
        """)


def list_passkeys(db_path: str | Path, *, rp_id: Optional[str] = None) -> List[Dict[str, Any]]:
    path_str = str(db_path)
    if path_str != ":memory:" and not Path(path_str).exists():
        return []
    try:
        with _DB_LOCK, duckdb.connect(path_str, read_only=True) as con:
            sql = """
                SELECT credential_id, user_id, label, alg, sign_count, rp_id, transports_json, created_at, last_used_at
                FROM admin_passkeys
            """
            params: List[Any] = []
            if rp_id:
                sql += " WHERE rp_id = ?"
                params.append(rp_id)
            sql += " ORDER BY created_at DESC"
            rows = con.execute(sql, params).fetchall()
    except duckdb.CatalogException:
        return []
    except duckdb.IOException:
        return []

    out: List[Dict[str, Any]] = []
    for r in rows:
        out.append({
            "credential_id": r[0],
            "user_id": r[1],
            "label": r[2],
            "alg": int(r[3]),
            "sign_count": int(r[4]),
            "rp_id": r[5],
            "transports": json.loads(r[6] or "[]"),
            "created_at": r[7].astimezone(timezone.utc).isoformat() if isinstance(r[7], datetime) else str(r[7]),
            "last_used_at": r[8].astimezone(timezone.utc).isoformat() if isinstance(r[8], datetime) else (str(r[8]) if r[8] else None),
        })
    return out


def delete_passkey(db_path: str | Path, credential_id: str) -> bool:
    clean_id = str(credential_id or "").strip()
    if not clean_id:
        return False
    _ensure_passkeys_table(db_path)
    path_str = str(db_path)
    with _DB_LOCK, duckdb_write_lock(path_str), duckdb.connect(path_str, read_only=False) as con:
        existing = con.execute("SELECT 1 FROM admin_passkeys WHERE credential_id = ?", [clean_id]).fetchone()
        if not existing:
            return False
        con.execute("DELETE FROM admin_passkeys WHERE credential_id = ?", [clean_id])
    return True


# ==================== Attestation & Assertion Verification ====================

def verify_and_store_registration(
    db_path: str | Path,
    *,
    credential_id_b64: str,
    client_data_json_b64: str,
    attestation_object_b64: str,
    label: str = "My Passkey",
    transports: Optional[List[str]] = None,
) -> Dict[str, Any]:
    client_data_bytes = b64url_decode(client_data_json_b64)
    client_data = json.loads(client_data_bytes.decode("utf-8"))
    if client_data.get("type") != "webauthn.create":
        raise ValueError("Invalid clientDataJSON.type for registration")

    challenge_ctx = consume_challenge(str(client_data.get("challenge") or ""), "register")
    origin = str(client_data.get("origin") or "").rstrip("/")
    if origin not in challenge_ctx["allowed_origins"]:
        raise ValueError(f"Origin mismatch: {origin!r}")

    att_bytes = b64url_decode(attestation_object_b64)
    att_obj, _ = cbor_decode(att_bytes)
    if not isinstance(att_obj, dict) or "authData" not in att_obj:
        raise ValueError("Malformed WebAuthn attestationObject")

    auth_data: bytes = att_obj["authData"]
    if len(auth_data) < 55:
        raise ValueError("Truncated authenticatorData in attestation")

    rp_id = str(challenge_ctx["rp_id"])
    expected_rp_hash = hashlib.sha256(rp_id.encode("utf-8")).digest()
    if not hmac.compare_digest(auth_data[:32], expected_rp_hash):
        raise ValueError("RP ID hash mismatch in attestation")

    flags = auth_data[32]
    if (flags & 0x01) == 0:
        raise ValueError("User presence (UP) flag missing")
    if (flags & 0x40) == 0:
        raise ValueError("Attested credential data (AT) flag missing")

    sign_count = struct.unpack(">I", auth_data[33:37])[0]
    cred_id_len = struct.unpack(">H", auth_data[53:55])[0]
    cred_id_end = 55 + cred_id_len
    if cred_id_end >= len(auth_data):
        raise ValueError("Truncated credentialId in authData")

    cred_id_bytes = auth_data[55:cred_id_end]
    cred_id_from_auth = b64url_encode(cred_id_bytes)
    if credential_id_b64 and b64url_decode(credential_id_b64) != cred_id_bytes:
        raise ValueError("Credential ID mismatch")

    cose_bytes = auth_data[cred_id_end:]
    cose_map, _ = cbor_decode(cose_bytes)
    if not isinstance(cose_map, dict):
        raise ValueError("Invalid COSE public key map")
    alg, _ = _cose_to_public_key(cose_map)

    clean_label = (str(label or "My Passkey").strip() or "My Passkey")[:64]
    cose_b64 = b64url_encode(cose_bytes)
    transports_json = json.dumps([str(t) for t in (transports or []) if t], allow_nan=False)
    now_utc = datetime.now(timezone.utc)

    _ensure_passkeys_table(db_path)
    path_str = str(db_path)
    with _DB_LOCK, duckdb_write_lock(path_str), duckdb.connect(path_str, read_only=False) as con:
        con.execute(
            """
            INSERT INTO admin_passkeys (
                credential_id, user_id, label, public_key_cose_b64,
                alg, sign_count, rp_id, transports_json, created_at, last_used_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
            ON CONFLICT (credential_id) DO UPDATE SET
                label = excluded.label,
                public_key_cose_b64 = excluded.public_key_cose_b64,
                alg = excluded.alg,
                sign_count = excluded.sign_count,
                rp_id = excluded.rp_id,
                transports_json = excluded.transports_json
            """,
            [
                cred_id_from_auth,
                "admin",
                clean_label,
                cose_b64,
                int(alg),
                int(sign_count),
                rp_id,
                transports_json,
                now_utc,
            ],
        )

    return {
        "credential_id": cred_id_from_auth,
        "label": clean_label,
        "alg": int(alg),
        "rp_id": rp_id,
        "created_at": now_utc.isoformat(),
    }


def verify_assertion_and_update(
    db_path: str | Path,
    *,
    credential_id_b64: str,
    client_data_json_b64: str,
    authenticator_data_b64: str,
    signature_b64: str,
) -> Dict[str, Any]:
    client_data_bytes = b64url_decode(client_data_json_b64)
    client_data = json.loads(client_data_bytes.decode("utf-8"))
    if client_data.get("type") != "webauthn.get":
        raise ValueError("Invalid clientDataJSON.type for authentication")

    challenge_ctx = consume_challenge(str(client_data.get("challenge") or ""), "login")
    origin = str(client_data.get("origin") or "").rstrip("/")
    if origin not in challenge_ctx["allowed_origins"]:
        raise ValueError(f"Origin mismatch: {origin!r}")

    clean_cred_id = b64url_encode(b64url_decode(credential_id_b64))
    path_str = str(db_path)
    if path_str != ":memory:" and not Path(path_str).exists():
        raise ValueError("No registered Passkeys found")

    with _DB_LOCK, duckdb.connect(path_str, read_only=True) as con:
        try:
            row = con.execute(
                """
                SELECT public_key_cose_b64, alg, sign_count, rp_id, label
                FROM admin_passkeys
                WHERE credential_id = ?
                """,
                [clean_cred_id],
            ).fetchone()
        except duckdb.CatalogException as exc:
            raise ValueError("No registered Passkeys found") from exc

    if row is None:
        raise ValueError("Unknown Passkey credential")

    cose_b64, _alg, stored_count, stored_rp_id, label = row
    rp_id = str(challenge_ctx["rp_id"])
    if stored_rp_id != rp_id:
        raise ValueError("Passkey RP ID does not match host")

    auth_data = b64url_decode(authenticator_data_b64)
    if len(auth_data) < 37:
        raise ValueError("Truncated authenticatorData in assertion")

    expected_rp_hash = hashlib.sha256(rp_id.encode("utf-8")).digest()
    if not hmac.compare_digest(auth_data[:32], expected_rp_hash):
        raise ValueError("RP ID hash mismatch in assertion")

    flags = auth_data[32]
    if (flags & 0x01) == 0:
        raise ValueError("User presence (UP) flag missing")

    new_count = struct.unpack(">I", auth_data[33:37])[0]
    if (int(stored_count) > 0 or int(new_count) > 0) and int(new_count) <= int(stored_count):
        raise ValueError("Passkey sign_count did not increment (possible cloned key)")

    cose_map, _ = cbor_decode(b64url_decode(cose_b64))
    signed_data = auth_data + hashlib.sha256(client_data_bytes).digest()
    signature = b64url_decode(signature_b64)
    _verify_cose_signature(cose_map, signed_data, signature)

    now_utc = datetime.now(timezone.utc)
    with _DB_LOCK, duckdb_write_lock(path_str), duckdb.connect(path_str, read_only=False) as con:
        con.execute(
            """
            UPDATE admin_passkeys
            SET sign_count = ?, last_used_at = ?
            WHERE credential_id = ?
            """,
            [int(new_count), now_utc, clean_cred_id],
        )

    return {
        "credential_id": clean_cred_id,
        "label": label,
        "rp_id": rp_id,
        "sign_count": int(new_count),
    }
