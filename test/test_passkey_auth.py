"""
test/test_passkey_auth.py - End-to-end cryptographic tests for FIDO2 / WebAuthn Passkey
registration, login, replay protection, sign_count monotonicity, and session cookies.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from api.main import app
from core.netlimiter import default_limiter, paper_limiter
from core.passkey import b64url_encode, clear_challenges


def _cbor_uint(mt: int, val: int) -> bytes:
    prefix = mt << 5
    if val < 24:
        return bytes([prefix | val])
    if val < 256:
        return bytes([prefix | 24, val])
    return bytes([prefix | 25]) + val.to_bytes(2, "big")


def _cbor_int(val: int) -> bytes:
    if val >= 0:
        return _cbor_uint(0, val)
    return _cbor_uint(1, -1 - val)


def _cbor_bytes(data: bytes) -> bytes:
    return _cbor_uint(2, len(data)) + data


def _cbor_text(s: str) -> bytes:
    b = s.encode("utf-8")
    return _cbor_uint(3, len(b)) + b


def _encode_ec2_cose(pub_key: ec.EllipticCurvePublicKey) -> bytes:
    nums = pub_key.public_numbers()
    x = nums.x.to_bytes(32, "big")
    y = nums.y.to_bytes(32, "big")
    # CBOR map with 5 entries: {1: 2 (EC2), 3: -7 (ES256), -1: 1 (P-256), -2: x, -3: y}
    return (
        bytes([0xA5])
        + _cbor_int(1) + _cbor_int(2)
        + _cbor_int(3) + _cbor_int(-7)
        + _cbor_int(-1) + _cbor_int(1)
        + _cbor_int(-2) + _cbor_bytes(x)
        + _cbor_int(-3) + _cbor_bytes(y)
    )


def _encode_attestation_object(rp_id: str, cred_id: bytes, cose_pub: bytes, sign_count: int = 0) -> bytes:
    rp_hash = hashlib.sha256(rp_id.encode("utf-8")).digest()
    flags = bytes([0x45])  # UP (0x01) | UV (0x04) | AT (0x40)
    sc = struct.pack(">I", sign_count)
    aaguid = b"\x00" * 16
    cred_len = struct.pack(">H", len(cred_id))
    auth_data = rp_hash + flags + sc + aaguid + cred_len + cred_id + cose_pub
    # CBOR map(3): {"fmt": "none", "attStmt": {}, "authData": auth_data}
    return (
        bytes([0xA3])
        + _cbor_text("fmt") + _cbor_text("none")
        + _cbor_text("attStmt") + bytes([0xA0])
        + _cbor_text("authData") + _cbor_bytes(auth_data)
    )


class TestPasskeyAuth(unittest.TestCase):
    API_KEY = "test-admin-key-once-only"

    def setUp(self):
        default_limiter._store.clear()
        paper_limiter._store.clear()
        clear_challenges()
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "passkey_test.duckdb")
        self.client = TestClient(app, base_url="https://stockdata.david888.com")

    def tearDown(self):
        default_limiter._store.clear()
        paper_limiter._store.clear()
        clear_challenges()
        self.tmp_dir.cleanup()

    def test_passkey_registration_login_replay_and_backtest_access(self):
        priv_key = ec.generate_private_key(ec.SECP256R1())
        pub_key = priv_key.public_key()
        cose_pub = _encode_ec2_cose(pub_key)
        cred_id_raw = b"cred-touchid-demo-001"
        cred_id_b64 = b64url_encode(cred_id_raw)
        host_headers = {"Host": "stockdata.david888.com", "Origin": "https://stockdata.david888.com"}

        with patch.dict(
            os.environ,
            {
                "WATCHLIST_API_KEY": self.API_KEY,
                "DEPLOYMENT_MODE": "production",
            },
        ), patch("core.config.config.db.DUCKDB_PATH", self.db_path):
            # 1. Guest has no passkeys initially & /backtest/runs is 401
            st0 = self.client.get("/api/v1/auth/passkey/status", headers=host_headers)
            self.assertEqual(st0.status_code, 200)
            self.assertFalse(st0.json()["authenticated"])
            self.assertFalse(st0.json()["has_passkeys"])
            self.assertEqual(self.client.get("/api/v1/backtest/runs", headers=host_headers).status_code, 401)

            # 2. Registering without API Key MUST fail closed (401)
            r_unauth = self.client.post(
                "/api/v1/auth/passkey/register/options",
                json={"label": "MacBook"},
                headers=host_headers,
            )
            self.assertEqual(r_unauth.status_code, 401)

            # 3. Admin uses API Key ONCE to obtain registration challenge & store Passkey
            opt_reg = self.client.post(
                "/api/v1/auth/passkey/register/options",
                json={"label": "David MacBook"},
                headers={**host_headers, "X-API-Key": self.API_KEY},
            )
            self.assertEqual(opt_reg.status_code, 200)
            reg_pk = opt_reg.json()["publicKey"]
            self.assertEqual(reg_pk["rp"]["id"], "stockdata.david888.com")

            client_data_reg = json.dumps({
                "type": "webauthn.create",
                "challenge": reg_pk["challenge"],
                "origin": "https://stockdata.david888.com",
            }).encode("utf-8")
            att_obj = _encode_attestation_object("stockdata.david888.com", cred_id_raw, cose_pub, sign_count=0)

            ver_reg = self.client.post(
                "/api/v1/auth/passkey/register/verify",
                json={
                    "credential_id": cred_id_b64,
                    "client_data_json": b64url_encode(client_data_reg),
                    "attestation_object": b64url_encode(att_obj),
                    "label": "David MacBook",
                    "transports": ["internal"],
                },
                headers={**host_headers, "X-API-Key": self.API_KEY},
            )
            self.assertEqual(ver_reg.status_code, 200)
            self.assertTrue(ver_reg.json()["authenticated"])
            self.client.cookies.clear()

            # 4. Login with Passkey WITHOUT sending X-API-Key!
            opt_login = self.client.post("/api/v1/auth/passkey/login/options", headers=host_headers)
            self.assertEqual(opt_login.status_code, 200)
            login_pk = opt_login.json()["publicKey"]
            self.assertEqual(login_pk["allowCredentials"][0]["id"], cred_id_b64)

            client_data_login = json.dumps({
                "type": "webauthn.get",
                "challenge": login_pk["challenge"],
                "origin": "https://stockdata.david888.com",
            }).encode("utf-8")
            rp_hash = hashlib.sha256(b"stockdata.david888.com").digest()
            auth_data_login = rp_hash + bytes([0x05]) + struct.pack(">I", 1)
            signed_payload = auth_data_login + hashlib.sha256(client_data_login).digest()
            sig_bytes = priv_key.sign(signed_payload, ec.ECDSA(hashes.SHA256()))

            ver_login = self.client.post(
                "/api/v1/auth/passkey/login/verify",
                json={
                    "credential_id": cred_id_b64,
                    "client_data_json": b64url_encode(client_data_login),
                    "authenticator_data": b64url_encode(auth_data_login),
                    "signature": b64url_encode(sig_bytes),
                },
                headers=host_headers,
            )
            self.assertEqual(ver_login.status_code, 200)
            self.assertEqual(ver_login.json()["auth_method"], "passkey")

            # 5. Replay same login challenge MUST fail (401)
            replay = self.client.post(
                "/api/v1/auth/passkey/login/verify",
                json={
                    "credential_id": cred_id_b64,
                    "client_data_json": b64url_encode(client_data_login),
                    "authenticator_data": b64url_encode(auth_data_login),
                    "signature": b64url_encode(sig_bytes),
                },
                headers=host_headers,
            )
            self.assertEqual(replay.status_code, 401)

            # 6. Status now reports authenticated via Passkey & /backtest/runs unlocks via cookie (404 on empty DB, NOT 401)
            st1 = self.client.get("/api/v1/auth/passkey/status", headers=host_headers)
            self.assertEqual(st1.status_code, 200)
            self.assertTrue(st1.json()["authenticated"])
            self.assertEqual(st1.json()["auth_method"], "passkey")
            self.assertEqual(len(st1.json()["passkeys"]), 1)

            bt_resp = self.client.get("/api/v1/backtest/runs", headers=host_headers)
            self.assertNotEqual(bt_resp.status_code, 401)

            # 7. Cloned / non-incremented sign_count (sign_count=1 <= stored 1) rejected
            opt_login2 = self.client.post("/api/v1/auth/passkey/login/options", headers=host_headers)
            ch2 = opt_login2.json()["publicKey"]["challenge"]
            cd2 = json.dumps({"type": "webauthn.get", "challenge": ch2, "origin": "https://stockdata.david888.com"}).encode("utf-8")
            ad_clone = rp_hash + bytes([0x05]) + struct.pack(">I", 1)
            sig2 = priv_key.sign(ad_clone + hashlib.sha256(cd2).digest(), ec.ECDSA(hashes.SHA256()))
            clone_resp = self.client.post(
                "/api/v1/auth/passkey/login/verify",
                json={
                    "credential_id": cred_id_b64,
                    "client_data_json": b64url_encode(cd2),
                    "authenticator_data": b64url_encode(ad_clone),
                    "signature": b64url_encode(sig2),
                },
                headers=host_headers,
            )
            self.assertEqual(clone_resp.status_code, 401)

            # 8. Logout clears cookie and locks /backtest/runs back to 401
            self.assertEqual(self.client.post("/api/v1/auth/passkey/logout", headers=host_headers).status_code, 200)
            self.assertEqual(self.client.get("/api/v1/backtest/runs", headers=host_headers).status_code, 401)


if __name__ == "__main__":
    unittest.main()
