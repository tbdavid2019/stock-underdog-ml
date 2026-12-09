/**
 * api/static/js/passkey-auth.js
 * Native WebAuthn / Passkey client helper (kept separate from read-only backtest-paper.js).
 */

export function isWebAuthnSupported() {
    return (
        typeof window !== 'undefined' &&
        typeof window.PublicKeyCredential !== 'undefined' &&
        typeof navigator !== 'undefined' &&
        navigator.credentials &&
        typeof navigator.credentials.create === 'function' &&
        typeof navigator.credentials.get === 'function'
    );
}

export function bufferToBase64url(buf) {
    const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    let binary = '';
    for (let i = 0; i < bytes.byteLength; i += 1) {
        binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

export function base64urlToBuffer(b64url) {
    const clean = String(b64url || '').replace(/-/g, '+').replace(/_/g, '/');
    const pad = clean.length % 4 === 0 ? '' : '='.repeat(4 - (clean.length % 4));
    const binary = atob(clean + pad);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
        bytes[i] = binary.charCodeAt(i);
    }
    return bytes.buffer;
}

function authHeaders(apiKey = null, hasBody = true) {
    const h = { Accept: 'application/json' };
    if (hasBody) h['Content-Type'] = 'application/json';
    if (typeof apiKey === 'string' && apiKey.trim()) {
        h['X-API-Key'] = apiKey.trim();
    }
    return h;
}

async function parseJsonOrThrow(res, fallbackMsg) {
    let data = {};
    try {
        data = await res.json();
    } catch (_) {}
    if (!res.ok) {
        throw new Error(data.detail || fallbackMsg || `HTTP ${res.status}`);
    }
    return data;
}

export async function fetchPasskeyStatus(apiKey = null) {
    const res = await fetch('/api/v1/auth/passkey/status', {
        method: 'GET',
        credentials: 'same-origin',
        headers: authHeaders(apiKey, false),
    });
    return await parseJsonOrThrow(res, '無法取得 Passkey 狀態');
}

export async function registerPasskeyDevice({ apiKey = null, label = '我的 Passkey' } = {}) {
    if (!isWebAuthnSupported()) {
        throw new Error('此瀏覽器或環境不支援 WebAuthn / Passkey（需 HTTPS 或 localhost）');
    }
    const optRes = await fetch('/api/v1/auth/passkey/register/options', {
        method: 'POST',
        credentials: 'same-origin',
        headers: authHeaders(apiKey, true),
        body: JSON.stringify({ label }),
    });
    const optData = await parseJsonOrThrow(optRes, '無法取得 Passkey 註冊挑戰');
    const pk = optData.publicKey;
    const creationOptions = {
        ...pk,
        challenge: base64urlToBuffer(pk.challenge),
        user: {
            ...pk.user,
            id: base64urlToBuffer(pk.user.id),
        },
        excludeCredentials: (pk.excludeCredentials || []).map((c) => ({
            ...c,
            id: base64urlToBuffer(c.id),
        })),
    };

    const cred = await navigator.credentials.create({ publicKey: creationOptions });
    if (!cred) {
        throw new Error('Passkey 註冊已取消');
    }
    const transports = typeof cred.response.getTransports === 'function'
        ? cred.response.getTransports()
        : [];

    const verifyRes = await fetch('/api/v1/auth/passkey/register/verify', {
        method: 'POST',
        credentials: 'same-origin',
        headers: authHeaders(apiKey, true),
        body: JSON.stringify({
            credential_id: cred.id || bufferToBase64url(cred.rawId),
            client_data_json: bufferToBase64url(cred.response.clientDataJSON),
            attestation_object: bufferToBase64url(cred.response.attestationObject),
            label,
            transports,
        }),
    });
    return await parseJsonOrThrow(verifyRes, 'Passkey 註冊驗證失敗');
}

export async function loginWithPasskey() {
    if (!isWebAuthnSupported()) {
        throw new Error('此瀏覽器或環境不支援 WebAuthn / Passkey（需 HTTPS 或 localhost）');
    }
    const optRes = await fetch('/api/v1/auth/passkey/login/options', {
        method: 'POST',
        credentials: 'same-origin',
        headers: authHeaders(null, true),
        body: JSON.stringify({}),
    });
    const optData = await parseJsonOrThrow(optRes, '無法取得 Passkey 登入挑戰');
    const pk = optData.publicKey;
    const requestOptions = {
        ...pk,
        challenge: base64urlToBuffer(pk.challenge),
        allowCredentials: (pk.allowCredentials || []).map((c) => ({
            ...c,
            id: base64urlToBuffer(c.id),
        })),
    };

    const assertion = await navigator.credentials.get({ publicKey: requestOptions });
    if (!assertion) {
        throw new Error('Passkey 登入已取消');
    }

    const verifyRes = await fetch('/api/v1/auth/passkey/login/verify', {
        method: 'POST',
        credentials: 'same-origin',
        headers: authHeaders(null, true),
        body: JSON.stringify({
            credential_id: assertion.id || bufferToBase64url(assertion.rawId),
            client_data_json: bufferToBase64url(assertion.response.clientDataJSON),
            authenticator_data: bufferToBase64url(assertion.response.authenticatorData),
            signature: bufferToBase64url(assertion.response.signature),
        }),
    });
    return await parseJsonOrThrow(verifyRes, 'Passkey 登入驗證失敗');
}

export async function logoutPasskeySession() {
    const res = await fetch('/api/v1/auth/passkey/logout', {
        method: 'POST',
        credentials: 'same-origin',
        headers: authHeaders(null, false),
    });
    return await parseJsonOrThrow(res, '登出失敗');
}

export async function deletePasskeyCredential(credentialId, apiKey = null) {
    const res = await fetch(`/api/v1/auth/passkey/credentials/${encodeURIComponent(credentialId)}`, {
        method: 'DELETE',
        credentials: 'same-origin',
        headers: authHeaders(apiKey, false),
    });
    return await parseJsonOrThrow(res, '移除 Passkey 失敗');
}
