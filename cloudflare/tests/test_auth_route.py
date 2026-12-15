"""HTTP tests cho GET /api/auth/me và việc giữ nguyên hành vi các endpoint khác."""

from __future__ import annotations

import base64
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Stub workers/workers.asgi trước khi import worker (giống test_worker.py).
_workers = types.ModuleType("workers")
_workers_asgi = types.ModuleType("workers.asgi")


class _Default:
    pass


_workers_asgi.entrypoint = lambda app: _Default
_workers.asgi = _workers_asgi
sys.modules["workers"] = _workers
sys.modules["workers.asgi"] = _workers_asgi

import supabase_auth  # noqa: E402
import worker  # noqa: E402
from supabase_auth import (  # noqa: E402
    MAX_TOKEN_BYTES,
    AuthUnavailableError,
    InvalidTokenError,
)

SUBJECT = "0f8fad5b-d9cb-469f-a165-70867728950e"
DEEP_NESTING_DEPTH = 2998
DEEP_NESTING_KID = "key-1"


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def coordinate(fill: int) -> str:
    return b64url(bytes([fill]) * 32)


JWKS_V1 = {
    "keys": [
        {
            "kty": "EC",
            "crv": "P-256",
            "alg": "ES256",
            "use": "sig",
            "kid": DEEP_NESTING_KID,
            "x": coordinate(1),
            "y": coordinate(2),
        }
    ]
}


class StaticJWKSProvider:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        return self.payload


class AcceptingCrypto:
    def __init__(self):
        self.calls = 0

    async def verify_es256(self, jwk, signing_input, signature):
        self.calls += 1
        return True


def deeply_nested_malformed_array() -> str:
    """Mảng lồng sâu thiếu một dấu đóng.

    Python 3.13 báo RecursionError khi giải mã; Python 3.14 báo
    JSONDecodeError. Cả hai phải được chuẩn hóa thành malformed_json.
    """
    return (
        "[" * DEEP_NESTING_DEPTH
        + "]" * (DEEP_NESTING_DEPTH - 1)
    )


def deeply_nested_json_token(*, in_header: bool) -> str:
    """Token dưới 8 KiB có JSON lồng sâu malformed ở header hoặc claims."""
    nested = deeply_nested_malformed_array()
    if in_header:
        header = (
            '{"alg":"ES256","kid":"' + DEEP_NESTING_KID
            + '","typ":"JWT","x":' + nested + "}"
        )
        payload = "{}"
    else:
        header = (
            '{"alg":"ES256","kid":"' + DEEP_NESTING_KID
            + '","typ":"JWT"}'
        )
        payload = '{"x":' + nested + "}"
    signature = b64url(b"s" * 64)
    return (
        f"{b64url(header.encode('utf-8'))}."
        f"{b64url(payload.encode('utf-8'))}.{signature}"
    )


class EnvMiddleware:
    def __init__(self, app, env):
        self.app = app
        self.env = env

    async def __call__(self, scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            scope = dict(scope)
            scope["env"] = self.env
        await self.app(scope, receive, send)


def make_client(env) -> TestClient:
    return TestClient(EnvMiddleware(worker.app, env))


def assert_security_headers(response) -> None:
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


def test_auth_config_returns_only_public_config_without_auth():
    public_key = "sb_publishable_test_public_key_1234567890"
    env = {
        "SUPABASE_URL": "https://Poc-Project.supabase.co/",
        "SUPABASE_PUBLISHABLE_KEY": public_key,
        "CLOUDFLARE_API_TOKEN": "secret-worker-token",
        "OPENROUTER_API_KEY": "secret-openrouter-token",
        "SUPABASE_JWT_AUDIENCE": "authenticated",
    }
    with make_client(env) as client:
        response = client.get("/api/auth/config")

    assert response.status_code == 200
    assert response.json() == {
        "supabase_url": "https://poc-project.supabase.co",
        "supabase_publishable_key": public_key,
    }
    assert set(response.json()) == {
        "supabase_url",
        "supabase_publishable_key",
    }
    assert response.headers["cache-control"] == "no-store"
    assert "secret-worker-token" not in response.text
    assert "secret-openrouter-token" not in response.text
    assert_security_headers(response)


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"SUPABASE_URL": "https://poc-project.supabase.co"},
        {
            "SUPABASE_PUBLISHABLE_KEY": (
                "sb_publishable_test_public_key_1234567890"
            )
        },
        {
            "SUPABASE_URL": "http://poc-project.supabase.co",
            "SUPABASE_PUBLISHABLE_KEY": (
                "sb_publishable_test_public_key_1234567890"
            ),
        },
    ],
)
def test_auth_config_missing_or_invalid_configuration_is_generic_503(env):
    with make_client(env) as client:
        response = client.get("/api/auth/config")

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Cấu hình xác thực công khai chưa khả dụng."
    }
    assert "supabase_url" not in response.text
    assert "supabase_publishable_key" not in response.text
    assert_security_headers(response)


@pytest.mark.parametrize(
    "secret_key",
    [
        "sb_secret_abcdefghijklmnopqrstuvwxyz",
        "sb_publishable_service_role_1234567890",
        (
            "eyJhbGciOiJIUzI1NiJ9."
            "c2VydmljZV9yb2xl."
            "c2ln"
        ),
    ],
)
def test_auth_config_rejects_secret_or_service_role_keys(secret_key):
    env = {
        "SUPABASE_URL": "https://poc-project.supabase.co",
        "SUPABASE_PUBLISHABLE_KEY": secret_key,
    }
    with make_client(env) as client:
        response = client.get("/api/auth/config")

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Cấu hình xác thực công khai chưa khả dụng."
    }
    assert secret_key not in response.text
    assert "supabase_publishable_key" not in response.text
    assert_security_headers(response)


def test_auth_me_returns_verified_user_id(monkeypatch):
    captured = {}

    async def fake_authenticate(authorization, env, *, now=None):
        captured["authorization"] = authorization
        captured["env"] = env
        return SimpleNamespace(subject=SUBJECT)

    monkeypatch.setattr(worker, "authenticate_request", fake_authenticate)
    env = {"SUPABASE_URL": "https://poc-project.supabase.co"}

    with make_client(env) as client:
        response = client.get(
            "/api/auth/me",
            headers={"Authorization": "Bearer synthetic.jwt.token"},
        )

    assert response.status_code == 200
    assert response.json() == {"user_id": SUBJECT}
    assert captured["authorization"] == "Bearer synthetic.jwt.token"
    assert captured["env"] is env
    assert_security_headers(response)


def test_auth_me_missing_header_is_401_without_network():
    env = {"SUPABASE_URL": "https://poc-project.supabase.co"}

    with make_client(env) as client:
        response = client.get("/api/auth/me")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["detail"] == (
        "Access token không hợp lệ hoặc đã hết hạn."
    )
    assert_security_headers(response)


@pytest.mark.parametrize("authorization", ["Basic abc", "Bearer", "Bearer a b"])
def test_auth_me_non_bearer_scheme_is_401(authorization):
    env = {"SUPABASE_URL": "https://poc-project.supabase.co"}

    with make_client(env) as client:
        response = client.get(
            "/api/auth/me",
            headers={"Authorization": authorization},
        )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_auth_me_malformed_jwt_is_401_without_network():
    env = {"SUPABASE_URL": "https://poc-project.supabase.co"}

    with make_client(env) as client:
        response = client.get(
            "/api/auth/me",
            headers={"Authorization": "Bearer not-a-jwt"},
        )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("in_header", [True, False], ids=["header", "claims"])
def test_auth_me_deeply_nested_json_is_401(monkeypatch, in_header):
    provider = StaticJWKSProvider(JWKS_V1)
    crypto = AcceptingCrypto()
    monkeypatch.setattr(
        supabase_auth, "JWKSProvider", lambda url: provider
    )
    monkeypatch.setattr(supabase_auth, "_WEB_CRYPTO", crypto)
    monkeypatch.setattr(supabase_auth, "_CACHE_REGISTRY", {})

    token = deeply_nested_json_token(in_header=in_header)
    assert len(token.encode("utf-8")) <= MAX_TOKEN_BYTES
    if not in_header:
        header_segment = token.split(".")[0]
        header_json = base64.urlsafe_b64decode(
            header_segment + "=" * (-len(header_segment) % 4)
        ).decode("utf-8")
        assert f'"kid":"{DEEP_NESTING_KID}"' in header_json
        assert JWKS_V1["keys"][0]["kid"] == DEEP_NESTING_KID
    env = {"SUPABASE_URL": "https://poc-project.supabase.co"}

    with make_client(env) as client:
        response = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {
        "detail": "Access token không hợp lệ hoặc đã hết hạn."
    }
    assert_security_headers(response)
    if in_header:
        assert provider.calls == 0
        assert crypto.calls == 0
    else:
        assert provider.calls == 1
        assert crypto.calls == 1


@pytest.mark.parametrize(
    "code",
    ["invalid_signature", "expired", "unknown_kid", "malformed_token"],
)
def test_auth_me_invalid_token_is_401_without_leaking_details(
    monkeypatch, code
):
    async def fake_authenticate(authorization, env, *, now=None):
        raise InvalidTokenError(code)

    monkeypatch.setattr(worker, "authenticate_request", fake_authenticate)
    token = "header.payload.signature"

    with make_client({}) as client:
        response = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {
        "detail": "Access token không hợp lệ hoặc đã hết hạn."
    }
    assert code not in response.text
    assert token not in response.text
    assert_security_headers(response)


def test_auth_me_missing_configuration_is_503():
    with make_client({}) as client:
        response = client.get(
            "/api/auth/me",
            headers={"Authorization": "Bearer synthetic.jwt.token"},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Xác thực chưa được cấu hình trên Worker."
    )
    assert "www-authenticate" not in response.headers
    assert_security_headers(response)


def test_auth_me_jwks_unavailable_is_503(monkeypatch):
    async def fake_authenticate(authorization, env, *, now=None):
        raise AuthUnavailableError("jwks_unavailable")

    monkeypatch.setattr(worker, "authenticate_request", fake_authenticate)
    env = {"SUPABASE_URL": "https://poc-project.supabase.co"}

    with make_client(env) as client:
        response = client.get(
            "/api/auth/me",
            headers={"Authorization": "Bearer synthetic.jwt.token"},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Dịch vụ xác thực hiện không khả dụng."
    )
    assert "jwks_unavailable" not in response.text
    assert_security_headers(response)


def test_auth_me_requires_worker_environment():
    with make_client(None) as client:
        response = client.get("/api/auth/me")

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Worker environment không khả dụng."
    )


def test_auth_me_rejects_post():
    env = {"SUPABASE_URL": "https://poc-project.supabase.co"}

    with make_client(env) as client:
        response = client.post("/api/auth/me")

    assert response.status_code == 405


PDF_BYTES = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"
DOC_ID = "11111111-1111-4111-8111-111111111111"
PROTECTED_ENV = {
    "SUPABASE_URL": "https://poc-project.supabase.co",
    "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_test_public_key_1234567890",
}


def _protected_request(client, path, method):
    if method == "GET":
        return client.get(path)
    if path == "/upload-pdf":
        return client.post(
            path,
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
    return client.post(
        path,
        json={"question": "What?", "document_id": DOC_ID},
    )


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/upload-pdf"),
        ("GET", "/documents"),
        ("POST", "/api/search"),
        ("POST", "/ask"),
    ],
)
@pytest.mark.parametrize(
    "authorization",
    [None, "Bearer not-a-jwt"],
)
def test_rag_endpoints_require_valid_jwt_without_downstream_calls(
    monkeypatch, method, path, authorization
):
    def forbidden(*args, **kwargs):
        raise AssertionError("registry/AI Search must not be called")

    monkeypatch.setattr(worker.DocumentRegistryClient, "from_env", forbidden)
    monkeypatch.setattr(worker.AISearchClient, "from_env", forbidden)
    headers = {}
    if authorization is not None:
        headers["Authorization"] = authorization

    with make_client(PROTECTED_ENV) as client:
        if method == "GET":
            response = client.get(path, headers=headers)
        elif path == "/upload-pdf":
            response = client.post(
                path,
                headers=headers,
                files={
                    "file": ("report.pdf", PDF_BYTES, "application/pdf")
                },
            )
        else:
            response = client.post(
                path,
                headers=headers,
                json={"question": "What?", "document_id": DOC_ID},
            )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {
        "detail": "Access token không hợp lệ hoặc đã hết hạn."
    }
    assert_security_headers(response)


def test_health_and_static_remain_open():
    with make_client({}) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
