"""Isolated tests for the Supabase Auth REST client and signup interpretation.

No real Supabase calls are made here. Runtime integration is executed separately
through the local Workers runtime.
"""

from __future__ import annotations

import asyncio
import functools
import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

POC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POC_DIR))
# The local POC uses a hard link; a clean CI checkout falls back to the tracked
# production transport in cloudflare/.
sys.path.append(str(POC_DIR.parent))

from auth_client import AuthClient, AuthTransportError  # noqa: E402

# Stub the Workers SDK so poc_auth_worker can be imported under CPython.
_workers = types.ModuleType("workers")


class _Response:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _WorkerEntrypoint:
    pass


_workers.Response = _Response
_workers.WorkerEntrypoint = _WorkerEntrypoint
sys.modules["workers"] = _workers

import poc_auth_worker as worker  # noqa: E402
import run_auth_poc as controller  # noqa: E402

BASE = "https://poc.supabase.co/auth/v1"
KEY = "sb_publishable_test_public_key_1234567890"
EMAIL = "user-a@example.test"


def async_test(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


class Recorder:
    def __init__(self, response: httpx.Response):
        self.response = response
        self.request: httpx.Request | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.request = request
        return self.response


def make_client(handler) -> tuple[AuthClient, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url=BASE,
    )
    return (
        AuthClient(base_url=BASE, apikey=KEY, http_client=http_client),
        http_client,
    )


def json_response(status: int, payload: Any, headers=None) -> httpx.Response:
    return httpx.Response(
        status,
        json=payload,
        headers=headers or {"content-type": "application/json"},
    )


# --- Headers and basic responses ------------------------------------------


@async_test
async def test_signup_sends_publishable_key_and_json() -> None:
    rec = Recorder(json_response(200, {"id": "user-id", "identities": [{}]}))
    client, http = make_client(rec)
    try:
        result = await client.signup(EMAIL, "not-a-real-password")
    finally:
        await http.aclose()

    assert result.status == 200
    assert result.ok
    assert rec.request.headers["apikey"] == KEY
    assert rec.request.headers["content-type"].startswith("application/json")
    assert "authorization" not in rec.request.headers
    assert rec.request.url.path.endswith("/auth/v1/signup")


@async_test
async def test_login_uses_password_grant() -> None:
    rec = Recorder(json_response(200, {"access_token": "a", "refresh_token": "r"}))
    client, http = make_client(rec)
    try:
        result = await client.login(EMAIL, "wrong")
    finally:
        await http.aclose()

    assert result.ok
    assert "grant_type=password" in str(rec.request.url)
    assert rec.request.headers["apikey"] == KEY


@async_test
async def test_current_user_and_logout_send_bearer() -> None:
    for method, expected_path in (
        ("get_user", "/user"),
        ("logout", "/logout"),
    ):
        rec = Recorder(
            httpx.Response(204) if method == "logout" else json_response(200, {"id": "u"})
        )
        client, http = make_client(rec)
        try:
            result = await getattr(client, method)("access-token")
        finally:
            await http.aclose()
        assert result.status in {200, 204}
        assert rec.request.headers["authorization"] == "Bearer access-token"
        assert expected_path in rec.request.url.path or expected_path in str(rec.request.url)


@async_test
async def test_refresh_and_recovery_requests() -> None:
    refresh_rec = Recorder(
        json_response(200, {"access_token": "new-a", "refresh_token": "new-r"})
    )
    client, http = make_client(refresh_rec)
    try:
        refreshed = await client.refresh("old-refresh")
    finally:
        await http.aclose()
    assert refreshed.status == 200
    assert refreshed.payload["refresh_token"] == "new-r"
    assert "grant_type=refresh_token" in str(refresh_rec.request.url)
    assert b"old-refresh" in refresh_rec.request.content

    for status, accepted in ((200, True), (422, False)):
        recover_rec = Recorder(json_response(status, {"message": "upstream"}))
        client, http = make_client(recover_rec)
        try:
            result = await client.recover(EMAIL)
        finally:
            await http.aclose()
        assert result.status == status
        assert result.ok is accepted
        assert EMAIL.encode() in recover_rec.request.content


# --- Status/error preservation --------------------------------------------


@async_test
async def test_duplicate_email_status_is_preserved() -> None:
    rec = Recorder(
        json_response(422, {"error_code": "email_exists", "msg": "User already registered"})
    )
    client, http = make_client(rec)
    try:
        result = await client.signup(EMAIL, "x")
    finally:
        await http.aclose()
    assert result.status == 422
    assert result.error_code == "email_exists"


@async_test
async def test_401_422_429_mapping() -> None:
    for status, expected in ((401, "unauthorized"), (422, "unprocessable"), (429, "rate_limited")):
        rec = Recorder(json_response(status, {"message": "upstream"}))
        client, http = make_client(rec)
        try:
            result = await client.login(EMAIL, "x")
        finally:
            await http.aclose()
        assert result.status == status
        assert result.error_code == expected


@async_test
async def test_empty_204_logout_is_handled() -> None:
    rec = Recorder(httpx.Response(204))
    client, http = make_client(rec)
    try:
        result = await client.logout("access-token")
    finally:
        await http.aclose()
    assert result.status == 204
    assert result.payload is None
    assert result.body_bytes == 0


@async_test
async def test_malformed_json_is_not_treated_as_success_payload() -> None:
    rec = Recorder(
        httpx.Response(
            200,
            content=b"{not-json",
            headers={"content-type": "application/json"},
        )
    )
    client, http = make_client(rec)
    try:
        result = await client.refresh("refresh-token")
    finally:
        await http.aclose()
    assert result.status == 200
    assert result.payload is None
    assert result.error_code is None


@async_test
async def test_redirect_status_is_surfaced_not_followed() -> None:
    rec = Recorder(
        httpx.Response(
            302,
            headers={"location": "https://example.invalid/elsewhere"},
        )
    )
    client, http = make_client(rec)
    try:
        result = await client.health()
    finally:
        await http.aclose()
    assert result.status == 302
    assert result.ok is False


# --- Transport failures ----------------------------------------------------


@async_test
async def test_timeout_maps_to_transport_error() -> None:
    def handler(request):
        raise httpx.ReadTimeout("synthetic timeout", request=request)

    client, http = make_client(handler)
    try:
        with pytest.raises(AuthTransportError) as exc_info:
            await client.health()
    finally:
        await http.aclose()
    assert exc_info.value.kind == "timeout"


@async_test
async def test_network_failure_maps_to_transport_error() -> None:
    def handler(request):
        raise httpx.ConnectError("synthetic failure", request=request)

    client, http = make_client(handler)
    try:
        with pytest.raises(AuthTransportError) as exc_info:
            await client.health()
    finally:
        await http.aclose()
    assert exc_info.value.kind == "transport"


# --- Signup interpretation in the Worker ----------------------------------


class FakeHTTP:
    async def aclose(self) -> None:
        return None


class FakeAuth:
    def __init__(self, response):
        self.response = response

    async def signup(self, email, password):
        return self.response


def fake_client(monkeypatch, response):
    monkeypatch.setattr(
        worker,
        "_client",
        lambda apikey: (FakeAuth(response), FakeHTTP()),
    )
    worker._SIGNUP_ATTEMPTED = False


def auth_response(status: int, payload: Any) -> worker.AuthResponse:
    return worker.AuthResponse(
        status=status,
        payload=payload,
        content_type="application/json",
        body_bytes=len(json.dumps(payload)),
        elapsed_ms=1.0,
    )


@async_test
async def test_signup_requires_email_confirmation(monkeypatch) -> None:
    payload = {
        "id": "user-id",
        "identities": [{"provider": "email"}],
        "email_confirmed_at": None,
        "confirmation_sent_at": "2026-12-11T00:00:00Z",
    }
    fake_client(monkeypatch, auth_response(200, payload))
    result = await worker._signup(KEY, EMAIL, "pw")
    assert result["stop"] is False
    assert result["confirmation_required"] is True
    assert result["session_present"] is False


@async_test
async def test_signup_auto_confirmed_has_session(monkeypatch) -> None:
    payload = {
        "id": "user-id",
        "identities": [{"provider": "email"}],
        "email_confirmed_at": "2026-12-11T00:00:00Z",
        "access_token": "synthetic-access",
        "refresh_token": "synthetic-refresh",
    }
    fake_client(monkeypatch, auth_response(200, payload))
    result = await worker._signup(KEY, EMAIL, "pw")
    assert result["stop"] is False
    assert result["confirmation_required"] is False
    assert result["session_present"] is True


@async_test
async def test_signup_duplicate_email_stops(monkeypatch) -> None:
    fake_client(
        monkeypatch,
        auth_response(422, {"error_code": "email_exists", "msg": "already registered"}),
    )
    result = await worker._signup(KEY, EMAIL, "pw")
    assert result["stop"] is True
    assert result["email_exists"] is True


@async_test
async def test_signup_empty_identities_is_ambiguous_and_stops(monkeypatch) -> None:
    fake_client(
        monkeypatch,
        auth_response(200, {"id": "user-id", "identities": []}),
    )
    result = await worker._signup(KEY, EMAIL, "pw")
    assert result["stop"] is True
    assert result["ambiguous_identities"] is True


@async_test
async def test_signup_cannot_be_attempted_twice(monkeypatch) -> None:
    fake_client(
        monkeypatch,
        auth_response(200, {"id": "u", "identities": [{}], "confirmation_sent_at": "x"}),
    )
    first = await worker._signup(KEY, EMAIL, "pw")
    second = await worker._signup(KEY, EMAIL, "pw")
    assert first["stop"] is False
    assert second["stop"] is True
    assert second["reason"] == "signup_already_attempted"


@async_test
async def test_resume_mode_blocks_signup_without_calling_upstream(monkeypatch) -> None:
    def must_not_call(*args, **kwargs):
        raise AssertionError("resume mode must not construct an Auth client")

    worker._SIGNUP_ATTEMPTED = False
    worker._RESUME_MODE = True
    monkeypatch.setattr(worker, "_client", must_not_call)
    try:
        result = await worker._signup(KEY, EMAIL, "pw")
    finally:
        worker._RESUME_MODE = False
    assert result["stop"] is True
    assert result["reason"] == "resume_mode_signup_forbidden"


def test_signup_allowed_matrix() -> None:
    assert controller.signup_allowed(resume_existing=False, marker_exists=False) is True
    assert controller.signup_allowed(resume_existing=False, marker_exists=True) is False
    assert controller.signup_allowed(resume_existing=True, marker_exists=False) is False
    assert controller.signup_allowed(resume_existing=True, marker_exists=True) is False


def test_non_json_response_diagnostics_never_include_body() -> None:
    result = controller._decode_local_response(
        503,
        b"<html>upstream-secret-looking-text</html>",
        "text/html",
    )
    assert result["error"] == "non_json_response"
    assert result["http_status"] == 503
    assert result["content_type"] == "text/html"
    assert result["body_bytes"] == len(b"<html>upstream-secret-looking-text</html>")
    assert "upstream-secret-looking-text" not in json.dumps(result)


def test_sanitize_keeps_diagnostics_but_drops_tokens() -> None:
    sanitized = controller._sanitize(
        {
            "ok": False,
            "error": "non_json_response",
            "http_status": 503,
            "content_type": "text/html",
            "body_bytes": 12,
            "access_token": "must-not-appear",
            "refresh_token": "must-not-appear",
        }
    )
    assert sanitized["http_status"] == 503
    assert sanitized["content_type"] == "text/html"
    assert sanitized["body_bytes"] == 12
    assert "access_token" not in sanitized
    assert "refresh_token" not in sanitized


def test_resume_flag_parsing(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_auth_poc.py", "--resume-existing"])
    assert controller._parse_args().resume_existing is True
    monkeypatch.setattr(sys, "argv", ["run_auth_poc.py"])
    assert controller._parse_args().resume_existing is False
