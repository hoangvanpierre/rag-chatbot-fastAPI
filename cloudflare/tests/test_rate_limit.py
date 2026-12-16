"""Offline tests cho adapter và tích hợp Workers Rate Limiting."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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

import worker  # noqa: E402
from ai_search import ItemRecord, SearchChunk, UploadedItem  # noqa: E402
from document_names import build_registry_item_key  # noqa: E402
from openrouter import GenerationResult  # noqa: E402
from rate_limit import (  # noqa: E402
    RateLimitExceededError,
    RateLimiterUnavailableError,
    enforce_rate_limit,
)
from supabase_auth import InvalidTokenError  # noqa: E402
from supabase_documents import DocumentPage, DocumentRecord  # noqa: E402

USER_A = "0f8fad5b-d9cb-469f-a165-70867728950e"
USER_B = "8a7b6c5d-4e3f-4a2b-9c1d-0e1f2a3b4c5d"
TOKEN_A = "token-a"
TOKEN_B = "token-b"
DOC_ID = "11111111-1111-4111-8111-111111111111"
PDF_BYTES = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"
CREATED_AT = "2026-12-15T00:00:00+00:00"

RATE_LIMIT_429_DETAIL = (
    "Bạn đã gửi quá nhiều yêu cầu. Vui lòng thử lại sau."
)
RATE_LIMIT_503_DETAIL = (
    "Dịch vụ giới hạn tần suất hiện không khả dụng. Vui lòng thử lại sau."
)

ROUTE_CASES = [
    pytest.param("POST", "/upload-pdf", 5, id="upload-pdf"),
    pytest.param("GET", "/documents", 1, id="documents"),
    pytest.param("POST", "/api/search", 4, id="api-search"),
    pytest.param("POST", "/ask", 10, id="ask"),
]

_UNSET = object()


@dataclass(frozen=True)
class JsOptions:
    """Đại diện cho plain JavaScript object sau bước JSON.parse giả lập."""

    payload: dict[str, Any]


@pytest.fixture(autouse=True)
def fake_js_module(monkeypatch):
    parse_calls: list[str] = []

    class FakeJSON:
        @staticmethod
        def parse(serialized: str):
            parse_calls.append(serialized)
            return JsOptions(json.loads(serialized))

    module = types.ModuleType("js")
    module.JSON = FakeJSON
    monkeypatch.setitem(sys.modules, "js", module)
    return parse_calls


class FakeRateLimiterBinding:
    def __init__(
        self,
        *,
        limit: int = 60,
        forced_success: object = _UNSET,
        error: Exception | None = None,
        result: object = _UNSET,
    ) -> None:
        self.limit_value = limit
        self.forced_success = forced_success
        self.error = error
        self.result = result
        self.raw_calls: list[object] = []
        self.calls: list[dict[str, object]] = []
        self.counts: dict[str, int] = {}

    async def limit(self, options: object):
        self.raw_calls.append(options)
        if isinstance(options, JsOptions):
            payload = options.payload
        elif isinstance(options, dict):
            payload = options
        else:
            payload = {
                "key": getattr(options, "key", None),
                "delta": getattr(options, "delta", None),
            }
        self.calls.append(
            {"key": payload.get("key"), "delta": payload.get("delta")}
        )
        if self.error is not None:
            raise self.error
        if self.result is not _UNSET:
            return self.result
        if self.forced_success is not _UNSET:
            return SimpleNamespace(success=self.forced_success)
        key = payload.get("key")
        delta = payload.get("delta")
        count = self.counts.get(key, 0)
        if count >= self.limit_value:
            return SimpleNamespace(success=False)
        self.counts[key] = count + delta
        return SimpleNamespace(success=True)


class EnvMiddleware:
    def __init__(self, app, env):
        self.app = app
        self.env = env

    async def __call__(self, scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            scope = dict(scope)
            scope["env"] = self.env
        await self.app(scope, receive, send)


def make_client(env, authorization: str | None = f"Bearer {TOKEN_A}") -> TestClient:
    headers = {}
    if authorization is not None:
        headers["Authorization"] = authorization
    return TestClient(EnvMiddleware(worker.app, env), headers=headers)


def request_route(client: TestClient, method: str, path: str):
    if path == "/upload-pdf":
        return client.request(
            method,
            path,
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
    if path in {"/api/search", "/ask"}:
        return client.request(
            method,
            path,
            json={"question": "What?", "document_id": DOC_ID},
        )
    return client.request(method, path)


def owner_for_token(token: str) -> str | None:
    if token == TOKEN_A:
        return USER_A
    if token == TOKEN_B:
        return USER_B
    return None


class RouteState:
    def __init__(self) -> None:
        self.registry_calls: list[tuple[object, ...]] = []
        self.ai_calls: list[tuple[object, ...]] = []
        self.openrouter_calls: list[object] = []
        key = build_registry_item_key(DOC_ID)
        self.items: dict[str, ItemRecord] = {
            key: ItemRecord(
                id="item-1",
                key=key,
                status="completed",
                chunks_count=1,
                metadata={
                    "document_id": DOC_ID,
                    "document_name": "report.pdf",
                },
            )
        }

    def downstream_call_count(self) -> int:
        return (
            len(self.registry_calls)
            + len(self.ai_calls)
            + len(self.openrouter_calls)
        )


class FakeRegistrySession:
    def __init__(self, state: RouteState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def list_owned_documents(
        self,
        access_token,
        owner_id,
        *,
        active_only=True,
        page=1,
        page_size=50,
    ):
        self.state.registry_calls.append(
            ("list", owner_id, active_only, page, page_size)
        )
        return DocumentPage(
            records=[],
            page=page,
            page_size=page_size,
            has_more=False,
            next_page=None,
        )

    async def get_owned_document(
        self,
        access_token,
        document_id,
        *,
        owner_id=None,
        include_revoked=False,
    ):
        self.state.registry_calls.append(
            ("get", document_id, owner_id, include_revoked)
        )
        if document_id != DOC_ID:
            return None
        token_owner = owner_for_token(access_token)
        if owner_id is not None:
            if token_owner is None or token_owner.lower() != owner_id.lower():
                return None
        owner = owner_id or token_owner
        if owner is None:
            return None
        return DocumentRecord(
            document_id=DOC_ID,
            owner_id=owner,
            document_name="report.pdf",
            created_at=CREATED_AT,
            revoked_at=None,
        )

    async def create_document(self, access_token, document_name):
        self.state.registry_calls.append(("create", document_name))
        owner = owner_for_token(access_token)
        if owner is None:
            raise AssertionError("unexpected access token")
        return DocumentRecord(
            document_id=DOC_ID,
            owner_id=owner,
            document_name=document_name,
            created_at=CREATED_AT,
            revoked_at=None,
        )

    async def revoke_document(
        self, access_token, document_id, *, owner_id
    ):
        self.state.registry_calls.append(("revoke", document_id, owner_id))
        return None


class FakeAISearchSession:
    def __init__(self, state: RouteState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def upload_item(
        self,
        filename,
        content,
        *,
        document_id=None,
        item_key=None,
        document_name=None,
        wait_for_completion=False,
    ):
        self.state.ai_calls.append(
            ("upload", filename, document_id, item_key, document_name)
        )
        key = item_key or build_registry_item_key(document_id or DOC_ID)
        metadata = {
            "document_id": document_id,
            "document_name": document_name,
        }
        self.state.items[key] = ItemRecord(
            id="item-1",
            key=key,
            status="completed",
            chunks_count=1,
            metadata=metadata,
        )
        return UploadedItem(
            document_id=document_id,
            document_name=document_name,
            item_id="item-1",
            key=key,
            status="completed",
            chunk_count=1,
            metadata=metadata,
        )

    async def find_item_by_key(self, key, *, timeout=None):
        self.state.ai_calls.append(("find", key))
        return self.state.items.get(key)

    async def search_chunks(self, question, document_id, *, top_k=5):
        self.state.ai_calls.append(("search", question, document_id, top_k))
        return [
            SearchChunk(
                text="Context passage for the answer.",
                score=0.9,
                chunk_id="chunk-1",
                document_id=document_id,
                document_name="report.pdf",
                item_key=build_registry_item_key(document_id),
            )
        ]


class FakeOpenRouterSession:
    def __init__(self, state: RouteState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def complete(self, messages):
        self.state.openrouter_calls.append(messages)
        return GenerationResult(
            answer="Câu trả lời thử nghiệm.",
            model="test-model",
            usage={
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
        )


@pytest.fixture
def route_runtime(monkeypatch):
    state = RouteState()

    async def fake_authenticate(authorization, env, *, now=None):
        if authorization == f"Bearer {TOKEN_A}":
            return SimpleNamespace(subject=USER_A)
        if authorization == f"Bearer {TOKEN_B}":
            return SimpleNamespace(subject=USER_B)
        raise InvalidTokenError("missing_token")

    class FakeRegistryClient:
        @classmethod
        def from_env(cls, env, **kwargs):
            return FakeRegistrySession(state)

    class FakeAISearchClient:
        @classmethod
        def from_env(cls, env):
            return FakeAISearchSession(state)

    class FakeOpenRouterClient:
        @classmethod
        def from_env(cls, env):
            return FakeOpenRouterSession(state)

    monkeypatch.setattr(worker, "authenticate_request", fake_authenticate)
    monkeypatch.setattr(worker, "DocumentRegistryClient", FakeRegistryClient)
    monkeypatch.setattr(worker, "AISearchClient", FakeAISearchClient)
    monkeypatch.setattr(worker, "OpenRouterClient", FakeOpenRouterClient)
    return state


class FakeAssetResponse:
    status = 200
    headers = {"content-type": "text/plain"}

    async def bytes(self):
        return b"asset-body"


class FakeAssets:
    def __init__(self) -> None:
        self.urls: list[str] = []

    async def fetch(self, url: str):
        self.urls.append(url)
        return FakeAssetResponse()


@pytest.mark.parametrize(
    "env_factory",
    [
        pytest.param(lambda binding: {"RATE_LIMITER": binding}, id="mapping"),
        pytest.param(
            lambda binding: SimpleNamespace(RATE_LIMITER=binding),
            id="attribute",
        ),
    ],
)
def test_adapter_binding_lookup_key_delta_and_js_object_conversion(
    env_factory, fake_js_module
):
    binding = FakeRateLimiterBinding()
    env = env_factory(binding)

    asyncio.run(enforce_rate_limit(env, USER_A, 10))

    assert binding.calls == [{"key": USER_A, "delta": 10}]
    assert len(binding.raw_calls) == 1
    options = binding.raw_calls[0]
    assert isinstance(options, JsOptions)
    assert set(options.payload) == {"key", "delta"}
    assert len(fake_js_module) == 1
    assert json.loads(fake_js_module[0]) == {"key": USER_A, "delta": 10}


def test_adapter_requires_explicit_true_success():
    allowed = FakeRateLimiterBinding(result=SimpleNamespace(success=True))
    asyncio.run(
        enforce_rate_limit({"RATE_LIMITER": allowed}, USER_A, 5)
    )
    assert len(allowed.raw_calls) == 1

    mapping_allowed = FakeRateLimiterBinding(
        result={"success": True}
    )
    asyncio.run(
        enforce_rate_limit({"RATE_LIMITER": mapping_allowed}, USER_A, 5)
    )

    denied = FakeRateLimiterBinding(result=SimpleNamespace(success=False))
    with pytest.raises(RateLimitExceededError):
        asyncio.run(enforce_rate_limit({"RATE_LIMITER": denied}, USER_A, 5))


@pytest.mark.parametrize("env", [None, {}, SimpleNamespace()])
def test_adapter_missing_binding_fails_closed(env):
    with pytest.raises(RateLimiterUnavailableError) as exc_info:
        asyncio.run(enforce_rate_limit(env, USER_A, 1))
    assert exc_info.value.code == "missing_binding"


def test_adapter_missing_limit_method_fails_closed():
    with pytest.raises(RateLimiterUnavailableError) as exc_info:
        asyncio.run(
            enforce_rate_limit(
                {"RATE_LIMITER": SimpleNamespace()}, USER_A, 1
            )
        )
    assert exc_info.value.code == "missing_limit_method"


@pytest.mark.parametrize(
    "result",
    [
        None,
        SimpleNamespace(),
        SimpleNamespace(success="true"),
        SimpleNamespace(success=1),
        SimpleNamespace(success=0),
        {"other": True},
        {"success": None},
        "success",
    ],
)
def test_adapter_malformed_result_fails_closed(result):
    binding = FakeRateLimiterBinding(result=result)
    with pytest.raises(RateLimiterUnavailableError) as exc_info:
        asyncio.run(
            enforce_rate_limit({"RATE_LIMITER": binding}, USER_A, 1)
        )
    assert exc_info.value.code == "invalid_result"


def test_adapter_binding_exception_fails_closed_without_leaking():
    binding = FakeRateLimiterBinding(
        error=RuntimeError("internal binding detail")
    )
    with pytest.raises(RateLimiterUnavailableError) as exc_info:
        asyncio.run(
            enforce_rate_limit({"RATE_LIMITER": binding}, USER_A, 1)
        )
    assert exc_info.value.code == "limit_call_failed"
    assert "internal binding detail" not in str(exc_info.value)


def test_adapter_sync_call_exception_fails_closed():
    class SyncRaisingBinding:
        def limit(self, options):
            raise RuntimeError("sync failure")

    with pytest.raises(RateLimiterUnavailableError) as exc_info:
        asyncio.run(
            enforce_rate_limit(
                {"RATE_LIMITER": SyncRaisingBinding()}, USER_A, 1
            )
        )
    assert exc_info.value.code == "limit_call_failed"


@pytest.mark.parametrize(
    "user_id",
    [None, "", "   ", " user ", "bad user", "line\nbreak", 123],
)
def test_adapter_invalid_subject_fails_safely(user_id):
    binding = FakeRateLimiterBinding()
    with pytest.raises(RateLimiterUnavailableError) as exc_info:
        asyncio.run(
            enforce_rate_limit({"RATE_LIMITER": binding}, user_id, 1)
        )
    assert exc_info.value.code == "invalid_subject"
    assert binding.raw_calls == []


@pytest.mark.parametrize(
    "delta",
    [0, -1, 1.5, "1", True, False, None],
)
def test_adapter_invalid_delta_fails_safely(delta):
    binding = FakeRateLimiterBinding()
    with pytest.raises(RateLimiterUnavailableError) as exc_info:
        asyncio.run(
            enforce_rate_limit({"RATE_LIMITER": binding}, USER_A, delta)
        )
    assert exc_info.value.code == "invalid_delta"
    assert binding.raw_calls == []


def test_adapter_js_conversion_failure_fails_closed(monkeypatch):
    class FailingJSON:
        @staticmethod
        def parse(serialized):
            raise ValueError("cannot parse")

    module = types.ModuleType("js")
    module.JSON = FailingJSON
    monkeypatch.setitem(sys.modules, "js", module)
    binding = FakeRateLimiterBinding()

    with pytest.raises(RateLimiterUnavailableError) as exc_info:
        asyncio.run(
            enforce_rate_limit({"RATE_LIMITER": binding}, USER_A, 1)
        )
    assert exc_info.value.code == "options_conversion_failed"
    assert binding.raw_calls == []


def test_adapter_missing_js_runtime_fails_closed(monkeypatch):
    monkeypatch.setitem(sys.modules, "js", None)
    binding = FakeRateLimiterBinding()

    with pytest.raises(RateLimiterUnavailableError) as exc_info:
        asyncio.run(
            enforce_rate_limit({"RATE_LIMITER": binding}, USER_A, 1)
        )
    assert exc_info.value.code == "js_unavailable"
    assert binding.raw_calls == []


@pytest.mark.parametrize("method,path,delta", ROUTE_CASES)
def test_route_allowed_calls_limiter_once_with_weight(
    route_runtime, method, path, delta
):
    binding = FakeRateLimiterBinding(limit=60)
    env = {"RATE_LIMITER": binding}

    with make_client(env) as client:
        response = request_route(client, method, path)

    assert response.status_code == 200
    assert binding.calls == [{"key": USER_A, "delta": delta}]
    assert len(binding.raw_calls) == 1
    assert route_runtime.downstream_call_count() > 0


@pytest.mark.parametrize("method,path,delta", ROUTE_CASES)
def test_route_rejected_returns_generic_429_without_downstream_calls(
    route_runtime, method, path, delta
):
    binding = FakeRateLimiterBinding(forced_success=False)
    env = {"RATE_LIMITER": binding}

    with make_client(env) as client:
        response = request_route(client, method, path)

    assert response.status_code == 429
    assert response.json() == {"detail": RATE_LIMIT_429_DETAIL}
    assert "retry-after" not in response.headers
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert USER_A not in response.text
    assert TOKEN_A not in response.text
    assert binding.calls == [{"key": USER_A, "delta": delta}]
    assert route_runtime.downstream_call_count() == 0


@pytest.mark.parametrize("method,path,delta", ROUTE_CASES)
@pytest.mark.parametrize(
    "failure_case",
    [
        pytest.param("missing", id="missing-binding"),
        pytest.param("error", id="binding-error"),
        pytest.param("malformed", id="malformed-result"),
    ],
)
def test_route_missing_or_failed_limiter_returns_generic_503_without_downstream(
    route_runtime, method, path, delta, failure_case
):
    if failure_case == "missing":
        env = {}
        binding = None
    elif failure_case == "error":
        binding = FakeRateLimiterBinding(
            error=RuntimeError("secret internal limiter error")
        )
        env = {"RATE_LIMITER": binding}
    else:
        binding = FakeRateLimiterBinding(
            result=SimpleNamespace(success="invalid")
        )
        env = {"RATE_LIMITER": binding}

    with make_client(env) as client:
        response = request_route(client, method, path)

    assert response.status_code == 503
    assert response.json() == {"detail": RATE_LIMIT_503_DETAIL}
    assert "secret internal limiter error" not in response.text
    assert USER_A not in response.text
    assert TOKEN_A not in response.text
    assert route_runtime.downstream_call_count() == 0
    if binding is not None:
        assert binding.calls == [{"key": USER_A, "delta": delta}]


@pytest.mark.parametrize("method,path,delta", ROUTE_CASES)
@pytest.mark.parametrize(
    "authorization",
    [None, "Bearer not-a-jwt"],
)
def test_route_invalid_auth_returns_401_before_limiter(
    route_runtime, method, path, delta, authorization
):
    binding = FakeRateLimiterBinding(forced_success=True)
    env = {"RATE_LIMITER": binding}

    with make_client(env, authorization=authorization) as client:
        response = request_route(client, method, path)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {
        "detail": "Access token không hợp lệ hoặc đã hết hạn."
    }
    assert binding.raw_calls == []
    assert route_runtime.downstream_call_count() == 0


def test_route_per_user_isolation_and_forged_inputs_do_not_change_key(
    route_runtime,
):
    binding = FakeRateLimiterBinding(limit=10)
    env = {"RATE_LIMITER": binding}
    forged_headers = {
        "X-User-Id": USER_B,
        "CF-Connecting-IP": "203.0.113.9",
        "X-Document-Id": DOC_ID,
    }
    body = {
        "question": "What?",
        "document_id": DOC_ID,
        "document_name": "b@example.com",
    }

    with make_client(env, authorization=f"Bearer {TOKEN_A}") as client_a:
        first = client_a.post("/ask", json=body, headers=forged_headers)
    assert first.status_code == 200
    downstream_after_a = route_runtime.downstream_call_count()
    assert downstream_after_a > 0

    with make_client(env, authorization=f"Bearer {TOKEN_A}") as client_a:
        second = client_a.post("/ask", json=body, headers=forged_headers)
    assert second.status_code == 429
    assert second.json() == {"detail": RATE_LIMIT_429_DETAIL}
    assert route_runtime.downstream_call_count() == downstream_after_a

    with make_client(env, authorization=f"Bearer {TOKEN_B}") as client_b:
        third = client_b.post(
            "/ask",
            json={
                "question": "What?",
                "document_id": DOC_ID,
                "document_name": USER_A,
            },
            headers={"X-User-Id": USER_A},
        )
    assert third.status_code == 200
    assert binding.calls == [
        {"key": USER_A, "delta": 10},
        {"key": USER_A, "delta": 10},
        {"key": USER_B, "delta": 10},
    ]
    assert binding.counts == {USER_A: 10, USER_B: 10}
    assert all(
        call["key"] not in {DOC_ID, "b@example.com", "203.0.113.9"}
        for call in binding.calls
    )


def test_unmetered_routes_do_not_call_limiter(route_runtime):
    binding = FakeRateLimiterBinding(forced_success=False)
    env = SimpleNamespace(
        SUPABASE_URL="https://poc-project.supabase.co",
        SUPABASE_PUBLISHABLE_KEY=(
            "sb_publishable_test_public_key_1234567890"
        ),
        RATE_LIMITER=binding,
        ASSETS=FakeAssets(),
    )

    with make_client(env, authorization=f"Bearer {TOKEN_A}") as client:
        auth_me = client.get("/api/auth/me")
        health = client.get("/api/health")
        auth_config = client.get("/api/auth/config")
        ai_status = client.get("/api/ai-search/status")
        index = client.get("/")
        static_css = client.get("/static/style.css")

    assert auth_me.status_code == 200
    assert auth_me.json() == {"user_id": USER_A}
    assert health.status_code == 200
    assert auth_config.status_code == 200
    assert ai_status.status_code == 200
    assert ai_status.json() == {"configured": False}
    assert index.status_code == 200
    assert static_css.status_code == 200
    assert binding.raw_calls == []
