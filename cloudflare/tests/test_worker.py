import asyncio
from dataclasses import replace
import json
import sys
import types
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Stub workers/workers.asgi before importing worker so the FastAPI app can be
# imported in a normal Python test environment (outside the Workers runtime).
_workers = types.ModuleType("workers")
_workers_asgi = types.ModuleType("workers.asgi")


class _Default:
    pass


_workers_asgi.entrypoint = lambda app: _Default
_workers.asgi = _workers_asgi
sys.modules["workers"] = _workers
sys.modules["workers.asgi"] = _workers_asgi

import worker  # noqa: E402
from ai_search import (  # noqa: E402
    MAX_PDF_SIZE,
    AISearchClient as RealAISearchClient,
    AISearchConfig,
    AISearchError,
    AISearchRejectedError,
    AISearchUnavailableError,
    ItemPage,
    ItemRecord,
    SearchChunk,
    UploadedItem,
    UploadWarning,
)
from supabase_auth import InvalidTokenError  # noqa: E402
from supabase_documents import (  # noqa: E402
    DocumentPage,
    DocumentRecord,
    DocumentRegistryUnavailableError,
)
from openrouter import (  # noqa: E402
    NO_INFORMATION_ANSWER,
    GenerationResult,
    OpenRouterConfigError,
    OpenRouterError,
    OpenRouterResponseError,
    OpenRouterTimeoutError,
    OpenRouterUnavailableError,
)

PDF_BYTES = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"
ACCOUNT_ID = "acct-123"
TOKEN = "secret-token-value"
OPENROUTER_KEY = "openrouter-secret-key"
INSTANCE = "rag-instance"
BASE_URL = "https://api.cloudflare.test/client/v4"
USER_ID = "0f8fad5b-d9cb-469f-a165-70867728950e"
USER_B_ID = "8a7b6c5d-4e3f-4a2b-9c1d-0e1f2a3b4c5d"
ACCESS_TOKEN_B = "test-user-b-access-token"
LEGACY_ID = "44444444-4444-4444-8444-444444444444"
DOC_1_ID = "11111111-1111-4111-8111-111111111111"
DOC_2_ID = "22222222-2222-4222-8222-222222222222"
DOC_3_ID = "33333333-3333-4333-8333-333333333333"
MISSING_ID = "99999999-9999-4999-8999-999999999999"
ACCESS_TOKEN = "test-user-access-token"
CREATED_AT = "2026-12-15T00:00:00+00:00"
REVOKED_AT = "2026-12-15T01:00:00+00:00"

DOC_COMPLETED = {
    "document_id": DOC_1_ID,
    "document_name": "report.pdf",
    "chunk_count": 3,
    "status": "completed",
    "searchable": True,
}
DOC_QUEUED = {
    "document_id": DOC_2_ID,
    "document_name": "queued.pdf",
    "chunk_count": 0,
    "status": "queued",
    "searchable": False,
}


class EnvMiddleware:
    def __init__(self, app, env):
        self.app = app
        self.env = env

    async def __call__(self, scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            scope = dict(scope)
            scope["env"] = self.env
        await self.app(scope, receive, send)


class FakeRateLimiter:
    async def limit(self, options):
        return SimpleNamespace(success=True)


def _with_default_rate_limiter(env):
    if isinstance(env, dict):
        env.setdefault("RATE_LIMITER", FakeRateLimiter())
    elif env is not None and not hasattr(env, "RATE_LIMITER"):
        try:
            setattr(env, "RATE_LIMITER", FakeRateLimiter())
        except Exception:
            pass
    return env


def make_client(env) -> TestClient:
    return TestClient(
        EnvMiddleware(worker.app, _with_default_rate_limiter(env)),
        headers={"Authorization": f"Bearer {ACCESS_TOKEN}"},
    )


class FakeRegistrySession:
    def __init__(self, factory):
        self.factory = factory

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def create_document(self, access_token, document_name):
        self.factory.token_seen = access_token
        self.factory.create_calls.append(document_name)
        if self.factory.create_error is not None:
            raise self.factory.create_error
        record = DocumentRecord(
            document_id=self.factory.create_document_id,
            owner_id=self.factory.create_owner_id,
            document_name=document_name,
            created_at=CREATED_AT,
            revoked_at=None,
        )
        self.factory.records[record.document_id] = record
        self.factory.created_records.append(record)
        return record

    async def get_owned_document(
        self,
        access_token,
        document_id,
        *,
        owner_id=None,
        include_revoked=False,
    ):
        self.factory.get_calls.append(
            (document_id, owner_id, include_revoked)
        )
        if self.factory.get_error is not None:
            raise self.factory.get_error
        record = self.factory.records.get(document_id)
        if record is None:
            return None
        if owner_id is not None and record.owner_id.lower() != owner_id.lower():
            return None
        if not include_revoked and record.revoked_at is not None:
            return None
        return record

    async def list_owned_documents(
        self,
        access_token,
        owner_id,
        *,
        active_only=True,
        page=1,
        page_size=50,
    ):
        self.factory.list_calls.append(
            (owner_id, active_only, page, page_size)
        )
        if self.factory.list_error is not None:
            raise self.factory.list_error
        active = []
        for record in self.factory.records.values():
            if record.owner_id.lower() != owner_id.lower():
                continue
            if active_only and record.revoked_at is not None:
                continue
            active.append(record)
        start = (page - 1) * page_size
        page_records = active[start:start + page_size]
        has_more = len(active) > start + page_size
        return DocumentPage(
            records=page_records,
            page=page,
            page_size=page_size,
            has_more=has_more,
            next_page=page + 1 if has_more else None,
        )

    async def revoke_document(self, access_token, document_id, *, owner_id):
        self.factory.revoke_calls.append((document_id, owner_id))
        if self.factory.revoke_error is not None:
            raise self.factory.revoke_error
        if self.factory.revoke_apply_then_raise_once:
            self.factory.revoke_apply_then_raise_once = False
            current = self.factory.records.get(document_id)
            if current is not None:
                self.factory.records[document_id] = replace(
                    current, revoked_at=REVOKED_AT
                )
            raise DocumentRegistryUnavailableError("ambiguous_patch")
        current = self.factory.records.get(document_id)
        if (
            current is None
            or current.owner_id.lower() != owner_id.lower()
            or current.revoked_at is not None
        ):
            return None
        updated = replace(current, revoked_at=REVOKED_AT)
        self.factory.records[document_id] = updated
        return updated


class FakeRegistryFactory:
    def __init__(self):
        self.records = {
            DOC_1_ID: DocumentRecord(
                DOC_1_ID, USER_ID, "report.pdf", CREATED_AT, None
            ),
            DOC_2_ID: DocumentRecord(
                DOC_2_ID, USER_ID, "queued.pdf", CREATED_AT, None
            ),
            DOC_3_ID: DocumentRecord(
                DOC_3_ID, USER_ID, "document.pdf", CREATED_AT, None
            ),
        }
        self.create_document_id = DOC_1_ID
        self.create_owner_id = USER_ID
        self.token_seen = None
        self.create_calls = []
        self.created_records = []
        self.get_calls = []
        self.list_calls = []
        self.revoke_calls = []
        self.create_error = None
        self.get_error = None
        self.list_error = None
        self.revoke_error = None
        self.revoke_apply_then_raise_once = False

    def from_env(self, env, **kwargs):
        return FakeRegistrySession(self)


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    async def fake_authenticate(authorization, env, *, now=None):
        if not isinstance(authorization, str) or not authorization.startswith(
            "Bearer "
        ):
            raise InvalidTokenError("missing_token")
        return SimpleNamespace(subject=USER_ID)

    fake_js = types.ModuleType("js")
    fake_js.JSON = SimpleNamespace(parse=lambda value: json.loads(value))
    monkeypatch.setitem(sys.modules, "js", fake_js)
    monkeypatch.setattr(worker, "authenticate_request", fake_authenticate)
    factory = FakeRegistryFactory()
    monkeypatch.setattr(worker, "DocumentRegistryClient", factory)
    return factory


@pytest.fixture(autouse=True)
def upload_verify_clock(monkeypatch):
    state = {"now": 0.0, "sleeps": []}

    async def fake_sleep(seconds):
        state["sleeps"].append(seconds)
        state["now"] += seconds

    monkeypatch.setattr(worker, "_upload_verify_now", lambda: state["now"])
    monkeypatch.setattr(worker, "_upload_verify_sleep", fake_sleep)
    return state


class FakeAssetResponse:
    def __init__(self, body: bytes, content_type: str):
        self._body = body
        self.status = 200
        self.headers = {"content-type": content_type}

    async def bytes(self) -> bytes:
        return self._body


class FakeAssets:
    def __init__(self):
        self.urls: list[str] = []

    async def fetch(self, url: str) -> FakeAssetResponse:
        self.urls.append(url)
        if url.endswith("index.html"):
            return FakeAssetResponse(b"<html>index</html>", "text/html")
        return FakeAssetResponse(b"body{color:red}", "text/css")


class FakeSession:
    def __init__(self, factory):
        self.factory = factory

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def upload_item(
        self,
        filename: str,
        content: bytes,
        *,
        document_id: str | None = None,
        item_key: str | None = None,
        document_name: str | None = None,
        wait_for_completion: bool = False,
    ):
        self.factory.upload_calls.append(
            (filename, content, wait_for_completion)
        )
        self.factory.upload_kwargs.append(
            {
                "document_id": document_id,
                "item_key": item_key,
                "document_name": document_name,
            }
        )
        if self.factory.upload_error is not None:
            raise self.factory.upload_error
        return self.factory.upload_result

    async def find_item_by_key(self, key: str, *, timeout=None):
        self.factory.lookup_calls.append(key)
        self.factory.lookup_timeouts.append(timeout)
        if self.factory.lookup_hook is not None:
            self.factory.lookup_hook(key, timeout)
        responses = self.factory.lookup_responses
        if responses is not None:
            index = min(len(self.factory.lookup_calls) - 1, len(responses) - 1)
            response = responses[index]
            if isinstance(response, Exception):
                raise response
            return response
        if self.factory.documents_error is not None:
            raise self.factory.documents_error
        documents = self.factory.documents_result.get("documents", [])
        for doc in documents:
            if not isinstance(doc, dict):
                continue
            expected = f"{doc.get('document_id')}-document.pdf"
            if expected == key:
                return ItemRecord(
                    id=f"item-{doc.get('document_id')}",
                    key=key,
                    status=str(doc.get("status") or "error"),
                    chunks_count=int(doc.get("chunk_count") or 0),
                    metadata={
                        "document_id": doc.get("document_id"),
                        "document_name": doc.get("document_name"),
                    },
                    warnings=[],
                )
        upload_result = self.factory.upload_result
        if (
            isinstance(upload_result, UploadedItem)
            and upload_result.key == key
        ):
            metadata = upload_result.metadata or {
                "document_id": upload_result.document_id,
                "document_name": upload_result.document_name,
            }
            return ItemRecord(
                id=upload_result.item_id,
                key=upload_result.key,
                status=upload_result.status,
                chunks_count=upload_result.chunk_count,
                metadata=metadata,
                warnings=list(upload_result.warnings),
            )
        return None

    async def list_items(
        self,
        *,
        page: int = 1,
        per_page: int = 20,
        status: str | None = None,
        search: str | None = None,
        item_id: str | None = None,
        key: str | None = None,
        metadata_filter=None,
        source: str | None = "builtin",
        timeout=None,
    ):
        self.factory.list_items_calls.append(
            {
                "page": page,
                "per_page": per_page,
                "metadata_filter": metadata_filter,
                "source": source,
                "timeout": timeout,
            }
        )
        if self.factory.documents_error is not None:
            raise self.factory.documents_error
        allowed_ids = None
        if isinstance(metadata_filter, dict):
            document_filter = metadata_filter.get("document_id")
            if isinstance(document_filter, dict):
                raw_ids = document_filter.get("$in")
                if isinstance(raw_ids, list):
                    allowed_ids = set(raw_ids)
        items = []
        for doc in self.factory.documents_result.get("documents", []):
            if not isinstance(doc, dict):
                continue
            doc_id = doc.get("document_id")
            if allowed_ids is not None and doc_id not in allowed_ids:
                continue
            items.append(
                ItemRecord(
                    id=f"item-{doc_id}",
                    key=f"{doc_id}-document.pdf",
                    status=str(doc.get("status") or "error"),
                    chunks_count=int(doc.get("chunk_count") or 0),
                    metadata={
                        "document_id": doc_id,
                        "document_name": doc.get("document_name"),
                    },
                    warnings=[],
                )
            )
        return ItemPage(
            items=items,
            page=page,
            per_page=per_page,
            total_count=len(items),
            count=len(items),
        )

    async def list_documents(
        self,
        *,
        per_page: int = 50,
        source: str | None = "builtin",
    ):
        self.factory.list_calls.append((per_page, source))
        if self.factory.documents_error is not None:
            raise self.factory.documents_error
        return self.factory.documents_result

    async def search_chunks(
        self,
        question: str,
        document_id: str,
        *,
        top_k: int = 5,
    ):
        self.factory.search_calls.append((question, document_id, top_k))
        if self.factory.search_error is not None:
            raise self.factory.search_error
        return self.factory.chunks_result


class FakeClientFactory:
    def __init__(
        self,
        *,
        upload_result=None,
        documents_result=None,
        chunks_result=None,
        upload_error=None,
        documents_error=None,
        search_error=None,
        lookup_responses=None,
        lookup_hook=None,
    ):
        self.upload_result = upload_result
        self.documents_result = documents_result or {
            "documents": [],
            "total": 0,
        }
        self.chunks_result = chunks_result or []
        self.upload_error = upload_error
        self.documents_error = documents_error
        self.search_error = search_error
        self.lookup_responses = lookup_responses
        self.lookup_hook = lookup_hook
        self.env_seen = None
        self.upload_calls = []
        self.upload_kwargs = []
        self.list_calls = []
        self.list_items_calls = []
        self.lookup_calls = []
        self.lookup_timeouts = []
        self.search_calls = []

    def from_env(self, env, **kwargs):
        self.env_seen = env
        return FakeSession(self)


class FakeOpenRouterSession:
    def __init__(self, factory):
        self.factory = factory

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def complete(self, messages):
        self.factory.calls.append(messages)
        if self.factory.error is not None:
            raise self.factory.error
        return self.factory.result


class FakeOpenRouterFactory:
    def __init__(
        self,
        *,
        result=None,
        error=None,
        from_env_error=None,
    ):
        self.result = result or GenerationResult(
            answer="Câu trả lời",
            model="actual/model:free",
            finish_reason="stop",
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        )
        self.error = error
        self.from_env_error = from_env_error
        self.env_seen = None
        self.calls = []

    def from_env(self, env, **kwargs):
        self.env_seen = env
        if self.from_env_error is not None:
            raise self.from_env_error
        return FakeOpenRouterSession(self)


def uploaded_item(
    *,
    status: str = "queued",
    document_id: str = DOC_1_ID,
    document_name: str = "report.pdf",
    chunk_count: int = 0,
    warnings: list[UploadWarning] | None = None,
    item_id: str = "item-1",
    key: str | None = None,
    metadata: dict | None = None,
    metadata_state: str = "valid",
) -> UploadedItem:
    if metadata is None and metadata_state == "valid":
        metadata = {
            "document_id": document_id,
            "document_name": document_name,
        }
    return UploadedItem(
        document_id=document_id,
        document_name=document_name,
        item_id=item_id,
        key=key if key is not None else f"{document_id}-document.pdf",
        status=status,
        chunk_count=chunk_count,
        metadata=metadata,
        warnings=warnings or [],
        metadata_state=metadata_state,
    )


def item_record(
    *,
    document_id: str = DOC_1_ID,
    document_name: str = "report.pdf",
    status: str = "queued",
    chunks_count: int = 0,
    key: str | None = None,
    warnings: list[UploadWarning] | None = None,
) -> ItemRecord:
    return ItemRecord(
        id="item-1",
        key=key or f"{document_id}-document.pdf",
        status=status,
        chunks_count=chunks_count,
        metadata={
            "document_id": document_id,
            "document_name": document_name,
        },
        warnings=warnings or [],
    )


def test_health_and_ai_search_status():
    with make_client({}) as client:
        health = client.get("/api/health")
        status = client.get("/api/ai-search/status")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert status.status_code == 200
    assert status.json() == {"configured": False}

    env = {
        "CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID,
        "CLOUDFLARE_API_TOKEN": TOKEN,
        "AI_SEARCH_INSTANCE": INSTANCE,
    }
    with make_client(env) as client:
        status = client.get("/api/ai-search/status")

    assert status.status_code == 200
    assert status.json() == {"configured": True}
    assert INSTANCE not in status.text
    assert TOKEN not in status.text


def test_static_assets_and_api_route_priority():
    assets = FakeAssets()
    env = types.SimpleNamespace(ASSETS=assets)

    with make_client(env) as client:
        root = client.get("/")
        css = client.get("/static/style.css")
        health = client.get("/api/health")

    assert root.status_code == 200
    assert root.text == "<html>index</html>"
    assert css.status_code == 200
    assert css.text == "body{color:red}"
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert assets.urls == [
        "https://assets.local/index.html",
        "https://assets.local/style.css",
    ]


def test_upload_valid_pdf(monkeypatch):
    env = {"CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID}
    factory = FakeClientFactory(upload_result=uploaded_item(status="queued"))
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client(env) as client:
        response = client.post(
            "/upload-pdf",
            files={
                "file": ("../report.pdf", PDF_BYTES, "application/pdf")
            },
        )

    assert response.status_code == 202
    payload = response.json()
    assert payload["document_id"] == DOC_1_ID
    assert payload["document_name"] == "report.pdf"
    assert payload["status"] == "queued"
    assert payload["chunk_count"] == 0
    assert payload["searchable"] is False
    assert payload["retrieval_ready"] is False
    assert payload["warnings"] == []
    assert "đang được xử lý" in payload["message"]

    assert factory.env_seen is env
    assert len(factory.upload_calls) == 1
    filename, content, wait_for_completion = factory.upload_calls[0]
    assert filename == "../report.pdf"
    assert content == PDF_BYTES
    assert wait_for_completion is False
    assert factory.upload_kwargs[0] == {
        "document_id": DOC_1_ID,
        "item_key": f"{DOC_1_ID}-document.pdf",
        "document_name": "report.pdf",
    }
    assert factory.lookup_calls == []


@pytest.mark.parametrize(
    ("status", "chunk_count", "expected_status", "expected_searchable"),
    [
        ("queued", 0, 202, False),
        ("running", 0, 202, False),
        ("completed", 2, 200, True),
    ],
)
def test_upload_status_http_mapping(
    monkeypatch,
    registry,
    status,
    chunk_count,
    expected_status,
    expected_searchable,
):
    factory = FakeClientFactory(
        upload_result=uploaded_item(status=status, chunk_count=chunk_count)
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == expected_status
    payload = response.json()
    assert payload["status"] == status
    assert payload["searchable"] is expected_searchable
    assert payload["retrieval_ready"] is expected_searchable
    assert factory.upload_calls[0][2] is False
    assert factory.lookup_calls == []
    assert registry.records[DOC_1_ID].revoked_at is None


def test_upload_completed_zero_chunks_is_not_searchable(monkeypatch, registry):
    factory = FakeClientFactory(
        upload_result=uploaded_item(status="completed", chunk_count=0)
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["searchable"] is False
    assert payload["retrieval_ready"] is False


@pytest.mark.parametrize(
    "bad_item",
    [
        pytest.param(uploaded_item(item_id=""), id="empty-item-id"),
        pytest.param(uploaded_item(item_id="   "), id="blank-item-id"),
        pytest.param(uploaded_item(metadata={}), id="missing-metadata"),
        pytest.param(
            uploaded_item(
                metadata={
                    "document_id": DOC_2_ID,
                    "document_name": "report.pdf",
                }
            ),
            id="wrong-metadata-document-id",
        ),
        pytest.param(
            uploaded_item(
                metadata={
                    "document_id": DOC_1_ID,
                    "document_name": "other.pdf",
                }
            ),
            id="wrong-metadata-document-name",
        ),
        pytest.param(
            uploaded_item(key=f"{DOC_1_ID}-other.pdf"),
            id="wrong-key",
        ),
        pytest.param(
            uploaded_item(
                document_name="other.pdf",
                metadata={
                    "document_id": DOC_1_ID,
                    "document_name": "report.pdf",
                },
            ),
            id="wrong-returned-document-name",
        ),
        pytest.param(
            uploaded_item(
                warnings=[
                    UploadWarning(
                        code="custom_metadata_field_not_filterable",
                        field="document_id",
                        affects_document_id=True,
                    )
                ]
            ),
            id="not-filterable",
        ),
        pytest.param(
            uploaded_item(
                item_id="",
                metadata=None,
                metadata_state="null",
            ),
            id="null-metadata-empty-item-id",
        ),
        pytest.param(
            uploaded_item(
                key=f"{DOC_1_ID}-other.pdf",
                metadata=None,
                metadata_state="null",
            ),
            id="null-metadata-wrong-key",
        ),
    ],
)
def test_upload_rejects_invalid_provider_item(
    monkeypatch, registry, bad_item
):
    factory = FakeClientFactory(upload_result=bad_item)
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Không thể xác minh tài liệu sau khi tải lên Cloudflare AI Search."
    )
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert factory.lookup_calls == []


def test_upload_document_id_warning_revokes_and_fails(
    monkeypatch, registry
):
    warning = UploadWarning(
        code="custom_metadata_field_not_filterable",
        field="document_id",
        affects_document_id=True,
    )
    factory = FakeClientFactory(
        upload_result=uploaded_item(
            status="completed",
            chunk_count=2,
            warnings=[warning],
        )
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Không thể xác minh tài liệu sau khi tải lên Cloudflare AI Search."
    )
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert registry.revoke_calls == [(DOC_1_ID, USER_ID)]


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("report.txt", PDF_BYTES),
        ("report.pdf", b""),
        ("report.pdf", b"not a pdf"),
    ],
)
def test_upload_invalid_pdf_is_rejected(monkeypatch, filename, content):
    factory = FakeClientFactory(upload_result=uploaded_item())
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": (filename, content, "application/pdf")},
        )

    assert response.status_code == 400
    assert factory.upload_calls == []


def test_upload_oversized_pdf_is_rejected(monkeypatch):
    content = b"%PDF-" + b"x" * MAX_PDF_SIZE
    factory = FakeClientFactory(upload_result=uploaded_item())
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("large.pdf", content, "application/pdf")},
        )

    assert response.status_code == 413
    assert factory.upload_calls == []


def test_upload_missing_configuration_returns_503():
    with make_client({}) as client:
        upload = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
        documents = client.get("/documents")
        search = client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_2_ID},
        )

    assert upload.status_code == 503
    assert documents.status_code == 503
    assert search.status_code == 503
    for response in (upload, documents, search):
        assert "chưa được cấu hình" in response.json()["detail"]


def test_documents_route_lists_only_verified_registry_documents(
    monkeypatch, registry
):
    third = {
        "document_id": DOC_3_ID,
        "document_name": "document.pdf",
        "chunk_count": 1,
        "status": "completed",
        "searchable": True,
    }
    ai_factory = FakeClientFactory(
        documents_result={
            "documents": [DOC_COMPLETED, DOC_QUEUED, third],
            "total": 3,
        }
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)

    with make_client({}) as client:
        response = client.get("/documents")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 3
    documents = {
        document["document_id"]: document
        for document in payload["documents"]
    }
    assert documents[DOC_1_ID]["status"] == "completed"
    assert documents[DOC_1_ID]["searchable"] is True
    assert documents[DOC_1_ID]["chunk_count"] == 3
    assert documents[DOC_2_ID]["status"] == "queued"
    assert documents[DOC_2_ID]["searchable"] is False
    assert documents[DOC_3_ID]["status"] == "completed"
    assert ai_factory.lookup_calls == []
    assert len(ai_factory.list_items_calls) == 1
    batch_call = ai_factory.list_items_calls[0]
    assert batch_call["metadata_filter"] == {
        "document_id": {"$in": [DOC_1_ID, DOC_2_ID, DOC_3_ID]}
    }
    assert batch_call["source"] == "builtin"
    assert batch_call["per_page"] == 50


def test_documents_batch_filter_uses_only_active_owned_ids(
    monkeypatch, registry
):
    registry.records[DOC_2_ID] = replace(
        registry.records[DOC_2_ID],
        owner_id=USER_B_ID,
    )
    registry.records[DOC_3_ID] = replace(
        registry.records[DOC_3_ID],
        revoked_at=REVOKED_AT,
    )
    other_user_doc = {
        "document_id": DOC_2_ID,
        "document_name": "queued.pdf",
        "chunk_count": 2,
        "status": "completed",
        "searchable": True,
    }
    revoked_doc = {
        "document_id": DOC_3_ID,
        "document_name": "document.pdf",
        "chunk_count": 2,
        "status": "completed",
        "searchable": True,
    }
    ai_factory = FakeClientFactory(
        documents_result={
            "documents": [DOC_COMPLETED, other_user_doc, revoked_doc],
            "total": 3,
        }
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)

    with make_client({}) as client:
        response = client.get("/documents")

    assert response.status_code == 200
    payload = response.json()
    assert [doc["document_id"] for doc in payload["documents"]] == [DOC_1_ID]
    assert len(ai_factory.list_items_calls) == 1
    assert ai_factory.list_items_calls[0]["metadata_filter"] == {
        "document_id": {"$in": [DOC_1_ID]}
    }
    assert ai_factory.list_items_calls[0]["source"] == "builtin"
    assert ai_factory.lookup_calls == []


def test_documents_missing_ai_item_appears_verifying(monkeypatch, registry):
    registry.records = {
        DOC_1_ID: DocumentRecord(
            DOC_1_ID, USER_ID, "report.pdf", CREATED_AT, None
        )
    }
    ai_factory = FakeClientFactory(
        documents_result={"documents": [], "total": 0}
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)

    with make_client({}) as client:
        response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["documents"] == [
        {
            "document_id": DOC_1_ID,
            "document_name": "report.pdf",
            "chunk_count": 0,
            "status": "verifying",
            "searchable": False,
        }
    ]
    assert response.json()["total"] == 1


def test_completed_document_with_zero_chunks_is_not_searchable(
    monkeypatch, registry
):
    registry.records = {
        DOC_1_ID: DocumentRecord(
            DOC_1_ID, USER_ID, "report.pdf", CREATED_AT, None
        )
    }
    zero_chunks = {
        "document_id": DOC_1_ID,
        "document_name": "report.pdf",
        "chunk_count": 0,
        "status": "completed",
        "searchable": True,
    }
    ai_factory = FakeClientFactory(
        documents_result={"documents": [zero_chunks], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        docs = client.get("/documents")
        search = client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        )
        ask = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert docs.status_code == 200
    assert docs.json()["documents"] == [
        {
            "document_id": DOC_1_ID,
            "document_name": "report.pdf",
            "chunk_count": 0,
            "status": "completed",
            "searchable": False,
        }
    ]
    assert search.status_code == 409
    assert ask.status_code == 409
    assert ai_factory.search_calls == []
    assert llm_factory.calls == []


def test_search_document_not_found(monkeypatch):
    factory = FakeClientFactory(
        documents_result={"documents": [DOC_QUEUED], "total": 1}
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/api/search",
            json={"question": "What?", "document_id": MISSING_ID},
        )

    assert response.status_code == 404
    assert factory.search_calls == []


def test_search_queued_document_is_rejected(monkeypatch):
    factory = FakeClientFactory(
        documents_result={"documents": [DOC_QUEUED], "total": 1}
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_2_ID},
        )

    assert response.status_code == 409
    assert factory.search_calls == []


def test_search_completed_document_returns_chunks(monkeypatch):
    chunks = [
        SearchChunk(
            text="first chunk",
            score=0.9,
            chunk_id="chunk-1",
            document_id=DOC_1_ID,
            document_name="report.pdf",
            item_key="doc-1-report.pdf",
        ),
        SearchChunk(
            text="second chunk",
            score=0.8,
            chunk_id="chunk-2",
            document_id=DOC_1_ID,
            document_name="report.pdf",
            item_key="doc-1-report.pdf",
        ),
    ]
    factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=chunks,
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/api/search",
            json={
                "question": " What is this? ",
                "document_id": DOC_1_ID,
                "top_k": 3,
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["document_id"] == DOC_1_ID
    assert payload["document_name"] == "report.pdf"
    assert payload["question"] == "What is this?"
    assert payload["total"] == 2
    assert [chunk["text"] for chunk in payload["chunks"]] == [
        "first chunk",
        "second chunk",
    ]
    assert payload["chunks"][0]["id"] == "chunk-1"
    assert payload["chunks"][0]["score"] == 0.9
    assert "answer" not in payload
    assert factory.search_calls == [("What is this?", DOC_1_ID, 3)]


def test_search_requires_document_id(monkeypatch):
    factory = FakeClientFactory()
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        missing = client.post(
            "/api/search", json={"question": "What?"}
        )
        blank = client.post(
            "/api/search",
            json={"question": "What?", "document_id": "   "},
        )

    assert missing.status_code == 422
    assert blank.status_code == 422
    assert factory.search_calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"question": "", "document_id": DOC_1_ID},
        {"question": "What?", "document_id": DOC_1_ID, "top_k": 0},
        {"question": "What?", "document_id": DOC_1_ID, "top_k": 51},
    ],
)
def test_search_validates_question_and_top_k(monkeypatch, body):
    factory = FakeClientFactory()
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post("/api/search", json=body)

    assert response.status_code == 422
    assert factory.search_calls == []


def ask_chunks() -> list[SearchChunk]:
    return [
        SearchChunk(
            text="Toán học giúp mô hình hóa vấn đề.",
            score=0.9,
            chunk_id="chunk-1",
            document_id=DOC_1_ID,
            document_name="report.pdf",
            item_key="doc-1-report.pdf",
        ),
        SearchChunk(
            text="AI dùng xác suất và tối ưu hóa.",
            score=0.8,
            chunk_id="chunk-2",
            document_id=DOC_1_ID,
            document_name="report.pdf",
            item_key="doc-1-report.pdf",
        ),
    ]


def test_ask_end_to_end_response_contract(monkeypatch):
    env = {
        "CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID,
        "OPENROUTER_API_KEY": OPENROUTER_KEY,
    }
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    question = "Toán học đóng vai trò gì trong AI?"
    with make_client(env) as client:
        response = client.post(
            "/ask",
            json={
                "question": question,
                "document_id": DOC_1_ID,
                "document_name": "legacy-name.pdf",
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "answer",
        "model",
        "response_time_seconds",
        "usage",
    }
    assert payload["answer"] == "Câu trả lời"
    assert payload["model"] == "actual/model:free"
    assert isinstance(payload["response_time_seconds"], float)
    assert payload["response_time_seconds"] >= 0.0
    assert payload["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }

    assert ai_factory.env_seen is env
    assert llm_factory.env_seen is env
    assert ai_factory.search_calls == [(question, DOC_1_ID, 5)]
    assert len(llm_factory.calls) == 1

    messages = llm_factory.calls[0]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
    ]
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert NO_INFORMATION_ANSWER in system
    assert "không đáng tin cậy" in system
    assert "citation" in system
    assert question in user
    assert "Toán học giúp mô hình hóa vấn đề." in user
    assert "AI dùng xác suất và tối ưu hóa." in user
    assert "legacy-name.pdf" not in user


def test_ask_generalization_capacity_passage_reaches_generation(
    monkeypatch,
):
    relevant = (
        "Statistical questions (particularly the generalization capacity "
        "of these networks) are intentionally set aside, though they are "
        "of crucial importance."
    )
    chunks = [
        SearchChunk(
            text=(
                "## Contents\n### Page 1\nAbstractThis overview article "
                "highlights the role of mathematics in AI. " + relevant
            ),
            score=0.51,
            document_id=DOC_1_ID,
            document_name="The mathematics of AI Paper.pdf",
        ),
        SearchChunk(
            text="### Page 9 [13] Andreas Griewank and Andrea Walther. "
            "Evaluating derivatives. SIAM, 2008.",
            score=0.47,
            document_id=DOC_1_ID,
        ),
        SearchChunk(
            text="# 546dae41 ## Metadata - PDFFormatVersion=1.4 - "
            "Producer=GPL Ghostscript",
            score=0.44,
            document_id=DOC_1_ID,
        ),
    ]
    question = "What does the paper say about generalization capacity?"

    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=chunks,
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": question, "document_id": DOC_1_ID},
        )

    assert response.status_code == 200
    assert ai_factory.search_calls == [(question, DOC_1_ID, 5)]
    assert len(llm_factory.calls) == 1

    messages = llm_factory.calls[0]
    system = messages[0]["content"]
    user = messages[1]["content"]

    assert relevant in user
    assert all(chunk.text in user for chunk in chunks)
    assert question in user
    assert "một phần" in system
    assert "ngoài phạm vi" in system
    assert "khi không có đoạn nào" in system
    assert response.json()["answer"] == "Câu trả lời"


def test_ask_document_not_found(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_QUEUED], "total": 1}
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": MISSING_ID},
        )

    assert response.status_code == 404
    assert ai_factory.search_calls == []
    assert llm_factory.calls == []


def test_ask_document_still_indexing(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_QUEUED], "total": 1}
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_2_ID},
        )

    assert response.status_code == 409
    assert ai_factory.search_calls == []
    assert llm_factory.calls == []


@pytest.mark.parametrize(
    "chunks",
    [[], [SearchChunk(text="   ")]],
)
def test_ask_no_chunks_skips_openrouter(monkeypatch, chunks):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=chunks,
    )
    llm_factory = FakeOpenRouterFactory(
        error=AssertionError("OpenRouter must not be called")
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert response.status_code == 200
    assert response.json() == {
        "answer": NO_INFORMATION_ANSWER,
        "model": "",
        "response_time_seconds": 0.0,
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }
    assert llm_factory.calls == []
    assert llm_factory.env_seen is None


def test_ask_missing_ai_search_configuration(monkeypatch):
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert response.status_code == 503
    assert "AI Search" in response.json()["detail"]
    assert llm_factory.calls == []


def test_ask_missing_openrouter_configuration(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory(
        from_env_error=OpenRouterConfigError(
            "Thiếu cấu hình OpenRouter: OPENROUTER_API_KEY"
        )
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert response.status_code == 503
    assert "OpenRouter" in response.json()["detail"]
    assert llm_factory.calls == []


def test_ask_openrouter_timeout_maps_to_504(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory(
        error=OpenRouterTimeoutError("timeout")
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert response.status_code == 504


def test_ask_openrouter_unavailable_maps_to_503(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory(
        error=OpenRouterUnavailableError("429")
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert response.status_code == 503


def test_ask_empty_generation_maps_to_502(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory(
        error=OpenRouterResponseError("empty answer")
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert response.status_code == 502


def test_ask_openrouter_error_is_sanitized(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory(
        error=OpenRouterError(
            f"raw upstream body key={OPENROUTER_KEY}"
        )
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert response.status_code == 502
    assert OPENROUTER_KEY not in response.text
    assert "raw upstream" not in response.text
    assert response.json()["detail"] == (
        "Không thể tạo câu trả lời từ OpenRouter."
    )


def test_ask_document_id_isolation(monkeypatch, registry):
    doc_2 = {
        "document_id": DOC_2_ID,
        "document_name": "second.pdf",
        "chunk_count": 1,
        "status": "completed",
        "searchable": True,
    }
    registry.records[DOC_2_ID] = DocumentRecord(
        DOC_2_ID, USER_ID, "second.pdf", CREATED_AT, None
    )
    chunks = [
        replace(
            chunk,
            document_id=DOC_2_ID,
            document_name="second.pdf",
            item_key=f"{DOC_2_ID}-document.pdf",
        )
        for chunk in ask_chunks()
    ]
    ai_factory = FakeClientFactory(
        documents_result={
            "documents": [DOC_COMPLETED, doc_2],
            "total": 2,
        },
        chunks_result=chunks,
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_2_ID},
        )

    assert response.status_code == 200
    assert ai_factory.search_calls == [("What?", DOC_2_ID, 5)]


@pytest.mark.parametrize(
    "body",
    [
        {"question": "What?"},
        {"question": "What?", "document_id": ""},
        {"question": "What?", "document_id": "   "},
        {"question": "", "document_id": DOC_1_ID},
    ],
)
def test_ask_validates_question_and_document_id(monkeypatch, body):
    ai_factory = FakeClientFactory()
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post("/ask", json=body)

    assert response.status_code == 422
    assert ai_factory.search_calls == []
    assert llm_factory.calls == []


def test_upstream_errors_are_sanitized(monkeypatch):
    secret_error = AISearchError(
        f"HTTP 500 raw upstream body token={TOKEN}"
    )

    factory = FakeClientFactory(documents_error=secret_error)
    monkeypatch.setattr(worker, "AISearchClient", factory)
    with make_client({}) as client:
        documents = client.get("/documents")

    assert documents.status_code == 502
    assert TOKEN not in documents.text
    assert "raw upstream" not in documents.text
    assert documents.json()["detail"] == (
        "Không thể lấy danh sách tài liệu từ Cloudflare AI Search."
    )

    factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        search_error=secret_error,
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)
    with make_client({}) as client:
        search = client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert search.status_code == 502
    assert TOKEN not in search.text
    assert "raw upstream" not in search.text
    assert search.json()["detail"] == (
        "Cloudflare AI Search hiện không thể xử lý yêu cầu."
    )


def run_body_limit(body: bytes, headers: list[tuple[bytes, bytes]]):
    downstream_called = False

    async def downstream(scope, receive, send):
        nonlocal downstream_called
        downstream_called = True
        received = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            received.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break
        await send(
            {"type": "http.response.start", "status": 200, "headers": []}
        )
        await send(
            {
                "type": "http.response.body",
                "body": bytes(received),
            }
        )

    middleware = worker.UploadBodyLimitMiddleware(
        downstream,
        max_body_size=worker.MAX_REQUEST_BODY_SIZE,
        path="/upload-pdf",
    )
    sent = []
    messages = [
        {"type": "http.request", "body": body, "more_body": False}
    ]

    async def receive():
        if messages:
            return messages.pop(0)
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/upload-pdf",
        "headers": headers,
    }
    asyncio.run(middleware(scope, receive, send))
    status = next(
        message["status"]
        for message in sent
        if message["type"] == "http.response.start"
    )
    return status, downstream_called


def test_upload_body_limit_counts_actual_bytes():
    oversized = b"x" * (worker.MAX_REQUEST_BODY_SIZE + 1)

    status, downstream_called = run_body_limit(oversized, [])
    assert status == 413
    assert downstream_called is False

    status, downstream_called = run_body_limit(
        oversized, [(b"content-length", b"10")]
    )
    assert status == 413
    assert downstream_called is False

    status, downstream_called = run_body_limit(
        b"",
        [
            (
                b"content-length",
                str(worker.MAX_REQUEST_BODY_SIZE + 1).encode(),
            )
        ],
    )
    assert status == 413
    assert downstream_called is False

    status, downstream_called = run_body_limit(
        b"small body", [(b"content-length", b"10")]
    )
    assert status == 200
    assert downstream_called is True


def assert_security_headers(response) -> None:
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == (
        "strict-origin-when-cross-origin"
    )
    permissions = response.headers["permissions-policy"]
    assert "camera=()" in permissions
    assert "microphone=()" in permissions
    assert "geolocation=()" in permissions


def test_security_headers_on_success_static_and_errors():
    assets = FakeAssets()
    env = types.SimpleNamespace(ASSETS=assets)

    with make_client(env) as client:
        health = client.get("/api/health")
        static = client.get("/static/style.css")
        validation = client.post(
            "/ask", json={"question": "What?"}
        )
        cross_origin = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
            headers={"Origin": "https://evil.example"},
        )
        wrong_type = client.post(
            "/ask",
            content=(
                '{"question":"What?",'
                f'"document_id":"{DOC_1_ID}"}}'
            ),
            headers={"Content-Type": "text/plain"},
        )

    assert health.status_code == 200
    assert static.status_code == 200
    assert validation.status_code == 422
    assert cross_origin.status_code == 403
    assert wrong_type.status_code == 415
    for response in (
        health,
        static,
        validation,
        cross_origin,
        wrong_type,
    ):
        assert_security_headers(response)


def test_cross_origin_post_is_rejected():
    with make_client({}) as client:
        for origin in (
            "https://evil.example",
            "http://testserver:8080",
            "null",
        ):
            response = client.post(
                "/ask",
                json={"question": "What?", "document_id": DOC_1_ID},
                headers={"Origin": origin},
            )
            assert response.status_code == 403
            assert "cross-origin" in response.json()["detail"]
            assert "access-control-allow-origin" not in response.headers
            assert_security_headers(response)


def test_same_origin_post_is_allowed(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
            headers={"Origin": "http://testserver"},
        )

    assert response.status_code == 200
    assert response.json()["model"] == "actual/model:free"


@pytest.mark.parametrize("path", ["/ask", "/api/search"])
def test_json_content_type_is_required(path):
    with make_client({}) as client:
        response = client.post(
            path,
            content=(
                '{"question":"What?",'
                f'"document_id":"{DOC_1_ID}"}}'
            ),
            headers={"Content-Type": "text/plain"},
        )

    assert response.status_code == 415
    assert "application/json" in response.json()["detail"]
    assert_security_headers(response)


def test_json_content_type_with_charset_is_accepted(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=ask_chunks(),
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)

    with make_client({}) as client:
        response = client.post(
            "/api/search",
            content=(
                '{"question":"What?",'
                f'"document_id":"{DOC_1_ID}"}}'
            ),
            headers={"Content-Type": "application/json; charset=utf-8"},
        )

    assert response.status_code == 200


@pytest.mark.parametrize("path", ["/ask", "/api/search"])
def test_question_length_limit_is_4000(path):
    with make_client({}) as client:
        response = client.post(
            path,
            json={
                "question": "x" * 4001,
                "document_id": DOC_1_ID,
            },
        )

    assert response.status_code == 422


def test_upload_body_limit_response_has_security_headers():
    content = b"%PDF-" + b"x" * worker.MAX_REQUEST_BODY_SIZE

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("big.pdf", content, "application/pdf")},
        )

    assert response.status_code == 413
    assert_security_headers(response)


def test_unhandled_exception_is_generic(monkeypatch):
    class ExplodingFactory:
        def from_env(self, env, **kwargs):
            raise RuntimeError(f"internal secret {TOKEN}")

    monkeypatch.setattr(worker, "AISearchClient", ExplodingFactory())
    app = EnvMiddleware(worker.app, _with_default_rate_limiter({}))
    with TestClient(
        app,
        headers={"Authorization": f"Bearer {ACCESS_TOKEN}"},
        raise_server_exceptions=False,
    ) as client:
        response = client.get("/documents")

    assert response.status_code == 500
    assert response.json() == {"detail": "Lỗi máy chủ nội bộ."}
    assert TOKEN not in response.text
    assert "Traceback" not in response.text
    assert_security_headers(response)


def run_json_body_limit(
    body: bytes,
    headers: list[tuple[bytes, bytes]],
    path: str = "/ask",
):
    downstream_called = False

    async def downstream(scope, receive, send):
        nonlocal downstream_called
        downstream_called = True
        received = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            received.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break
        await send(
            {"type": "http.response.start", "status": 200, "headers": []}
        )
        await send(
            {"type": "http.response.body", "body": bytes(received)}
        )

    middleware = worker.JSONBodyLimitMiddleware(
        downstream,
        max_body_size=worker.MAX_JSON_BODY_SIZE,
        paths=tuple(worker._JSON_POST_PATHS),
    )
    sent = []
    messages = [
        {"type": "http.request", "body": body, "more_body": False}
    ]

    async def receive():
        if messages:
            return messages.pop(0)
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": headers,
    }
    asyncio.run(middleware(scope, receive, send))
    status = next(
        message["status"]
        for message in sent
        if message["type"] == "http.response.start"
    )
    return status, downstream_called


def test_json_body_limit_counts_actual_bytes():
    oversized = b"x" * (worker.MAX_JSON_BODY_SIZE + 1)

    status, called = run_json_body_limit(oversized, [])
    assert status == 413
    assert called is False

    status, called = run_json_body_limit(
        oversized, [(b"content-length", b"10")]
    )
    assert status == 413
    assert called is False

    status, called = run_json_body_limit(
        b"",
        [
            (
                b"content-length",
                str(worker.MAX_JSON_BODY_SIZE + 1).encode(),
            )
        ],
    )
    assert status == 413
    assert called is False

    status, called = run_json_body_limit(
        b"small body", [(b"content-length", b"10")]
    )
    assert status == 200
    assert called is True

    status, called = run_json_body_limit(
        oversized, [], path="/api/search"
    )
    assert status == 413
    assert called is False


@pytest.mark.parametrize("path", ["/ask", "/api/search"])
def test_json_body_limit_via_http(path):
    body = json.dumps(
        {"question": "x" * 40000, "document_id": DOC_1_ID}
    )

    with make_client({}) as client:
        response = client.post(
            path,
            content=body,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert "32 KB" in response.json()["detail"]
    assert_security_headers(response)


def test_json_body_limit_is_applied_before_json_parsing():
    body = b"{" + b"x" * (worker.MAX_JSON_BODY_SIZE + 1)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            content=body,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413


def test_maximum_question_still_works_within_json_body_limit(monkeypatch):
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={
                "question": "x" * 4000,
                "document_id": DOC_1_ID,
            },
        )

    assert response.status_code == 200
    assert response.json()["answer"] == "Câu trả lời"


def test_upload_lookup_unavailable_then_match_succeeds(
    monkeypatch, registry
):
    factory = FakeClientFactory(
        upload_error=AISearchUnavailableError(
            f"timeout {TOKEN} {DOC_1_ID}", status_code=504
        ),
        lookup_responses=[
            AISearchError(f"beta unavailable {TOKEN}", status_code=502),
            item_record(status="queued"),
        ],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["document_id"] == DOC_1_ID
    assert registry.records[DOC_1_ID].revoked_at is None
    assert len(factory.lookup_calls) == 2
    assert TOKEN not in response.text
    assert "beta unavailable" not in response.text


def _upload_diag_events(output: str) -> list[dict]:
    prefix = "[rag-upload-diag] "
    return [
        json.loads(line[len(prefix):])
        for line in output.splitlines()
        if line.startswith(prefix)
    ]


def test_upload_diagnostics_sanitized_for_validation_failure(
    monkeypatch, registry, capsys
):
    factory = FakeClientFactory(
        upload_result=uploaded_item(metadata={}),
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({"CLOUDFLARE_API_TOKEN": TOKEN}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    output = capsys.readouterr().out
    events = _upload_diag_events(output)
    by_event = {event["event"]: event for event in events}
    assert all(
        event["document_id"] == DOC_1_ID
        for event in events
    )
    assert by_event["upload_started"]["document_id"] == DOC_1_ID
    assert by_event["provider_upload_returned"]["metadata_present"] is False
    validation = by_event["item_validation"]
    assert validation["key_match"] is True
    assert validation["document_id_match"] is True
    assert validation["document_name_match"] is True
    assert validation["metadata_document_id_match"] is False
    assert validation["metadata_document_name_match"] is False
    assert validation["metadata_filterable"] is True
    assert validation["status"] == "queued"
    assert validation["chunk_count"] == 0
    assert validation["validation_passed"] is False
    assert by_event["final_decision"]["http_status"] == 502
    assert by_event["final_decision"]["reason_code"] == "item_validation_failed"
    assert by_event["registry_decision"]["decision"] == "revoked"
    assert by_event["registry_decision"]["reason_code"] == "item_validation_failed"
    assert TOKEN not in output
    assert ACCESS_TOKEN not in output
    assert PDF_BYTES.decode("latin-1") not in output
    assert "report.pdf" not in output


def test_upload_diagnostics_sanitized_for_provider_exception(
    monkeypatch, registry, capsys
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchRejectedError(
            f"raw provider detail {TOKEN} {ACCESS_TOKEN}",
            status_code=403,
            error_code=7099,
        ),
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({"CLOUDFLARE_API_TOKEN": TOKEN}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    output = capsys.readouterr().out
    events = _upload_diag_events(output)
    by_event = {event["event"]: event for event in events}
    exception_event = by_event["provider_upload_exception"]
    assert exception_event["exception_class"] == "AISearchRejectedError"
    assert exception_event["status_code"] == 403
    assert exception_event["error_code"] == 7099
    assert by_event["final_decision"]["http_status"] == 502
    assert by_event["final_decision"]["reason_code"] == "provider_rejected"
    assert by_event["registry_decision"]["decision"] == "revoked"
    assert by_event["registry_decision"]["reason_code"] == "provider_rejected"
    assert "raw provider detail" not in output
    assert TOKEN not in output
    assert ACCESS_TOKEN not in output
    assert PDF_BYTES.decode("latin-1") not in output


def test_upload_diagnostics_log_pending_verification_outcomes(
    monkeypatch, registry, capsys
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[None],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    output = capsys.readouterr().out
    events = _upload_diag_events(output)
    assert any(
        event["event"] == "verification_started"
        and event["document_id"] == DOC_1_ID
        for event in events
    )
    outcomes = [
        event for event in events if event["event"] == "verification_outcome"
    ]
    assert len(outcomes) > 1
    assert all(
        event["document_id"] == DOC_1_ID
        and event["outcome"] == "not_found"
        and event["exception_class"] is None
        for event in outcomes
    )
    final = next(
        event for event in events if event["event"] == "final_decision"
    )
    assert final["http_status"] == 202
    assert final["decision"] == "verifying_pending"
    assert final["reason_code"] == "ambiguous_pending_verification"
    registry_event = next(
        event for event in events if event["event"] == "registry_decision"
    )
    assert registry_event["decision"] == "kept_active"
    assert TOKEN not in output


def test_upload_generic_exception_returns_safe_502(monkeypatch, registry):
    class ExplodingFactory:
        def from_env(self, env, **kwargs):
            raise RuntimeError(f"secret={TOKEN} {ACCESS_TOKEN}")

    monkeypatch.setattr(worker, "AISearchClient", ExplodingFactory())

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Không thể xác minh tài liệu sau khi tải lên Cloudflare AI Search."
    )
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert TOKEN not in response.text
    assert ACCESS_TOKEN not in response.text
    assert "secret=" not in response.text


# --- Task 1.2 ownership / revocation / partial failure tests ----------------


def test_upload_ignores_forged_owner_and_document_ids(monkeypatch, registry):
    factory = FakeClientFactory(upload_result=uploaded_item(status="queued"))
    monkeypatch.setattr(worker, "AISearchClient", factory)
    forged_document_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            data={
                "owner_id": USER_B_ID,
                "document_id": forged_document_id,
            },
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["document_id"] == DOC_1_ID
    assert response.json()["document_id"] != forged_document_id
    assert registry.create_calls == ["report.pdf"]
    assert registry.records[DOC_1_ID].owner_id == USER_ID
    assert factory.upload_kwargs[0]["document_id"] == DOC_1_ID
    assert factory.upload_kwargs[0]["item_key"] == (
        f"{DOC_1_ID}-document.pdf"
    )


def test_upload_definite_rejection_revokes_without_lookup(
    monkeypatch, registry
):
    secret_error = AISearchRejectedError(f"raw upstream {TOKEN}")
    factory = FakeClientFactory(
        upload_result=uploaded_item(),
        upload_error=secret_error,
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Không thể tải tài liệu lên Cloudflare AI Search."
    )
    assert TOKEN not in response.text
    assert "raw upstream" not in response.text
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert registry.revoke_calls == [(DOC_1_ID, USER_ID)]
    assert factory.lookup_calls == []


def test_upload_ambiguous_success_is_verified_by_exact_key(
    monkeypatch, registry
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout ambiguous"),
        lookup_responses=[item_record(status="queued")],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["document_id"] == DOC_1_ID
    assert response.json()["document_name"] == "report.pdf"
    assert response.json()["status"] == "queued"
    assert registry.records[DOC_1_ID].revoked_at is None
    assert factory.lookup_calls == [f"{DOC_1_ID}-document.pdf"]


def test_upload_ambiguous_missing_after_retries_returns_pending_verifying(
    monkeypatch, registry, upload_verify_clock
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("connection lost"),
        lookup_responses=[None],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    payload = response.json()
    assert payload["document_id"] == DOC_1_ID
    assert payload["status"] == "verifying"
    assert payload["chunk_count"] == 0
    assert payload["searchable"] is False
    assert payload["retrieval_ready"] is False
    assert payload["document_id_filterable"] is False
    assert "xác minh" in payload["message"]
    assert registry.records[DOC_1_ID].revoked_at is None
    assert len(factory.lookup_calls) > 1
    assert upload_verify_clock["now"] == pytest.approx(
        worker._UPLOAD_VERIFY_WINDOW_SECONDS
    )


def test_upload_accepted_queued_returns_without_lookup(
    monkeypatch, registry, upload_verify_clock
):
    factory = FakeClientFactory(
        upload_result=uploaded_item(status="queued"),
        lookup_responses=[None],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert registry.records[DOC_1_ID].revoked_at is None
    assert factory.lookup_calls == []
    assert upload_verify_clock["sleeps"] == []


def test_upload_transient_metadata_mismatch_then_match_succeeds(
    monkeypatch, registry, upload_verify_clock
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[
            item_record(status="completed", document_name="stale.pdf"),
            item_record(status="queued"),
        ],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["document_id"] == DOC_1_ID
    assert response.json()["status"] == "queued"
    assert registry.records[DOC_1_ID].revoked_at is None
    assert len(factory.lookup_calls) == 2
    assert upload_verify_clock["now"] > 0


def test_upload_persistent_mismatch_until_deadline_returns_verifying(
    monkeypatch, registry, upload_verify_clock
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[item_record(document_name="stale.pdf")],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "verifying"
    assert response.json()["searchable"] is False
    assert response.json()["retrieval_ready"] is False
    assert len(factory.lookup_calls) > 1
    assert upload_verify_clock["now"] == pytest.approx(
        worker._UPLOAD_VERIFY_WINDOW_SECONDS
    )
    assert all(
        0 < delay <= worker._UPLOAD_VERIFY_MAX_DELAY_SECONDS
        for delay in upload_verify_clock["sleeps"]
    )
    assert all(
        timeout is not None and 0 < timeout <= worker._UPLOAD_VERIFY_WINDOW_SECONDS
        for timeout in factory.lookup_timeouts
    )
    assert registry.records[DOC_1_ID].revoked_at is None


def test_upload_lookup_receives_remaining_deadline_timeout(
    monkeypatch, registry, upload_verify_clock
):
    observations = []

    def hook(key, timeout):
        observations.append((upload_verify_clock["now"], timeout))
        if len(observations) == 1:
            upload_verify_clock["now"] += 0.15

    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[None, item_record(status="queued")],
        lookup_hook=hook,
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert len(observations) == 2
    window = worker._UPLOAD_VERIFY_WINDOW_SECONDS
    assert observations[0][0] == pytest.approx(0.0)
    assert observations[0][1] == pytest.approx(window)
    assert observations[1][0] == pytest.approx(0.25)
    assert observations[1][1] == pytest.approx(window - observations[1][0])
    assert all(
        timeout is not None and timeout <= window - now
        for now, timeout in observations
    )


@pytest.mark.parametrize("advance_seconds", [5.0, 6.0])
def test_upload_match_returned_after_deadline_is_rejected(
    monkeypatch,
    registry,
    upload_verify_clock,
    advance_seconds,
):
    def hook(key, timeout):
        upload_verify_clock["now"] += advance_seconds

    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[item_record(status="completed")],
        lookup_hook=hook,
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "verifying"
    assert response.json()["searchable"] is False
    assert len(factory.lookup_calls) == 1
    assert factory.lookup_timeouts == pytest.approx(
        [worker._UPLOAD_VERIFY_WINDOW_SECONDS]
    )
    assert upload_verify_clock["sleeps"] == []
    assert registry.records[DOC_1_ID].revoked_at is None


def test_upload_no_new_lookup_starts_after_deadline(
    monkeypatch, registry, upload_verify_clock
):
    def hook(key, timeout):
        upload_verify_clock["now"] += (
            worker._UPLOAD_VERIFY_WINDOW_SECONDS
        )

    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[item_record(status="completed")],
        lookup_hook=hook,
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "verifying"
    assert response.json()["searchable"] is False
    assert len(factory.lookup_calls) == 1
    assert upload_verify_clock["sleeps"] == []
    assert registry.records[DOC_1_ID].revoked_at is None


@pytest.mark.parametrize(
    "mismatched_item",
    [
        pytest.param(
            ItemRecord(
                id="item-1",
                key=f"{DOC_1_ID}-document.pdf",
                status="completed",
                chunks_count=1,
                metadata={
                    "document_id": DOC_2_ID,
                    "document_name": "report.pdf",
                },
            ),
            id="wrong-document-id",
        ),
        pytest.param(
            item_record(status="completed", document_name="other.pdf"),
            id="wrong-document-name",
        ),
        pytest.param(
            ItemRecord(
                id="item-1",
                key=f"{DOC_2_ID}-document.pdf",
                status="completed",
                chunks_count=1,
                metadata={
                    "document_id": DOC_1_ID,
                    "document_name": "report.pdf",
                },
            ),
            id="wrong-key",
        ),
        pytest.param(
            item_record(
                status="completed",
                warnings=[
                    UploadWarning(
                        code="custom_metadata_field_not_filterable",
                        field="document_id",
                        affects_document_id=True,
                    )
                ],
            ),
            id="not-filterable",
        ),
    ],
)
def test_upload_mismatched_or_unfilterable_item_never_accepted(
    monkeypatch, registry, upload_verify_clock, mismatched_item
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[mismatched_item],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "verifying"
    assert response.json()["searchable"] is False
    assert len(factory.lookup_calls) > 1
    assert upload_verify_clock["now"] == pytest.approx(
        worker._UPLOAD_VERIFY_WINDOW_SECONDS
    )
    assert registry.records[DOC_1_ID].revoked_at is None


def test_upload_missing_after_accepted_retries_returns_verifying(
    monkeypatch, registry, upload_verify_clock
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[None],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "verifying"
    assert response.json()["searchable"] is False
    assert len(factory.lookup_calls) > 1
    assert upload_verify_clock["now"] == pytest.approx(
        worker._UPLOAD_VERIFY_WINDOW_SECONDS
    )
    assert registry.records[DOC_1_ID].revoked_at is None


def test_upload_lookup_mismatch_and_unavailable_keep_pending_verification(
    monkeypatch, registry, upload_verify_clock
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[item_record(document_name="other.pdf")],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)
    with make_client({}) as client:
        mismatch = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
    assert mismatch.status_code == 202
    assert mismatch.json()["status"] == "verifying"
    assert mismatch.json()["searchable"] is False
    assert len(factory.lookup_calls) > 1
    assert upload_verify_clock["now"] == pytest.approx(
        worker._UPLOAD_VERIFY_WINDOW_SECONDS
    )
    assert registry.records[DOC_1_ID].revoked_at is None

    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[AISearchError("beta unavailable secret=" + TOKEN)],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)
    with make_client({}) as client:
        unavailable = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
    assert unavailable.status_code == 202
    assert unavailable.json()["status"] == "verifying"
    assert unavailable.json()["searchable"] is False
    assert len(factory.lookup_calls) > 1
    assert registry.records[DOC_1_ID].revoked_at is None
    assert TOKEN not in unavailable.text


def test_upload_ambiguous_lookup_warning_keeps_pending_verification(
    monkeypatch, registry
):
    warning = UploadWarning(
        code="custom_metadata_field_not_filterable",
        field="document_id",
        affects_document_id=True,
    )
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[item_record(status="completed", warnings=[warning])],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)
    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
    assert response.status_code == 202
    assert response.json()["status"] == "verifying"
    assert response.json()["searchable"] is False
    assert registry.records[DOC_1_ID].revoked_at is None


def test_upload_ambiguous_later_lookup_finds_completed_item(
    monkeypatch, registry
):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[
            None,
            None,
            item_record(status="completed", chunks_count=3),
        ],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["chunk_count"] == 3
    assert payload["searchable"] is True
    assert payload["retrieval_ready"] is True
    assert len(factory.lookup_calls) == 3
    assert registry.records[DOC_1_ID].revoked_at is None


def test_upload_pending_verification_polling_and_readiness_flow(
    monkeypatch, registry
):
    registry.records = {
        DOC_1_ID: DocumentRecord(
            DOC_1_ID, USER_ID, "report.pdf", CREATED_AT, None
        )
    }
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        documents_result={"documents": [], "total": 0},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        upload = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
        assert upload.status_code == 202
        assert upload.json()["status"] == "verifying"
        assert upload.json()["searchable"] is False
        assert registry.records[DOC_1_ID].revoked_at is None

        pending_docs = client.get("/documents")
        assert pending_docs.status_code == 200
        assert pending_docs.json()["documents"] == [
            {
                "document_id": DOC_1_ID,
                "document_name": "report.pdf",
                "chunk_count": 0,
                "status": "verifying",
                "searchable": False,
            }
        ]
        assert client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 404
        assert client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 404

        def set_ai_document(status, chunk_count):
            factory.documents_result = {
                "documents": [
                    {
                        "document_id": DOC_1_ID,
                        "document_name": "report.pdf",
                        "chunk_count": chunk_count,
                        "status": status,
                        "searchable": status == "completed" and chunk_count > 0,
                    }
                ],
                "total": 1,
            }

        set_ai_document("queued", 0)
        queued_docs = client.get("/documents")
        assert queued_docs.json()["documents"][0]["status"] == "queued"
        assert queued_docs.json()["documents"][0]["searchable"] is False
        assert client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 409
        assert client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 409

        set_ai_document("completed", 0)
        zero_chunk_docs = client.get("/documents")
        assert zero_chunk_docs.json()["documents"][0]["status"] == "completed"
        assert zero_chunk_docs.json()["documents"][0]["searchable"] is False
        assert client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 409
        assert client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 409
        assert factory.search_calls == []
        assert llm_factory.calls == []

        set_ai_document("completed", 2)
        ready_docs = client.get("/documents")
        assert ready_docs.json()["documents"][0]["status"] == "completed"
        assert ready_docs.json()["documents"][0]["chunk_count"] == 2
        assert ready_docs.json()["documents"][0]["searchable"] is True
        search = client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        )
        assert search.status_code == 200
        ask = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )
        assert ask.status_code == 200
        assert len(llm_factory.calls) == 1
        assert registry.records[DOC_1_ID].revoked_at is None


@pytest.mark.parametrize("status", ["error", "skipped", "outdated"])
def test_upload_null_metadata_terminal_status_revokes_and_fails_closed(
    monkeypatch, registry, status
):
    factory = FakeClientFactory(
        upload_result=uploaded_item(
            status=status,
            document_name="",
            metadata=None,
            metadata_state="null",
        )
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Cloudflare AI Search không thể lập chỉ mục tài liệu."
    )
    assert factory.lookup_calls == []
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert registry.revoke_calls == [(DOC_1_ID, USER_ID)]


def test_upload_null_metadata_then_documents_metadata_becomes_ready(
    monkeypatch, registry
):
    registry.records = {
        DOC_1_ID: DocumentRecord(
            DOC_1_ID, USER_ID, "report.pdf", CREATED_AT, None
        )
    }
    factory = FakeClientFactory(
        upload_result=uploaded_item(
            status="queued",
            document_name="",
            metadata=None,
            metadata_state="null",
        ),
        documents_result={"documents": [], "total": 0},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        upload = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
        assert upload.status_code == 202
        payload = upload.json()
        assert payload["document_id"] == DOC_1_ID
        assert payload["status"] == "verifying"
        assert payload["chunk_count"] == 0
        assert payload["searchable"] is False
        assert payload["retrieval_ready"] is False
        assert payload["document_id_filterable"] is False
        assert registry.records[DOC_1_ID].revoked_at is None
        assert factory.lookup_calls == []

        pending_docs = client.get("/documents")
        assert pending_docs.json()["documents"] == [
            {
                "document_id": DOC_1_ID,
                "document_name": "report.pdf",
                "chunk_count": 0,
                "status": "verifying",
                "searchable": False,
            }
        ]
        assert client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 404
        assert client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 404

        def set_ai_document(status, chunk_count):
            factory.documents_result = {
                "documents": [
                    {
                        "document_id": DOC_1_ID,
                        "document_name": "report.pdf",
                        "chunk_count": chunk_count,
                        "status": status,
                    }
                ],
                "total": 1,
            }

        set_ai_document("queued", 0)
        queued_docs = client.get("/documents")
        assert queued_docs.json()["documents"][0]["status"] == "queued"
        assert queued_docs.json()["documents"][0]["searchable"] is False
        assert client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 409
        assert client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 409

        set_ai_document("completed", 0)
        zero_docs = client.get("/documents")
        assert zero_docs.json()["documents"][0]["status"] == "completed"
        assert zero_docs.json()["documents"][0]["searchable"] is False
        assert client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 409
        assert client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 409
        assert factory.search_calls == []
        assert llm_factory.calls == []

        set_ai_document("completed", 2)
        ready_docs = client.get("/documents")
        assert ready_docs.json()["documents"][0]["status"] == "completed"
        assert ready_docs.json()["documents"][0]["chunk_count"] == 2
        assert ready_docs.json()["documents"][0]["searchable"] is True
        assert client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 200
        assert client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 200
        assert len(llm_factory.calls) == 1
        assert registry.records[DOC_1_ID].revoked_at is None


def test_upload_null_metadata_remaining_unavailable_stays_non_searchable(
    monkeypatch, registry
):
    registry.records = {
        DOC_1_ID: DocumentRecord(
            DOC_1_ID, USER_ID, "report.pdf", CREATED_AT, None
        )
    }
    factory = FakeClientFactory(
        upload_result=uploaded_item(
            status="queued",
            document_name="",
            metadata=None,
            metadata_state="null",
        ),
        documents_result={"documents": [], "total": 0},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        upload = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
        assert upload.status_code == 202
        assert upload.json()["status"] == "verifying"
        first_docs = client.get("/documents")
        second_docs = client.get("/documents")
        for docs in (first_docs, second_docs):
            assert docs.status_code == 200
            assert docs.json()["documents"] == [
                {
                    "document_id": DOC_1_ID,
                    "document_name": "report.pdf",
                    "chunk_count": 0,
                    "status": "verifying",
                    "searchable": False,
                }
            ]
        assert client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 404
        assert client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 404
        assert factory.search_calls == []
        assert llm_factory.calls == []
        assert registry.records[DOC_1_ID].revoked_at is None


def test_pending_verification_never_verifiable_stays_non_searchable(
    monkeypatch, registry
):
    registry.records = {
        DOC_1_ID: DocumentRecord(
            DOC_1_ID, USER_ID, "report.pdf", CREATED_AT, None
        )
    }
    mismatched = {
        "document_id": DOC_1_ID,
        "document_name": "other.pdf",
        "chunk_count": 5,
        "status": "completed",
        "searchable": True,
    }
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        documents_result={"documents": [mismatched], "total": 1},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        upload = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
        assert upload.status_code == 202
        assert upload.json()["status"] == "verifying"
        assert upload.json()["searchable"] is False

        docs = client.get("/documents")
        assert docs.status_code == 200
        assert docs.json()["documents"] == [
            {
                "document_id": DOC_1_ID,
                "document_name": "report.pdf",
                "chunk_count": 0,
                "status": "verifying",
                "searchable": False,
            }
        ]
        assert client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 404
        assert client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        ).status_code == 404
        assert factory.search_calls == []
        assert llm_factory.calls == []
        assert registry.records[DOC_1_ID].revoked_at is None


def test_upload_malformed_provider_response_revokes(monkeypatch, registry):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchError(
            "Cloudflare AI Search trả về kết quả upload không hợp lệ."
        ),
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Không thể xác minh tài liệu sau khi tải lên Cloudflare AI Search."
    )
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert registry.revoke_calls == [(DOC_1_ID, USER_ID)]
    assert factory.lookup_calls == []


@pytest.mark.parametrize("status", ["error", "skipped", "outdated"])
def test_terminal_upload_status_revokes_and_never_returns_success(
    monkeypatch, registry, status
):
    factory = FakeClientFactory(
        upload_result=uploaded_item(status=status),
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)
    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Cloudflare AI Search không thể lập chỉ mục tài liệu."
    )
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert factory.lookup_calls == []


def test_ambiguous_verified_terminal_item_revokes(monkeypatch, registry):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        lookup_responses=[item_record(status="outdated")],
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)
    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )
    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Cloudflare AI Search không thể lập chỉ mục tài liệu."
    )
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT


@pytest.mark.parametrize("status", ["error", "skipped", "outdated"])
def test_terminal_active_item_cannot_be_searched_or_chatted(
    monkeypatch, registry, status
):
    terminal = ItemRecord(
        id="item-1",
        key=f"{DOC_1_ID}-document.pdf",
        status=status,
        chunks_count=0,
        metadata={
            "document_id": DOC_1_ID,
            "document_name": "report.pdf",
        },
    )
    factory = FakeClientFactory(
        upload_result=None,
        lookup_responses=[terminal],
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)
    with make_client({}) as client:
        search = client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        )
        ask = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )
    assert search.status_code == 409
    assert ask.status_code == 409
    assert factory.search_calls == []
    assert llm_factory.calls == []


def test_upload_definite_rejection_revoke_patch_reads_back_confirmation(
    monkeypatch, registry
):
    registry.revoke_apply_then_raise_once = True
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchRejectedError("definite rejection"),
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Không thể tải tài liệu lên Cloudflare AI Search."
    )
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert len(registry.revoke_calls) == 1
    assert (DOC_1_ID, USER_ID, True) in registry.get_calls


def test_upload_revoke_failure_returns_error_never_success(
    monkeypatch, registry
):
    registry.revoke_error = DocumentRegistryUnavailableError(
        "registry_revoke_unavailable"
    )
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchRejectedError("definite rejection"),
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Không thể xác nhận trạng thái thu hồi tài liệu."
    )
    assert registry.records[DOC_1_ID].revoked_at is None
    assert (DOC_1_ID, USER_ID, True) in registry.get_calls


def test_upload_verification_lookup_failure_returns_pending_verifying(
    monkeypatch, registry
):
    secret_error = AISearchError("beta lookup unavailable secret=" + TOKEN)
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchUnavailableError("timeout"),
        documents_error=secret_error,
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "verifying"
    assert response.json()["searchable"] is False
    assert registry.records[DOC_1_ID].revoked_at is None
    assert TOKEN not in response.text
    assert "beta lookup" not in response.text


def test_upload_metadata_mismatch_revokes(monkeypatch, registry):
    factory = FakeClientFactory(
        upload_result=uploaded_item(
            status="completed",
            document_name="different.pdf",
        )
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 502
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT


def test_upload_missing_ai_configuration_revokes_reserved_row(registry):
    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 503
    assert "AI Search" in response.json()["detail"]
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT


class MockTransportAISearchFactory:
    def __init__(self, handler):
        self.handler = handler
        self.http_clients: list[httpx.AsyncClient] = []

    def from_env(self, env, **kwargs):
        config = AISearchConfig(
            account_id=ACCOUNT_ID,
            api_token=TOKEN,
            instance=INSTANCE,
            base_url=BASE_URL,
        )
        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(self.handler)
        )
        self.http_clients.append(http_client)
        return RealAISearchClient(config, http_client=http_client)


def close_mock_http_clients(factory):
    async def close_all():
        for http_client in factory.http_clients:
            await http_client.aclose()

    asyncio.run(close_all())


def make_upload_transport_handler(failure, *, lookup_items):
    calls = {"posts": 0, "gets": []}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls["posts"] += 1
            if failure == "timeout":
                raise httpx.ReadTimeout("synthetic upload timeout", request=request)
            if failure == "success_false":
                return httpx.Response(
                    200,
                    json={
                        "success": False,
                        "errors": [{"message": "validation rejected"}],
                    },
                )
            return httpx.Response(
                int(failure),
                json={
                    "success": False,
                    "errors": [{"message": "upstream unavailable"}],
                },
            )
        if request.method == "GET":
            calls["gets"].append(request)
            params = request.url.params
            key = params.get("key")
            assert params.get("source") == "builtin"
            matched = [
                item
                for item in lookup_items
                if key is not None and item.get("key") == key
            ]
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "result": matched,
                    "result_info": {
                        "page": 1,
                        "per_page": 50,
                        "total_count": len(matched),
                        "count": len(matched),
                    },
                },
            )
        return httpx.Response(404)

    return handler, calls


def mock_ai_item_payload(
    document_id: str = DOC_1_ID,
    document_name: str = "report.pdf",
) -> dict:
    return {
        "id": "item-1",
        "key": f"{document_id}-document.pdf",
        "status": "queued",
        "chunks_count": 0,
        "metadata": {
            "document_id": document_id,
            "document_name": document_name,
        },
    }


@pytest.mark.parametrize(
    "status_value",
    [pytest.param(None, id="missing-status"), pytest.param("mystery", id="unknown-status")],
)
def test_upload_missing_or_unknown_provider_status_fails_closed(
    monkeypatch, registry, status_value
):
    calls = {"posts": 0, "gets": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls["posts"] += 1
            result = {
                "id": "item-1",
                "key": f"{DOC_1_ID}-document.pdf",
                "chunks_count": 0,
                "metadata": {
                    "document_id": DOC_1_ID,
                    "document_name": "report.pdf",
                },
            }
            if status_value is not None:
                result["status"] = status_value
            return httpx.Response(
                200,
                json={"success": True, "result": result},
            )
        calls["gets"] += 1
        return httpx.Response(500)

    factory = MockTransportAISearchFactory(handler)
    monkeypatch.setattr(worker, "AISearchClient", factory)
    try:
        with make_client({}) as client:
            response = client.post(
                "/upload-pdf",
                files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
            )
    finally:
        close_mock_http_clients(factory)

    assert response.status_code == 502
    assert response.status_code != 202
    assert response.json()["detail"] == (
        "Cloudflare AI Search không thể lập chỉ mục tài liệu."
    )
    assert calls == {"posts": 1, "gets": 0}
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert registry.revoke_calls == [(DOC_1_ID, USER_ID)]


def test_real_ai_client_upload_null_metadata_returns_verifying(
    monkeypatch, registry
):
    calls = {"posts": 0, "gets": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls["posts"] += 1
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "result": {
                        "id": "item-1",
                        "key": f"{DOC_1_ID}-document.pdf",
                        "status": "queued",
                        "chunks_count": 0,
                        "metadata": None,
                    },
                },
            )
        calls["gets"] += 1
        return httpx.Response(500)

    factory = MockTransportAISearchFactory(handler)
    monkeypatch.setattr(worker, "AISearchClient", factory)
    try:
        with make_client({}) as client:
            response = client.post(
                "/upload-pdf",
                files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
            )
    finally:
        close_mock_http_clients(factory)

    assert response.status_code == 202
    payload = response.json()
    assert payload["document_id"] == DOC_1_ID
    assert payload["status"] == "verifying"
    assert payload["chunk_count"] == 0
    assert payload["searchable"] is False
    assert payload["retrieval_ready"] is False
    assert payload["document_id_filterable"] is False
    assert calls == {"posts": 1, "gets": 0}
    assert registry.records[DOC_1_ID].revoked_at is None
    assert registry.revoke_calls == []


@pytest.mark.parametrize(
    "bad_metadata",
    [
        pytest.param([], id="list"),
        pytest.param("bad", id="string"),
        pytest.param(123, id="integer"),
    ],
)
def test_real_ai_client_malformed_non_null_metadata_fails_closed(
    monkeypatch, registry, bad_metadata
):
    calls = {"posts": 0, "gets": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls["posts"] += 1
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "result": {
                        "id": "item-1",
                        "key": f"{DOC_1_ID}-document.pdf",
                        "status": "queued",
                        "chunks_count": 0,
                        "metadata": bad_metadata,
                    },
                },
            )
        calls["gets"] += 1
        return httpx.Response(500)

    factory = MockTransportAISearchFactory(handler)
    monkeypatch.setattr(worker, "AISearchClient", factory)
    try:
        with make_client({}) as client:
            response = client.post(
                "/upload-pdf",
                files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
            )
    finally:
        close_mock_http_clients(factory)

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Không thể xác minh tài liệu sau khi tải lên Cloudflare AI Search."
    )
    assert calls == {"posts": 1, "gets": 0}
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert registry.revoke_calls == [(DOC_1_ID, USER_ID)]


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param("408", id="http-408"),
        pytest.param("499", id="http-499"),
        pytest.param("503", id="http-5xx"),
        pytest.param("timeout", id="read-timeout"),
    ],
)
def test_real_ai_client_ambiguous_upload_returns_pending_verifying(
    monkeypatch, registry, failure
):
    handler, calls = make_upload_transport_handler(
        failure, lookup_items=[]
    )
    factory = MockTransportAISearchFactory(handler)
    monkeypatch.setattr(worker, "AISearchClient", factory)
    try:
        with make_client({}) as client:
            response = client.post(
                "/upload-pdf",
                files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
            )
    finally:
        close_mock_http_clients(factory)

    assert response.status_code == 202
    payload = response.json()
    assert payload["document_id"] == DOC_1_ID
    assert payload["status"] == "verifying"
    assert payload["searchable"] is False
    assert payload["retrieval_ready"] is False
    assert calls["posts"] == 1
    assert len(calls["gets"]) > 1
    assert all(
        request.url.params.get("key") == f"{DOC_1_ID}-document.pdf"
        for request in calls["gets"]
    )
    assert registry.records[DOC_1_ID].revoked_at is None
    assert registry.revoke_calls == []


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param("408", id="http-408"),
        pytest.param("499", id="http-499"),
        pytest.param("503", id="http-5xx"),
        pytest.param("timeout", id="read-timeout"),
    ],
)
def test_real_ai_client_ambiguous_upload_verified_does_not_revoke(
    monkeypatch, registry, failure
):
    handler, calls = make_upload_transport_handler(
        failure, lookup_items=[mock_ai_item_payload()]
    )
    factory = MockTransportAISearchFactory(handler)
    monkeypatch.setattr(worker, "AISearchClient", factory)
    try:
        with make_client({}) as client:
            response = client.post(
                "/upload-pdf",
                files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
            )
    finally:
        close_mock_http_clients(factory)

    assert response.status_code == 202
    assert response.json()["document_id"] == DOC_1_ID
    assert calls["posts"] == 1
    assert len(calls["gets"]) == 1
    assert calls["gets"][0].url.params.get("key") == (
        f"{DOC_1_ID}-document.pdf"
    )
    assert registry.records[DOC_1_ID].revoked_at is None


@pytest.mark.parametrize(
    ("error_code", "error_message"),
    [
        pytest.param(7095, "item_write_rate_limited", id="item-write-rate-limited"),
        pytest.param(
            7116,
            "monthly ingestion quota exceeded",
            id="monthly-ingestion-quota",
        ),
        pytest.param(
            7112,
            "monthly storage quota exceeded",
            id="monthly-storage-quota",
        ),
        pytest.param(
            7114,
            "AI Search instance overloaded",
            id="instance-overloaded",
        ),
    ],
)
def test_real_ai_client_upload_429_is_definitive_rejection(
    monkeypatch, registry, error_code, error_message
):
    calls = {"posts": 0, "gets": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls["posts"] += 1
            return httpx.Response(
                429,
                headers={"Retry-After": "120"},
                json={
                    "success": False,
                    "errors": [
                        {"code": error_code, "message": error_message}
                    ],
                },
            )
        calls["gets"] += 1
        return httpx.Response(500)

    factory = MockTransportAISearchFactory(handler)
    monkeypatch.setattr(worker, "AISearchClient", factory)
    try:
        with make_client({}) as client:
            response = client.post(
                "/upload-pdf",
                files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
            )
    finally:
        close_mock_http_clients(factory)

    assert response.status_code == 429
    assert response.status_code != 202
    assert response.headers["retry-after"] == "120"
    assert response.json()["detail"] == (
        "Cloudflare AI Search đang giới hạn tần suất "
        "hoặc hạn mức tải lên. Vui lòng thử lại sau."
    )
    assert error_message not in response.text
    assert TOKEN not in response.text
    assert calls == {"posts": 1, "gets": 0}
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT
    assert registry.revoke_calls == [(DOC_1_ID, USER_ID)]


def test_upload_429_ignores_unsafe_unicode_retry_after(monkeypatch, registry):
    factory = FakeClientFactory(
        upload_result=None,
        upload_error=AISearchRejectedError(
            "rate limited",
            status_code=429,
            retry_after="²",
        ),
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 429
    assert "retry-after" not in response.headers
    assert response.json()["detail"] == (
        "Cloudflare AI Search đang giới hạn tần suất "
        "hoặc hạn mức tải lên. Vui lòng thử lại sau."
    )
    assert factory.lookup_calls == []
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT


def test_real_ai_client_success_false_is_definite_rejection(
    monkeypatch, registry
):
    handler, calls = make_upload_transport_handler(
        "success_false", lookup_items=[mock_ai_item_payload()]
    )
    factory = MockTransportAISearchFactory(handler)
    monkeypatch.setattr(worker, "AISearchClient", factory)
    try:
        with make_client({}) as client:
            response = client.post(
                "/upload-pdf",
                files={"file": ("report.pdf", PDF_BYTES, "application/pdf")},
            )
    finally:
        close_mock_http_clients(factory)

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Không thể tải tài liệu lên Cloudflare AI Search."
    )
    assert calls["posts"] == 1
    assert calls["gets"] == []
    assert registry.records[DOC_1_ID].revoked_at == REVOKED_AT


def test_two_user_ownership_isolation(monkeypatch, registry):
    async def two_user_authenticate(authorization, env, *, now=None):
        if isinstance(authorization, str) and authorization.endswith(
            ACCESS_TOKEN_B
        ):
            return SimpleNamespace(subject=USER_B_ID)
        return SimpleNamespace(subject=USER_ID)

    monkeypatch.setattr(worker, "authenticate_request", two_user_authenticate)
    registry.records[DOC_2_ID] = DocumentRecord(
        DOC_2_ID, USER_B_ID, "queued.pdf", CREATED_AT, None
    )
    third = {
        "document_id": DOC_3_ID,
        "document_name": "document.pdf",
        "chunk_count": 1,
        "status": "completed",
        "searchable": True,
    }
    ai_factory = FakeClientFactory(
        documents_result={
            "documents": [DOC_COMPLETED, DOC_QUEUED, third],
            "total": 3,
        },
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        a_docs = client.get("/documents")
        a_search_b = client.post(
            "/api/search",
            json={
                "question": "What?",
                "document_id": DOC_2_ID,
                "owner_id": USER_B_ID,
            },
        )
        a_ask_b = client.post(
            "/ask",
            json={
                "question": "What?",
                "document_id": DOC_2_ID,
                "owner_id": USER_B_ID,
            },
        )
        b_docs = client.get(
            "/documents",
            headers={"Authorization": f"Bearer {ACCESS_TOKEN_B}"},
        )
        b_search_a = client.post(
            "/api/search",
            headers={"Authorization": f"Bearer {ACCESS_TOKEN_B}"},
            json={
                "question": "What?",
                "document_id": DOC_1_ID,
                "owner_id": USER_ID,
            },
        )

    assert a_docs.status_code == 200
    assert {
        doc["document_id"] for doc in a_docs.json()["documents"]
    } == {DOC_1_ID, DOC_3_ID}
    assert a_search_b.status_code == 404
    assert a_ask_b.status_code == 404
    assert b_docs.status_code == 200
    assert [doc["document_id"] for doc in b_docs.json()["documents"]] == [
        DOC_2_ID
    ]
    assert b_search_a.status_code == 404
    assert ai_factory.search_calls == []
    assert llm_factory.calls == []


def test_user_b_upload_creates_b_owned_row(monkeypatch, registry):
    async def b_authenticate(authorization, env, *, now=None):
        return SimpleNamespace(subject=USER_B_ID)

    monkeypatch.setattr(worker, "authenticate_request", b_authenticate)
    new_id = "55555555-5555-4555-8555-555555555555"
    registry.create_document_id = new_id
    registry.create_owner_id = USER_B_ID
    factory = FakeClientFactory(
        upload_result=uploaded_item(
            status="queued",
            document_id=new_id,
            document_name="b.pdf",
        )
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/upload-pdf",
            files={"file": ("b.pdf", PDF_BYTES, "application/pdf")},
        )

    assert response.status_code == 202
    assert response.json()["document_id"] == new_id
    assert registry.records[new_id].owner_id == USER_B_ID
    assert factory.upload_kwargs[0]["document_id"] == new_id
    assert factory.upload_kwargs[0]["item_key"] == f"{new_id}-document.pdf"


def test_revoked_rows_are_excluded_from_list_search_and_ask(
    monkeypatch, registry
):
    registry.records[DOC_1_ID] = replace(
        registry.records[DOC_1_ID], revoked_at=REVOKED_AT
    )
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED, DOC_QUEUED], "total": 2},
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        docs = client.get("/documents")
        search = client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        )
        ask = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert docs.status_code == 200
    assert DOC_1_ID not in {
        doc["document_id"] for doc in docs.json()["documents"]
    }
    assert search.status_code == 404
    assert ask.status_code == 404
    assert f"{DOC_1_ID}-document.pdf" not in ai_factory.lookup_calls
    assert ai_factory.search_calls == []
    assert llm_factory.calls == []


def test_legacy_unregistered_documents_are_not_visible_or_accessible(
    monkeypatch, registry
):
    legacy = {
        "document_id": LEGACY_ID,
        "document_name": "legacy.pdf",
        "chunk_count": 2,
        "status": "completed",
        "searchable": True,
    }
    third = {
        "document_id": DOC_3_ID,
        "document_name": "document.pdf",
        "chunk_count": 1,
        "status": "completed",
        "searchable": True,
    }
    ai_factory = FakeClientFactory(
        documents_result={
            "documents": [DOC_COMPLETED, DOC_QUEUED, third, legacy],
            "total": 4,
        },
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        docs = client.get("/documents")
        search = client.post(
            "/api/search",
            json={"question": "What?", "document_id": LEGACY_ID},
        )
        ask = client.post(
            "/ask",
            json={"question": "What?", "document_id": LEGACY_ID},
        )

    assert docs.status_code == 200
    assert LEGACY_ID not in {
        doc["document_id"] for doc in docs.json()["documents"]
    }
    assert {doc["document_id"] for doc in docs.json()["documents"]} == {
        DOC_1_ID,
        DOC_2_ID,
        DOC_3_ID,
    }
    assert search.status_code == 404
    assert ask.status_code == 404
    assert ai_factory.lookup_calls == []
    assert len(ai_factory.list_items_calls) == 1
    batch_filter = ai_factory.list_items_calls[0]["metadata_filter"]
    assert batch_filter == {
        "document_id": {"$in": [DOC_1_ID, DOC_2_ID, DOC_3_ID]}
    }
    assert LEGACY_ID not in batch_filter["document_id"]["$in"]
    assert ai_factory.search_calls == []
    assert llm_factory.calls == []


def test_documents_route_is_bounded_and_returns_next_page(
    monkeypatch, registry
):
    registry.records = {}
    ai_docs = []
    for index in range(51):
        doc_id = str(uuid.UUID(int=1000 + index))
        registry.records[doc_id] = DocumentRecord(
            doc_id, USER_ID, "document.pdf", CREATED_AT, None
        )
        ai_docs.append(
            {
                "document_id": doc_id,
                "document_name": "document.pdf",
                "chunk_count": 1,
                "status": "completed",
                "searchable": True,
            }
        )
    ai_factory = FakeClientFactory(
        documents_result={"documents": ai_docs, "total": 51}
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)

    with make_client({}) as client:
        page1 = client.get("/documents")
        list_items_after_page1 = len(ai_factory.list_items_calls)
        page2 = client.get("/documents?page=2")
        too_large = client.get("/documents?page_size=51")
        bad_page = client.get("/documents?page=0")

    assert page1.status_code == 200
    body1 = page1.json()
    assert len(body1["documents"]) == 50
    assert body1["total"] == 50
    assert body1["pagination"] == {
        "page": 1,
        "page_size": 50,
        "has_more": True,
        "next_page": 2,
    }
    assert list_items_after_page1 == 1
    assert ai_factory.lookup_calls == []
    assert len(
        ai_factory.list_items_calls[0]["metadata_filter"]["document_id"]["$in"]
    ) == 50

    assert page2.status_code == 200
    body2 = page2.json()
    assert len(body2["documents"]) == 1
    assert body2["total"] == 1
    assert body2["pagination"] == {
        "page": 2,
        "page_size": 50,
        "has_more": False,
        "next_page": None,
    }
    assert len(ai_factory.list_items_calls) == 2
    assert len(
        ai_factory.list_items_calls[1]["metadata_filter"]["document_id"]["$in"]
    ) == 1
    assert too_large.status_code == 422
    assert bad_page.status_code == 422


def test_metadata_mismatch_excluded_and_blocks_search(monkeypatch, registry):
    mismatched = {
        "document_id": DOC_1_ID,
        "document_name": "other.pdf",
        "chunk_count": 1,
        "status": "completed",
        "searchable": True,
    }
    ai_factory = FakeClientFactory(
        documents_result={"documents": [mismatched], "total": 1},
        chunks_result=ask_chunks(),
    )
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)

    with make_client({}) as client:
        docs = client.get("/documents")
        search = client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert docs.status_code == 200
    listed = docs.json()
    assert listed["total"] == 3
    listed_by_id = {
        document["document_id"]: document
        for document in listed["documents"]
    }
    assert listed_by_id[DOC_1_ID] == {
        "document_id": DOC_1_ID,
        "document_name": "report.pdf",
        "chunk_count": 0,
        "status": "verifying",
        "searchable": False,
    }
    assert all(
        document["status"] == "verifying"
        and document["searchable"] is False
        for document in listed["documents"]
    )
    assert listed["pagination"] == {
        "page": 1,
        "page_size": 50,
        "has_more": False,
        "next_page": None,
    }
    assert search.status_code == 404
    assert ai_factory.search_calls == []


def test_cross_document_chunks_are_rejected_for_search_and_ask(monkeypatch):
    chunks = [
        SearchChunk(
            text="allowed chunk",
            chunk_id="chunk-1",
            document_id=DOC_1_ID,
            document_name="report.pdf",
            item_key=f"{DOC_1_ID}-document.pdf",
        ),
        SearchChunk(
            text="cross-user secret chunk",
            chunk_id="chunk-other",
            document_id=DOC_2_ID,
            document_name="queued.pdf",
            item_key=f"{DOC_2_ID}-document.pdf",
        ),
    ]
    ai_factory = FakeClientFactory(
        documents_result={"documents": [DOC_COMPLETED], "total": 1},
        chunks_result=chunks,
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        search = client.post(
            "/api/search",
            json={"question": "What?", "document_id": DOC_1_ID},
        )
        ask = client.post(
            "/ask",
            json={"question": "What?", "document_id": DOC_1_ID},
        )

    assert search.status_code == 200
    assert search.json()["total"] == 1
    assert [chunk["text"] for chunk in search.json()["chunks"]] == [
        "allowed chunk"
    ]
    assert "cross-user secret chunk" not in search.text
    assert ask.status_code == 200
    assert len(llm_factory.calls) == 1
    messages_text = json.dumps(llm_factory.calls[0])
    assert "allowed chunk" in messages_text
    assert "cross-user secret chunk" not in messages_text
