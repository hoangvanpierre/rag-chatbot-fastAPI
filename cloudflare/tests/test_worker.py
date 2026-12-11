import asyncio
import json
import sys
import types
from pathlib import Path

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
    SearchChunk,
    UploadedItem,
    UploadWarning,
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

DOC_COMPLETED = {
    "document_id": "doc-1",
    "document_name": "report.pdf",
    "chunk_count": 3,
    "status": "completed",
    "searchable": True,
}
DOC_QUEUED = {
    "document_id": "doc-2",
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


def make_client(env) -> TestClient:
    return TestClient(EnvMiddleware(worker.app, env))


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
        wait_for_completion: bool = False,
    ):
        self.factory.upload_calls.append(
            (filename, content, wait_for_completion)
        )
        if self.factory.upload_error is not None:
            raise self.factory.upload_error
        return self.factory.upload_result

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
        self.env_seen = None
        self.upload_calls = []
        self.list_calls = []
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
    document_id: str = "doc-1",
    document_name: str = "report.pdf",
    chunk_count: int = 0,
    warnings: list[UploadWarning] | None = None,
) -> UploadedItem:
    return UploadedItem(
        document_id=document_id,
        document_name=document_name,
        item_id="item-1",
        key=f"{document_id}-{document_name}",
        status=status,
        chunk_count=chunk_count,
        warnings=warnings or [],
    )


def item_payload(
    document_id: str,
    status: str,
    chunks_count: int,
    name: str = "document.pdf",
) -> dict:
    return {
        "id": f"item-{document_id}",
        "key": f"{document_id}-{name}",
        "status": status,
        "chunks_count": chunks_count,
        "metadata": {
            "document_id": document_id,
            "document_name": name,
        },
    }


def list_payload(
    items: list[dict],
    *,
    page: int,
    per_page: int,
    total_count: int,
) -> dict:
    return {
        "success": True,
        "result": items,
        "result_info": {
            "page": page,
            "per_page": per_page,
            "total_count": total_count,
            "count": len(items),
        },
    }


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

    assert response.status_code == 200
    payload = response.json()
    assert payload["document_id"] == "doc-1"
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


def test_upload_completed_with_document_id_warning_is_not_ready(
    monkeypatch,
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

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["searchable"] is False
    assert payload["retrieval_ready"] is False
    assert payload["document_id_filterable"] is False
    assert payload["warnings"][0]["code"] == (
        "custom_metadata_field_not_filterable"
    )
    assert payload["warnings"][0]["recognized"] is True
    assert payload["document_id_warnings"][0]["field"] == "document_id"
    assert "chưa thể" in payload["message"]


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
            json={"question": "What?", "document_id": "doc-1"},
        )

    assert upload.status_code == 503
    assert documents.status_code == 503
    assert search.status_code == 503
    for response in (upload, documents, search):
        assert "chưa được cấu hình" in response.json()["detail"]


def test_documents_route_paginates_and_exposes_status(monkeypatch):
    requested_pages: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["per_page"] == "50"
        assert request.url.params["source"] == "builtin"
        page = int(request.url.params["page"])
        requested_pages.append(page)
        if page == 1:
            return httpx.Response(
                200,
                json=list_payload(
                    [
                        item_payload("doc-1", "completed", 2),
                        item_payload("doc-2", "queued", 0),
                    ],
                    page=1,
                    per_page=50,
                    total_count=3,
                ),
            )
        return httpx.Response(
            200,
            json=list_payload(
                [item_payload("doc-3", "completed", 1)],
                page=2,
                per_page=50,
                total_count=3,
            ),
        )

    class RealFactory:
        def from_env(self, env, **kwargs):
            config = AISearchConfig(
                account_id=ACCOUNT_ID,
                api_token=TOKEN,
                instance=INSTANCE,
                base_url=BASE_URL,
            )
            http_client = httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            )
            return RealAISearchClient(
                config, http_client=http_client
            )

    monkeypatch.setattr(worker, "AISearchClient", RealFactory())

    with make_client({}) as client:
        response = client.get("/documents")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 3
    documents = {
        document["document_id"]: document
        for document in payload["documents"]
    }
    assert documents["doc-1"]["status"] == "completed"
    assert documents["doc-1"]["searchable"] is True
    assert documents["doc-1"]["chunk_count"] == 2
    assert documents["doc-2"]["status"] == "queued"
    assert documents["doc-2"]["searchable"] is False
    assert documents["doc-3"]["status"] == "completed"
    assert requested_pages == [1, 2]


def test_search_document_not_found(monkeypatch):
    factory = FakeClientFactory(
        documents_result={"documents": [DOC_QUEUED], "total": 1}
    )
    monkeypatch.setattr(worker, "AISearchClient", factory)

    with make_client({}) as client:
        response = client.post(
            "/api/search",
            json={"question": "What?", "document_id": "missing"},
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
            json={"question": "What?", "document_id": "doc-2"},
        )

    assert response.status_code == 409
    assert factory.search_calls == []


def test_search_completed_document_returns_chunks(monkeypatch):
    chunks = [
        SearchChunk(
            text="first chunk",
            score=0.9,
            chunk_id="chunk-1",
            document_id="doc-1",
            document_name="report.pdf",
            item_key="doc-1-report.pdf",
        ),
        SearchChunk(
            text="second chunk",
            score=0.8,
            chunk_id="chunk-2",
            document_id="doc-1",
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
                "document_id": "doc-1",
                "top_k": 3,
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["document_id"] == "doc-1"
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
    assert factory.search_calls == [("What is this?", "doc-1", 3)]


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
        {"question": "", "document_id": "doc-1"},
        {"question": "What?", "document_id": "doc-1", "top_k": 0},
        {"question": "What?", "document_id": "doc-1", "top_k": 51},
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
            document_id="doc-1",
            document_name="report.pdf",
            item_key="doc-1-report.pdf",
        ),
        SearchChunk(
            text="AI dùng xác suất và tối ưu hóa.",
            score=0.8,
            chunk_id="chunk-2",
            document_id="doc-1",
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
                "document_id": "doc-1",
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
    assert ai_factory.search_calls == [(question, "doc-1", 5)]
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
            document_id="doc-1",
            document_name="The mathematics of AI Paper.pdf",
        ),
        SearchChunk(
            text="### Page 9 [13] Andreas Griewank and Andrea Walther. "
            "Evaluating derivatives. SIAM, 2008.",
            score=0.47,
            document_id="doc-1",
        ),
        SearchChunk(
            text="# 546dae41 ## Metadata - PDFFormatVersion=1.4 - "
            "Producer=GPL Ghostscript",
            score=0.44,
            document_id="doc-1",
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
            json={"question": question, "document_id": "doc-1"},
        )

    assert response.status_code == 200
    assert ai_factory.search_calls == [(question, "doc-1", 5)]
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
            json={"question": "What?", "document_id": "missing"},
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
            json={"question": "What?", "document_id": "doc-2"},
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
            json={"question": "What?", "document_id": "doc-1"},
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
            json={"question": "What?", "document_id": "doc-1"},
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
            json={"question": "What?", "document_id": "doc-1"},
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
            json={"question": "What?", "document_id": "doc-1"},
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
            json={"question": "What?", "document_id": "doc-1"},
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
            json={"question": "What?", "document_id": "doc-1"},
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
            json={"question": "What?", "document_id": "doc-1"},
        )

    assert response.status_code == 502
    assert OPENROUTER_KEY not in response.text
    assert "raw upstream" not in response.text
    assert response.json()["detail"] == (
        "Không thể tạo câu trả lời từ OpenRouter."
    )


def test_ask_document_id_isolation(monkeypatch):
    doc_2 = {
        "document_id": "doc-2",
        "document_name": "second.pdf",
        "chunk_count": 1,
        "status": "completed",
        "searchable": True,
    }
    ai_factory = FakeClientFactory(
        documents_result={
            "documents": [DOC_COMPLETED, doc_2],
            "total": 2,
        },
        chunks_result=ask_chunks(),
    )
    llm_factory = FakeOpenRouterFactory()
    monkeypatch.setattr(worker, "AISearchClient", ai_factory)
    monkeypatch.setattr(worker, "OpenRouterClient", llm_factory)

    with make_client({}) as client:
        response = client.post(
            "/ask",
            json={"question": "What?", "document_id": "doc-2"},
        )

    assert response.status_code == 200
    assert ai_factory.search_calls == [("What?", "doc-2", 5)]


@pytest.mark.parametrize(
    "body",
    [
        {"question": "What?"},
        {"question": "What?", "document_id": ""},
        {"question": "What?", "document_id": "   "},
        {"question": "", "document_id": "doc-1"},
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
            json={"question": "What?", "document_id": "doc-1"},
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
            json={"question": "What?", "document_id": "doc-1"},
            headers={"Origin": "https://evil.example"},
        )
        wrong_type = client.post(
            "/ask",
            content='{"question":"What?","document_id":"doc-1"}',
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
                json={"question": "What?", "document_id": "doc-1"},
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
            json={"question": "What?", "document_id": "doc-1"},
            headers={"Origin": "http://testserver"},
        )

    assert response.status_code == 200
    assert response.json()["model"] == "actual/model:free"


@pytest.mark.parametrize("path", ["/ask", "/api/search"])
def test_json_content_type_is_required(path):
    with make_client({}) as client:
        response = client.post(
            path,
            content='{"question":"What?","document_id":"doc-1"}',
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
            content='{"question":"What?","document_id":"doc-1"}',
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
                "document_id": "doc-1",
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
    app = EnvMiddleware(worker.app, {})
    with TestClient(app, raise_server_exceptions=False) as client:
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
        {"question": "x" * 40000, "document_id": "doc-1"}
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
                "document_id": "doc-1",
            },
        )

    assert response.status_code == 200
    assert response.json()["answer"] == "Câu trả lời"
