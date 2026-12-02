"""Unit tests for POST /upload-pdf.

Mocks PDF extraction and ChromaDB writes — no OpenRouter API, no real PDF
file, no running vector database.
Run: python -m pytest -q test/test_upload.py
"""

import asyncio
import io
import os
import re
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

import main
from main import (
    MAX_FILE_SIZE,
    MAX_REQUEST_BODY_SIZE,
    READ_CHUNK_SIZE,
    RequestBodyLimitMiddleware,
    app,
)
from rag_chatbot import LLMAPIError, OPENROUTER_MODEL

client = TestClient(app)

DATA_DIR = "data"
PDF_BYTES = (
    b"%PDF-1.4\n"
    b"1 0 obj\n<< /Type /Catalog >>\nendobj\n"
    b"trailer\n<< /Root 1 0 R >>\n"
    b"%%EOF\n"
)
# ~1KB text => nhiều hơn 1 chunk với chunk_size=500
EXTRACTABLE_TEXT = "Mathematics is the foundation of AI. " * 30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _data_files():
    return set(os.listdir(DATA_DIR)) if os.path.isdir(DATA_DIR) else set()


def _upload(filename, content):
    return client.post(
        "/upload-pdf",
        files={"file": (filename, content, "application/pdf")},
    )


def _make_upload(content: bytes, filename) -> UploadFile:
    return UploadFile(file=io.BytesIO(content), filename=filename)


def _multipart_body(
    content: bytes,
    filename: str = "chunked.pdf",
    boundary: str = "----rag-upload-boundary",
) -> bytes:
    return (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()


def _upload_chunked(content: bytes, filename: str = "chunked.pdf"):
    """Upload with Transfer-Encoding: chunked (không có Content-Length)."""
    boundary = "----rag-upload-boundary"
    body = _multipart_body(content, filename=filename, boundary=boundary)

    def chunks():
        for i in range(0, len(body), READ_CHUNK_SIZE):
            yield body[i : i + READ_CHUNK_SIZE]

    return client.post(
        "/upload-pdf",
        content=chunks(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )


def _call_middleware(limit: int, messages: list, headers: list | None = None):
    """Gọi middleware trực tiếp với một chuỗi ASGI message cho trước."""
    handler_called = False

    async def inner_app(scope, receive, send):
        nonlocal handler_called
        while True:
            message = await receive()
            if message["type"] != "http.request" or not message.get("more_body", False):
                break
        handler_called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = RequestBodyLimitMiddleware(inner_app, max_body_size=limit)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/upload-pdf",
        "headers": headers or [],
    }
    queue = list(messages)
    sent = []

    async def receive():
        return queue.pop(0) if queue else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    return handler_called, sent


# ---------------------------------------------------------------------------
# Valid uploads
# ---------------------------------------------------------------------------

def test_valid_upload_returns_document_name_and_chunks():
    before = _data_files()
    with patch("main.extract_text_from_pdf", return_value=EXTRACTABLE_TEXT) as mock_extract, \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload("report.pdf", PDF_BYTES)

    assert resp.status_code == 200
    body = resp.json()
    assert body["document_name"] == "report.pdf"
    assert "chunks" in body["message"]
    assert uuid.UUID(body["document_id"]).version == 4

    mock_extract.assert_called_once()
    mock_add.assert_called_once()
    assert mock_add.call_args.args[0]  # chunks non-empty
    assert mock_add.call_args.kwargs["document_name"] == "report.pdf"
    assert mock_add.call_args.kwargs["document_id"] == body["document_id"]

    assert _data_files() == before  # no temp file left behind


def test_uppercase_extension_accepted():
    with patch("main.extract_text_from_pdf", return_value=EXTRACTABLE_TEXT), \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload("REPORT.PDF", PDF_BYTES)

    assert resp.status_code == 200
    assert resp.json()["document_name"] == "REPORT.PDF"
    assert mock_add.call_args.kwargs["document_name"] == "REPORT.PDF"


def test_duplicate_filenames_receive_different_document_ids():
    with patch("main.extract_text_from_pdf", return_value=EXTRACTABLE_TEXT), \
         patch("main.add_chunks_to_db") as mock_add:
        first = _upload("same-name.pdf", PDF_BYTES)
        second = _upload("same-name.pdf", PDF_BYTES)

    assert first.status_code == second.status_code == 200
    first_id = first.json()["document_id"]
    second_id = second.json()["document_id"]

    assert uuid.UUID(first_id).version == 4
    assert uuid.UUID(second_id).version == 4
    assert first_id != second_id

    assert mock_add.call_count == 2
    assert mock_add.call_args_list[0].kwargs["document_id"] == first_id
    assert mock_add.call_args_list[1].kwargs["document_id"] == second_id


# ---------------------------------------------------------------------------
# Invalid extensions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("filename", ["notes.txt", "archive.zip", "malware.pdf.exe", "no_extension"])
def test_invalid_extension_rejected(filename):
    before = _data_files()
    with patch("main.extract_text_from_pdf") as mock_extract, \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload(filename, PDF_BYTES)

    assert resp.status_code == 400
    mock_extract.assert_not_called()
    mock_add.assert_not_called()
    assert _data_files() == before


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("..\\..\\evil.pdf", "evil.pdf"),
        ("my report@v2!.pdf", "my report_v2_.pdf"),
        ("", ""),
        (None, ""),
    ],
)
def test_sanitize_filename(raw, expected):
    assert main.sanitize_filename(raw) == expected


def test_uploaded_filename_never_used_as_path():
    """Tên upload không bao giờ được dùng để tạo đường dẫn — server sinh UUID."""

    def fake_extract(path):
        return EXTRACTABLE_TEXT

    with patch("main.extract_text_from_pdf", side_effect=fake_extract) as mock_extract, \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload("..\\..\\evil.pdf", PDF_BYTES)

    assert resp.status_code == 200
    assert resp.json()["document_name"] == "evil.pdf"
    assert mock_add.call_args.kwargs["document_name"] == "evil.pdf"

    # Đường dẫn do server tạo: data/<uuid>.pdf, không chứa tên upload
    temp_path = mock_extract.call_args.args[0]
    assert os.path.dirname(temp_path) == DATA_DIR
    assert re.fullmatch(r"[0-9a-f]{32}\.pdf", os.path.basename(temp_path))


# ---------------------------------------------------------------------------
# Size limit / empty file
# ---------------------------------------------------------------------------

def test_oversized_file_rejected_with_413():
    before = _data_files()
    oversized = PDF_BYTES + b"a" * MAX_FILE_SIZE  # > 10 MB
    with patch("main.extract_text_from_pdf") as mock_extract, \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload("huge.pdf", oversized)

    assert resp.status_code == 413
    mock_extract.assert_not_called()
    mock_add.assert_not_called()
    assert _data_files() == before  # partial temp file deleted


def test_empty_file_rejected():
    before = _data_files()
    with patch("main.extract_text_from_pdf") as mock_extract, \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload("empty.pdf", b"")

    assert resp.status_code == 400
    mock_extract.assert_not_called()
    mock_add.assert_not_called()
    assert _data_files() == before


def test_file_is_read_in_chunks():
    """File lớn hơn READ_CHUNK_SIZE phải được đọc qua nhiều lần read()."""

    class CountingUpload(UploadFile):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.read_calls = 0

        async def read(self, size: int = -1) -> bytes:
            self.read_calls += 1
            return await super().read(size)

    content = PDF_BYTES + b"a" * (READ_CHUNK_SIZE * 3)  # ~4 chunk dữ liệu
    upload = CountingUpload(file=io.BytesIO(content), filename="chunked.pdf")
    with patch("main.extract_text_from_pdf", return_value=EXTRACTABLE_TEXT), \
         patch("main.add_chunks_to_db"):
        asyncio.run(main.upload_pdf(upload))

    # 4 lần đọc dữ liệu + 1 lần đọc nhận b"" (EOF)
    assert upload.read_calls >= 4
    assert upload.file.closed


# ---------------------------------------------------------------------------
# HTTP request body limit (Task 2.1)
# ---------------------------------------------------------------------------

def test_request_body_limit_rejects_oversized_content_length():
    """Body > 10 MB bị chặn trước khi FastAPI parse multipart."""
    before = _data_files()
    with patch("main.extract_text_from_pdf") as mock_extract, \
         patch("main.add_chunks_to_db") as mock_add:
        resp = client.post(
            "/upload-pdf",
            content=b"x" * (MAX_REQUEST_BODY_SIZE + 1),
        )

    assert resp.status_code == 413
    assert "Request body" in resp.json()["detail"]
    mock_extract.assert_not_called()
    mock_add.assert_not_called()
    assert _data_files() == before


def test_request_body_limit_rejects_chunked_body_without_content_length():
    """Không có Content-Length: middleware đếm byte và vẫn trả 413."""
    before = _data_files()
    with patch("main.extract_text_from_pdf") as mock_extract, \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload_chunked(b"a" * MAX_REQUEST_BODY_SIZE, filename="big.pdf")

    assert resp.status_code == 413
    assert "Request body" in resp.json()["detail"]
    mock_extract.assert_not_called()
    mock_add.assert_not_called()
    assert _data_files() == before


def test_chunked_upload_without_content_length_is_accepted():
    """Upload nhỏ qua chunked transfer vẫn được xử lý bình thường."""
    before = _data_files()
    with patch("main.extract_text_from_pdf", return_value=EXTRACTABLE_TEXT), \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload_chunked(PDF_BYTES, filename="chunked.pdf")

    assert resp.status_code == 200
    assert resp.json()["document_name"] == "chunked.pdf"
    mock_add.assert_called_once()
    assert _data_files() == before


def test_middleware_counts_body_across_multiple_chunks():
    """Không có Content-Length: giới hạn áp dụng cho tổng nhiều chunk."""
    called, sent = _call_middleware(
        limit=10,
        messages=[
            {"type": "http.request", "body": b"a" * 6, "more_body": True},
            {"type": "http.request", "body": b"b" * 6, "more_body": False},
        ],
    )

    assert called is False
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413


def test_middleware_rejects_declared_content_length_before_handler():
    called, sent = _call_middleware(
        limit=10,
        messages=[{"type": "http.request", "body": b"a" * 5, "more_body": True}],
        headers=[(b"content-length", b"11")],
    )

    assert called is False
    assert sent[0]["status"] == 413


def test_middleware_counts_when_content_length_understates_body():
    """Content-Length nhỏ hơn body thật không được dùng để bỏ qua kiểm tra."""
    called, sent = _call_middleware(
        limit=10,
        messages=[{"type": "http.request", "body": b"a" * 11, "more_body": False}],
        headers=[(b"content-length", b"5")],
    )

    assert called is False
    assert sent[0]["status"] == 413


def test_middleware_allows_body_exactly_at_limit():
    called, sent = _call_middleware(
        limit=10,
        messages=[{"type": "http.request", "body": b"a" * 10, "more_body": False}],
    )

    assert called is True
    assert sent[0]["status"] == 200


def test_upload_endpoint_still_enforces_file_size(monkeypatch):
    """Defense in depth: endpoint vẫn kiểm tra MAX_FILE_SIZE khi middleware bị bỏ qua."""
    monkeypatch.setattr(main, "MAX_FILE_SIZE", 1024)
    before = _data_files()
    upload = _make_upload(PDF_BYTES + b"a" * 2048, "huge.pdf")

    with patch("main.extract_text_from_pdf") as mock_extract, \
         patch("main.add_chunks_to_db") as mock_add:
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(main.upload_pdf(upload))

    assert exc_info.value.status_code == 413
    mock_extract.assert_not_called()
    mock_add.assert_not_called()
    assert upload.file.closed
    assert _data_files() == before


# ---------------------------------------------------------------------------
# Invalid PDF content
# ---------------------------------------------------------------------------

def test_missing_pdf_signature_rejected():
    before = _data_files()
    with patch("main.extract_text_from_pdf") as mock_extract, \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload("fake.pdf", b"this is definitely not a pdf file")

    assert resp.status_code == 400
    mock_extract.assert_not_called()
    mock_add.assert_not_called()
    assert _data_files() == before


def test_signature_must_be_within_first_1024_bytes():
    before = _data_files()
    with patch("main.extract_text_from_pdf") as mock_extract:
        resp = _upload("late.pdf", b"x" * 1100 + b"%PDF-1.4 rest of the file")

    assert resp.status_code == 400
    mock_extract.assert_not_called()
    assert _data_files() == before


# ---------------------------------------------------------------------------
# Extraction failures
# ---------------------------------------------------------------------------

def test_no_extractable_text_returns_422():
    before = _data_files()
    error = ValueError("Không tìm thấy text... PDF scanned có thể cần OCR")
    with patch("main.extract_text_from_pdf", side_effect=error), \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload("scanned.pdf", PDF_BYTES)

    assert resp.status_code == 422
    assert "OCR" in resp.json()["detail"]
    mock_add.assert_not_called()
    assert _data_files() == before


def test_invalid_pdf_from_parser_returns_400():
    before = _data_files()
    with patch("main.extract_text_from_pdf", side_effect=RuntimeError("corrupt xref")), \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload("broken.pdf", PDF_BYTES)

    assert resp.status_code == 400
    mock_add.assert_not_called()
    assert _data_files() == before


def test_no_chunks_after_chunking_returns_422():
    before = _data_files()
    with patch("main.extract_text_from_pdf", return_value="   \n  "), \
         patch("main.add_chunks_to_db") as mock_add:
        resp = _upload("blank.pdf", PDF_BYTES)

    assert resp.status_code == 422
    mock_add.assert_not_called()
    assert _data_files() == before


# ---------------------------------------------------------------------------
# Temporary-file cleanup + upload close
# ---------------------------------------------------------------------------

def test_temp_file_deleted_after_success():
    before = _data_files()
    with patch("main.extract_text_from_pdf", return_value=EXTRACTABLE_TEXT), \
         patch("main.add_chunks_to_db"):
        resp = _upload("ok.pdf", PDF_BYTES)

    assert resp.status_code == 200
    assert _data_files() == before


def test_temp_file_deleted_after_failure():
    before = _data_files()
    with patch("main.extract_text_from_pdf", side_effect=ValueError("no text")), \
         patch("main.add_chunks_to_db"):
        resp = _upload("bad.pdf", PDF_BYTES)

    assert resp.status_code == 422
    assert _data_files() == before


def test_upload_file_closed_on_success():
    upload = _make_upload(PDF_BYTES, "a.pdf")
    with patch("main.extract_text_from_pdf", return_value=EXTRACTABLE_TEXT), \
         patch("main.add_chunks_to_db"):
        result = asyncio.run(main.upload_pdf(upload))

    assert result["document_name"] == "a.pdf"
    assert upload.file.closed


def test_upload_file_closed_on_failure():
    upload = _make_upload(PDF_BYTES, "wrong.txt")
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(main.upload_pdf(upload))

    assert exc_info.value.status_code == 400
    assert upload.file.closed


# ---------------------------------------------------------------------------
# Document ID propagation through API
# ---------------------------------------------------------------------------

def _ask_result():
    return {
        "answer": "answer",
        "model": "actual/model:free",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        "response_time_seconds": 0.12,
    }


def test_ask_forwards_document_id_and_returns_model_metadata():
    document_id = str(uuid.uuid4())
    with patch("main.answer_question", return_value=_ask_result()) as mock_answer:
        resp = client.post(
            "/ask",
            json={
                "question": "What is this?",
                "document_name": "report.pdf",
                "document_id": document_id,
            },
        )

    assert resp.status_code == 200
    assert resp.json() == {
        "answer": "answer",
        "model": "actual/model:free",
        "response_time_seconds": 0.12,
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
    }
    mock_answer.assert_called_once_with(
        "What is this?",
        document_name="report.pdf",
        document_id=document_id,
    )


def test_ask_without_filters_forwards_none():
    with patch("main.answer_question", return_value=_ask_result()) as mock_answer:
        resp = client.post("/ask", json={"question": "What is this?"})

    assert resp.status_code == 200
    mock_answer.assert_called_once_with(
        "What is this?",
        document_name=None,
        document_id=None,
    )


def test_compare_models_forwards_document_id():
    document_id = str(uuid.uuid4())
    results = [
        {
            "model": OPENROUTER_MODEL,
            "answer": "answer",
            "response_time_seconds": 0.1,
            "usage": {"total_tokens": 5},
            "finish_reason": "stop",
        }
    ]
    with patch("main.compare_models", return_value=results) as mock_compare:
        resp = client.post(
            "/compare-models",
            json={"question": "What is this?", "document_id": document_id},
        )

    assert resp.status_code == 200
    assert resp.json()["results"] == results
    mock_compare.assert_called_once_with(
        "What is this?",
        document_name=None,
        document_id=document_id,
    )


@pytest.mark.parametrize(
    "endpoint, target",
    [
        ("/ask", "main.answer_question"),
        ("/compare-models", "main.compare_models"),
    ],
)
def test_invalid_document_id_returns_422(endpoint, target):
    with patch(target) as mock_target:
        resp = client.post(
            endpoint,
            json={"question": "What is this?", "document_id": "not-a-uuid"},
        )

    assert resp.status_code == 422
    mock_target.assert_not_called()


@pytest.mark.parametrize(
    "endpoint, target",
    [
        ("/ask", "main.answer_question"),
        ("/compare-models", "main.compare_models"),
    ],
)
def test_llm_error_maps_to_502(endpoint, target):
    with patch(
        target,
        side_effect=LLMAPIError("sensitive upstream detail and secret"),
    ):
        resp = client.post(endpoint, json={"question": "What is this?"})

    assert resp.status_code == 502
    assert resp.json() == {
        "detail": "Không thể hoàn tất yêu cầu do lỗi từ dịch vụ AI."
    }
    assert "sensitive upstream detail" not in resp.text
    assert "secret" not in resp.text


# ---------------------------------------------------------------------------
# Document discovery endpoint
# ---------------------------------------------------------------------------

def test_get_documents_returns_schema_and_total():
    documents = [
        {
            "document_id": str(uuid.uuid4()),
            "document_name": "report.pdf",
            "chunk_count": 3,
            "internal_path": "/private/tmp/file.pdf",  # must be filtered out
        },
        {
            "document_id": str(uuid.uuid4()),
            "document_name": "report.pdf",
            "chunk_count": 1,
        },
    ]

    with patch("main.list_documents", return_value=documents):
        resp = client.get("/documents")

    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "documents": [
            {
                "document_id": documents[0]["document_id"],
                "document_name": "report.pdf",
                "chunk_count": 3,
            },
            {
                "document_id": documents[1]["document_id"],
                "document_name": "report.pdf",
                "chunk_count": 1,
            },
        ],
        "total": 2,
    }
    assert "internal_path" not in body["documents"][0]


def test_get_documents_empty_collection():
    with patch("main.list_documents", return_value=[]):
        resp = client.get("/documents")

    assert resp.status_code == 200
    assert resp.json() == {"documents": [], "total": 0}


# ---------------------------------------------------------------------------
# Browser UI and static assets
# ---------------------------------------------------------------------------

def test_root_serves_chat_ui():
    resp = client.get("/")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "RAG Chatbot" in resp.text
    assert "/static/app.js" in resp.text
    assert "/static/style.css" in resp.text


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/static/style.css", "--accent"),
        ("/static/app.js", "askQuestion"),
    ],
)
def test_static_assets_are_served(path, expected):
    resp = client.get(path)

    assert resp.status_code == 200
    assert expected in resp.text


def test_docs_endpoint_remains_available():
    resp = client.get("/docs")

    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]


def test_upload_script_does_not_shadow_global_document():
    source = (Path(__file__).resolve().parents[1] / "static" / "app.js").read_text(
        encoding="utf-8"
    )

    assert "for (const document of" not in source
    assert "const document = selectedDocument()" not in source
    assert "documentInfo" in source
    assert "state.isUploading" in source
