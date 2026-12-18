import asyncio
import json
import sys
import uuid
from email.parser import BytesParser
from email.policy import default as email_policy
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_search import (  # noqa: E402
    AISearchClient,
    AISearchConfig,
    AISearchConfigError,
    AISearchError,
    AISearchRejectedError,
    AISearchUnavailableError,
    MAX_ITEM_CHUNKS,
    MAX_ITEM_CHUNK_TOTAL_TEXT_BYTES,
    MAX_PDF_SIZE,
    PDFValidationError,
    build_item_key,
    sanitize_filename,
    search_chunks as search_chunks_fn,
)

ACCOUNT_ID = "acct-123"
TOKEN = "secret-token-value"
INSTANCE = "rag-instance"
BASE_URL = "https://api.cloudflare.test/client/v4"
ITEMS_PATH = (
    f"/client/v4/accounts/{ACCOUNT_ID}/ai-search/namespaces/default"
    f"/instances/{INSTANCE}/items"
)
SEARCH_PATH = (
    f"/client/v4/accounts/{ACCOUNT_ID}/ai-search/namespaces/default"
    f"/instances/{INSTANCE}/search"
)

PDF_BYTES = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"


def make_config() -> AISearchConfig:
    return AISearchConfig(
        account_id=ACCOUNT_ID,
        api_token=TOKEN,
        instance=INSTANCE,
        base_url=BASE_URL,
    )


def run_with_client(handler, action):
    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http:
            client = AISearchClient(make_config(), http_client=http)
            return await action(client)

    return asyncio.run(scenario())


def parse_multipart(request: httpx.Request) -> dict[str, tuple[str | None, bytes]]:
    content_type = request.headers.get("content-type", "")
    raw = (
        b"Content-Type: "
        + content_type.encode()
        + b"\r\nMIME-Version: 1.0\r\n\r\n"
        + request.content
    )
    message = BytesParser(policy=email_policy).parsebytes(raw)
    parts: dict[str, tuple[str | None, bytes]] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            parts[name] = (
                part.get_filename(),
                part.get_payload(decode=True) or b"",
            )
    return parts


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


def upload_payload(
    filename: str,
    metadata: dict,
    *,
    status: str = "completed",
    chunks_count: int = 3,
    warnings: list | None = None,
) -> dict:
    result = {
        "id": "item-1",
        "key": filename,
        "status": status,
        "chunks_count": chunks_count,
        "metadata": metadata,
    }
    if warnings is not None:
        result["warnings"] = warnings
    return {"success": True, "result": result}


def test_upload_pdf_sends_multipart_metadata():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == ITEMS_PATH
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        parts = parse_multipart(request)
        seen["parts"] = parts
        filename, _ = parts["file"]
        metadata = json.loads(parts["metadata"][1].decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "id": "item-1",
                    "key": filename,
                    "status": "queued",
                    "chunks_count": 0,
                    "metadata": metadata,
                },
            },
        )

    result = run_with_client(
        handler, lambda client: client.upload_item("../report.pdf", PDF_BYTES)
    )

    assert result.document_name == "report.pdf"
    assert result.status == "queued"
    assert result.searchable is False
    assert result.item_id == "item-1"
    assert result["document_id"] == result.document_id
    assert result.warnings == []
    assert result.document_id_warnings == []
    assert result.document_id_filterable is True
    assert result.to_dict()["warnings"] == []
    assert result.to_dict()["document_id_warnings"] == []
    assert "document_id_filterable" in result.to_dict()
    assert uuid.UUID(result.document_id).version == 4

    metadata = json.loads(seen["parts"]["metadata"][1].decode("utf-8"))
    assert metadata == {
        "document_id": result.document_id,
        "document_name": "report.pdf",
    }
    filename, payload = seen["parts"]["file"]
    assert filename == f"{result.document_id}-report.pdf"
    assert payload == PDF_BYTES
    assert "wait_for_completion" not in seen["parts"]


def test_upload_missing_returned_metadata_does_not_use_local_fallback():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "id": "item-1",
                    "status": "queued",
                    "chunks_count": 0,
                },
            },
        )

    result = run_with_client(
        handler,
        lambda client: client.upload_item(
            "report.pdf",
            PDF_BYTES,
            document_id="11111111-1111-4111-8111-111111111111",
            document_name="report.pdf",
        ),
    )

    assert result.item_id == "item-1"
    assert result.key == ""
    assert result.document_id == ""
    assert result.document_name == ""
    assert result.metadata == {}
    assert result.metadata_state == "invalid"
    assert result.metadata_is_invalid is True


def test_upload_null_returned_metadata_preserves_unavailable_state():
    document_id = "11111111-1111-4111-8111-111111111111"
    key = f"{document_id}-document.pdf"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "id": "item-1",
                    "key": key,
                    "status": "queued",
                    "chunks_count": 0,
                    "metadata": None,
                },
            },
        )

    result = run_with_client(
        handler,
        lambda client: client.upload_item(
            "report.pdf",
            PDF_BYTES,
            document_id=document_id,
            document_name="report.pdf",
        ),
    )

    assert result.item_id == "item-1"
    assert result.key == key
    assert result.status == "queued"
    assert result.metadata is None
    assert result.metadata_state == "null"
    assert result.metadata_is_null is True
    assert result.metadata_is_valid is False
    assert result.metadata_is_invalid is False
    assert result.document_id == ""
    assert result.document_name == ""


@pytest.mark.parametrize(
    "bad_metadata",
    [
        pytest.param([], id="list"),
        pytest.param("not-a-map", id="string"),
        pytest.param(123, id="integer"),
    ],
)
def test_upload_non_null_malformed_metadata_marks_invalid(bad_metadata):
    document_id = "11111111-1111-4111-8111-111111111111"
    key = f"{document_id}-document.pdf"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "id": "item-1",
                    "key": key,
                    "status": "queued",
                    "chunks_count": 0,
                    "metadata": bad_metadata,
                },
            },
        )

    result = run_with_client(
        handler,
        lambda client: client.upload_item(
            "report.pdf",
            PDF_BYTES,
            document_id=document_id,
            document_name="report.pdf",
        ),
    )

    assert result.status == "queued"
    assert result.metadata == {}
    assert result.metadata_state == "invalid"
    assert result.metadata_is_invalid is True
    assert result.document_id == ""
    assert result.document_name == ""


def test_upload_diagnostic_response_shape_log_is_sanitized(capsys):
    document_id = "11111111-1111-4111-8111-111111111111"
    metadata = {
        "document_id": document_id,
        "document_name": "report.pdf",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "id": "item-1",
                    "key": f"{document_id}-document.pdf",
                    "status": "queued",
                    "chunks_count": 0,
                    "metadata": metadata,
                },
            },
        )

    result = run_with_client(
        handler,
        lambda client: client.upload_item(
            "report.pdf",
            PDF_BYTES,
            document_id=document_id,
            document_name="report.pdf",
        ),
    )

    assert result.status == "queued"
    output = capsys.readouterr().out
    prefix = "[rag-upload-diag] "
    events = [
        json.loads(line[len(prefix):])
        for line in output.splitlines()
        if line.startswith(prefix)
    ]
    shape = next(
        event
        for event in events
        if event["event"] == "provider_upload_response_received"
    )
    assert shape["document_id"] == document_id
    assert shape["result_is_dict"] is True
    assert shape["result_has_id"] is True
    assert shape["result_has_key"] is True
    assert shape["result_has_status"] is True
    assert shape["result_has_chunks_count"] is True
    assert shape["result_has_metadata"] is True
    assert shape["metadata_is_dict"] is True
    assert shape["metadata_is_null"] is False
    assert shape["metadata_state"] == "valid"
    assert shape["metadata_has_document_id"] is True
    assert shape["metadata_has_document_name"] is True
    assert TOKEN not in output
    assert "report.pdf" not in output


def test_upload_completed_with_zero_chunks_is_not_searchable():
    document_id = "11111111-1111-4111-8111-111111111111"
    metadata = {
        "document_id": document_id,
        "document_name": "report.pdf",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=upload_payload(
                f"{document_id}-document.pdf",
                metadata,
                status="completed",
                chunks_count=0,
            ),
        )

    result = run_with_client(
        handler,
        lambda client: client.upload_item(
            "report.pdf",
            PDF_BYTES,
            document_id=document_id,
            document_name="report.pdf",
        ),
    )

    assert result.status == "completed"
    assert result.chunk_count == 0
    assert result.searchable is False
    assert result.retrieval_ready is False


@pytest.mark.parametrize(
    "status_value",
    [pytest.param(None, id="missing-status"), pytest.param("mystery", id="unknown-status")],
)
def test_upload_missing_or_unknown_status_fails_closed(status_value):
    document_id = "11111111-1111-4111-8111-111111111111"
    key = f"{document_id}-document.pdf"
    metadata = {
        "document_id": document_id,
        "document_name": "report.pdf",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        payload = upload_payload(key, metadata)
        result = payload["result"]
        if status_value is None:
            result.pop("status", None)
        else:
            result["status"] = status_value
        return httpx.Response(200, json=payload)

    result = run_with_client(
        handler,
        lambda client: client.upload_item(
            "report.pdf",
            PDF_BYTES,
            document_id=document_id,
            document_name="report.pdf",
        ),
    )

    assert result.item_id == "item-1"
    assert result.key == key
    assert result.document_id == document_id
    assert result.document_name == "report.pdf"
    assert result.metadata == metadata
    assert result.status == "error"
    assert result.searchable is False
    assert result.retrieval_ready is False


def test_duplicate_filenames_get_distinct_keys():
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        parts = parse_multipart(request)
        filename, _ = parts["file"]
        metadata = json.loads(parts["metadata"][1].decode("utf-8"))
        calls.append((filename, metadata["document_id"]))
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "id": f"item-{len(calls)}",
                    "key": filename,
                    "status": "completed",
                    "chunks_count": 2,
                    "metadata": metadata,
                },
            },
        )

    async def action(client: AISearchClient):
        first = await client.upload_item("same.pdf", PDF_BYTES)
        second = await client.upload_item("same.pdf", PDF_BYTES)
        return first, second

    first, second = run_with_client(handler, action)

    assert first.document_id != second.document_id
    assert first.key != second.key
    assert len(calls) == 2
    assert calls[0][0] != calls[1][0]
    assert calls[0][1] != calls[1][1]
    assert first.key == f"{first.document_id}-same.pdf"
    assert second.key == f"{second.document_id}-same.pdf"


def test_upload_parses_warnings_and_blocks_unfilterable_document_id():
    warnings = [
        {
            "code": "custom_metadata_field_not_filterable",
            "field": "document_id",
        },
        {
            "code": "custom_metadata_value_not_indexed",
            "field": "document_id",
            "expected_type": "text",
        },
        {
            "code": "custom_metadata_field_not_filterable",
            "field": "folder",
        },
        {"code": "unknown_warning", "field": "document_id"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        parts = parse_multipart(request)
        filename, _ = parts["file"]
        metadata = json.loads(parts["metadata"][1].decode("utf-8"))
        return httpx.Response(
            200,
            json=upload_payload(
                filename,
                metadata,
                status="completed",
                chunks_count=3,
                warnings=warnings,
            ),
        )

    result = run_with_client(
        handler, lambda client: client.upload_item("warned.pdf", PDF_BYTES)
    )

    assert result.status == "completed"
    assert len(result.warnings) == 4
    assert [warning.code for warning in result.warnings] == [
        "custom_metadata_field_not_filterable",
        "custom_metadata_value_not_indexed",
        "custom_metadata_field_not_filterable",
        "unknown_warning",
    ]
    assert result.warnings[0].recognized is True
    assert result.warnings[1].recognized is True
    assert result.warnings[2].recognized is True
    assert result.warnings[3].recognized is False
    assert result.warnings[0].affects_document_id is True
    assert result.warnings[2].affects_document_id is False
    assert len(result.document_id_warnings) == 3

    assert result.document_id_filterable is False
    assert result.is_document_id_filterable is False
    assert result.searchable is False
    assert result.retrieval_ready is False

    data = result.to_dict()
    assert data["document_id_filterable"] is False
    assert data["searchable"] is False
    assert data["retrieval_ready"] is False
    assert len(data["warnings"]) == 4
    assert len(data["document_id_warnings"]) == 3
    assert data["warnings"][1]["expected_type"] == "text"
    assert data["warnings"][0]["recognized"] is True
    assert TOKEN not in json.dumps(data)


def test_upload_warning_for_other_field_does_not_block_document_id():
    warnings = [
        {
            "code": "custom_metadata_field_not_filterable",
            "field": "folder",
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        parts = parse_multipart(request)
        filename, _ = parts["file"]
        metadata = json.loads(parts["metadata"][1].decode("utf-8"))
        return httpx.Response(
            200,
            json=upload_payload(
                filename,
                metadata,
                status="completed",
                chunks_count=5,
                warnings=warnings,
            ),
        )

    result = run_with_client(
        handler, lambda client: client.upload_item("folder.pdf", PDF_BYTES)
    )

    assert len(result.warnings) == 1
    assert result.warnings[0].recognized is True
    assert result.warnings[0].affects_document_id is False
    assert result.document_id_warnings == []
    assert result.document_id_filterable is True
    assert result.is_document_id_filterable is True
    assert result.searchable is True
    assert result.retrieval_ready is True

    data = result.to_dict()
    assert data["document_id_filterable"] is True
    assert data["searchable"] is True
    assert data["document_id_warnings"] == []


def test_unknown_document_id_warning_is_not_marked_ready():
    warnings = [{"code": "future_warning", "field": "document_id"}]

    def handler(request: httpx.Request) -> httpx.Response:
        parts = parse_multipart(request)
        filename, _ = parts["file"]
        metadata = json.loads(parts["metadata"][1].decode("utf-8"))
        return httpx.Response(
            200,
            json=upload_payload(
                filename,
                metadata,
                status="completed",
                chunks_count=1,
                warnings=warnings,
            ),
        )

    result = run_with_client(
        handler, lambda client: client.upload_item("future.pdf", PDF_BYTES)
    )

    assert result.warnings[0].recognized is False
    assert result.warnings[0].affects_document_id is True
    assert result.document_id_filterable is False
    assert result.searchable is False
    assert result.retrieval_ready is False


def test_list_items_supports_pagination_and_status_filter():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == ITEMS_PATH
        assert request.url.params["page"] == "2"
        assert request.url.params["per_page"] == "2"
        assert request.url.params["status"] == "completed"
        assert request.url.params["source"] == "builtin"
        return httpx.Response(
            200,
            json=list_payload(
                [item_payload("doc-2", "completed", 4)],
                page=2,
                per_page=2,
                total_count=3,
            ),
        )

    page = run_with_client(
        handler,
        lambda client: client.list_items(
            page=2, per_page=2, status="completed"
        ),
    )

    assert page.page == 2
    assert page.per_page == 2
    assert page.total_count == 3
    assert page.count == 1
    assert len(page) == 1
    assert page.items[0].document_id == "doc-2"
    assert page.items[0].chunks_count == 4
    assert page[0]["document_id"] == "doc-2"


def test_list_items_completed_zero_chunks_is_not_searchable():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=list_payload(
                [item_payload("doc-zero", "completed", 0)],
                page=1,
                per_page=50,
                total_count=1,
            ),
        )

    page = run_with_client(
        handler,
        lambda client: client.list_items(page=1, per_page=50),
    )

    assert len(page) == 1
    assert page.items[0].status == "completed"
    assert page.items[0].chunks_count == 0
    assert page.items[0].searchable is False


def test_list_documents_paginates_and_marks_only_completed_searchable():
    requested_pages: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        requested_pages.append(page)
        assert request.url.params["per_page"] == "2"
        assert request.url.params["source"] == "builtin"
        if page == 1:
            return httpx.Response(
                200,
                json=list_payload(
                    [
                        item_payload("doc-completed", "completed", 5),
                        item_payload("doc-queued", "queued", 0),
                    ],
                    page=1,
                    per_page=2,
                    total_count=3,
                ),
            )
        return httpx.Response(
            200,
            json=list_payload(
                [item_payload("doc-running", "running", 1)],
                page=2,
                per_page=2,
                total_count=3,
            ),
        )

    result = run_with_client(
        handler, lambda client: client.list_documents(per_page=2)
    )

    assert requested_pages == [1, 2]
    assert result["total"] == 3
    documents = {doc["document_id"]: doc for doc in result["documents"]}
    assert documents["doc-completed"]["chunk_count"] == 5
    assert documents["doc-completed"]["status"] == "completed"
    assert documents["doc-completed"]["searchable"] is True
    assert documents["doc-queued"]["status"] == "queued"
    assert documents["doc-queued"]["searchable"] is False
    assert documents["doc-running"]["status"] == "running"
    assert documents["doc-running"]["searchable"] is False


def test_list_items_source_override_and_omission():
    params_seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        params_seen.append(request.url.params)
        return httpx.Response(
            200,
            json=list_payload([], page=1, per_page=20, total_count=0),
        )

    async def action(client: AISearchClient):
        await client.list_items()
        await client.list_items(
            source="web-crawler:https://example.com"
        )
        await client.list_items(source=None)
        await client.list_items(source="")

    run_with_client(handler, action)

    assert params_seen[0].get("source") == "builtin"
    assert (
        params_seen[1].get("source")
        == "web-crawler:https://example.com"
    )
    assert params_seen[2].get("source") is None
    assert params_seen[3].get("source") is None


def test_list_documents_propagates_custom_source_across_pages():
    custom_source = "web-crawler:https://example.com"
    requested: list[tuple[int, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        requested.append((page, request.url.params.get("source")))
        assert request.url.params["per_page"] == "2"
        if page == 1:
            return httpx.Response(
                200,
                json=list_payload(
                    [
                        item_payload("doc-1", "completed", 2),
                        item_payload("doc-2", "completed", 1),
                    ],
                    page=1,
                    per_page=2,
                    total_count=3,
                ),
            )
        return httpx.Response(
            200,
            json=list_payload(
                [item_payload("doc-3", "completed", 4)],
                page=2,
                per_page=2,
                total_count=3,
            ),
        )

    result = run_with_client(
        handler,
        lambda client: client.list_documents(
            per_page=2, source=custom_source
        ),
    )

    assert requested == [(1, custom_source), (2, custom_source)]
    assert result["total"] == 3


def test_list_documents_skips_items_without_document_id():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=list_payload(
                [
                    item_payload("doc-1", "completed", 3),
                    {
                        "id": "legacy",
                        "key": "legacy.pdf",
                        "status": "completed",
                        "chunks_count": 7,
                        "metadata": {},
                    },
                ],
                page=1,
                per_page=50,
                total_count=2,
            ),
        )

    result = run_with_client(
        handler, lambda client: client.list_documents()
    )
    assert result["total"] == 1
    assert result["documents"][0]["document_id"] == "doc-1"


def test_search_filters_by_document_id_and_returns_chunks():
    document_id = str(uuid.uuid4())
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["payload"] = json.loads(request.content)
        assert "/chat/completions" not in request.url.path
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "chunks": [
                        {
                            "id": "chunk-1",
                            "text": "first chunk",
                            "score": 0.9,
                            "item": {
                                "key": "doc-key",
                                "metadata": {
                                    "document_id": document_id,
                                    "document_name": "report.pdf",
                                },
                            },
                        },
                        {
                            "id": "chunk-2",
                            "text": "second chunk",
                            "score": 0.8,
                            "item": {
                                "key": "doc-key",
                                "metadata": {
                                    "document_id": document_id,
                                    "document_name": "report.pdf",
                                },
                            },
                        },
                        {
                            "id": "chunk-3",
                            "text": "third chunk",
                            "score": 0.7,
                        },
                    ]
                },
            },
        )

    chunks = run_with_client(
        handler,
        lambda client: client.search_chunks(
            "What is in the document?", document_id, top_k=2
        ),
    )

    assert captured["path"] == SEARCH_PATH
    payload = captured["payload"]
    assert payload["messages"] == [
        {"role": "user", "content": "What is in the document?"}
    ]
    retrieval = payload["ai_search_options"]["retrieval"]
    assert retrieval["filters"] == {"document_id": document_id}
    assert retrieval["max_num_results"] == 2
    assert retrieval["retrieval_type"] == "vector"

    assert len(chunks) == 2
    assert [chunk.text for chunk in chunks] == ["first chunk", "second chunk"]
    assert chunks[0]["text"] == "first chunk"
    assert chunks[0].score == 0.9
    assert chunks[0].chunk_id == "chunk-1"
    assert chunks[0].document_id == document_id
    assert chunks[0].document_name == "report.pdf"


@pytest.mark.parametrize("top_k", [1, 3, 5])
def test_search_chunks_respects_alternative_top_k_values(top_k):
    document_id = str(uuid.uuid4())
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "chunks": [
                        {
                            "id": f"chunk-{index}",
                            "text": f"text {index}",
                            "score": 1 - index / 10,
                            "item": {
                                "metadata": {
                                    "document_id": document_id,
                                }
                            },
                        }
                        for index in range(1, 6)
                    ]
                },
            },
        )

    chunks = run_with_client(
        handler,
        lambda client: client.search_chunks(
            "question", document_id, top_k=top_k
        ),
    )

    retrieval = captured["payload"]["ai_search_options"]["retrieval"]
    assert retrieval["max_num_results"] == top_k
    assert len(chunks) == top_k
    assert chunks[0].text == "text 1"


def test_module_level_search_wrapper_uses_env_configuration():
    document_id = str(uuid.uuid4())
    env = {
        "CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID,
        "CLOUDFLARE_API_TOKEN": TOKEN,
        "AI_SEARCH_INSTANCE": INSTANCE,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == SEARCH_PATH
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "chunks": [
                        {
                            "id": "chunk-1",
                            "text": "wrapped result",
                            "item": {
                                "metadata": {
                                    "document_id": document_id,
                                    "document_name": "document.pdf",
                                }
                            },
                        }
                    ]
                },
            },
        )

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http:
            return await search_chunks_fn(
                env, "question", document_id, http_client=http
            )

    chunks = asyncio.run(scenario())
    assert [chunk.text for chunk in chunks] == ["wrapped result"]


def test_search_returns_empty_for_no_matches():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"success": True, "result": {"chunks": []}},
        )

    chunks = run_with_client(
        handler,
        lambda client: client.search_chunks("missing?", str(uuid.uuid4())),
    )
    assert chunks == []


def test_search_requires_document_id_without_fallback():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200, json={"success": True, "result": {"chunks": []}}
        )

    async def action(client: AISearchClient):
        with pytest.raises(ValueError):
            await client.search_chunks("question", "")
        with pytest.raises(ValueError):
            await client.search_chunks("question", "   ")

    run_with_client(handler, action)
    assert calls == 0


def test_http_error_is_safe_and_does_not_expose_token():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={
                "success": False,
                "errors": [{"code": 1234, "message": "upstream exploded"}],
            },
        )

    async def action(client: AISearchClient):
        with pytest.raises(AISearchError) as exc_info:
            await client.search_chunks("question", str(uuid.uuid4()))
        return exc_info.value

    error = run_with_client(handler, action)
    message = str(error)
    assert error.status_code == 500
    assert "500" in message
    assert "upstream exploded" in message
    assert TOKEN not in message
    assert "Bearer" not in message


def test_success_false_payload_raises_clean_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": False,
                "errors": [{"code": 99, "message": "invalid filter"}],
            },
        )

    async def action(client: AISearchClient):
        with pytest.raises(AISearchError) as exc_info:
            await client.search_chunks("question", str(uuid.uuid4()))
        return exc_info.value

    error = run_with_client(handler, action)
    assert "invalid filter" in str(error)
    assert TOKEN not in str(error)


def test_invalid_json_raises_clean_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"not-json-at-all",
            headers={"content-type": "application/json"},
        )

    async def action(client: AISearchClient):
        with pytest.raises(AISearchError) as exc_info:
            await client.search_chunks("question", str(uuid.uuid4()))
        return exc_info.value

    error = run_with_client(handler, action)
    assert "JSON" in str(error)
    assert TOKEN not in str(error)


def test_network_error_is_safe():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async def action(client: AISearchClient):
        with pytest.raises(AISearchError) as exc_info:
            await client.search_chunks("question", str(uuid.uuid4()))
        return exc_info.value

    error = run_with_client(handler, action)
    assert "kết nối" in str(error).lower()
    assert TOKEN not in str(error)


@pytest.mark.parametrize(
    ("retry_after_header", "expected_retry_after"),
    [
        ("60", "60"),
        ("0", "0"),
        ("not-a-number", None),
        ("-1", None),
        ("1e3", None),
    ],
)
def test_upload_http_429_is_definitive_rejection_with_retry_after(
    retry_after_header, expected_retry_after
):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": retry_after_header},
            json={
                "success": False,
                "errors": [
                    {
                        "code": 7095,
                        "message": "item_write_rate_limited",
                    }
                ],
            },
        )

    async def action(client: AISearchClient):
        with pytest.raises(AISearchRejectedError) as exc_info:
            await client.upload_item("report.pdf", PDF_BYTES)
        return exc_info.value

    error = run_with_client(handler, action)
    assert not isinstance(error, AISearchUnavailableError)
    assert error.status_code == 429
    assert error.retry_after == expected_retry_after
    assert TOKEN not in str(error)


def test_safe_retry_after_ignores_unicode_digits():
    class FakeResponse:
        headers = {"retry-after": "²"}

    assert "²".isdigit() is True
    assert AISearchClient._safe_retry_after(FakeResponse()) is None

    class MixedUnicodeResponse:
        headers = {"retry-after": "12²"}

    assert AISearchClient._safe_retry_after(MixedUnicodeResponse()) is None


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (400, AISearchRejectedError),
        (408, AISearchUnavailableError),
        (409, AISearchRejectedError),
        (429, AISearchUnavailableError),
        (499, AISearchUnavailableError),
        (500, AISearchUnavailableError),
        (503, AISearchUnavailableError),
    ],
)
def test_http_error_status_classification(status, error_type):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"success": False, "errors": []})

    async def action(client: AISearchClient):
        with pytest.raises(error_type):
            await client.search_chunks("question", str(uuid.uuid4()))

    run_with_client(handler, action)


def test_transport_and_success_false_classification():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("synthetic", request=request)

    async def timeout_action(client: AISearchClient):
        with pytest.raises(AISearchUnavailableError):
            await client.search_chunks("question", str(uuid.uuid4()))

    run_with_client(timeout_handler, timeout_action)

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("synthetic", request=request)

    async def connect_action(client: AISearchClient):
        with pytest.raises(AISearchUnavailableError):
            await client.search_chunks("question", str(uuid.uuid4()))

    run_with_client(connect_handler, connect_action)

    def success_false_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"success": False, "errors": [{"message": "invalid"}]},
        )

    async def rejected_action(client: AISearchClient):
        with pytest.raises(AISearchRejectedError):
            await client.search_chunks("question", str(uuid.uuid4()))

    run_with_client(success_false_handler, rejected_action)


def test_missing_configuration_is_reported_without_secrets():
    with pytest.raises(AISearchConfigError) as exc_info:
        AISearchConfig.from_env({})

    message = str(exc_info.value)
    assert "CLOUDFLARE_ACCOUNT_ID" in message
    assert "CLOUDFLARE_API_TOKEN" in message
    assert "AI_SEARCH_INSTANCE" in message

    with pytest.raises(AISearchConfigError) as exc_info:
        AISearchConfig.from_env(
            {
                "CLOUDFLARE_ACCOUNT_ID": "acct",
                "CLOUDFLARE_API_TOKEN": "super-secret-token",
            }
        )
    assert "super-secret-token" not in str(exc_info.value)


def test_configuration_namespace_defaults_and_attribute_env():
    class Env:
        CLOUDFLARE_ACCOUNT_ID = "acct"
        CLOUDFLARE_API_TOKEN = "token"
        AI_SEARCH_INSTANCE = "instance"

    config = AISearchConfig.from_env(Env())
    assert config.namespace == "default"
    assert config.account_id == "acct"
    assert config.api_token == "token"
    assert config.instance == "instance"


def test_oversized_pdf_is_rejected_before_http():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async def action(client: AISearchClient):
        with pytest.raises(PDFValidationError):
            await client.upload_item(
                "large.pdf", b"%PDF-" + b"x" * MAX_PDF_SIZE
            )

    run_with_client(handler, action)
    assert calls == 0


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("document.txt", PDF_BYTES),
        ("document.pdf", b""),
        ("document.pdf", b"not a pdf"),
    ],
)
def test_invalid_pdf_is_rejected_before_http(filename, content):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async def action(client: AISearchClient):
        with pytest.raises(PDFValidationError):
            await client.upload_item(filename, content)

    run_with_client(handler, action)
    assert calls == 0


def test_filename_sanitization_and_key_length():
    assert sanitize_filename("../report.pdf") == "report.pdf"
    assert sanitize_filename("..\\report.pdf") == "report.pdf"
    assert sanitize_filename("report<>.pdf") == "report__.pdf"

    long_name = sanitize_filename("a" * 300 + ".pdf")
    assert len(long_name) <= 128
    assert long_name.endswith(".pdf")

    document_id = str(uuid.uuid4())
    key = build_item_key(document_id, long_name)
    assert len(key) <= 128
    assert key.startswith(f"{document_id}-")
    assert key.endswith(".pdf")
    assert build_item_key(document_id, "same.pdf") == (
        f"{document_id}-same.pdf"
    )


def test_upload_accepts_preallocated_document_id_and_registry_key():
    document_id = "11111111-1111-4111-8111-111111111111"
    expected_key = f"{document_id}-document.pdf"
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        parts = parse_multipart(request)
        filename, _ = parts["file"]
        metadata = json.loads(parts["metadata"][1].decode("utf-8"))
        seen["filename"] = filename
        seen["metadata"] = metadata
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "id": "item-1",
                    "key": filename,
                    "status": "queued",
                    "chunks_count": 0,
                    "metadata": metadata,
                },
            },
        )

    result = run_with_client(
        handler,
        lambda client: client.upload_item(
            "report.pdf",
            PDF_BYTES,
            document_id=document_id,
            item_key=expected_key,
            document_name="report.pdf",
        ),
    )

    assert result.document_id == document_id
    assert result.key == expected_key
    assert result.document_name == "report.pdf"
    assert seen["filename"] == expected_key
    assert seen["metadata"] == {
        "document_id": document_id,
        "document_name": "report.pdf",
    }


def test_upload_rejects_mismatched_preallocated_key_and_bad_document_id():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500)

    async def action(client: AISearchClient):
        document_id = "11111111-1111-4111-8111-111111111111"
        with pytest.raises(AISearchError):
            await client.upload_item(
                "report.pdf",
                PDF_BYTES,
                document_id=document_id,
                item_key=f"{document_id}-report.pdf",
            )
        with pytest.raises(AISearchError):
            await client.upload_item(
                "report.pdf",
                PDF_BYTES,
                document_id="not-a-uuid",
            )

    run_with_client(handler, action)
    assert calls == []


def test_find_item_by_key_uses_exact_beta_filter_without_unbounded_fallback():
    document_id = "11111111-1111-4111-8111-111111111111"
    key = f"{document_id}-document.pdf"
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.method == "GET"
        assert request.url.path == ITEMS_PATH
        params = dict(request.url.params)
        assert params["key"] == key
        assert params["source"] == "builtin"
        assert params["page"] == "1"
        assert params["per_page"] == "50"
        return httpx.Response(
            200,
            json=list_payload(
                [item_payload(document_id, "completed", 2, "document.pdf")],
                page=1,
                per_page=50,
                total_count=1,
            ),
        )

    result = run_with_client(handler, lambda client: client.find_item_by_key(key))
    assert result is not None
    assert result.key == key
    assert result.document_id == document_id
    assert len(seen) == 1


def test_find_item_by_key_filters_non_exact_or_ambiguous_results():
    document_id = "11111111-1111-4111-8111-111111111111"
    key = f"{document_id}-document.pdf"

    def other_key_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=list_payload(
                [item_payload("22222222-2222-4222-8222-222222222222", "completed", 1)],
                page=1,
                per_page=50,
                total_count=1,
            ),
        )

    assert (
        run_with_client(
            other_key_handler, lambda client: client.find_item_by_key(key)
        )
        is None
    )

    def duplicate_handler(request: httpx.Request) -> httpx.Response:
        item = item_payload(document_id, "completed", 1, "document.pdf")
        return httpx.Response(
            200,
            json=list_payload(
                [item, {**item, "id": "item-2"}],
                page=1,
                per_page=50,
                total_count=2,
            ),
        )

    async def action(client: AISearchClient):
        with pytest.raises(AISearchError):
            await client.find_item_by_key(key)

    run_with_client(duplicate_handler, action)


def test_find_item_by_key_beta_failure_is_unavailable_without_fallback():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, json={"success": False, "errors": [{"message": "unavailable"}]})

    async def action(client: AISearchClient):
        with pytest.raises(AISearchError):
            await client.find_item_by_key("11111111-1111-4111-8111-111111111111-document.pdf")

    run_with_client(handler, action)
    assert len(calls) == 1


def test_find_item_by_key_returns_none_when_empty():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json=list_payload([], page=1, per_page=50, total_count=0),
        )

    key = "11111111-1111-4111-8111-111111111111-document.pdf"
    assert run_with_client(handler, lambda client: client.find_item_by_key(key)) is None
    assert len(calls) == 1


def test_find_item_by_key_passes_per_request_timeout_extension():
    key = "11111111-1111-4111-8111-111111111111-document.pdf"
    seen_timeouts = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(request.extensions.get("timeout"))
        return httpx.Response(
            200,
            json=list_payload([], page=1, per_page=50, total_count=0),
        )

    assert (
        run_with_client(
            handler,
            lambda client: client.find_item_by_key(key, timeout=1.25),
        )
        is None
    )
    timeout = seen_timeouts[0]
    assert timeout["connect"] == pytest.approx(1.25)
    assert timeout["read"] == pytest.approx(1.25)
    assert timeout["write"] == pytest.approx(1.25)
    assert timeout["pool"] == pytest.approx(1.25)


@pytest.mark.parametrize(
    "bad_timeout",
    [0, -1, True, float("nan"), float("inf"), "1"],
)
def test_find_item_by_key_rejects_invalid_timeout(bad_timeout):
    calls = []
    key = "11111111-1111-4111-8111-111111111111-document.pdf"

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json=list_payload([], page=1, per_page=50, total_count=0),
        )

    async def action(client: AISearchClient):
        with pytest.raises(ValueError):
            await client.find_item_by_key(key, timeout=bad_timeout)

    run_with_client(handler, action)
    assert calls == []


def test_upload_wait_for_completion_does_not_inherit_lookup_timeout():
    document_id = "11111111-1111-4111-8111-111111111111"
    key = f"{document_id}-document.pdf"
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            seen["upload_timeout"] = request.extensions.get("timeout")
            parts = parse_multipart(request)
            assert parts["wait_for_completion"][1] == b"true"
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "result": {
                        "id": "item-1",
                        "key": key,
                        "status": "queued",
                        "chunks_count": 0,
                        "metadata": {
                            "document_id": document_id,
                            "document_name": "report.pdf",
                        },
                    },
                },
            )
        seen["lookup_timeout"] = request.extensions.get("timeout")
        return httpx.Response(
            200,
            json=list_payload([], page=1, per_page=50, total_count=0),
        )

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=30.0,
        ) as http:
            client = AISearchClient(make_config(), http_client=http)
            await client.upload_item(
                "report.pdf",
                PDF_BYTES,
                document_id=document_id,
                item_key=key,
                document_name="report.pdf",
                wait_for_completion=True,
            )
            await client.find_item_by_key(key, timeout=1.25)

    asyncio.run(scenario())
    assert seen["upload_timeout"]["read"] == pytest.approx(30.0)
    assert seen["lookup_timeout"]["read"] == pytest.approx(1.25)


CHUNK_DOCUMENT_ID = "11111111-1111-4111-8111-111111111111"
CHUNK_DOCUMENT_NAME = "report.pdf"
CHUNK_ITEM_ID = "item-chunk-1"
CHUNK_ITEM_KEY = f"{CHUNK_DOCUMENT_ID}-document.pdf"
CHUNKS_PATH = ITEMS_PATH + f"/{CHUNK_ITEM_ID}/chunks"
_UNSET = object()
_REMOVE = object()


def build_chunk_item(**overrides) -> dict:
    item = {
        "key": CHUNK_ITEM_KEY,
        "metadata": {
            "document_id": CHUNK_DOCUMENT_ID,
            "document_name": CHUNK_DOCUMENT_NAME,
        },
        "timestamp": 1700000001,
    }
    for key, value in overrides.items():
        if value is _REMOVE:
            item.pop(key, None)
        else:
            item[key] = value
    return item


def build_chunk(index: int, **overrides) -> dict:
    chunk = {
        "id": f"chunk-{index}",
        "text": f"chunk text {index}",
        "item": build_chunk_item(timestamp=1700000000 + index),
        "start_byte": index * 100,
        "end_byte": index * 100 + 99,
    }
    for key, value in overrides.items():
        if value is _REMOVE:
            chunk.pop(key, None)
        else:
            chunk[key] = value
    return chunk


def chunks_payload(
    chunks: list[dict],
    *,
    offset: int = 0,
    limit: int = 100,
    total: int | None = None,
    count: int | None = None,
    success: object = True,
    result: object = _UNSET,
    result_info: object = _UNSET,
) -> dict:
    payload: dict = {
        "success": success,
        "result": chunks if result is _UNSET else result,
    }
    if result_info is _UNSET:
        payload["result_info"] = {
            "count": len(chunks) if count is None else count,
            "limit": limit,
            "offset": offset,
            "total": len(chunks) if total is None else total,
        }
    elif result_info is not _REMOVE:
        payload["result_info"] = result_info
    return payload


async def list_chunks(client: AISearchClient, **kwargs):
    return await client.list_item_chunks(
        CHUNK_ITEM_ID,
        CHUNK_ITEM_KEY,
        CHUNK_DOCUMENT_ID,
        kwargs.pop("document_name", CHUNK_DOCUMENT_NAME),
        **kwargs,
    )


def run_item_chunks(handler, **kwargs):
    return run_with_client(handler, lambda client: list_chunks(client, **kwargs))


def capture_chunk_error(handler, **kwargs) -> AISearchError:
    async def action(client: AISearchClient):
        with pytest.raises(AISearchError) as exc_info:
            await list_chunks(client, **kwargs)
        return exc_info.value

    return run_with_client(handler, action)


def test_list_item_chunks_single_page_preserves_all_fields():
    seen: list[httpx.Request] = []
    media_chunk = build_chunk(
        1,
        media_start_ms=1000,
        media_end_ms=2500,
        source_media_type="audio",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.method == "GET"
        assert request.url.path == CHUNKS_PATH
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        assert request.url.params["limit"] == "100"
        assert request.url.params["offset"] == "0"
        return httpx.Response(
            200,
            json=chunks_payload(
                [media_chunk], offset=0, limit=100, total=1
            ),
        )

    chunks = run_item_chunks(handler)

    assert len(seen) == 1
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "chunk-1"
    assert chunk.id == "chunk-1"
    assert chunk["chunk_id"] == "chunk-1"
    assert chunk.text == "chunk text 1"
    assert chunk.item_key == CHUNK_ITEM_KEY
    assert chunk.item_metadata == {
        "document_id": CHUNK_DOCUMENT_ID,
        "document_name": CHUNK_DOCUMENT_NAME,
    }
    assert chunk.metadata == chunk.item_metadata
    assert chunk.metadata_state == "valid"
    assert chunk.item_metadata_state == "valid"
    assert chunk.metadata_is_valid is True
    assert chunk.metadata_verified is True
    assert chunk.document_id == CHUNK_DOCUMENT_ID
    assert chunk.document_name == CHUNK_DOCUMENT_NAME
    assert chunk.item_timestamp == 1700000001.0
    assert chunk.timestamp == 1700000001.0
    assert chunk.start_byte == 100
    assert chunk.end_byte == 199
    assert chunk.media_start_ms == 1000
    assert chunk.media_end_ms == 2500
    assert chunk.source_media_type == "audio"
    data = chunk.to_dict()
    assert data["id"] == "chunk-1"
    assert data["item_metadata"] == chunk.item_metadata
    assert data["metadata_state"] == "valid"
    assert data["metadata_verified"] is True


def test_list_item_chunks_multi_page_offset_progression_and_order():
    all_chunks = [build_chunk(index) for index in range(1, 6)]
    offsets_requested: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        assert request.url.params["limit"] == "2"
        offsets_requested.append(offset)
        page = all_chunks[offset : offset + 2]
        return httpx.Response(
            200,
            json=chunks_payload(
                page, offset=offset, limit=2, total=5
            ),
        )

    chunks = run_item_chunks(handler, page_size=2)

    assert offsets_requested == [0, 2, 4]
    assert [chunk.chunk_id for chunk in chunks] == [
        f"chunk-{index}" for index in range(1, 6)
    ]
    assert len({chunk.chunk_id for chunk in chunks}) == 5
    assert [chunk.start_byte for chunk in chunks] == [
        100,
        200,
        300,
        400,
        500,
    ]


def test_list_item_chunks_accepts_limit_alias():
    seen_params: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1)], offset=0, limit=2, total=1
            ),
        )

    chunks = run_item_chunks(handler, limit=2)
    assert len(chunks) == 1
    assert seen_params == [{"limit": "2", "offset": "0"}]


def test_list_item_chunks_empty_document():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.params["offset"] == "0"
        assert request.url.params["limit"] == "100"
        return httpx.Response(
            200,
            json=chunks_payload([], offset=0, limit=100, total=0),
        )

    assert run_item_chunks(handler) == []
    assert calls == 1


def test_list_item_chunks_exactly_100_chunks_is_single_page():
    all_chunks = [build_chunk(index) for index in range(1, 101)]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.params["offset"] == "0"
        assert request.url.params["limit"] == "100"
        return httpx.Response(
            200,
            json=chunks_payload(
                all_chunks, offset=0, limit=100, total=100
            ),
        )

    chunks = run_item_chunks(handler)
    assert calls == 1
    assert len(chunks) == 100
    assert [chunk.chunk_id for chunk in chunks] == [
        f"chunk-{index}" for index in range(1, 101)
    ]


def test_list_item_chunks_more_than_100_chunks_paginates_without_loss():
    all_chunks = [build_chunk(index) for index in range(1, 251)]
    offsets_requested: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        offsets_requested.append(offset)
        assert request.url.params["limit"] == "100"
        page = all_chunks[offset : offset + 100]
        return httpx.Response(
            200,
            json=chunks_payload(
                page, offset=offset, limit=100, total=250
            ),
        )

    chunks = run_item_chunks(handler)
    assert offsets_requested == [0, 100, 200]
    assert len(chunks) == 250
    assert len({chunk.chunk_id for chunk in chunks}) == 250
    assert [chunk.chunk_id for chunk in chunks] == [
        f"chunk-{index}" for index in range(1, 251)
    ]


@pytest.mark.parametrize(
    "result_info",
    [
        pytest.param(_REMOVE, id="missing"),
        pytest.param(None, id="null"),
        pytest.param([], id="list"),
        pytest.param("bad-info", id="string"),
    ],
)
def test_list_item_chunks_missing_or_invalid_result_info(result_info):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1)], result_info=result_info
            ),
        )

    error = capture_chunk_error(handler)
    assert isinstance(error, AISearchError)
    assert error.reason_code in {
        "provider_chunks_result_info_missing",
        "provider_chunks_result_info_invalid",
    }
    assert "bad-info" not in str(error)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        pytest.param("count", _REMOVE, id="count-missing"),
        pytest.param("count", None, id="count-null"),
        pytest.param("count", -1, id="count-negative"),
        pytest.param("count", 1.0, id="count-float"),
        pytest.param("count", True, id="count-bool"),
        pytest.param("count", "1", id="count-string"),
        pytest.param("limit", _REMOVE, id="limit-missing"),
        pytest.param("limit", -1, id="limit-negative"),
        pytest.param("offset", _REMOVE, id="offset-missing"),
        pytest.param("offset", -1, id="offset-negative"),
        pytest.param("total", _REMOVE, id="total-missing"),
        pytest.param("total", -1, id="total-negative"),
        pytest.param("total", "1", id="total-string"),
        pytest.param("total", False, id="total-bool"),
    ],
)
def test_list_item_chunks_malformed_result_info_fields(field, bad_value):
    def handler(request: httpx.Request) -> httpx.Response:
        info = {
            "count": 1,
            "limit": 100,
            "offset": 0,
            "total": 1,
        }
        if bad_value is _REMOVE:
            info.pop(field, None)
        else:
            info[field] = bad_value
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1)], result_info=info
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunks_result_info_invalid"


@pytest.mark.parametrize(
    ("success_value", "error_type", "reason_code"),
    [
        pytest.param(_REMOVE, AISearchError, "provider_chunks_invalid_success", id="missing"),
        pytest.param("true", AISearchError, "provider_chunks_invalid_success", id="string"),
        pytest.param(1, AISearchError, "provider_chunks_invalid_success", id="int"),
        pytest.param(None, AISearchError, "provider_chunks_invalid_success", id="null"),
        pytest.param(False, AISearchRejectedError, "provider_success_false", id="false"),
    ],
)
def test_list_item_chunks_invalid_success_flag(
    success_value, error_type, reason_code
):
    def handler(request: httpx.Request) -> httpx.Response:
        payload = chunks_payload([build_chunk(1)])
        if success_value is _REMOVE:
            payload.pop("success", None)
        else:
            payload["success"] = success_value
        return httpx.Response(200, json=payload)

    async def action(client: AISearchClient):
        with pytest.raises(error_type) as exc_info:
            await list_chunks(client)
        return exc_info.value

    error = run_with_client(handler, action)
    assert error.reason_code == reason_code
    assert TOKEN not in str(error)


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(_REMOVE, id="missing"),
        pytest.param(None, id="null"),
        pytest.param({}, id="object"),
        pytest.param("chunks", id="string"),
        pytest.param(123, id="integer"),
    ],
)
def test_list_item_chunks_invalid_result_shape(result):
    def handler(request: httpx.Request) -> httpx.Response:
        payload = chunks_payload(
            [build_chunk(1)], result=result
        )
        if result is _REMOVE:
            payload.pop("result", None)
        return httpx.Response(200, json=payload)

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunks_result_not_array"


@pytest.mark.parametrize(
    "bad_id",
    [
        pytest.param(_REMOVE, id="missing"),
        pytest.param(None, id="null"),
        pytest.param("", id="empty"),
        pytest.param("   ", id="whitespace"),
        pytest.param(123, id="integer"),
        pytest.param(True, id="bool"),
        pytest.param([], id="list"),
    ],
)
def test_list_item_chunks_rejects_missing_or_invalid_chunk_id(bad_id):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1, id=bad_id)],
                offset=0,
                limit=100,
                total=1,
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunk_id_invalid"


@pytest.mark.parametrize(
    "bad_text",
    [
        pytest.param(_REMOVE, id="missing"),
        pytest.param(None, id="null"),
        pytest.param("", id="empty"),
        pytest.param("   ", id="whitespace"),
        pytest.param(123, id="integer"),
        pytest.param(True, id="bool"),
        pytest.param(["text"], id="list"),
    ],
)
def test_list_item_chunks_rejects_missing_or_invalid_text(bad_text):
    secret = "confidential-chunk-text"
    chunks = [build_chunk(1, text=bad_text)]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(chunks),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunk_text_invalid"
    assert str(error)
    assert secret not in str(error)


def test_list_item_chunks_invalid_chunk_validation_error_hides_chunk_text():
    secret = "confidential-chunk-text-value"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1, id=123, text=secret)]
            ),
        )

    error = capture_chunk_error(handler)
    assert secret not in str(error)
    assert TOKEN not in str(error)


@pytest.mark.parametrize(
    "bad_item",
    [
        pytest.param(_REMOVE, id="missing"),
        pytest.param(None, id="null"),
        pytest.param([], id="list"),
        pytest.param("item", id="string"),
        pytest.param(123, id="integer"),
    ],
)
def test_list_item_chunks_rejects_missing_or_invalid_item_object(bad_item):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload([build_chunk(1, item=bad_item)]),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunk_item_invalid"


@pytest.mark.parametrize(
    "bad_key",
    [
        pytest.param(_REMOVE, id="missing"),
        pytest.param(None, id="null"),
        pytest.param("", id="empty"),
        pytest.param("   ", id="whitespace"),
        pytest.param(123, id="integer"),
        pytest.param(True, id="bool"),
    ],
)
def test_list_item_chunks_rejects_missing_or_invalid_item_key(bad_key):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1, item=build_chunk_item(key=bad_key))]
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunk_item_key_invalid"


def test_list_item_chunks_missing_metadata_is_preserved_not_fabricated():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [
                    build_chunk(
                        1, item=build_chunk_item(metadata=_REMOVE)
                    )
                ]
            ),
        )

    chunks = run_item_chunks(handler)
    chunk = chunks[0]
    assert chunk.item_metadata is None
    assert chunk.metadata is None
    assert chunk.metadata_state == "missing"
    assert chunk.metadata_is_missing is True
    assert chunk.metadata_is_null is False
    assert chunk.metadata_is_valid is False
    assert chunk.metadata_verified is False
    assert chunk.document_id is None
    assert chunk.document_name is None


def test_list_item_chunks_null_metadata_preserves_unavailable_state():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1, item=build_chunk_item(metadata=None))]
            ),
        )

    chunks = run_item_chunks(handler)
    chunk = chunks[0]
    assert chunk.item_metadata is None
    assert chunk.metadata_state == "null"
    assert chunk.metadata_is_null is True
    assert chunk.metadata_is_missing is False
    assert chunk.metadata_is_valid is False
    assert chunk.metadata_verified is False
    assert chunk.document_id is None
    assert chunk.document_name is None


def test_list_item_chunks_empty_metadata_object_is_unverified():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1, item=build_chunk_item(metadata={}))]
            ),
        )

    chunks = run_item_chunks(handler)
    chunk = chunks[0]
    assert chunk.item_metadata == {}
    assert chunk.metadata_state == "valid"
    assert chunk.metadata_verified is False
    assert chunk.document_id is None
    assert chunk.document_name is None


def test_list_item_chunks_partial_metadata_is_preserved_and_not_verified():
    partial_metadata = {"document_id": CHUNK_DOCUMENT_ID}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [
                    build_chunk(
                        1,
                        item=build_chunk_item(
                            metadata=partial_metadata
                        ),
                    )
                ]
            ),
        )

    chunks = run_item_chunks(handler)
    chunk = chunks[0]
    assert chunk.item_metadata == partial_metadata
    assert chunk.item_metadata == {
        "document_id": CHUNK_DOCUMENT_ID,
    }
    assert chunk.metadata_state == "valid"
    assert chunk.metadata_verified is False
    assert chunk.document_id == CHUNK_DOCUMENT_ID
    assert chunk.document_name is None


@pytest.mark.parametrize(
    "bad_metadata",
    [
        pytest.param([], id="list"),
        pytest.param("secret-metadata-value", id="string"),
        pytest.param(123, id="integer"),
        pytest.param(True, id="bool"),
    ],
)
def test_list_item_chunks_rejects_malformed_non_null_metadata(bad_metadata):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [
                    build_chunk(
                        1,
                        item=build_chunk_item(
                            metadata=bad_metadata
                        ),
                    )
                ]
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunk_metadata_invalid"
    assert "secret-metadata-value" not in str(error)


@pytest.mark.parametrize(
    ("metadata", "reason_code", "secret"),
    [
        pytest.param(
            {
                "document_id": "22222222-2222-4222-8222-222222222222",
                "document_name": CHUNK_DOCUMENT_NAME,
            },
            "provider_chunk_metadata_document_id_mismatch",
            "22222222-2222-4222-8222-222222222222",
            id="wrong-document-id",
        ),
        pytest.param(
            {
                "document_id": 123,
                "document_name": CHUNK_DOCUMENT_NAME,
            },
            "provider_chunk_metadata_document_id_mismatch",
            "123",
            id="invalid-document-id-type",
        ),
        pytest.param(
            {
                "document_id": CHUNK_DOCUMENT_ID,
                "document_name": "other-secret-name.pdf",
            },
            "provider_chunk_metadata_document_name_mismatch",
            "other-secret-name.pdf",
            id="wrong-document-name",
        ),
    ],
)
def test_list_item_chunks_rejects_mismatched_ownership_metadata(
    metadata, reason_code, secret
):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [
                    build_chunk(
                        1,
                        item=build_chunk_item(metadata=metadata),
                    )
                ]
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == reason_code
    assert secret not in str(error)
    assert TOKEN not in str(error)


def test_list_item_chunks_rejects_wrong_item_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [
                    build_chunk(
                        1,
                        item=build_chunk_item(
                            key="other-secret-item-key"
                        ),
                    )
                ]
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunk_item_key_mismatch"
    assert "other-secret-item-key" not in str(error)


@pytest.mark.parametrize(
    ("overrides", "reason_code"),
    [
        pytest.param(
            {"start_byte": -1},
            "provider_chunk_start_byte_invalid",
            id="negative-start",
        ),
        pytest.param(
            {"start_byte": "100"},
            "provider_chunk_start_byte_invalid",
            id="string-start",
        ),
        pytest.param(
            {"start_byte": True},
            "provider_chunk_start_byte_invalid",
            id="bool-start",
        ),
        pytest.param(
            {"start_byte": 1.5},
            "provider_chunk_start_byte_invalid",
            id="fractional-start",
        ),
        pytest.param(
            {"end_byte": -1},
            "provider_chunk_end_byte_invalid",
            id="negative-end",
        ),
        pytest.param(
            {"end_byte": "200"},
            "provider_chunk_end_byte_invalid",
            id="string-end",
        ),
        pytest.param(
            {"end_byte": False},
            "provider_chunk_end_byte_invalid",
            id="bool-end",
        ),
        pytest.param(
            {"start_byte": 250, "end_byte": 199},
            "provider_chunk_byte_offset_invalid",
            id="start-after-end",
        ),
    ],
)
def test_list_item_chunks_rejects_invalid_byte_offsets(overrides, reason_code):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload([build_chunk(1, **overrides)]),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == reason_code


def test_list_item_chunks_accepts_null_optional_offsets_and_timestamp():
    def handler(request: httpx.Request) -> httpx.Response:
        chunk = build_chunk(
            1,
            start_byte=None,
            end_byte=None,
            item=build_chunk_item(timestamp=None),
        )
        return httpx.Response(
            200,
            json=chunks_payload([chunk]),
        )

    chunks = run_item_chunks(handler)
    chunk = chunks[0]
    assert chunk.start_byte is None
    assert chunk.end_byte is None
    assert chunk.item_timestamp is None


@pytest.mark.parametrize(
    "bad_timestamp",
    [
        pytest.param(10**400, id="huge-positive-integer"),
        pytest.param(-(10**400), id="huge-negative-integer"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="infinity"),
        pytest.param(float("-inf"), id="negative-infinity"),
        pytest.param("1700000000", id="string"),
        pytest.param("", id="empty-string"),
        pytest.param(True, id="bool-true"),
        pytest.param(False, id="bool-false"),
    ],
)
def test_list_item_chunks_rejects_invalid_item_timestamp(bad_timestamp):
    def handler(request: httpx.Request) -> httpx.Response:
        payload = chunks_payload(
            [
                build_chunk(
                    1,
                    item=build_chunk_item(timestamp=bad_timestamp),
                )
            ]
        )
        return httpx.Response(
            200,
            content=json.dumps(
                payload, allow_nan=True
            ).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunk_timestamp_invalid"
    assert TOKEN not in str(error)
    if isinstance(bad_timestamp, str) and bad_timestamp:
        assert bad_timestamp not in str(error)
    if isinstance(bad_timestamp, int) and not isinstance(bad_timestamp, bool):
        assert str(abs(bad_timestamp)) not in str(error)


def test_list_item_chunks_enforces_aggregate_text_limit_across_pages():
    calls: list[int] = []
    first_text = "a" * (MAX_ITEM_CHUNK_TOTAL_TEXT_BYTES - 1)
    second_text = "漢"

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        calls.append(offset)
        if offset == 0:
            chunk = build_chunk(1, text=first_text)
            return httpx.Response(
                200,
                json=chunks_payload(
                    [chunk], offset=0, limit=1, total=2
                ),
            )
        chunk = build_chunk(2, text=second_text)
        return httpx.Response(
            200,
            json=chunks_payload(
                [chunk], offset=1, limit=1, total=2
            ),
        )

    async def action(client: AISearchClient):
        with pytest.raises(AISearchError) as exc_info:
            await list_chunks(client, page_size=1)
        return exc_info.value

    error = run_with_client(handler, action)
    assert error.reason_code == "provider_chunks_text_limit_exceeded"
    assert first_text not in str(error)
    assert second_text not in str(error)
    assert len(str(error)) < 500
    assert calls == [0, 1]


def test_list_item_chunks_counts_utf8_text_bytes_at_exact_limit(
    monkeypatch,
):
    monkeypatch.setattr(
        "ai_search.MAX_ITEM_CHUNK_TOTAL_TEXT_BYTES", 4
    )
    seen_offsets: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        seen_offsets.append(offset)
        text = "ab" if offset == 0 else "é"
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(offset + 1, text=text)],
                offset=offset,
                limit=1,
                total=2,
            ),
        )

    chunks = run_item_chunks(handler, page_size=1)
    assert seen_offsets == [0, 1]
    assert [chunk.text for chunk in chunks] == ["ab", "é"]


def test_list_item_chunks_rejects_invalid_media_fields():
    def bad_timing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [
                    build_chunk(
                        1,
                        media_start_ms=500,
                        media_end_ms=100,
                    )
                ]
            ),
        )

    assert (
        capture_chunk_error(bad_timing_handler).reason_code
        == "provider_chunk_media_timing_invalid"
    )

    def bad_type_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1, source_media_type="image")]
            ),
        )

    assert (
        capture_chunk_error(bad_type_handler).reason_code
        == "provider_chunk_media_type_invalid"
    )


def test_list_item_chunks_rejects_duplicate_chunk_ids_across_pages():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        calls.append(offset)
        if offset == 0:
            chunk = build_chunk(1, id="duplicate-id")
        else:
            chunk = build_chunk(2, id="duplicate-id")
        return httpx.Response(
            200,
            json=chunks_payload(
                [chunk], offset=offset, limit=1, total=2
            ),
        )

    error = capture_chunk_error(handler, page_size=1)
    assert error.reason_code == "provider_chunk_duplicate_id"
    assert calls == [0, 1]


def test_list_item_chunks_rejects_duplicate_chunk_ids_within_page():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [
                    build_chunk(1, id="same-id"),
                    build_chunk(2, id="same-id"),
                ]
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunk_duplicate_id"


def test_list_item_chunks_rejects_inconsistent_total_across_pages():
    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        total = 2 if offset == 0 else 3
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(offset + 1)],
                offset=offset,
                limit=1,
                total=total,
            ),
        )

    error = capture_chunk_error(handler, page_size=1)
    assert error.reason_code == "provider_chunks_total_inconsistent"


@pytest.mark.parametrize(
    ("result_info", "reason_code"),
    [
        pytest.param(
            {"count": 1, "limit": 100, "offset": 1, "total": 1},
            "provider_chunks_result_info_invalid",
            id="offset-mismatch",
        ),
        pytest.param(
            {"count": 1, "limit": 50, "offset": 0, "total": 1},
            "provider_chunks_result_info_invalid",
            id="limit-mismatch",
        ),
        pytest.param(
            {"count": 2, "limit": 100, "offset": 0, "total": 1},
            "provider_chunks_count_inconsistent",
            id="count-mismatch-length",
        ),
        pytest.param(
            {"count": 1, "limit": 100, "offset": 2, "total": 2},
            "provider_chunks_result_info_invalid",
            id="offset-mismatch-other",
        ),
    ],
)
def test_list_item_chunks_rejects_malformed_page_pagination_fields(
    result_info, reason_code
):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1)], result_info=result_info
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == reason_code


def test_list_item_chunks_rejects_count_past_total():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1), build_chunk(2)],
                offset=0,
                limit=100,
                total=1,
                count=2,
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunks_count_inconsistent"


def test_list_item_chunks_rejects_non_progressing_empty_page():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        calls.append(offset)
        return httpx.Response(
            200,
            json=chunks_payload(
                [], offset=offset, limit=100, total=2
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunks_pagination_stalled"
    assert calls == [0]


def test_list_item_chunks_rejects_non_progressing_later_page():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        calls.append(offset)
        if offset == 0:
            return httpx.Response(
                200,
                json=chunks_payload(
                    [build_chunk(1)],
                    offset=0,
                    limit=1,
                    total=2,
                ),
            )
        return httpx.Response(
            200,
            json=chunks_payload(
                [], offset=1, limit=1, total=2
            ),
        )

    error = capture_chunk_error(handler, page_size=1)
    assert error.reason_code == "provider_chunks_pagination_stalled"
    assert calls == [0, 1]


def test_list_item_chunks_rejects_unreasonable_total_before_extra_requests():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(1)],
                offset=0,
                limit=100,
                total=MAX_ITEM_CHUNKS + 1,
            ),
        )

    error = capture_chunk_error(handler)
    assert error.reason_code == "provider_chunks_limit_exceeded"
    assert calls == 1


def test_list_item_chunks_rejects_when_page_limit_reached(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr("ai_search.MAX_ITEM_CHUNK_PAGES", 1)

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        calls.append(offset)
        return httpx.Response(
            200,
            json=chunks_payload(
                [build_chunk(offset + 1)],
                offset=offset,
                limit=1,
                total=2,
            ),
        )

    error = capture_chunk_error(handler, page_size=1)
    assert error.reason_code == "provider_chunks_page_limit"
    assert calls == [0]


def test_list_item_chunks_failure_on_later_page_returns_no_partial_result():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        calls.append(offset)
        if offset == 0:
            return httpx.Response(
                200,
                json=chunks_payload(
                    [build_chunk(1)],
                    offset=0,
                    limit=1,
                    total=2,
                ),
            )
        return httpx.Response(
            503,
            json={
                "success": False,
                "errors": [{"message": "later page unavailable"}],
            },
        )

    async def action(client: AISearchClient):
        with pytest.raises(AISearchUnavailableError) as exc_info:
            await list_chunks(client, page_size=1)
        return exc_info.value

    error = run_with_client(handler, action)
    assert error.status_code == 503
    assert calls == [0, 1]


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        pytest.param(404, AISearchRejectedError, id="404"),
        pytest.param(429, AISearchUnavailableError, id="429"),
        pytest.param(500, AISearchUnavailableError, id="500"),
        pytest.param(503, AISearchUnavailableError, id="503"),
    ],
)
def test_list_item_chunks_http_error_classification_and_sanitization(
    status, error_type
):
    secret = "sensitive-upstream-response-body-secret"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "success": False,
                "errors": [{"code": 123, "message": "upstream failure"}],
                "sensitive_body": secret,
            },
        )

    async def action(client: AISearchClient):
        with pytest.raises(error_type) as exc_info:
            await list_chunks(client)
        return exc_info.value

    error = run_with_client(handler, action)
    assert isinstance(error, error_type)
    assert error.status_code == status
    assert secret not in str(error)
    assert TOKEN not in str(error)
    assert "Bearer" not in str(error)


def test_list_item_chunks_plain_text_error_body_is_not_exposed():
    secret = "raw-sensitive-plain-body-secret"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            content=secret.encode("utf-8"),
            headers={"content-type": "text/plain"},
        )

    error = capture_chunk_error(handler)
    assert error.status_code == 404
    assert secret not in str(error)
    assert TOKEN not in str(error)


@pytest.mark.parametrize(
    "exception_factory",
    [
        pytest.param(
            lambda request: httpx.ReadTimeout(
                "sensitive-timeout-detail", request=request
            ),
            id="timeout",
        ),
        pytest.param(
            lambda request: httpx.ConnectError(
                "sensitive-connect-detail", request=request
            ),
            id="connection",
        ),
    ],
)
def test_list_item_chunks_transport_failures_are_unavailable_and_safe(
    exception_factory,
):
    def handler(request: httpx.Request) -> httpx.Response:
        raise exception_factory(request)

    async def action(client: AISearchClient):
        with pytest.raises(AISearchUnavailableError) as exc_info:
            await list_chunks(client)
        return exc_info.value

    error = run_with_client(handler, action)
    assert TOKEN not in str(error)
    assert "sensitive-timeout-detail" not in str(error)
    assert "sensitive-connect-detail" not in str(error)


@pytest.mark.parametrize(
    "bad_item_id",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="whitespace"),
        pytest.param(None, id="null"),
        pytest.param(123, id="integer"),
        pytest.param("../other", id="path-traversal"),
        pytest.param("..", id="dot-dot"),
        pytest.param(".", id="dot"),
        pytest.param("item/other", id="slash"),
        pytest.param("item\\other", id="backslash"),
        pytest.param("item\nother", id="control-character"),
    ],
)
def test_list_item_chunks_rejects_invalid_item_id_before_http(bad_item_id):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async def action(client: AISearchClient):
        with pytest.raises(ValueError):
            await client.list_item_chunks(
                bad_item_id,
                CHUNK_ITEM_KEY,
                CHUNK_DOCUMENT_ID,
                CHUNK_DOCUMENT_NAME,
            )

    run_with_client(handler, action)
    assert calls == 0


def test_list_item_chunks_rejects_invalid_arguments_before_http():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async def action(client: AISearchClient):
        invalid_calls = [
            (CHUNK_ITEM_ID, "", CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {}),
            (CHUNK_ITEM_ID, "   ", CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {}),
            (CHUNK_ITEM_ID, None, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, "", CHUNK_DOCUMENT_NAME, {}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, "   ", CHUNK_DOCUMENT_NAME, {}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, None, CHUNK_DOCUMENT_NAME, {}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, "", {}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, "   ", {}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, 123, {}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"page_size": 0}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"page_size": 101}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"page_size": True}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"page_size": "10"}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"limit": 0}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"limit": 101}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"page_size": 2, "limit": 3}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"timeout": 0}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"timeout": -1}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"timeout": True}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"timeout": float("nan")}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"timeout": float("inf")}),
            (CHUNK_ITEM_ID, CHUNK_ITEM_KEY, CHUNK_DOCUMENT_ID, CHUNK_DOCUMENT_NAME, {"timeout": "1"}),
        ]
        for item_id, item_key, document_id, document_name, kwargs in invalid_calls:
            with pytest.raises(ValueError):
                await client.list_item_chunks(
                    item_id,
                    item_key,
                    document_id,
                    document_name,
                    **kwargs,
                )

    run_with_client(handler, action)
    assert calls == 0


def capture_chunk_page_error(handler, **kwargs) -> AISearchError:
    async def action(client: AISearchClient):
        with pytest.raises(AISearchError) as exc_info:
            await client.list_item_chunks_page(
                CHUNK_ITEM_ID,
                CHUNK_ITEM_KEY,
                CHUNK_DOCUMENT_ID,
                CHUNK_DOCUMENT_NAME,
                **kwargs,
            )
        return exc_info.value

    return run_with_client(handler, action)


def test_list_item_chunks_page_returns_one_validated_page():
    seen: list[dict] = []
    all_chunks = [build_chunk(index) for index in range(1, 6)]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        assert request.url.path == CHUNKS_PATH
        offset = int(request.url.params["offset"])
        limit = int(request.url.params["limit"])
        page_chunks = all_chunks[offset : offset + limit]
        return httpx.Response(
            200,
            json=chunks_payload(
                page_chunks,
                offset=offset,
                limit=limit,
                total=len(all_chunks),
            ),
        )

    page = run_with_client(
        handler,
        lambda client: client.list_item_chunks_page(
            CHUNK_ITEM_ID,
            CHUNK_ITEM_KEY,
            CHUNK_DOCUMENT_ID,
            CHUNK_DOCUMENT_NAME,
            offset=2,
            page_size=2,
        ),
    )

    assert seen == [{"limit": "2", "offset": "2"}]
    assert [chunk.chunk_id for chunk in page.chunks] == [
        "chunk-3",
        "chunk-4",
    ]
    assert page.offset == 2
    assert page.limit == 2
    assert page.count == 2
    assert page.total == 5
    assert page.next_offset == 4
    assert page.has_more is True
    assert page.done is False
    assert len(page) == 2
    assert [chunk.chunk_id for chunk in page] == ["chunk-3", "chunk-4"]


def test_list_item_chunks_page_accepts_limit_alias_and_empty_document():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(
            200,
            json=chunks_payload([], offset=0, limit=2, total=0),
        )

    page = run_with_client(
        handler,
        lambda client: client.list_item_chunks_page(
            CHUNK_ITEM_ID,
            CHUNK_ITEM_KEY,
            CHUNK_DOCUMENT_ID,
            CHUNK_DOCUMENT_NAME,
            limit=2,
        ),
    )

    assert seen == [{"limit": "2", "offset": "0"}]
    assert page.chunks == []
    assert page.count == 0
    assert page.total == 0
    assert page.done is True
    assert page.has_more is False


@pytest.mark.parametrize(
    "bad_offset",
    [-1, True, False, 1.0, "0", None, MAX_ITEM_CHUNKS + 1],
)
def test_list_item_chunks_page_rejects_invalid_offset_before_http(
    bad_offset,
):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async def action(client: AISearchClient):
        with pytest.raises(ValueError):
            await client.list_item_chunks_page(
                CHUNK_ITEM_ID,
                CHUNK_ITEM_KEY,
                CHUNK_DOCUMENT_ID,
                CHUNK_DOCUMENT_NAME,
                offset=bad_offset,
            )

    run_with_client(handler, action)
    assert calls == 0


@pytest.mark.parametrize(
    ("result_info", "reason_code"),
    [
        pytest.param(
            _REMOVE,
            "provider_chunks_result_info_missing",
            id="missing-result-info",
        ),
        pytest.param(
            {"count": 1, "limit": 100, "offset": 1, "total": 1},
            "provider_chunks_result_info_invalid",
            id="offset-mismatch",
        ),
        pytest.param(
            {"count": 1, "limit": 50, "offset": 0, "total": 1},
            "provider_chunks_result_info_invalid",
            id="limit-mismatch",
        ),
        pytest.param(
            {"count": 2, "limit": 100, "offset": 0, "total": 1},
            "provider_chunks_count_inconsistent",
            id="count-mismatch-length",
        ),
        pytest.param(
            {"count": 1, "limit": 100, "offset": 0, "total": 0},
            "provider_chunks_count_inconsistent",
            id="count-past-total",
        ),
        pytest.param(
            {"count": 0, "limit": 100, "offset": 0, "total": 2},
            "provider_chunks_pagination_stalled",
            id="empty-page-before-total",
        ),
        pytest.param(
            {
                "count": 1,
                "limit": 100,
                "offset": 0,
                "total": MAX_ITEM_CHUNKS + 1,
            },
            "provider_chunks_limit_exceeded",
            id="unreasonable-total",
        ),
    ],
)
def test_list_item_chunks_page_rejects_invalid_pagination(
    result_info, reason_code
):
    def handler(request: httpx.Request) -> httpx.Response:
        raw_chunks = (
            []
            if isinstance(result_info, dict)
            and result_info.get("count") == 0
            else [build_chunk(1)]
        )
        return httpx.Response(
            200,
            json=chunks_payload(raw_chunks, result_info=result_info),
        )

    error = capture_chunk_page_error(handler)
    assert error.reason_code == reason_code


def test_list_item_chunks_page_rejects_duplicate_ids_and_ownership_mismatch():
    duplicate_handler = lambda request: httpx.Response(
        200,
        json=chunks_payload(
            [build_chunk(1, id="same"), build_chunk(2, id="same")],
            offset=0,
            limit=100,
            total=2,
        ),
    )
    duplicate_error = capture_chunk_page_error(duplicate_handler)
    assert duplicate_error.reason_code == "provider_chunk_duplicate_id"

    secret = "other-secret-name.pdf"
    mismatch_handler = lambda request: httpx.Response(
        200,
        json=chunks_payload(
            [
                build_chunk(
                    1,
                    item=build_chunk_item(
                        metadata={
                            "document_id": CHUNK_DOCUMENT_ID,
                            "document_name": secret,
                        }
                    ),
                )
            ]
        ),
    )
    mismatch_error = capture_chunk_page_error(mismatch_handler)
    assert (
        mismatch_error.reason_code
        == "provider_chunk_metadata_document_name_mismatch"
    )
    assert secret not in str(mismatch_error)


def test_list_item_chunks_page_enforces_text_limit_and_hides_content(
    monkeypatch,
):
    monkeypatch.setattr("ai_search.MAX_ITEM_CHUNK_TOTAL_TEXT_BYTES", 4)
    secret = "abcde"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=chunks_payload([build_chunk(1, text=secret)]),
        )

    error = capture_chunk_page_error(handler)
    assert error.reason_code == "provider_chunks_text_limit_exceeded"
    assert secret not in str(error)
