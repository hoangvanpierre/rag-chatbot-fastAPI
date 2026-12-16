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
