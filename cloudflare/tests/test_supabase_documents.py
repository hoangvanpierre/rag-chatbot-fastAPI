"""Offline tests cho PostgREST registry và canonical document naming."""

from __future__ import annotations

import asyncio
import functools
import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import document_names  # noqa: E402
import supabase_documents  # noqa: E402
from document_names import (  # noqa: E402
    build_registry_item_key,
    canonical_document_name,
    is_canonical_document_name,
)
from supabase_documents import (  # noqa: E402
    DocumentPage,
    DocumentRecord,
    DocumentRegistryClient,
    DocumentRegistryConfigError,
    DocumentRegistryError,
    DocumentRegistryForbiddenError,
    DocumentRegistryUnauthorizedError,
    DocumentRegistryUnavailableError,
    DocumentRegistryValidationError,
    SupabaseDocumentsConfig,
    validate_document_id,
    validate_publishable_key,
)

BASE = "https://project.supabase.co"
KEY = "sb_publishable_test_public_key_1234567890"
TOKEN = "synthetic-user-access-token"
OWNER = "0f8fad5b-d9cb-469f-a165-70867728950e"
DOC_ID = "11111111-1111-4111-8111-111111111111"
OTHER_DOC_ID = "22222222-2222-4222-8222-222222222222"
CREATED_AT = "2026-12-15T00:00:00+00:00"
REVOKED_AT = "2026-12-15T01:00:00+00:00"
MIGRATION = (
    Path(__file__).resolve().parents[2]
    / "supabase"
    / "migrations"
    / "20261215000000_rag_documents.sql"
)


def async_test(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


def record_row(
    *,
    document_id: str = DOC_ID,
    owner_id: str = OWNER,
    document_name: str = "report.pdf",
    revoked_at: str | None = None,
) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "owner_id": owner_id,
        "document_name": document_name,
        "created_at": CREATED_AT,
        "revoked_at": revoked_at,
    }


def make_client(handler, *, max_response_bytes: int = 4096):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = DocumentRegistryClient(
        SupabaseDocumentsConfig(BASE, KEY),
        http_client=http,
        max_response_bytes=max_response_bytes,
    )
    return client, http


class Recorder:
    def __init__(self, response: httpx.Response):
        self.response = response
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response

    @property
    def request(self) -> httpx.Request:
        return self.requests[-1]


class TrackingStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks
        self.consumed = 0

    async def __aiter__(self):
        for chunk in self._chunks:
            self.consumed += 1
            yield chunk


# --- Canonical document names / migration parity ----------------------------


def test_canonical_name_matches_sql_constraint_regex():
    migration = MIGRATION.read_text(encoding="utf-8")
    assert (
        "document_name ~ '^[A-Za-z0-9][A-Za-z0-9._-]{0,123}[.]pdf$'"
        in migration
    )
    assert document_names.CANONICAL_DOCUMENT_NAME_REGEX.pattern == (
        r"^[A-Za-z0-9][A-Za-z0-9._-]{0,123}\.pdf$"
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "document.pdf"),
        ("", "document.pdf"),
        ("../report.pdf", "report.pdf"),
        ("C:\\fakepath\\report.pdf", "report.pdf"),
        ("report.PDF", "report.pdf"),
        ("Báo cáo 2026.pdf", "B_o_c_o_2026.pdf"),
        ("---.pdf", "document.pdf"),
        (".pdf", "document.pdf"),
        ("a..pdf", "a.pdf"),
        ("file name.txt", "file_name.txt.pdf"),
        ("x" * 300 + ".pdf", "x" * 124 + ".pdf"),
    ],
)
def test_canonical_document_name_is_safe_and_deterministic(raw, expected):
    result = canonical_document_name(raw)
    assert result == expected
    assert is_canonical_document_name(result)
    assert len(result) <= 128


@pytest.mark.parametrize(
    "value",
    [
        "",
        "report.PDF",
        "../report.pdf",
        "a b.pdf",
        "report.txt",
        "a" * 125 + ".pdf",
        "é.pdf",
        None,
        123,
    ],
)
def test_non_canonical_names_are_rejected_by_db_grammar(value):
    assert is_canonical_document_name(value) is False


def test_registry_item_key_depends_only_on_document_id():
    assert build_registry_item_key(DOC_ID) == f"{DOC_ID}-document.pdf"
    with pytest.raises(ValueError):
        build_registry_item_key("not-a-uuid")


def test_migration_preserves_least_privilege_and_tombstone_contract():
    sql = MIGRATION.read_text(encoding="utf-8")
    assert "grant select on table public.rag_documents to authenticated;" in sql
    assert (
        "grant insert (document_name) on table public.rag_documents to authenticated;"
        in sql
    )
    assert (
        "grant update (revoked_at) on table public.rag_documents to authenticated;"
        in sql
    )
    assert "grant update (" in sql
    assert "document_id" not in sql.split("grant update (", 1)[1].split(
        " to authenticated", 1
    )[0]
    assert "for update" in sql and "revoked_at is null" in sql
    assert "revoked_at is not null" in sql
    assert "for delete" not in sql.lower()
    assert "grant execute on function public.rag_documents_enforce_revocation" not in sql
    assert "revoke all on function public.rag_documents_enforce_revocation()" in sql
    assert "service_role" in sql
    assert "poc_" not in sql.split("create table", 1)[1].split(";", 1)[0]
    assert "old.revoked_at is not null" in sql
    assert "new.revoked_at is null" in sql
    assert "new.document_id is distinct from old.document_id" in sql
    assert "new.owner_id is distinct from old.owner_id" in sql
    assert "new.revoked_at := pg_catalog.now()" in sql


def test_client_does_not_expose_delete_or_arbitrary_update_operations():
    for name in (
        "delete_document",
        "update_document",
        "set_document_id",
        "set_owner_id",
        "clear_revocation",
    ):
        assert not hasattr(DocumentRegistryClient, name)


# --- Configuration / UUID validation ---------------------------------------


def test_config_requires_valid_url_and_publishable_key():
    config = SupabaseDocumentsConfig.from_env(
        {
            "SUPABASE_URL": "https://Project.supabase.co/",
            "SUPABASE_PUBLISHABLE_KEY": KEY,
        }
    )
    assert config.project_url == "https://project.supabase.co"
    assert config.publishable_key == KEY

    attr_env = SimpleNamespace(
        SUPABASE_URL="https://project.supabase.co",
        SUPABASE_PUBLISHABLE_KEY=KEY,
    )
    assert SupabaseDocumentsConfig.from_env(attr_env).publishable_key == KEY


@pytest.mark.parametrize(
    "key",
    [
        None,
        "",
        "short",
        "sb_secret_12345678901234567890",
        "sb_publishable_service_role_1234567890",
        "eyJhbGciOiJIUzI1NiJ9.c2VydmljZV9yb2xl.c2ln",
        "sb_publishable_has space_1234567890",
    ],
)
def test_config_rejects_missing_or_secret_keys(key):
    with pytest.raises(DocumentRegistryConfigError):
        validate_publishable_key(key)


def test_config_rejects_missing_or_invalid_supabase_url():
    with pytest.raises(DocumentRegistryConfigError):
        SupabaseDocumentsConfig.from_env(
            {"SUPABASE_PUBLISHABLE_KEY": KEY}
        )
    with pytest.raises(DocumentRegistryConfigError):
        SupabaseDocumentsConfig.from_env(
            {
                "SUPABASE_URL": "http://project.supabase.co",
                "SUPABASE_PUBLISHABLE_KEY": KEY,
            }
        )


def test_validate_document_id_canonicalizes_and_rejects_bad_values():
    assert validate_document_id(DOC_ID.upper()) == DOC_ID
    for value in (None, "", "doc-1", "not-a-uuid", 123):
        with pytest.raises(DocumentRegistryValidationError):
            validate_document_id(value)


# --- Request contract -------------------------------------------------------


@async_test
async def test_create_document_sends_only_document_name_and_user_credentials():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        seen["body"] = json.loads(request.content)
        return httpx.Response(201, json=[record_row(document_name="report.pdf")])

    client, http = make_client(handler)
    try:
        record = await client.create_document(TOKEN, "report.pdf")
    finally:
        await http.aclose()

    request = seen["request"]
    assert record == DocumentRecord(
        document_id=DOC_ID,
        owner_id=OWNER,
        document_name="report.pdf",
        created_at=CREATED_AT,
        revoked_at=None,
    )
    assert request.method == "POST"
    assert request.url.path == "/rest/v1/rag_documents"
    assert request.headers["apikey"] == KEY
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    assert request.headers["prefer"] == "return=representation"
    assert request.headers["content-type"] == "application/json"
    assert seen["body"] == {"document_name": "report.pdf"}
    assert "owner_id" not in seen["body"]
    assert "document_id" not in seen["body"]


@async_test
async def test_create_document_rejects_noncanonical_name_without_network():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500)

    client, http = make_client(handler)
    try:
        with pytest.raises(DocumentRegistryValidationError):
            await client.create_document(TOKEN, "bad name.PDF")
    finally:
        await http.aclose()
    assert calls == []


@async_test
async def test_create_document_rejects_secret_key_never_used():
    # Sanity check that a secret-looking key cannot construct a client config.
    with pytest.raises(DocumentRegistryConfigError):
        SupabaseDocumentsConfig.from_env(
            {
                "SUPABASE_URL": BASE,
                "SUPABASE_PUBLISHABLE_KEY": "sb_secret_abcdefghijklmnopqrstuvwxyz",
            }
        )


@async_test
async def test_get_owned_document_uses_filters_and_revoked_null():
    rec = Recorder(httpx.Response(200, json=[record_row()]))
    client, http = make_client(rec)
    try:
        record = await client.get_owned_document(
            TOKEN,
            DOC_ID.upper(),
            owner_id=OWNER.upper(),
        )
    finally:
        await http.aclose()

    assert record is not None and record.document_id == DOC_ID
    request = rec.request
    assert request.method == "GET"
    assert request.url.path == "/rest/v1/rag_documents"
    params = dict(request.url.params)
    assert params["document_id"] == f"eq.{DOC_ID}"
    assert params["owner_id"] == f"eq.{OWNER}"
    assert params["revoked_at"] == "is.null"
    assert params["limit"] == "1"
    assert "select" in params


@async_test
async def test_get_owned_document_empty_and_include_revoked():
    rec = Recorder(httpx.Response(200, json=[]))
    client, http = make_client(rec)
    try:
        assert await client.get_owned_document(TOKEN, DOC_ID) is None
    finally:
        await http.aclose()

    rec = Recorder(
        httpx.Response(200, json=[record_row(revoked_at=REVOKED_AT)])
    )
    client, http = make_client(rec)
    try:
        record = await client.get_owned_document(
            TOKEN,
            DOC_ID,
            owner_id=OWNER,
            include_revoked=True,
        )
    finally:
        await http.aclose()
    assert record is not None and record.revoked_at == REVOKED_AT
    assert "revoked_at" not in rec.request.url.params


@async_test
async def test_get_owned_document_rejects_invalid_uuid_without_network():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=[])

    client, http = make_client(handler)
    try:
        with pytest.raises(DocumentRegistryValidationError):
            await client.get_owned_document(TOKEN, "not-a-uuid")
    finally:
        await http.aclose()
    assert calls == []


@async_test
async def test_list_owned_documents_filters_owner_and_revoked():
    rec = Recorder(
        httpx.Response(
            200,
            json=[
                record_row(),
                record_row(
                    document_name="second.pdf", document_id=OTHER_DOC_ID
                ),
            ],
        )
    )
    client, http = make_client(rec)
    try:
        result = await client.list_owned_documents(TOKEN, OWNER)
    finally:
        await http.aclose()

    assert isinstance(result, DocumentPage)
    assert [row.document_id for row in result.records] == [
        DOC_ID,
        OTHER_DOC_ID,
    ]
    assert result.page == 1
    assert result.page_size == 50
    assert result.has_more is False
    assert result.next_page is None
    request = rec.request
    params = dict(request.url.params)
    assert params["owner_id"] == f"eq.{OWNER}"
    assert params["revoked_at"] == "is.null"
    assert params["order"] == "created_at.desc,document_id.asc"
    assert params["limit"] == "51"
    assert params["offset"] == "0"


@async_test
async def test_list_owned_documents_excludes_revoked_rows_from_response():
    rec = Recorder(
        httpx.Response(200, json=[record_row(revoked_at=REVOKED_AT)])
    )
    client, http = make_client(rec)
    try:
        result = await client.list_owned_documents(TOKEN, OWNER)
    finally:
        await http.aclose()
    assert result.records == []


@async_test
async def test_list_owned_documents_bounded_pagination_and_next_page():
    def page_row(index: int) -> dict[str, Any]:
        return record_row(
            document_id=str(uuid.UUID(int=index + 1)),
            document_name=f"file{index}.pdf",
        )

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        offset = int(request.url.params["offset"])
        if offset == 0:
            return httpx.Response(
                200, json=[page_row(i) for i in range(51)]
            )
        return httpx.Response(200, json=[page_row(50)])

    client, http = make_client(handler, max_response_bytes=64 * 1024)
    try:
        first = await client.list_owned_documents(TOKEN, OWNER)
        second = await client.list_owned_documents(
            TOKEN, OWNER, page=2
        )
    finally:
        await http.aclose()

    assert len(first.records) == 50
    assert first.page == 1
    assert first.page_size == 50
    assert first.has_more is True
    assert first.next_page == 2
    assert len(second.records) == 1
    assert second.page == 2
    assert second.has_more is False
    assert second.next_page is None
    assert [(item["limit"], item["offset"]) for item in seen] == [
        ("51", "0"),
        ("51", "50"),
    ]


@async_test
async def test_list_owned_documents_rejects_bad_page_bounds_without_network():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=[])

    client, http = make_client(handler)
    try:
        for kwargs in (
            {"page": 0},
            {"page": True},
            {"page_size": 0},
            {"page_size": 51},
        ):
            with pytest.raises(DocumentRegistryValidationError):
                await client.list_owned_documents(
                    TOKEN, OWNER, **kwargs
                )
    finally:
        await http.aclose()
    assert calls == []


@async_test
async def test_revoke_document_uses_owner_active_filter_and_tombstone():
    rec = Recorder(
        httpx.Response(200, json=[record_row(revoked_at=REVOKED_AT)])
    )
    client, http = make_client(rec)
    try:
        record = await client.revoke_document(
            TOKEN, DOC_ID, owner_id=OWNER
        )
    finally:
        await http.aclose()

    assert record is not None and record.revoked_at == REVOKED_AT
    request = rec.request
    assert request.method == "PATCH"
    params = dict(request.url.params)
    assert params["document_id"] == f"eq.{DOC_ID}"
    assert params["owner_id"] == f"eq.{OWNER}"
    assert params["revoked_at"] == "is.null"
    body = json.loads(request.content)
    assert isinstance(body.get("revoked_at"), str)
    assert body["revoked_at"]
    assert request.headers["prefer"] == "return=representation"


@async_test
async def test_revoke_document_empty_or_unconfirmed_response():
    rec = Recorder(httpx.Response(204))
    client, http = make_client(rec)
    try:
        assert (
            await client.revoke_document(TOKEN, DOC_ID, owner_id=OWNER)
            is None
        )
    finally:
        await http.aclose()

    rec = Recorder(httpx.Response(200, json=[record_row()]))
    client, http = make_client(rec)
    try:
        with pytest.raises(DocumentRegistryUnavailableError):
            await client.revoke_document(TOKEN, DOC_ID, owner_id=OWNER)
    finally:
        await http.aclose()


# --- Error mapping, sanitization, response limits ---------------------------


@async_test
async def test_http_errors_map_to_sanitized_registry_errors():
    cases = [
        (401, DocumentRegistryUnauthorizedError),
        (403, DocumentRegistryForbiddenError),
        (429, DocumentRegistryUnavailableError),
        (500, DocumentRegistryUnavailableError),
        (503, DocumentRegistryUnavailableError),
        (400, DocumentRegistryError),
    ]
    for status, error_type in cases:
        secret_body = {
            "code": "42501",
            "message": f"raw upstream secret {KEY} token={TOKEN}",
            "hint": "internal",
        }
        client, http = make_client(
            lambda request, s=status, b=secret_body: httpx.Response(
                s, json=b
            )
        )
        try:
            with pytest.raises(error_type) as exc_info:
                await client.get_owned_document(TOKEN, DOC_ID)
        finally:
            await http.aclose()
        assert KEY not in str(exc_info.value)
        assert TOKEN not in str(exc_info.value)
        assert "raw upstream" not in str(exc_info.value)
        assert "42501" not in str(exc_info.value)


@async_test
async def test_transport_timeout_and_invalid_json_are_unavailable():
    def timeout_handler(request):
        raise httpx.ReadTimeout("synthetic", request=request)

    client, http = make_client(timeout_handler)
    try:
        with pytest.raises(DocumentRegistryUnavailableError):
            await client.get_owned_document(TOKEN, DOC_ID)
    finally:
        await http.aclose()

    def connect_handler(request):
        raise httpx.ConnectError("synthetic", request=request)

    client, http = make_client(connect_handler)
    try:
        with pytest.raises(DocumentRegistryUnavailableError):
            await client.get_owned_document(TOKEN, DOC_ID)
    finally:
        await http.aclose()

    client, http = make_client(
        lambda request: httpx.Response(200, content=b"not-json")
    )
    try:
        with pytest.raises(DocumentRegistryUnavailableError):
            await client.get_owned_document(TOKEN, DOC_ID)
    finally:
        await http.aclose()


@async_test
async def test_missing_access_token_is_unauthorized_without_network():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=[])

    client, http = make_client(handler)
    try:
        with pytest.raises(DocumentRegistryUnauthorizedError):
            await client.get_owned_document("", DOC_ID)
    finally:
        await http.aclose()
    assert calls == []


@async_test
async def test_response_cap_rejects_oversized_length_before_reading():
    stream = TrackingStream([b"x"])
    response = httpx.Response(
        200,
        headers={"content-length": "9999"},
        stream=stream,
    )
    client, http = make_client(lambda request: response, max_response_bytes=10)
    try:
        with pytest.raises(DocumentRegistryUnavailableError):
            await client.get_owned_document(TOKEN, DOC_ID)
    finally:
        await http.aclose()
    assert stream.consumed == 0


@async_test
async def test_response_cap_stops_streaming_at_limit():
    stream = TrackingStream([b"x" * 4 for _ in range(10)])
    response = httpx.Response(200, stream=stream)
    client, http = make_client(lambda request: response, max_response_bytes=10)
    try:
        with pytest.raises(DocumentRegistryUnavailableError):
            await client.get_owned_document(TOKEN, DOC_ID)
    finally:
        await http.aclose()
    assert 0 < stream.consumed < 10


@async_test
async def test_malformed_or_ambiguous_rows_fail_closed():
    client, http = make_client(
        lambda request: httpx.Response(
            200, json=[record_row(), record_row(document_id=OTHER_DOC_ID)]
        )
    )
    try:
        with pytest.raises(DocumentRegistryUnavailableError):
            await client.get_owned_document(TOKEN, DOC_ID)
    finally:
        await http.aclose()

    bad_row = record_row()
    bad_row.pop("document_id")
    client, http = make_client(
        lambda request: httpx.Response(200, json=[bad_row])
    )
    try:
        with pytest.raises(DocumentRegistryUnavailableError):
            await client.get_owned_document(TOKEN, DOC_ID)
    finally:
        await http.aclose()


@async_test
async def test_registry_client_passes_limit_to_async_client(monkeypatch):
    captured = {}
    underlying = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=[])
        )
    )

    def fake_create_client(**kwargs):
        captured.update(kwargs)
        return underlying

    monkeypatch.setattr(
        supabase_documents, "create_async_client", fake_create_client
    )
    client = DocumentRegistryClient.from_env(
        {
            "SUPABASE_URL": BASE,
            "SUPABASE_PUBLISHABLE_KEY": KEY,
        },
        max_response_bytes=1234,
    )
    try:
        assert client.config.publishable_key == KEY
    finally:
        await client.aclose()
    assert captured["max_response_bytes"] == 1234
    assert captured["http_client"] is None
