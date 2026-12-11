"""Isolated tests for the PostgREST client and RLS test orchestration."""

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

from postgrest_client import (  # noqa: E402
    PostgRESTClient,
    PostgRESTTransportError,
    RestResponse,
)

# Stub Workers SDK before importing the Worker.
if "workers" not in sys.modules:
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

import poc_rls_worker as worker  # noqa: E402

BASE = "https://poc.supabase.co"
KEY = "sb_publishable_test_public_key_1234567890"
TOKEN = "synthetic-access-token"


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


def make_client(handler):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return PostgRESTClient(base_url=BASE, apikey=KEY, http_client=http), http


def json_response(status: int, payload: Any, headers=None):
    return httpx.Response(
        status,
        json=payload,
        headers=headers or {"content-type": "application/json"},
    )


@async_test
async def test_select_builds_tenant_headers_and_filters() -> None:
    rec = Recorder(json_response(200, [{"id": "row-1"}]))
    client, http = make_client(rec)
    try:
        result = await client.select(
            "poc_rls_items",
            access_token=TOKEN,
            columns="id,label",
            filters={"id": "eq.row-1"},
        )
    finally:
        await http.aclose()

    assert result.ok
    assert result.rows == [{"id": "row-1"}]
    assert rec.request.headers["apikey"] == KEY
    assert rec.request.headers["authorization"] == f"Bearer {TOKEN}"
    assert rec.request.url.path == "/rest/v1/poc_rls_items"
    assert "select=id%2Clabel" in str(rec.request.url)
    assert "id=eq.row-1" in str(rec.request.url)


@async_test
async def test_insert_update_delete_use_expected_verbs_and_prefer() -> None:
    rec = Recorder(json_response(201, [{"id": "row-1"}]))
    client, http = make_client(rec)
    try:
        inserted = await client.insert(
            "poc_rls_items",
            access_token=TOKEN,
            row={"owner_id": "owner-1", "label": "x"},
        )
    finally:
        await http.aclose()
    assert inserted.ok
    assert rec.request.method == "POST"
    assert rec.request.headers["prefer"] == "return=representation"
    assert b"owner-1" in rec.request.content

    rec = Recorder(httpx.Response(204))
    client, http = make_client(rec)
    try:
        updated = await client.update(
            "poc_rls_items",
            access_token=TOKEN,
            filters={"id": "eq.row-1"},
            changes={"label": "changed"},
        )
    finally:
        await http.aclose()
    assert updated.ok and updated.payload is None
    assert rec.request.method == "PATCH"

    rec = Recorder(httpx.Response(204))
    client, http = make_client(rec)
    try:
        deleted = await client.delete(
            "poc_rls_items",
            access_token=TOKEN,
            filters={"id": "eq.row-1"},
        )
    finally:
        await http.aclose()
    assert deleted.ok
    assert rec.request.method == "DELETE"


@async_test
async def test_rls_error_body_is_preserved_safely() -> None:
    rec = Recorder(
        json_response(
            403,
            {
                "code": "42501",
                "message": "new row violates row-level security policy",
                "details": None,
                "hint": None,
            },
        )
    )
    client, http = make_client(rec)
    try:
        result = await client.insert(
            "poc_rls_items",
            access_token=TOKEN,
            row={"owner_id": "other-user"},
        )
    finally:
        await http.aclose()
    assert result.ok is False
    assert result.status == 403
    assert result.error and result.error["code"] == "42501"


@async_test
async def test_timeout_and_network_failures_map_to_transport_error() -> None:
    def timeout_handler(request):
        raise httpx.ReadTimeout("synthetic", request=request)

    client, http = make_client(timeout_handler)
    try:
        with pytest.raises(PostgRESTTransportError) as exc_info:
            await client.select("poc_rls_items", access_token=TOKEN)
    finally:
        await http.aclose()
    assert exc_info.value.kind == "timeout"

    def network_handler(request):
        raise httpx.ConnectError("synthetic", request=request)

    client, http = make_client(network_handler)
    try:
        with pytest.raises(PostgRESTTransportError) as exc_info:
            await client.select("poc_rls_items", access_token=TOKEN)
    finally:
        await http.aclose()
    assert exc_info.value.kind == "transport"


@async_test
async def test_malformed_json_is_kept_as_empty_payload() -> None:
    rec = Recorder(
        httpx.Response(
            200,
            content=b"not-json",
            headers={"content-type": "application/json"},
        )
    )
    client, http = make_client(rec)
    try:
        result = await client.select("poc_rls_items", access_token=TOKEN)
    finally:
        await http.aclose()
    assert result.status == 200
    assert result.payload is None
    assert result.rows == []


# --- Worker orchestration with a deterministic fake PostgREST ---------------


def rest(
    status: int,
    payload: Any = None,
    content_range: str | None = None,
) -> RestResponse:
    return RestResponse(
        status=status,
        payload=payload,
        content_type="application/json",
        content_range=content_range,
        body_bytes=0,
        elapsed_ms=1.0,
    )


class FakeHTTP:
    async def aclose(self):
        return None


class FakeRest:
    def __init__(self):
        self.calls: list[str] = []
        self.rows: dict[str, dict[str, Any]] = {}
        self.tokens = {"token-a": "user-a", "token-b": "user-b"}

    async def insert(self, table, *, access_token, row):
        self.calls.append("insert")
        if row["label"].startswith("forged"):
            return rest(403, {"code": "42501", "message": "rls"})
        row_id = "a-row" if access_token == "token-a" else "b-row"
        stored = {**row, "id": row_id}
        self.rows[row_id] = stored
        return rest(201, [stored])

    async def select(self, table, *, access_token, columns="*", filters=None):
        self.calls.append("select")
        filters = filters or {}
        if (filters.get("label") or "").startswith("eq.forged"):
            return rest(200, [])
        target = filters.get("id")
        if not target:
            return rest(200, [])
        row_id = target.removeprefix("eq.")
        row = self.rows.get(row_id)
        if not row or row.get("owner_id") != self.tokens.get(access_token):
            return rest(200, [])
        return rest(200, [row])

    async def update(self, table, *, access_token, filters, changes):
        self.calls.append("update")
        row_id = (filters.get("id") or "").removeprefix("eq.")
        row = self.rows.get(row_id)
        if row and row.get("owner_id") == self.tokens.get(access_token):
            row.update(changes)
        return rest(204)

    async def delete(self, table, *, access_token, filters):
        self.calls.append("delete")
        row_id = (filters.get("id") or "").removeprefix("eq.")
        row = self.rows.get(row_id)
        if row and row.get("owner_id") == self.tokens.get(access_token):
            self.rows.pop(row_id, None)
        return rest(204)


@async_test
async def test_run_tests_checks_all_tenant_assertions(monkeypatch) -> None:
    fake = FakeRest()
    monkeypatch.setattr(
        worker,
        "_clients",
        lambda apikey: (None, fake, FakeHTTP()),
    )
    worker._SESSIONS.clear()
    worker._SESSIONS.update(
        {
            "a": {"access_token": "token-a", "refresh_token": "r-a", "user_id": "user-a"},
            "b": {"access_token": "token-b", "refresh_token": "r-b", "user_id": "user-b"},
        }
    )
    try:
        result = await worker._run_tests(KEY)
    finally:
        worker._SESSIONS.clear()

    assert result["ok"] is True
    assert all(result["checks"].values())
    assert "forged_owner_insert_rejected" in result["checks"]
    serialized = json.dumps(result)
    assert "token-a" not in serialized
    assert "token-b" not in serialized
