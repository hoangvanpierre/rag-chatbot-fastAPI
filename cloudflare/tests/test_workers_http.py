import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_search import AISearchClient, AISearchConfig  # noqa: E402
from openrouter import OpenRouterClient, OpenRouterConfig  # noqa: E402
from workers_http import (  # noqa: E402
    MAX_RESPONSE_BYTES,
    FetchResponseTooLarge,
    WorkersFetchTransport,
    create_async_client,
    is_worker_runtime,
)


class FakeSignal:
    def __init__(self):
        self.aborted = False


class FakeAbortController:
    def __init__(self):
        self.signal = FakeSignal()

    @classmethod
    def new(cls):
        return cls()

    def abort(self):
        self.signal.aborted = True


class FakeProxy:
    def __init__(self, callback):
        self.callback = callback
        self.destroyed = False

    def __call__(self):
        self.callback()

    def destroy(self):
        self.destroyed = True


class FakeHeaders:
    def __init__(self, pairs):
        self.pairs = list(pairs)

    @classmethod
    def new(cls, pairs):
        return cls(pairs)

    def __iter__(self):
        return iter(self.pairs)


class FakeUint8Array:
    def __init__(self, data):
        self.data = bytes(data)

    @classmethod
    def new(cls, data):
        return cls(data)

    def to_bytes(self):
        return self.data


class FakeRequest:
    def __init__(self, url, **options):
        self.url = str(url)
        self.method = options.get("method")
        self.headers = options.get("headers")
        self.body = options.get("body")
        self.signal = options.get("signal")
        self.redirect = options.get("redirect")

    @classmethod
    def new(cls, url, **options):
        return cls(url, **options)


class FakeArrayBuffer:
    def __init__(self, data):
        self._data = data

    def to_bytes(self):
        return self._data


class FakeResponse:
    def __init__(self, status, headers=None, body=b""):
        self.status = status
        self.headers = FakeHeaders(headers or [])
        self._body = body

    async def arrayBuffer(self):
        return FakeArrayBuffer(self._body)


class FakeReader:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.cancelled = False
        self.released = False

    async def read(self):
        if not self.chunks:
            return SimpleNamespace(done=True, value=None)
        return SimpleNamespace(
            done=False,
            value=FakeUint8Array(self.chunks.pop(0)),
        )

    async def cancel(self):
        self.cancelled = True

    def releaseLock(self):
        self.released = True


class FakeBodyStream:
    def __init__(self, chunks):
        self.reader = FakeReader(chunks)

    def getReader(self):
        return self.reader


class FakeStreamingResponse(FakeResponse):
    def __init__(self, status, chunks, headers=None):
        super().__init__(status, headers=headers, body=b"".join(chunks))
        self.body = FakeBodyStream(chunks)


class FakeJsApi:
    def __init__(self, handler, *, timeout_immediate=False):
        self.handler = handler
        self.requests: list[FakeRequest] = []
        self.timeout_calls: list[tuple[FakeProxy, int]] = []
        self.cleared: list[int] = []
        self.timeout_immediate = timeout_immediate
        self.Headers = FakeHeaders
        self.Request = FakeRequest
        self.Uint8Array = FakeUint8Array
        self.AbortController = FakeAbortController
        self.fetch = self._fetch
        self.to_js = lambda value: value
        self.create_proxy = FakeProxy
        self.setTimeout = self._set_timeout
        self.clearTimeout = self._clear_timeout

    async def _fetch(self, request: FakeRequest):
        self.requests.append(request)
        return await self.handler(request)

    def _set_timeout(self, callback, delay):
        self.timeout_calls.append((callback, delay))
        timer = len(self.timeout_calls)
        if self.timeout_immediate:
            callback()
        return timer

    def _clear_timeout(self, timer):
        self.cleared.append(timer)


def run_transport(
    js_api,
    request,
    *,
    max_response_bytes=8 * 1024 * 1024,
):
    transport = WorkersFetchTransport(
        js_api=js_api,
        max_response_bytes=max_response_bytes,
    )

    async def scenario():
        try:
            return await transport.handle_async_request(request)
        finally:
            await transport.aclose()

    return asyncio.run(scenario())


def json_response(payload, status=200):
    body = json.dumps(payload).encode("utf-8")
    return FakeResponse(
        status,
        [("content-type", "application/json")],
        body,
    )


def test_method_url_and_query_conversion():
    async def handler(request):
        return FakeResponse(200, [("x-test", "yes")], b"ok")

    js = FakeJsApi(handler)
    request = httpx.Request(
        "GET",
        "https://api.example.com/items",
        params={"page": "2", "per_page": "5"},
    )

    response = run_transport(js, request)

    captured = js.requests[0]
    assert captured.method == "GET"
    assert captured.url == (
        "https://api.example.com/items?page=2&per_page=5"
    )
    assert response.status_code == 200
    assert response.content == b"ok"
    assert response.headers["x-test"] == "yes"


def test_fetch_requests_reject_redirects():
    async def handler(request):
        assert request.redirect == "error"
        return FakeResponse(200, body=b"ok")

    js = FakeJsApi(handler)
    response = run_transport(
        js,
        httpx.Request("GET", "https://api.example.com/redirect-test"),
    )

    assert js.requests[0].redirect == "error"
    assert response.content == b"ok"


def test_redirect_rejection_maps_to_connect_error():
    async def handler(request):
        assert request.redirect == "error"
        raise RuntimeError("redirect blocked by fetch")

    transport = WorkersFetchTransport(js_api=FakeJsApi(handler))

    async def scenario():
        with pytest.raises(httpx.ConnectError) as exc_info:
            await transport.handle_async_request(
                httpx.Request(
                    "GET",
                    "https://api.example.com/redirected",
                )
            )
        await transport.aclose()
        return exc_info.value

    error = asyncio.run(scenario())
    assert "redirect blocked by fetch" not in str(error)


def test_authorization_and_content_type_are_preserved():
    async def handler(request):
        return FakeResponse(200, body=b"")

    js = FakeJsApi(handler)
    request = httpx.Request(
        "POST",
        "https://api.example.com/upload",
        headers={
            "Authorization": "Bearer top-secret",
            "Content-Type": "multipart/form-data; boundary=abc123",
            "X-Custom": "value",
        },
        content=b"body",
    )

    run_transport(js, request)
    pairs = js.requests[0].headers.pairs
    headers = {name.lower(): value for name, value in pairs}

    assert headers["authorization"] == "Bearer top-secret"
    assert headers["content-type"] == (
        "multipart/form-data; boundary=abc123"
    )
    assert headers["x-custom"] == "value"
    assert "host" not in headers
    assert "content-length" not in headers
    assert "connection" not in headers
    assert "transfer-encoding" not in headers
    assert "accept-encoding" not in headers


def test_binary_multipart_body_is_preserved():
    body = b"--abc123\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n\x00\x01\xff\r\n--abc123--\r\n"

    async def handler(request):
        return FakeResponse(200, body=b"")

    js = FakeJsApi(handler)
    request = httpx.Request(
        "POST",
        "https://api.example.com/items",
        headers={"Content-Type": "multipart/form-data; boundary=abc123"},
        content=body,
    )

    run_transport(js, request)

    captured = js.requests[0]
    assert captured.headers.pairs[0][1] == (
        "multipart/form-data; boundary=abc123"
    )
    assert captured.body.data == body


def test_unread_multipart_request_body_is_materialized_and_preserved():
    metadata = "tai-lieu-thu-nghiem"
    pdf_payload = (
        b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n"
        b"\x00\x01\xff\xfe\n"
    )

    async def handler(request):
        return FakeResponse(
            200,
            [("content-type", "application/json")],
            b'{"ok":true}',
        )

    js = FakeJsApi(handler)
    request = httpx.Request(
        "POST",
        "https://api.example.com/upload",
        data={"document_name": metadata},
        files={"file": ("report.pdf", pdf_payload, "application/pdf")},
    )
    content_type = request.headers["content-type"]
    assert content_type.startswith("multipart/form-data; boundary=")
    boundary = (
        content_type.split("boundary=", 1)[1].strip().strip('"')
    )
    with pytest.raises(httpx.RequestNotRead):
        _ = request.content

    response = run_transport(js, request)

    assert response.status_code == 200
    captured = js.requests[0]
    headers = {name.lower(): value for name, value in captured.headers.pairs}
    assert headers["content-type"] == content_type

    body = captured.body.data
    assert f"--{boundary}".encode("ascii") in body
    assert f"--{boundary}--".encode("ascii") in body
    assert b'name="document_name"' in body
    assert metadata.encode("utf-8") in body
    assert b'name="file"' in body
    assert b'filename="report.pdf"' in body
    assert b"application/pdf" in body
    assert pdf_payload in body


def test_binary_response_body_is_converted():
    async def handler(request):
        return FakeResponse(
            200,
            [("content-type", "application/octet-stream")],
            b"\x00\x01\xfe\xff",
        )

    response = run_transport(
        FakeJsApi(handler),
        httpx.Request("GET", "https://api.example.com/binary"),
    )

    assert response.content == b"\x00\x01\xfe\xff"
    assert response.headers["content-type"] == (
        "application/octet-stream"
    )


def test_empty_response_and_status_headers_are_preserved():
    async def handler(request):
        return FakeResponse(
            204, [("x-request-id", "req-1")], b""
        )

    response = run_transport(
        FakeJsApi(handler),
        httpx.Request("GET", "https://api.example.com/empty"),
    )

    assert response.status_code == 204
    assert response.content == b""
    assert response.headers["x-request-id"] == "req-1"


@pytest.mark.parametrize("status", [400, 404, 500, 503])
def test_http_error_statuses_are_propagated(status):
    async def handler(request):
        return FakeResponse(
            status,
            [("content-type", "application/json")],
            b'{"error":"upstream"}',
        )

    response = run_transport(
        FakeJsApi(handler),
        httpx.Request("GET", "https://api.example.com/error"),
    )

    assert response.status_code == status
    assert response.content == b'{"error":"upstream"}'


def test_fetch_rejection_maps_to_connect_error():
    async def handler(request):
        raise RuntimeError("network down")

    transport = WorkersFetchTransport(js_api=FakeJsApi(handler))
    request = httpx.Request("GET", "https://api.example.com/fail")

    async def scenario():
        with pytest.raises(httpx.ConnectError):
            await transport.handle_async_request(request)
        await transport.aclose()

    asyncio.run(scenario())


def test_timeout_aborts_and_maps_to_read_timeout():
    async def handler(request):
        raise RuntimeError("aborted")

    js = FakeJsApi(handler, timeout_immediate=True)
    transport = WorkersFetchTransport(js_api=js)
    request = httpx.Request(
        "GET",
        "https://api.example.com/slow",
        extensions={"timeout": {"read": 2.5}},
    )

    async def scenario():
        with pytest.raises(httpx.ReadTimeout):
            await transport.handle_async_request(request)
        await transport.aclose()

    asyncio.run(scenario())
    assert js.timeout_calls[0][1] == 2500
    assert js.cleared


def test_response_body_cap_is_enforced():
    async def handler(request):
        return FakeResponse(200, [], b"12345")

    transport = WorkersFetchTransport(
        js_api=FakeJsApi(handler),
        max_response_bytes=4,
    )

    async def scenario():
        with pytest.raises(FetchResponseTooLarge):
            await transport.handle_async_request(
                httpx.Request(
                    "GET", "https://api.example.com/large"
                )
            )
        await transport.aclose()

    asyncio.run(scenario())


def test_streaming_response_body_is_read_and_released():
    holder = {}

    async def handler(request):
        holder["response"] = FakeStreamingResponse(
            200, [b"ab", b"cd"]
        )
        return holder["response"]

    response = run_transport(
        FakeJsApi(handler),
        httpx.Request("GET", "https://api.example.com/stream"),
        max_response_bytes=4,
    )

    assert response.content == b"abcd"
    assert holder["response"].body.reader.released is True


def test_streaming_response_cap_cancels_reader():
    holder = {}

    async def handler(request):
        holder["response"] = FakeStreamingResponse(
            200, [b"12", b"345"]
        )
        return holder["response"]

    transport = WorkersFetchTransport(
        js_api=FakeJsApi(handler),
        max_response_bytes=4,
    )

    async def scenario():
        with pytest.raises(FetchResponseTooLarge):
            await transport.handle_async_request(
                httpx.Request(
                    "GET", "https://api.example.com/stream-large"
                )
            )
        await transport.aclose()

    asyncio.run(scenario())
    assert holder["response"].body.reader.cancelled is True


def test_transport_close_is_safe():
    async def handler(request):
        return FakeResponse(200, body=b"")

    transport = WorkersFetchTransport(js_api=FakeJsApi(handler))

    async def scenario():
        await transport.aclose()
        await transport.aclose()
        assert transport.is_closed is True
        with pytest.raises(httpx.TransportError):
            await transport.handle_async_request(
                httpx.Request(
                    "GET", "https://api.example.com/after-close"
                )
            )

    asyncio.run(scenario())


def test_injected_client_is_preserved():
    injected = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"ok": True})
        )
    )

    result = create_async_client(http_client=injected)
    assert result is injected

    async def close():
        await injected.aclose()

    asyncio.run(close())


def test_normal_cpython_uses_standard_httpx_transport():
    client = create_async_client(timeout=1.0)
    assert isinstance(client._transport, httpx.AsyncHTTPTransport)

    async def close():
        await client.aclose()

    asyncio.run(close())


def test_worker_runtime_selects_fetch_transport(monkeypatch):
    marker_transport = httpx.MockTransport(
        lambda request: httpx.Response(200)
    )
    captured = {}

    def fake_transport(**kwargs):
        captured.update(kwargs)
        return marker_transport

    monkeypatch.setattr(
        sys.modules["workers_http"], "is_worker_runtime", lambda: True
    )
    monkeypatch.setattr(
        sys.modules["workers_http"],
        "WorkersFetchTransport",
        fake_transport,
    )

    client = create_async_client()
    assert client._transport is marker_transport
    assert captured["max_response_bytes"] == MAX_RESPONSE_BYTES

    async def close():
        await client.aclose()

    asyncio.run(close())


def test_worker_runtime_passes_custom_response_cap(monkeypatch):
    marker_transport = httpx.MockTransport(
        lambda request: httpx.Response(200)
    )
    captured = {}

    def fake_transport(**kwargs):
        captured.update(kwargs)
        return marker_transport

    monkeypatch.setattr(
        sys.modules["workers_http"], "is_worker_runtime", lambda: True
    )
    monkeypatch.setattr(
        sys.modules["workers_http"],
        "WorkersFetchTransport",
        fake_transport,
    )

    client = create_async_client(max_response_bytes=4096)
    assert client._transport is marker_transport
    assert captured == {"max_response_bytes": 4096}

    async def close():
        await client.aclose()

    asyncio.run(close())


def test_ai_search_get_items_regression():
    async def handler(request):
        assert request.method == "GET"
        assert "page=1" in request.url
        assert "per_page=2" in request.url
        assert "source=builtin" in request.url
        pairs = dict(request.headers.pairs)
        assert pairs["authorization"] == "Bearer search-token"
        return json_response(
            {
                "success": True,
                "result": [
                    {
                        "id": "item-1",
                        "key": "doc-1-report.pdf",
                        "status": "completed",
                        "chunks_count": 3,
                        "metadata": {
                            "document_id": "doc-1",
                            "document_name": "report.pdf",
                        },
                    }
                ],
                "result_info": {
                    "page": 1,
                    "per_page": 2,
                    "total_count": 1,
                    "count": 1,
                },
            }
        )

    js = FakeJsApi(handler)
    http = httpx.AsyncClient(
        transport=WorkersFetchTransport(js_api=js)
    )
    config = AISearchConfig(
        account_id="acct",
        api_token="search-token",
        instance="instance",
        base_url="https://api.cloudflare.test/client/v4",
    )
    client = AISearchClient(config, http_client=http)

    async def scenario():
        try:
            return await client.list_items(page=1, per_page=2)
        finally:
            await http.aclose()

    page = asyncio.run(scenario())
    assert page.total_count == 1
    assert page.items[0].document_id == "doc-1"


def test_ai_search_post_search_regression():
    async def handler(request):
        assert request.method == "POST"
        assert request.url == (
            "https://api.cloudflare.test/client/v4/accounts/acct/"
            "ai-search/namespaces/default/instances/instance/search"
        )
        body = json.loads(request.body.data.decode("utf-8"))
        assert body["ai_search_options"]["retrieval"]["filters"] == {
            "document_id": "doc-1"
        }
        return json_response(
            {
                "success": True,
                "result": {
                    "chunks": [
                        {
                            "id": "chunk-1",
                            "text": "relevant text",
                            "score": 0.9,
                            "item": {
                                "key": "doc-1-report.pdf",
                                "metadata": {
                                    "document_id": "doc-1",
                                    "document_name": "report.pdf",
                                },
                            },
                        }
                    ]
                },
            }
        )

    js = FakeJsApi(handler)
    http = httpx.AsyncClient(
        transport=WorkersFetchTransport(js_api=js)
    )
    config = AISearchConfig(
        account_id="acct",
        api_token="search-token",
        instance="instance",
        base_url="https://api.cloudflare.test/client/v4",
    )
    client = AISearchClient(config, http_client=http)

    async def scenario():
        try:
            return await client.search_chunks("question", "doc-1")
        finally:
            await http.aclose()

    chunks = asyncio.run(scenario())
    assert chunks[0].text == "relevant text"


def test_openrouter_post_regression():
    async def handler(request):
        assert request.method == "POST"
        assert request.url == (
            "https://openrouter.ai/api/v1/chat/completions"
        )
        body = json.loads(request.body.data.decode("utf-8"))
        assert body["stream"] is False
        assert body["reasoning"] == {"effort": "none"}
        return json_response(
            {
                "model": "provider/actual:free",
                "choices": [
                    {
                        "message": {"content": "answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                },
            }
        )

    js = FakeJsApi(handler)
    http = httpx.AsyncClient(
        transport=WorkersFetchTransport(js_api=js)
    )
    config = OpenRouterConfig(
        api_key="openrouter-token",
        model="openrouter/free",
    )
    client = OpenRouterClient(config, http_client=http)

    async def scenario():
        try:
            return await client.complete(
                [{"role": "user", "content": "question"}]
            )
        finally:
            await http.aclose()

    result = asyncio.run(scenario())
    assert result.answer == "answer"
    assert result.model == "provider/actual:free"
    assert result.usage["total_tokens"] == 5


def test_runtime_detection_helper_is_explicit():
    assert is_worker_runtime() is (sys.platform == "emscripten")
