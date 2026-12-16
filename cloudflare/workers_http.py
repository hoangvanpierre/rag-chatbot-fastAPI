"""HTTPX transport backed by the JavaScript Fetch API in Python Workers.

Pyodide's Python SSL implementation is not available in Cloudflare Workers.
This transport avoids Python sockets/TLS entirely and delegates outbound HTTPS
to the runtime's native `fetch`.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import httpx

DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_RESPONSE_BYTES = 8 * 1024 * 1024

# Fetch manages these itself; some are forbidden request headers.
_FORBIDDEN_REQUEST_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "connection",
        "transfer-encoding",
        "accept-encoding",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "upgrade",
    }
)


def is_worker_runtime() -> bool:
    """Reliable Pyodide/Workers check: CPython on Windows is not emscripten."""
    return sys.platform == "emscripten"


def _load_js_api() -> Any:
    """Load the JS Fetch primitives only inside the Workers Pyodide runtime."""
    from js import (  # type: ignore[import-not-found]
        AbortController,
        Headers,
        Request,
        Uint8Array,
        clearTimeout,
        fetch,
        setTimeout,
    )
    from pyodide.ffi import create_proxy, to_js  # type: ignore[import-not-found]

    return SimpleNamespace(
        AbortController=AbortController,
        Headers=Headers,
        Request=Request,
        Uint8Array=Uint8Array,
        clearTimeout=clearTimeout,
        fetch=fetch,
        setTimeout=setTimeout,
        create_proxy=create_proxy,
        to_js=to_js,
    )


class FetchResponseTooLarge(httpx.HTTPError):
    """Response body vượt quá giới hạn bộ nhớ của transport."""


class WorkersFetchTransport(httpx.AsyncBaseTransport):
    """Async HTTPX transport that uses the Workers native Fetch API.

    `js_api` is injectable for tests; production uses the real JS globals.
    """

    def __init__(
        self,
        *,
        js_api: Any | None = None,
        timeout: float | None = None,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        self._js = js_api or _load_js_api()
        self._default_timeout = timeout
        self.max_response_bytes = max_response_bytes
        self._closed = False

    @property
    def is_closed(self) -> bool:
        return self._closed

    async def __aenter__(self) -> "WorkersFetchTransport":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self._closed = True

    def _request_timeout(self, request: httpx.Request) -> float | None:
        extensions = request.extensions.get("timeout") or {}
        values = [
            float(value)
            for key in ("connect", "read", "write", "pool")
            if isinstance((value := extensions.get(key)), (int, float))
            and value > 0
        ]
        if values:
            return max(values)
        return self._default_timeout

    def _request_headers(self, request: httpx.Request):
        pairs = [
            (name, value)
            for name, value in request.headers.multi_items()
            if name.lower() not in _FORBIDDEN_REQUEST_HEADERS
        ]
        return self._js.Headers.new(pairs)

    async def _request_body(self, request: httpx.Request):
        try:
            content = request.content
        except httpx.RequestNotRead:
            # Multipart/file uploads keep an unconsumed async stream until
            # explicitly read; materialize it before handing bytes to Fetch.
            await request.aread()
            content = request.content
        if not content:
            return None
        # to_js copies buffer-protocol data into a JS TypedArray; Uint8Array
        # makes the binary body type explicit for Fetch.
        return self._js.Uint8Array.new(self._js.to_js(content))

    async def _prepare_request(self, request: httpx.Request):
        timeout = self._request_timeout(request)
        controller = None
        timer = None
        callback = None

        options: dict[str, Any] = {
            "method": request.method,
            "headers": self._request_headers(request),
            # Never follow upstream redirects; they could forward the request
            # (including Authorization) to an unexpected destination.
            "redirect": "error",
        }
        body = await self._request_body(request)
        if body is not None:
            options["body"] = body

        try:
            if timeout is not None and timeout > 0:
                controller = self._js.AbortController.new()
                options["signal"] = controller.signal
                # Keep the PyProxy alive until the timer is cleared/fires.
                callback = self._js.create_proxy(
                    lambda: controller.abort()
                )
                timer = self._js.setTimeout(
                    callback, max(1, int(timeout * 1000))
                )

            js_request = self._js.Request.new(
                str(request.url), **options
            )
        except Exception:
            self._cleanup_timer(timer, callback)
            raise

        return js_request, controller, timer, callback

    def _cleanup_timer(self, timer, callback) -> None:
        if timer is not None:
            try:
                self._js.clearTimeout(timer)
            except Exception:
                pass
        if callback is not None:
            try:
                callback.destroy()
            except Exception:
                pass

    async def _read_response_body(self, js_response: Any) -> bytes:
        """Read at most max_response_bytes; prefer streaming over arrayBuffer."""
        body_stream = getattr(js_response, "body", None)
        if body_stream is not None and hasattr(body_stream, "getReader"):
            reader = body_stream.getReader()
            chunks = bytearray()
            try:
                while True:
                    result = await reader.read()
                    if result.done:
                        break
                    value = result.value
                    data = (
                        value.to_bytes()
                        if hasattr(value, "to_bytes")
                        else bytes(value)
                    )
                    if len(chunks) + len(data) > self.max_response_bytes:
                        cancel = getattr(reader, "cancel", None)
                        if cancel is not None:
                            await cancel()
                        raise FetchResponseTooLarge(
                            "Fetch response body quá lớn."
                        )
                    chunks.extend(data)
            finally:
                release = getattr(reader, "releaseLock", None)
                if release is not None:
                    try:
                        release()
                    except Exception:
                        pass
            return bytes(chunks)

        # Fallback for environments/fakes without a ReadableStream.
        buffer = await js_response.arrayBuffer()
        body = bytes(buffer.to_bytes())
        if len(body) > self.max_response_bytes:
            raise FetchResponseTooLarge(
                "Fetch response body quá lớn."
            )
        return body

    async def _to_httpx_response(
        self,
        js_response: Any,
        request: httpx.Request,
    ) -> httpx.Response:
        status = int(js_response.status)

        headers: list[tuple[str, str]] = []
        try:
            for name, value in js_response.headers:
                headers.append((str(name), str(value)))
        except TypeError:
            def collect(value, name, _headers) -> None:
                headers.append((str(name), str(value)))

            js_response.headers.forEach(collect)

        for name, value in headers:
            if name.lower() == "content-length":
                try:
                    if int(value) > self.max_response_bytes:
                        raise FetchResponseTooLarge(
                            "Fetch response body quá lớn."
                        )
                except ValueError:
                    pass

        body = await self._read_response_body(js_response)
        return httpx.Response(
            status_code=status,
            headers=headers,
            content=body,
            request=request,
        )

    async def handle_async_request(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        if self._closed:
            raise httpx.TransportError("Fetch transport đã đóng.")

        js_request, controller, timer, callback = await self._prepare_request(
            request
        )
        try:
            try:
                js_response = await self._js.fetch(js_request)
                return await self._to_httpx_response(js_response, request)
            except httpx.HTTPError:
                raise
            except Exception as exc:
                if controller is not None and controller.signal.aborted:
                    raise httpx.ReadTimeout(
                        "Fetch request bị hủy do timeout."
                    ) from exc
                raise httpx.ConnectError(
                    "Fetch request thất bại."
                ) from exc
        finally:
            self._cleanup_timer(timer, callback)


def create_async_client(
    *,
    http_client: httpx.AsyncClient | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
    **kwargs: Any,
) -> httpx.AsyncClient:
    """Build an AsyncClient, preserving an injected client/transport.

    - Workers Pyodide: native Fetch transport.
    - Normal CPython: standard HTTPX transport.
    - Tests: a supplied `http_client` is returned unchanged.

    `max_response_bytes` is enforced by the Workers Fetch transport while the
    body is streamed, before it is buffered in memory.
    """
    if http_client is not None:
        return http_client

    client_timeout = httpx.Timeout(timeout)
    if is_worker_runtime():
        return httpx.AsyncClient(
            transport=WorkersFetchTransport(
                max_response_bytes=max_response_bytes
            ),
            timeout=client_timeout,
            **kwargs,
        )
    return httpx.AsyncClient(timeout=client_timeout, **kwargs)


# Convenience alias for callers that prefer this name.
create_http_client = create_async_client
