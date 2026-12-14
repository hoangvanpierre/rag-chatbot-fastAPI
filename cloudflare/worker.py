"""Cloudflare Python Worker dùng FastAPI.

Worker này phục vụ static assets và toàn bộ luồng RAG: upload/list/search qua
Cloudflare AI Search và sinh câu trả lời qua OpenRouter. Logic gọi dịch vụ nằm
trong các adapter `ai_search.py` / `openrouter.py`; Worker chỉ kiểm tra request
và ánh xạ lỗi sang HTTP an toàn.
"""

import time

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, field_validator
from workers import asgi

from ai_search import (
    MAX_PDF_SIZE,
    AISearchClient,
    AISearchConfig,
    AISearchConfigError,
    AISearchError,
    PDFValidationError,
    UploadedItem,
    validate_pdf,
)
from openrouter import (
    NO_INFORMATION_ANSWER,
    OpenRouterClient,
    OpenRouterConfigError,
    OpenRouterError,
    OpenRouterTimeoutError,
    OpenRouterUnavailableError,
    build_rag_messages,
)
from supabase_auth import (
    AuthConfigError,
    AuthUnavailableError,
    InvalidTokenError,
    authenticate_request,
)

app = FastAPI(title="RAG Chatbot Cloudflare Prototype", debug=False)

# Giới hạn toàn bộ HTTP body của upload, đủ cho PDF 4 MiB + multipart overhead.
MAX_REQUEST_BODY_SIZE = MAX_PDF_SIZE + 64 * 1024
# JSON request nhỏ; 32 KiB đủ cho question tối đa 4.000 ký tự và metadata.
MAX_JSON_BODY_SIZE = 32 * 1024

# Các header cần giữ lại khi proxy file tĩnh từ binding ASSETS.
_PASSED_HEADERS = ("content-type", "cache-control", "etag", "last-modified")

# Các route POST nhận JSON; các route khác dùng multipart hoặc không có body.
_JSON_POST_PATHS = frozenset({"/ask", "/api/search"})

SECURITY_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "strict-origin-when-cross-origin"),
    (
        "Permissions-Policy",
        "accelerometer=(), camera=(), geolocation=(), gyroscope=(), "
        "magnetometer=(), microphone=(), payment=(), usb=()",
    ),
)


def _header_value(scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


class SecurityHeadersMiddleware:
    """Gắn security headers cho mọi HTTP response, kể cả lỗi và static."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {name.lower() for name, _ in headers}
                for name, value in SECURITY_HEADERS:
                    key = name.lower().encode()
                    if key not in existing:
                        headers.append((key, value.encode()))
                        existing.add(key)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


class JSONContentTypeMiddleware:
    """Yêu cầu Content-Type JSON cho các POST JSON của ứng dụng."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        is_json_post = (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and (scope.get("path") or "").rstrip("/") in _JSON_POST_PATHS
        )
        if is_json_post:
            content_type = _header_value(scope, b"content-type") or ""
            media_type = content_type.split(";", 1)[0].strip().lower()
            if not (
                media_type == "application/json"
                or media_type.endswith("+json")
            ):
                response = JSONResponse(
                    status_code=415,
                    content={
                        "detail": "Content-Type phải là application/json."
                    },
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


class OriginCheckMiddleware:
    """Chặn POST cross-origin từ trình duyệt; không thêm CORS.

    Request không có Origin (CLI, server-to-server, test) được đi tiếp.
    Request có Origin phải trùng scheme + host của chính Worker.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") == "http" and scope.get("method") == "POST":
            origin = _header_value(scope, b"origin")
            if origin is not None:
                host = _header_value(scope, b"host") or ""
                scheme = scope.get("scheme") or "https"
                expected = f"{scheme}://{host}".strip().rstrip("/").lower()
                actual = origin.strip().rstrip("/").lower()
                if actual != expected:
                    response = JSONResponse(
                        status_code=403,
                        content={
                            "detail": "Yêu cầu cross-origin bị từ chối."
                        },
                    )
                    await response(scope, receive, send)
                    return

        await self.app(scope, receive, send)


class BodyLimitMiddleware:
    """Đếm và giới hạn body thực tế trước khi FastAPI parse request.

    Áp dụng cho danh sách path POST cụ thể. Đếm byte thực tế nên vẫn an toàn
    khi Content-Length bị thiếu hoặc khai báo thấp hơn body thật.
    """

    def __init__(
        self,
        app,
        max_body_size: int,
        paths: tuple[str, ...],
        detail: str,
    ) -> None:
        self.app = app
        self.max_body_size = max_body_size
        self.paths = frozenset(path.rstrip("/") or "/" for path in paths)
        self.detail = detail

    async def __call__(self, scope, receive, send) -> None:
        if not self._matches(scope):
            await self.app(scope, receive, send)
            return

        declared = self._declared_content_length(scope)
        if declared is not None and declared > self.max_body_size:
            await self._send_413(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_body_size:
                await self._send_413(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {
                    "type": "http.request",
                    "body": bytes(body),
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, replay, send)

    def _matches(self, scope) -> bool:
        return (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and (scope.get("path") or "").rstrip("/") in self.paths
        )

    @staticmethod
    def _declared_content_length(scope) -> int | None:
        lengths: list[int] = []
        for name, value in scope.get("headers", []):
            if name.lower() != b"content-length":
                continue
            try:
                length = int(value)
            except (TypeError, ValueError):
                continue
            if length >= 0:
                lengths.append(length)
        return max(lengths) if lengths else None

    async def _send_413(self, scope, receive, send) -> None:
        response = JSONResponse(
            status_code=413,
            content={"detail": self.detail},
        )
        await response(scope, receive, send)


class UploadBodyLimitMiddleware(BodyLimitMiddleware):
    """Giới hạn multipart upload của POST /upload-pdf."""

    def __init__(self, app, max_body_size: int, path: str = "/upload-pdf") -> None:
        self.path = path.rstrip("/") or "/"
        super().__init__(
            app,
            max_body_size,
            (path,),
            (
                "Request body quá lớn "
                "(tối đa khoảng 4 MB, gồm multipart overhead)"
            ),
        )


class JSONBodyLimitMiddleware(BodyLimitMiddleware):
    """Giới hạn 32 KiB cho các POST JSON trước khi parse."""

    def __init__(
        self,
        app,
        max_body_size: int = MAX_JSON_BODY_SIZE,
        paths: tuple[str, ...] = tuple(_JSON_POST_PATHS),
    ) -> None:
        super().__init__(
            app,
            max_body_size,
            paths,
            "Request body JSON quá lớn (tối đa 32 KB).",
        )


app.add_middleware(
    UploadBodyLimitMiddleware,
    max_body_size=MAX_REQUEST_BODY_SIZE,
    path="/upload-pdf",
)
app.add_middleware(
    JSONBodyLimitMiddleware,
    max_body_size=MAX_JSON_BODY_SIZE,
    paths=tuple(_JSON_POST_PATHS),
)
app.add_middleware(JSONContentTypeMiddleware)
app.add_middleware(OriginCheckMiddleware)
# Thêm cuối để security headers bọc cả response của các middleware phía trên.
app.add_middleware(SecurityHeadersMiddleware)


def _worker_env(request: Request):
    """Lấy binding/secrets từ scope; asgi.entrypoint đặt env vào scope."""
    env = request.scope.get("env")
    if env is None:
        raise HTTPException(
            status_code=503,
            detail="Worker environment không khả dụng.",
        )
    return env


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Không trả traceback/chi tiết nội bộ hoặc secret ra client."""
    return JSONResponse(
        status_code=500,
        content={"detail": "Lỗi máy chủ nội bộ."},
        headers=dict(SECURITY_HEADERS),
    )


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_id: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)

    @field_validator("question", "document_id")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("không được để trống")
        return text


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_id: str = Field(min_length=1)
    document_name: str | None = None  # legacy field; document_id quyết định

    @field_validator("question", "document_id")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("không được để trống")
        return text


def _select_ready_document(listing: object, document_id: str) -> dict:
    """Tìm document và bảo đảm đã completed/searchable trước khi retrieval."""
    raw_documents = (
        listing.get("documents") if isinstance(listing, dict) else []
    )
    documents = raw_documents if isinstance(raw_documents, list) else []

    document = next(
        (
            doc
            for doc in documents
            if isinstance(doc, dict)
            and doc.get("document_id") == document_id
        ),
        None,
    )
    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Không tìm thấy tài liệu với document_id đã cung cấp.",
        )

    status = str(document.get("status") or "")
    if status != "completed" or document.get("searchable") is not True:
        raise HTTPException(
            status_code=409,
            detail=(
                "Tài liệu chưa sẵn sàng để tìm kiếm "
                f"(trạng thái: {status or 'không xác định'})."
            ),
        )
    return document


def _empty_usage() -> dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def _upload_message(item: UploadedItem) -> str:
    """Thông báo trung thực về trạng thái index, không hứa hẹn quá mức."""
    if item.status == "completed" and item.retrieval_ready:
        return f"Đã xử lý {item.document_name}."
    if item.status in {"queued", "running"}:
        return (
            f"Đã tải lên {item.document_name}; "
            "tài liệu đang được xử lý."
        )
    if item.status == "completed" and not item.document_id_filterable:
        return (
            f"Đã tải lên {item.document_name} nhưng document_id "
            "chưa thể dùng để tìm kiếm."
        )
    if item.status in {"error", "skipped", "outdated"}:
        return (
            f"Đã tải lên {item.document_name}; "
            f"trạng thái xử lý: {item.status}."
        )
    return f"Đã tải lên {item.document_name}."


@app.get("/api/health")
async def health():
    """Xác nhận Worker và ASGI adapter đang chạy."""
    return {
        "status": "ok",
        "service": "rag-chatbot-cloudflare",
        "runtime": "cloudflare-python-worker",
    }


@app.get("/api/auth/me")
async def auth_me(request: Request):
    """Trả về ID người dùng đã xác thực từ Supabase access token.

    Chỉ xác thực danh tính; chưa áp dụng phân quyền sở hữu cho các endpoint RAG.
    """
    env = _worker_env(request)
    authorization = _header_value(request.scope, b"authorization")

    try:
        identity = await authenticate_request(authorization, env)
    except AuthConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail="Xác thực chưa được cấu hình trên Worker.",
        ) from exc
    except AuthUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="Dịch vụ xác thực hiện không khả dụng.",
        ) from exc
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=401,
            detail="Access token không hợp lệ hoặc đã hết hạn.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return {"user_id": identity.subject}


@app.get("/api/ai-search/status")
async def ai_search_status(request: Request):
    """Kiểm tra cấu hình AI Search mà không gọi mạng và không lộ token."""
    env = _worker_env(request)
    try:
        AISearchConfig.from_env(env)
    except AISearchConfigError:
        return {"configured": False}

    # Không trả instance/namespace/token ra ngoài; chỉ báo đã cấu hình.
    return {"configured": True}


@app.post("/upload-pdf")
async def upload_pdf(request: Request, file: UploadFile = File(...)):
    """Upload PDF lên AI Search; không ghi file ra filesystem của ứng dụng."""
    env = _worker_env(request)
    filename = file.filename or ""

    try:
        content = await file.read(MAX_PDF_SIZE + 1)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Không thể đọc file upload.",
        ) from exc
    finally:
        try:
            await file.close()
        except Exception:
            pass

    if len(content) > MAX_PDF_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File quá lớn (tối đa 4 MB)",
        )

    # Kiểm tra sớm để trả 400 rõ ràng; adapter vẫn kiểm tra lại lần nữa.
    try:
        validate_pdf(filename, content)
    except PDFValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        async with AISearchClient.from_env(env) as client:
            item = await client.upload_item(filename, content)
    except AISearchConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI Search chưa được cấu hình trên Worker.",
        ) from exc
    except PDFValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AISearchError as exc:
        raise HTTPException(
            status_code=502,
            detail="Không thể tải tài liệu lên Cloudflare AI Search.",
        ) from exc

    return {
        "message": _upload_message(item),
        "document_id": item.document_id,
        "document_name": item.document_name,
        "status": item.status,
        "chunk_count": item.chunk_count,
        "searchable": item.searchable,
        "retrieval_ready": item.retrieval_ready,
        "document_id_filterable": item.document_id_filterable,
        "warnings": [warning.to_dict() for warning in item.warnings],
        "document_id_warnings": [
            warning.to_dict() for warning in item.document_id_warnings
        ],
    }


@app.get("/documents")
async def documents(request: Request):
    """Liệt kê document; giữ shape {documents, total} của API hiện có."""
    env = _worker_env(request)
    try:
        async with AISearchClient.from_env(env) as client:
            return await client.list_documents()
    except AISearchConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI Search chưa được cấu hình trên Worker.",
        ) from exc
    except AISearchError as exc:
        raise HTTPException(
            status_code=502,
            detail="Không thể lấy danh sách tài liệu từ Cloudflare AI Search.",
        ) from exc


@app.post("/api/search")
async def search(request: Request, body: SearchRequest):
    """Tìm chunk trong đúng document đã hoàn tất index; không sinh câu trả lời."""
    env = _worker_env(request)

    try:
        async with AISearchClient.from_env(env) as client:
            listing = await client.list_documents()
            document = _select_ready_document(
                listing, body.document_id
            )
            chunks = await client.search_chunks(
                body.question,
                body.document_id,
                top_k=body.top_k,
            )
    except AISearchConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI Search chưa được cấu hình trên Worker.",
        ) from exc
    except AISearchError as exc:
        raise HTTPException(
            status_code=502,
            detail="Cloudflare AI Search hiện không thể xử lý yêu cầu.",
        ) from exc

    return {
        "document_id": body.document_id,
        "document_name": document.get("document_name"),
        "question": body.question,
        "chunks": [chunk.to_dict() for chunk in chunks],
        "total": len(chunks),
    }


@app.post("/ask")
async def ask(request: Request, body: AskRequest):
    """Luồng RAG hoàn chỉnh: AI Search retrieval + OpenRouter generation."""
    env = _worker_env(request)

    try:
        async with AISearchClient.from_env(env) as client:
            listing = await client.list_documents()
            _select_ready_document(listing, body.document_id)
            chunks = await client.search_chunks(
                body.question,
                body.document_id,
                top_k=5,
            )
    except AISearchConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI Search chưa được cấu hình trên Worker.",
        ) from exc
    except AISearchError as exc:
        raise HTTPException(
            status_code=502,
            detail="Cloudflare AI Search hiện không thể xử lý yêu cầu.",
        ) from exc

    usable_chunks = []
    for chunk in chunks:
        text = getattr(chunk, "text", None)
        if isinstance(text, str) and text.strip():
            usable_chunks.append(chunk)

    if not usable_chunks:
        # Không có context thì trả lời cố định, không tốn quota OpenRouter.
        return {
            "answer": NO_INFORMATION_ANSWER,
            "model": "",
            "response_time_seconds": 0.0,
            "usage": _empty_usage(),
        }

    messages = build_rag_messages(body.question, usable_chunks)
    started = time.perf_counter()

    try:
        async with OpenRouterClient.from_env(env) as client:
            result = await client.complete(messages)
    except OpenRouterConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail="OpenRouter chưa được cấu hình trên Worker.",
        ) from exc
    except OpenRouterTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="OpenRouter không phản hồi kịp thời.",
        ) from exc
    except OpenRouterUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="OpenRouter hiện không thể xử lý yêu cầu.",
        ) from exc
    except OpenRouterError as exc:
        raise HTTPException(
            status_code=502,
            detail="Không thể tạo câu trả lời từ OpenRouter.",
        ) from exc

    elapsed = max(0.0, time.perf_counter() - started)
    return {
        "answer": result.answer,
        "model": result.model,
        "response_time_seconds": round(elapsed, 4),
        "usage": result.usage,
    }


def _asset_path(path: str) -> str:
    """Ánh xạ URL của frontend hiện tại sang đường dẫn trong thư mục static.

    - `/` -> `index.html`
    - `/static/style.css` -> `style.css` (thư mục ../static là gốc asset store)
    - các path khác giữ nguyên
    """
    if path in ("", "/"):
        return "index.html"
    if path.startswith("static/"):
        return path.removeprefix("static/")
    return path


@app.get("/{path:path}")
async def static_files(path: str, request: Request):
    """Catch-all: chuyển request không khớp API cho Workers Static Assets.

    Route này được đăng ký sau các API route nên API luôn được ưu tiên.
    """
    env = _worker_env(request)
    asset_url = f"https://assets.local/{_asset_path(path)}"
    asset_response = await env.ASSETS.fetch(asset_url)
    body = await asset_response.bytes()

    headers = {}
    for name in _PASSED_HEADERS:
        value = asset_response.headers.get(name)
        if value:
            headers[name] = value

    return Response(
        content=body,
        status_code=asset_response.status,
        headers=headers,
    )


# workers-runtime-sdk's asgi.entrypoint đặt self.env vào scope["env"], vì vậy
# mọi route ở trên đọc được bindings/secrets qua request.scope["env"].
Default = asgi.entrypoint(app)
