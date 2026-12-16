"""Cloudflare Python Worker dùng FastAPI.

Worker này phục vụ static assets và toàn bộ luồng RAG: upload/list/search qua
Cloudflare AI Search và sinh câu trả lời qua OpenRouter. Logic gọi dịch vụ nằm
trong các adapter `ai_search.py` / `openrouter.py`; Worker chỉ kiểm tra request
và ánh xạ lỗi sang HTTP an toàn.
"""

import asyncio
from collections.abc import Mapping
from contextlib import asynccontextmanager
import time

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, field_validator
from workers import asgi

from ai_search import (
    MAX_PDF_SIZE,
    AISearchClient,
    AISearchConfig,
    AISearchConfigError,
    AISearchError,
    AISearchRejectedError,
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
from rate_limit import (
    ROUTE_DELTAS,
    RateLimitExceededError,
    RateLimiterUnavailableError,
    enforce_rate_limit,
)
from document_names import (
    build_registry_item_key,
    canonical_document_name,
)
from supabase_auth import (
    AuthConfigError,
    AuthUnavailableError,
    InvalidTokenError,
    authenticate_request,
    extract_bearer_token,
)
from supabase_documents import (
    DEFAULT_DOCUMENTS_PAGE_SIZE,
    MAX_DOCUMENTS_PAGE_SIZE,
    DocumentRegistryClient,
    SupabaseDocumentsConfig,
    DocumentRegistryConfigError,
    DocumentRegistryError,
    DocumentRegistryForbiddenError,
    DocumentRegistryUnauthorizedError,
    DocumentRegistryUnavailableError,
    DocumentRegistryValidationError,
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


_INVALID_TOKEN_DETAIL = "Access token không hợp lệ hoặc đã hết hạn."
_MISSING_DOCUMENT_DETAIL = (
    "Không tìm thấy tài liệu với document_id đã cung cấp."
)
_TERMINAL_AI_SEARCH_STATUSES = frozenset({"error", "skipped", "outdated"})
_UPLOAD_VERIFY_WINDOW_SECONDS = 5.0
_UPLOAD_VERIFY_INITIAL_DELAY_SECONDS = 0.1
_UPLOAD_VERIFY_MAX_DELAY_SECONDS = 0.5
_UPLOAD_VERIFICATION_DETAIL = (
    "Không thể xác minh tài liệu sau khi tải lên Cloudflare AI Search."
)
_TERMINAL_INDEXING_DETAIL = (
    "Cloudflare AI Search không thể lập chỉ mục tài liệu."
)

def _invalid_token_http() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=_INVALID_TOKEN_DETAIL,
        headers={"WWW-Authenticate": "Bearer"},
    )


_RATE_LIMIT_EXCEEDED_DETAIL = (
    "Bạn đã gửi quá nhiều yêu cầu. Vui lòng thử lại sau."
)
_RATE_LIMITER_UNAVAILABLE_DETAIL = (
    "Dịch vụ giới hạn tần suất hiện không khả dụng. Vui lòng thử lại sau."
)


def _missing_document_http() -> HTTPException:
    return HTTPException(status_code=404, detail=_MISSING_DOCUMENT_DETAIL)


async def _authenticated_request(
    request: Request,
    env: object,
) -> tuple[object, str]:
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
        raise _invalid_token_http() from exc
    try:
        token = extract_bearer_token(authorization)
    except InvalidTokenError as exc:
        raise _invalid_token_http() from exc
    return identity, token


async def _enforce_rate_limit(
    env: object,
    identity: object,
    route: str,
) -> None:
    try:
        await enforce_rate_limit(
            env,
            getattr(identity, "subject", None),
            ROUTE_DELTAS[route],
        )
    except RateLimitExceededError as exc:
        raise HTTPException(
            status_code=429,
            detail=_RATE_LIMIT_EXCEEDED_DETAIL,
        ) from exc
    except RateLimiterUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=_RATE_LIMITER_UNAVAILABLE_DETAIL,
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=_RATE_LIMITER_UNAVAILABLE_DETAIL,
        ) from exc


@asynccontextmanager
async def _registry_session(env: object):
    try:
        async with DocumentRegistryClient.from_env(env) as registry:
            yield registry
    except DocumentRegistryConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail="Kho tài liệu chưa được cấu hình trên Worker.",
        ) from exc
    except DocumentRegistryUnauthorizedError as exc:
        raise _invalid_token_http() from exc
    except DocumentRegistryForbiddenError as exc:
        raise HTTPException(
            status_code=403,
            detail="Không có quyền truy cập tài liệu.",
        ) from exc
    except DocumentRegistryValidationError as exc:
        raise _missing_document_http() from exc
    except DocumentRegistryUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="Dịch vụ kho tài liệu hiện không khả dụng.",
        ) from exc
    except DocumentRegistryError as exc:
        raise HTTPException(
            status_code=502,
            detail="Không thể truy cập kho tài liệu.",
        ) from exc


def _same_owner(left: object, right: object) -> bool:
    return (
        isinstance(left, str)
        and isinstance(right, str)
        and bool(left.strip())
        and left.strip().lower() == right.strip().lower()
    )


def _ensure_owned_record(record, identity: object) -> None:
    if (
        not _same_owner(record.owner_id, getattr(identity, "subject", None))
        or record.revoked_at is not None
    ):
        raise HTTPException(
            status_code=502,
            detail="Dữ liệu kho tài liệu không hợp lệ.",
        )


async def _get_active_owned_record(
    registry,
    access_token: str,
    identity: object,
    document_id: str,
):
    record = await registry.get_owned_document(
        access_token,
        document_id,
        owner_id=identity.subject,
    )
    if record is None:
        return None
    if not _same_owner(record.owner_id, identity.subject):
        raise HTTPException(
            status_code=502,
            detail="Dữ liệu kho tài liệu không hợp lệ.",
        )
    if record.revoked_at is not None:
        return None
    return record


def _is_terminal_ai_search_status(status: object) -> bool:
    return str(status or "").strip().lower() in _TERMINAL_AI_SEARCH_STATUSES


def _item_metadata_matches(item, record) -> bool:
    metadata = item.metadata if isinstance(item.metadata, Mapping) else {}
    return (
        item.key == build_registry_item_key(record.document_id)
        and metadata.get("document_id") == record.document_id
        and metadata.get("document_name") == record.document_name
    )


def _item_filterable(item) -> bool:
    return getattr(item, "document_id_filterable", True) is not False


async def _inspect_verified_item(ai_client, record, *, timeout=None):
    expected_key = build_registry_item_key(record.document_id)
    try:
        if timeout is None:
            item = await ai_client.find_item_by_key(expected_key)
        else:
            item = await ai_client.find_item_by_key(
                expected_key, timeout=timeout
            )
    except AISearchError as exc:
        return None, "unavailable", exc
    if item is None:
        return None, "missing", None
    if not _item_metadata_matches(item, record) or not _item_filterable(item):
        return None, "mismatch", None
    return item, "ok", None


async def _resolve_verified_item(ai_client, record):
    """Tra cứu chính xác item theo key deterministic; không list toàn bộ."""
    item, state, exc = await _inspect_verified_item(ai_client, record)
    if state == "unavailable":
        raise HTTPException(
            status_code=503,
            detail="Không thể xác minh tài liệu trên Cloudflare AI Search.",
        ) from exc
    if state != "ok":
        return None
    return item


def _upload_verify_now() -> float:
    return time.monotonic()


async def _upload_verify_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def _resolve_upload_item(ai_client, record):
    """Tra cứu sau upload trong cửa sổ có giới hạn.

    Cloudflare có thể trả metadata trung gian ngay sau upload; retry cả
    missing và mismatch tới deadline nhưng chỉ chấp nhận state ok (đúng key,
    document_id, document_name và document_id filterable).
    """
    deadline = _upload_verify_now() + _UPLOAD_VERIFY_WINDOW_SECONDS
    delay = _UPLOAD_VERIFY_INITIAL_DELAY_SECONDS
    last_error: Exception | None = None
    while True:
        remaining = deadline - _upload_verify_now()
        if remaining <= 0:
            break
        item, state, exc = await _inspect_verified_item(
            ai_client, record, timeout=remaining
        )
        deadline_expired = _upload_verify_now() >= deadline
        if state == "ok" and not deadline_expired:
            return item
        last_error = exc
        if deadline_expired:
            break
        remaining = deadline - _upload_verify_now()
        if remaining <= 0:
            break
        await _upload_verify_sleep(min(delay, remaining))
        delay = min(delay * 2, _UPLOAD_VERIFY_MAX_DELAY_SECONDS)
    if last_error is not None:
        raise HTTPException(
            status_code=503,
            detail="Không thể xác minh tài liệu trên Cloudflare AI Search.",
        ) from last_error
    return None


def _uploaded_item_from_verified(item, record) -> UploadedItem:
    metadata = item.metadata if isinstance(item.metadata, Mapping) else {}
    return UploadedItem(
        document_id=record.document_id,
        document_name=record.document_name,
        item_id=item.id,
        key=item.key,
        status=item.status,
        chunk_count=item.chunks_count,
        metadata=dict(metadata),
        warnings=list(getattr(item, "warnings", []) or []),
    )


async def _revoke_confirmed(
    registry,
    access_token: str,
    identity: object,
    document_id: str,
) -> None:
    """Thu hồi tombstone và xác nhận; không giả định PATCH thành công."""
    last_error: Exception | None = None
    for _ in range(2):
        try:
            revoked = await registry.revoke_document(
                access_token,
                document_id,
                owner_id=identity.subject,
            )
            if (
                revoked is not None
                and _same_owner(revoked.owner_id, identity.subject)
                and revoked.revoked_at is not None
            ):
                return
        except DocumentRegistryError as exc:
            last_error = exc

        try:
            current = await registry.get_owned_document(
                access_token,
                document_id,
                owner_id=identity.subject,
                include_revoked=True,
            )
        except DocumentRegistryError as exc:
            last_error = exc
            continue

        if (
            current is not None
            and _same_owner(current.owner_id, identity.subject)
            and current.revoked_at is not None
        ):
            return

    raise HTTPException(
        status_code=503,
        detail="Không thể xác nhận trạng thái thu hồi tài liệu.",
    ) from last_error


def _authorized_chunks(chunks: list, document_id: str) -> list:
    return [
        chunk
        for chunk in chunks
        if getattr(chunk, "document_id", None) == document_id
    ]


def _uploaded_item_matches(item: UploadedItem, record) -> bool:
    return (
        item.document_id == record.document_id
        and item.key == build_registry_item_key(record.document_id)
        and item.document_name == record.document_name
    )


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


@app.get("/api/auth/config")
async def auth_config(request: Request):
    """Cấu hình công khai Supabase cho frontend; không yêu cầu JWT."""
    env = _worker_env(request)
    try:
        config = SupabaseDocumentsConfig.from_env(env)
    except DocumentRegistryConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail="Cấu hình xác thực công khai chưa khả dụng.",
        ) from exc
    return JSONResponse(
        content={
            "supabase_url": config.project_url,
            "supabase_publishable_key": config.publishable_key,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/auth/me")
async def auth_me(request: Request):
    """Trả về ID người dùng đã xác thực từ Supabase access token."""
    env = _worker_env(request)
    identity, _ = await _authenticated_request(request, env)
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
    """Upload PDF lên AI Search sau khi đã đăng ký ownership trong Supabase."""
    env = _worker_env(request)
    identity, access_token = await _authenticated_request(request, env)
    await _enforce_rate_limit(env, identity, "/upload-pdf")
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

    document_name = canonical_document_name(filename)
    async with _registry_session(env) as registry:
        record = await registry.create_document(access_token, document_name)
        _ensure_owned_record(record, identity)
        expected_key = build_registry_item_key(record.document_id)
        try:
            async with AISearchClient.from_env(env) as client:
                item = None
                verified = None
                try:
                    item = await client.upload_item(
                        filename,
                        content,
                        document_id=record.document_id,
                        item_key=expected_key,
                        document_name=record.document_name,
                        wait_for_completion=True,
                    )
                except AISearchRejectedError as exc:
                    raise HTTPException(
                        status_code=502,
                        detail=(
                            "Không thể tải tài liệu lên Cloudflare AI Search."
                        ),
                    ) from exc
                except AISearchError as exc:
                    # Timeout/mất kết nối/phản hồi mơ hồ: tra cứu exact key
                    # trước khi quyết định thu hồi hay tiếp tục.
                    verified = await _resolve_upload_item(client, record)
                    if verified is None:
                        raise HTTPException(
                            status_code=502,
                            detail=_UPLOAD_VERIFICATION_DETAIL,
                        ) from exc
                    if _is_terminal_ai_search_status(verified.status):
                        raise HTTPException(
                            status_code=502,
                            detail=_TERMINAL_INDEXING_DETAIL,
                        ) from exc
                    item = _uploaded_item_from_verified(verified, record)

                if not item.document_id_filterable:
                    raise HTTPException(
                        status_code=502,
                        detail=_UPLOAD_VERIFICATION_DETAIL,
                    )
                if _is_terminal_ai_search_status(item.status):
                    raise HTTPException(
                        status_code=502,
                        detail=_TERMINAL_INDEXING_DETAIL,
                    )
                if not _uploaded_item_matches(item, record):
                    raise HTTPException(
                        status_code=502,
                        detail=_UPLOAD_VERIFICATION_DETAIL,
                    )
                if verified is None:
                    verified = await _resolve_upload_item(client, record)
                    if verified is None:
                        raise HTTPException(
                            status_code=502,
                            detail=_UPLOAD_VERIFICATION_DETAIL,
                        )
                    if _is_terminal_ai_search_status(verified.status):
                        raise HTTPException(
                            status_code=502,
                            detail=_TERMINAL_INDEXING_DETAIL,
                        )
        except HTTPException:
            await _revoke_confirmed(
                registry, access_token, identity, record.document_id
            )
            raise
        except AISearchConfigError as exc:
            http_error = HTTPException(
                status_code=503,
                detail="AI Search chưa được cấu hình trên Worker.",
            )
            await _revoke_confirmed(
                registry, access_token, identity, record.document_id
            )
            raise http_error from exc
        except PDFValidationError as exc:
            http_error = HTTPException(status_code=400, detail=str(exc))
            await _revoke_confirmed(
                registry, access_token, identity, record.document_id
            )
            raise http_error from exc
        except Exception as exc:
            http_error = HTTPException(
                status_code=502,
                detail=_UPLOAD_VERIFICATION_DETAIL,
            )
            await _revoke_confirmed(
                registry, access_token, identity, record.document_id
            )
            raise http_error from exc

    return {
        "message": _upload_message(item),
        "document_id": record.document_id,
        "document_name": record.document_name,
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
async def documents(
    request: Request,
    page: int = Query(1, ge=1),
    page_size: int = Query(
        DEFAULT_DOCUMENTS_PAGE_SIZE,
        ge=1,
        le=MAX_DOCUMENTS_PAGE_SIZE,
    ),
):
    """Liệt kê document thuộc người dùng theo trang giới hạn.

    Mỗi trang chỉ kiểm tra tối đa ``MAX_DOCUMENTS_PAGE_SIZE`` (50) dòng
    registry bằng exact-key lookup tuần tự, có pagination rõ ràng.
    """
    env = _worker_env(request)
    identity, access_token = await _authenticated_request(request, env)
    await _enforce_rate_limit(env, identity, "/documents")
    async with _registry_session(env) as registry:
        registry_page = await registry.list_owned_documents(
            access_token,
            identity.subject,
            active_only=True,
            page=page,
            page_size=page_size,
        )

    active_rows = [
        row
        for row in registry_page.records
        if _same_owner(row.owner_id, identity.subject)
        and row.revoked_at is None
    ]
    pagination = {
        "page": registry_page.page,
        "page_size": registry_page.page_size,
        "has_more": registry_page.has_more,
        "next_page": registry_page.next_page,
    }
    if not active_rows:
        return {
            "documents": [],
            "total": 0,
            "pagination": pagination,
        }

    documents: list[dict[str, object]] = []
    try:
        async with AISearchClient.from_env(env) as client:
            for row in active_rows:
                item = await _resolve_verified_item(client, row)
                if item is None:
                    continue
                documents.append(
                    {
                        "document_id": row.document_id,
                        "document_name": row.document_name,
                        "chunk_count": item.chunks_count,
                        "status": item.status,
                        "searchable": item.searchable,
                    }
                )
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
    return {
        "documents": documents,
        "total": len(documents),
        "pagination": pagination,
    }


@app.post("/api/search")
async def search(request: Request, body: SearchRequest):
    """Tìm chunk trong đúng document người dùng sở hữu; không sinh câu trả lời."""
    env = _worker_env(request)
    identity, access_token = await _authenticated_request(request, env)
    await _enforce_rate_limit(env, identity, "/api/search")

    async with _registry_session(env) as registry:
        record = await _get_active_owned_record(
            registry, access_token, identity, body.document_id
        )
    if record is None:
        raise _missing_document_http()

    try:
        async with AISearchClient.from_env(env) as client:
            item = await _resolve_verified_item(client, record)
            if item is None:
                raise _missing_document_http()
            if not item.searchable:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Tài liệu chưa sẵn sàng để tìm kiếm "
                        f"(trạng thái: {item.status or 'không xác định'})."
                    ),
                )
            chunks = await client.search_chunks(
                body.question,
                record.document_id,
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

    authorized_chunks = _authorized_chunks(chunks, record.document_id)
    return {
        "document_id": record.document_id,
        "document_name": record.document_name,
        "question": body.question,
        "chunks": [chunk.to_dict() for chunk in authorized_chunks],
        "total": len(authorized_chunks),
    }


@app.post("/ask")
async def ask(request: Request, body: AskRequest):
    """Luồng RAG hoàn chỉnh: AI Search retrieval + OpenRouter generation."""
    env = _worker_env(request)
    identity, access_token = await _authenticated_request(request, env)
    await _enforce_rate_limit(env, identity, "/ask")

    async with _registry_session(env) as registry:
        record = await _get_active_owned_record(
            registry, access_token, identity, body.document_id
        )
    if record is None:
        raise _missing_document_http()

    try:
        async with AISearchClient.from_env(env) as client:
            item = await _resolve_verified_item(client, record)
            if item is None:
                raise _missing_document_http()
            if not item.searchable:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Tài liệu chưa sẵn sàng để tìm kiếm "
                        f"(trạng thái: {item.status or 'không xác định'})."
                    ),
                )
            chunks = await client.search_chunks(
                body.question,
                record.document_id,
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
    for chunk in _authorized_chunks(chunks, record.document_id):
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
