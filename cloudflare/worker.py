"""Cloudflare Python Worker dùng FastAPI.

Worker này phục vụ static assets và toàn bộ luồng RAG: upload/list/search qua
Cloudflare AI Search và sinh câu trả lời qua OpenRouter. Logic gọi dịch vụ nằm
trong các adapter `ai_search.py` / `openrouter.py`; Worker chỉ kiểm tra request
và ánh xạ lỗi sang HTTP an toàn.
"""

import asyncio
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import inspect
import json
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
    AISearchUnavailableError,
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
from supabase_summary_jobs import (
    SummaryJobsBackendAuthError,
    SummaryJobsClient,
    SummaryJobsConfigError,
    SummaryJobsConflictError,
    SummaryJobsError,
    SummaryJobsForbiddenError,
    SummaryJobsUnauthorizedError,
    SummaryJobsUnavailableError,
    SummaryJobsValidationError,
    validate_document_id,
    validate_job_id,
)
from summary_workflow import SummaryWorkflow  # exported for Workers binding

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

SUMMARY_JOB_CREATE_ROUTE = "/documents/{document_id}/summary"
SUMMARY_JOB_GET_ROUTE = "/summary-jobs/{job_id}"
SUMMARY_WORKFLOW_BINDING = "SUMMARY_WORKFLOW"
_WORKFLOW_DISPATCH_FAILED_CODE = "workflow_dispatch_failed"
_MISSING_SUMMARY_JOB_DETAIL = (
    "Không tìm thấy công việc tóm tắt với job_id đã cung cấp."
)
_SUMMARY_DOCUMENT_NOT_READY_DETAIL = (
    "Tài liệu chưa sẵn sàng để tóm tắt."
)
_SUMMARY_SERVICE_CONFIG_DETAIL = (
    "Dịch vụ tóm tắt chưa được cấu hình trên Worker."
)
_SUMMARY_SERVICE_UNAVAILABLE_DETAIL = (
    "Dịch vụ tóm tắt hiện không khả dụng."
)
_SUMMARY_ACCESS_DENIED_DETAIL = (
    "Không có quyền truy cập công việc tóm tắt."
)
_SUMMARY_UPSTREAM_ERROR_DETAIL = (
    "Không thể truy cập dữ liệu tóm tắt."
)
_SUMMARY_DISPATCH_FAILED_DETAIL = (
    "Không thể khởi động quy trình tóm tắt."
)

_UPLOAD_DIAG_PREFIX = "[rag-upload-diag]"


def _upload_diag(event: str, document_id: str, **fields: object) -> None:
    """Ghi log chẩn đoán upload có cấu trúc, chỉ gồm trường an toàn."""
    payload: dict[str, object] = {
        "event": event,
        "document_id": document_id,
    }
    for key, value in fields.items():
        if value is None or isinstance(value, (str, int, bool)):
            payload[key] = value
        else:
            payload[key] = str(value)
    try:
        print(
            f"{_UPLOAD_DIAG_PREFIX} "
            + json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        )
    except Exception:
        pass


def _safe_diag_code(value: object) -> object | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if (
            text
            and len(text) <= 64
            and text.isascii()
            and all(char.isalnum() or char in "._:-" for char in text)
        ):
            return text
    return None


def _upload_exception_fields(exc: BaseException) -> dict[str, object]:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, bool) or not isinstance(status_code, int):
        status_code = None
    return {
        "exception_class": type(exc).__name__,
        "status_code": status_code,
        "error_code": _safe_diag_code(getattr(exc, "error_code", None)),
        "reason_code": _safe_diag_code(getattr(exc, "reason_code", None)),
    }


def _upload_validation_fields(item, record) -> dict[str, object]:
    metadata = item.metadata if isinstance(item.metadata, Mapping) else {}
    return {
        "metadata_state": getattr(item, "metadata_state", "valid"),
        "item_id_present": (
            isinstance(item.item_id, str) and bool(item.item_id.strip())
        ),
        "key_match": item.key == build_registry_item_key(record.document_id),
        "document_id_match": item.document_id == record.document_id,
        "document_name_match": item.document_name == record.document_name,
        "metadata_document_id_match": (
            metadata.get("document_id") == record.document_id
        ),
        "metadata_document_name_match": (
            metadata.get("document_name") == record.document_name
        ),
        "metadata_filterable": item.document_id_filterable is True,
        "status": item.status,
        "chunk_count": item.chunk_count,
    }


async def _revoke_with_diag(
    registry,
    access_token: str,
    identity: object,
    document_id: str,
    *,
    reason_code: str,
) -> None:
    try:
        await _revoke_confirmed(
            registry, access_token, identity, document_id
        )
    except Exception:
        _upload_diag(
            "registry_decision",
            document_id,
            decision="revoke_failed",
            reason_code=reason_code,
        )
        raise
    _upload_diag(
        "registry_decision",
        document_id,
        decision="revoked",
        reason_code=reason_code,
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


def _missing_summary_job_http() -> HTTPException:
    return HTTPException(
        status_code=404, detail=_MISSING_SUMMARY_JOB_DETAIL
    )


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


@asynccontextmanager
async def _summary_jobs_session(env: object):
    try:
        async with SummaryJobsClient.from_env(env) as jobs:
            yield jobs
    except SummaryJobsConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail=_SUMMARY_SERVICE_CONFIG_DETAIL,
        ) from exc
    except SummaryJobsBackendAuthError as exc:
        raise HTTPException(
            status_code=503,
            detail=_SUMMARY_SERVICE_UNAVAILABLE_DETAIL,
        ) from exc
    except SummaryJobsUnauthorizedError as exc:
        raise _invalid_token_http() from exc
    except SummaryJobsForbiddenError as exc:
        raise HTTPException(
            status_code=403,
            detail=_SUMMARY_ACCESS_DENIED_DETAIL,
        ) from exc
    except SummaryJobsConflictError as exc:
        raise HTTPException(
            status_code=503,
            detail=_SUMMARY_SERVICE_UNAVAILABLE_DETAIL,
        ) from exc
    except SummaryJobsValidationError as exc:
        raise HTTPException(
            status_code=502,
            detail=_SUMMARY_UPSTREAM_ERROR_DETAIL,
        ) from exc
    except SummaryJobsUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=_SUMMARY_SERVICE_UNAVAILABLE_DETAIL,
        ) from exc
    except SummaryJobsError as exc:
        raise HTTPException(
            status_code=502,
            detail=_SUMMARY_UPSTREAM_ERROR_DETAIL,
        ) from exc


WORKFLOW_LOOKUP_ACTIVE = "active"
WORKFLOW_LOOKUP_NON_TERMINAL = WORKFLOW_LOOKUP_ACTIVE
WORKFLOW_LOOKUP_TERMINAL = "terminal"
WORKFLOW_LOOKUP_NOT_FOUND = "not_found"
WORKFLOW_LOOKUP_UNKNOWN = "unknown"
_WORKFLOW_NON_TERMINAL_STATUSES = frozenset(
    {"queued", "running", "waiting", "waitingforpause", "paused"}
)
_WORKFLOW_TERMINAL_STATUSES = frozenset(
    {"complete", "errored", "terminated"}
)
_WORKFLOW_TERMINAL_RECONCILE_CODE = "workflow_instance_terminal"

DISPATCH_RECONCILIATION_CONFIRMED_FAILED = "confirmed_failed"
DISPATCH_RECONCILIATION_ALREADY_TERMINAL = "already_terminal"
DISPATCH_RECONCILIATION_UNCONFIRMED = "active_unconfirmed"
DISPATCH_RECONCILIATION_MISSING_OR_MISMATCH = "missing_or_mismatch"
DISPATCH_RECONCILIATION_UNAVAILABLE = "database_unavailable"


@dataclass(frozen=True, slots=True)
class DispatchReconciliationResult:
    outcome: str
    error: BaseException | None = None


class _SummaryWorkflowDispatchError(Exception):
    """Lỗi dispatch Workflow đã làm sạch, không chứa chi tiết upstream."""

    def __init__(self, code: str, *, mark_job_failed: bool = True) -> None:
        super().__init__(code)
        self.code = code
        self.mark_job_failed = mark_job_failed


class _SummaryWorkflowTerminalError(Exception):
    """Instance Workflow đã dừng ở trạng thái terminal."""

    def __init__(self, workflow_status: str | None = None) -> None:
        super().__init__("workflow_instance_terminal")
        self.workflow_status = workflow_status


def _binding_from_env(env: object, name: str) -> object | None:
    if env is None:
        return None
    if isinstance(env, Mapping):
        return env.get(name)
    try:
        return getattr(env, name, None)
    except Exception:
        return None


def _workflow_options(options: Mapping[str, object]) -> object:
    try:
        from js import JSON as js_json  # type: ignore[import-not-found]
    except Exception:
        return dict(options)
    try:
        return js_json.parse(
            json.dumps(dict(options), separators=(",", ":"))
        )
    except Exception as exc:
        raise _SummaryWorkflowDispatchError(
            "options_conversion_failed"
        ) from exc


async def _await_maybe(value):
    if inspect.isawaitable(value):
        return await value
    return value


def _is_workflow_not_found_error(exc: BaseException) -> bool:
    """Nhận diện đúng WorkflowError với mã ``instance.not_found`` của runtime.

    Runtime workerd tạo lỗi dạng
    ``new Error('(instance.not_found) Instance does not exist')`` với
    ``name == "WorkflowError"``. Không suy đoán từ message của exception khác.
    """
    name = getattr(exc, "name", None)
    if name != "WorkflowError":
        return False
    code = getattr(exc, "code", None)
    if code == "instance.not_found":
        return True
    message = getattr(exc, "message", None)
    if not isinstance(message, str):
        message = str(exc)
    return message.strip().startswith("(instance.not_found)")


def _extract_workflow_status(status_result: object) -> str | None:
    if isinstance(status_result, Mapping):
        raw = status_result.get("status")
    elif isinstance(status_result, str):
        raw = status_result
    else:
        raw = getattr(status_result, "status", None)
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower()
    return normalized or None


async def _classify_workflow_instance(
    binding: object, job_id: str
) -> str:
    """Phân loại instance: active/non-terminal, terminal, not_found, unknown."""
    getter = getattr(binding, "get", None)
    if not callable(getter):
        return WORKFLOW_LOOKUP_UNKNOWN
    try:
        instance = await _await_maybe(getter(job_id))
    except Exception as exc:
        if _is_workflow_not_found_error(exc):
            return WORKFLOW_LOOKUP_NOT_FOUND
        return WORKFLOW_LOOKUP_UNKNOWN
    # Runtime contract của Workflow.get() là trả về WorkflowInstance hoặc ném
    # WorkflowError(instance.not_found); giá trị None không phải bằng chứng
    # not-found được tài liệu hóa.
    if instance is None:
        return WORKFLOW_LOOKUP_UNKNOWN

    status_member = getattr(instance, "status", None)
    if callable(status_member):
        try:
            status_result = await _await_maybe(status_member())
        except Exception:
            return WORKFLOW_LOOKUP_UNKNOWN
    elif isinstance(status_member, str):
        status_result = status_member
    else:
        return WORKFLOW_LOOKUP_UNKNOWN

    workflow_status = _extract_workflow_status(status_result)
    if workflow_status in _WORKFLOW_NON_TERMINAL_STATUSES:
        return WORKFLOW_LOOKUP_ACTIVE
    if workflow_status in _WORKFLOW_TERMINAL_STATUSES:
        return WORKFLOW_LOOKUP_TERMINAL
    return WORKFLOW_LOOKUP_UNKNOWN


async def _dispatch_summary_workflow(env: object, job: object) -> None:
    binding = _binding_from_env(env, SUMMARY_WORKFLOW_BINDING)
    if binding is None:
        raise _SummaryWorkflowDispatchError("missing_binding")
    create = getattr(binding, "create", None)
    if not callable(create):
        raise _SummaryWorkflowDispatchError("missing_create_method")

    job_id = getattr(job, "job_id", None)
    owner_id = getattr(job, "owner_id", None)
    document_id = getattr(job, "document_id", None)
    if not all(
        isinstance(value, str) and value
        for value in (job_id, owner_id, document_id)
    ):
        raise _SummaryWorkflowDispatchError("invalid_job")
    options = _workflow_options(
        {
            "id": job_id,
            "params": {
                "job_id": job_id,
                "owner_id": owner_id,
                "document_id": document_id,
            },
        }
    )

    # Tối đa hai lần create với cùng job_id cố định; chỉ thử lại khi lookup
    # xác nhận chắc chắn instance chưa tồn tại.
    attempts_remaining = 2
    while attempts_remaining > 0:
        attempts_remaining -= 1
        try:
            await _await_maybe(create(options))
            return
        except Exception as exc:
            classification = await _classify_workflow_instance(
                binding, job_id
            )
            if classification == WORKFLOW_LOOKUP_ACTIVE:
                return
            if classification == WORKFLOW_LOOKUP_TERMINAL:
                raise _SummaryWorkflowTerminalError() from exc
            if classification == WORKFLOW_LOOKUP_UNKNOWN:
                raise _SummaryWorkflowDispatchError(
                    "dispatch_uncertain",
                    mark_job_failed=False,
                ) from exc
            if attempts_remaining > 0:
                continue
            raise _SummaryWorkflowDispatchError(
                "dispatch_failed",
                mark_job_failed=True,
            ) from exc


def _same_identifier(left: object, right: object) -> bool:
    return (
        isinstance(left, str)
        and isinstance(right, str)
        and bool(left.strip())
        and left.strip().lower() == right.strip().lower()
    )


def _job_matches_identity(
    job: object | None,
    *,
    job_id: str,
    owner_id: str,
    document_id: str,
) -> bool:
    if job is None:
        return False
    return (
        _same_identifier(getattr(job, "job_id", None), job_id)
        and _same_owner(getattr(job, "owner_id", None), owner_id)
        and _same_identifier(
            getattr(job, "document_id", None), document_id
        )
    )


def _reconciliation_for_job_state(
    job: object,
) -> DispatchReconciliationResult:
    status = getattr(job, "status", None)
    if status == "failed":
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_CONFIRMED_FAILED
        )
    if status == "completed":
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_ALREADY_TERMINAL
        )
    if status in {"queued", "running"}:
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_UNCONFIRMED
        )
    return DispatchReconciliationResult(
        DISPATCH_RECONCILIATION_UNAVAILABLE
    )


async def _mark_summary_job_dispatch_failed(
    jobs,
    job: object,
    identity: object,
    *,
    error_code: str = _WORKFLOW_DISPATCH_FAILED_CODE,
    from_statuses: tuple[str, ...] = ("queued",),
) -> DispatchReconciliationResult:
    job_id = getattr(job, "job_id", None)
    document_id = getattr(job, "document_id", None)
    owner_id = getattr(identity, "subject", None)
    job_owner = getattr(job, "owner_id", None)
    if not all(
        isinstance(value, str) and value.strip()
        for value in (job_id, document_id, owner_id)
    ) or not _same_owner(job_owner, owner_id):
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_MISSING_OR_MISMATCH
        )

    try:
        updated = await jobs.update_job(
            job_id,
            expected_owner_id=owner_id,
            expected_document_id=document_id,
            status="failed",
            stage="failed",
            error_code=error_code,
            completed_at=datetime.now(timezone.utc).isoformat(),
            from_statuses=from_statuses,
        )
    except Exception as exc:
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_UNAVAILABLE, exc
        )

    if updated is not None:
        if not _job_matches_identity(
            updated,
            job_id=job_id,
            owner_id=owner_id,
            document_id=document_id,
        ):
            return DispatchReconciliationResult(
                DISPATCH_RECONCILIATION_MISSING_OR_MISMATCH
            )
        return _reconciliation_for_job_state(updated)

    get_job = getattr(jobs, "get_job", None)
    if not callable(get_job):
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_UNAVAILABLE
        )
    try:
        current = await get_job(
            job_id,
            expected_owner_id=owner_id,
            expected_document_id=document_id,
        )
    except Exception as exc:
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_UNAVAILABLE, exc
        )
    if current is None:
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_MISSING_OR_MISMATCH
        )
    if not _job_matches_identity(
        current,
        job_id=job_id,
        owner_id=owner_id,
        document_id=document_id,
    ):
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_MISSING_OR_MISMATCH
        )
    status = getattr(current, "status", None)
    if status in {"completed", "failed"}:
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_ALREADY_TERMINAL
        )
    if status in {"queued", "running"}:
        return DispatchReconciliationResult(
            DISPATCH_RECONCILIATION_UNCONFIRMED
        )
    return DispatchReconciliationResult(
        DISPATCH_RECONCILIATION_UNAVAILABLE
    )


def _summary_job_accepted_dict(job: object) -> dict[str, object]:
    return {
        "job_id": getattr(job, "job_id", None),
        "document_id": getattr(job, "document_id", None),
        "status": getattr(job, "status", None),
        "stage": getattr(job, "stage", None),
        "progress": getattr(job, "progress", None),
        "created_at": getattr(job, "created_at", None),
        "updated_at": getattr(job, "updated_at", None),
    }


def _summary_job_public_dict(job: object) -> dict[str, object]:
    citations = getattr(job, "citations", [])
    if not isinstance(citations, list):
        citations = []
    return {
        "job_id": getattr(job, "job_id", None),
        "document_id": getattr(job, "document_id", None),
        "status": getattr(job, "status", None),
        "stage": getattr(job, "stage", None),
        "progress": getattr(job, "progress", None),
        "summary_text": getattr(job, "summary_text", None),
        "citations": list(citations),
        "error_code": getattr(job, "error_code", None),
        "created_at": getattr(job, "created_at", None),
        "started_at": getattr(job, "started_at", None),
        "completed_at": getattr(job, "completed_at", None),
        "updated_at": getattr(job, "updated_at", None),
    }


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
    _upload_diag(
        "verification_started",
        record.document_id,
        window_seconds=_UPLOAD_VERIFY_WINDOW_SECONDS,
    )
    deadline = _upload_verify_now() + _UPLOAD_VERIFY_WINDOW_SECONDS
    delay = _UPLOAD_VERIFY_INITIAL_DELAY_SECONDS
    last_error: Exception | None = None
    attempt = 0
    while True:
        remaining = deadline - _upload_verify_now()
        if remaining <= 0:
            break
        attempt += 1
        item, state, exc = await _inspect_verified_item(
            ai_client, record, timeout=remaining
        )
        deadline_expired = _upload_verify_now() >= deadline
        if state == "ok" and not deadline_expired:
            outcome = "found"
        elif state == "unavailable":
            outcome = "lookup_unavailable"
        else:
            outcome = "not_found"
        _upload_diag(
            "verification_outcome",
            record.document_id,
            attempt=attempt,
            outcome=outcome,
            lookup_state=state,
            deadline_expired=deadline_expired,
            **(
                _upload_exception_fields(exc)
                if exc is not None
                else {
                    "exception_class": None,
                    "status_code": None,
                    "error_code": None,
                    "reason_code": None,
                }
            ),
        )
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


def _pending_verification_item(record) -> UploadedItem:
    """Trạng thái trung gian khi upload mơ hồ và item chưa xuất hiện."""
    return UploadedItem(
        document_id=record.document_id,
        document_name=record.document_name,
        item_id="",
        key=build_registry_item_key(record.document_id),
        status="verifying",
        chunk_count=0,
        metadata={},
        warnings=[],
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
    metadata = item.metadata if isinstance(item.metadata, Mapping) else {}
    return (
        getattr(item, "metadata_state", "valid") == "valid"
        and isinstance(item.item_id, str)
        and bool(item.item_id.strip())
        and item.document_id == record.document_id
        and item.key == build_registry_item_key(record.document_id)
        and item.document_name == record.document_name
        and metadata.get("document_id") == record.document_id
        and metadata.get("document_name") == record.document_name
        and item.document_id_filterable is True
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
    if item.status == "verifying":
        return (
            f"Đã nhận {item.document_name}; "
            "tài liệu đang được xác minh trên Cloudflare AI Search."
        )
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
        failure_reason = "http_error"
        pending_reason_code = "ambiguous_pending_verification"
        _upload_diag("upload_started", record.document_id)
        try:
            async with AISearchClient.from_env(env) as client:
                item = None
                verified = None
                pending_verification = False
                item_source = "provider_upload"
                try:
                    item = await client.upload_item(
                        filename,
                        content,
                        document_id=record.document_id,
                        item_key=expected_key,
                        document_name=record.document_name,
                    )
                    _upload_diag(
                        "provider_upload_returned",
                        record.document_id,
                        item_id_present=(
                            isinstance(item.item_id, str)
                            and bool(item.item_id.strip())
                        ),
                        key_present=bool(item.key),
                        document_id_present=bool(item.document_id),
                        document_name_present=bool(item.document_name),
                        metadata_present=(
                            isinstance(item.metadata, Mapping)
                            and bool(item.metadata)
                        ),
                        metadata_state=getattr(
                            item, "metadata_state", "valid"
                        ),
                        status=item.status,
                        chunk_count=item.chunk_count,
                    )
                except AISearchRejectedError as exc:
                    _upload_diag(
                        "provider_upload_exception",
                        record.document_id,
                        **_upload_exception_fields(exc),
                    )
                    if getattr(exc, "status_code", None) == 429:
                        retry_after = getattr(exc, "retry_after", None)
                        headers = None
                        if (
                            isinstance(retry_after, str)
                            and retry_after
                            and retry_after.isascii()
                            and retry_after.isdigit()
                            and len(retry_after) <= 10
                        ):
                            headers = {
                                "Retry-After": str(int(retry_after))
                            }
                        failure_reason = "provider_429"
                        _upload_diag(
                            "final_decision",
                            record.document_id,
                            http_status=429,
                            decision="rejected_429",
                            reason_code=failure_reason,
                        )
                        raise HTTPException(
                            status_code=429,
                            detail=(
                                "Cloudflare AI Search đang giới hạn tần suất "
                                "hoặc hạn mức tải lên. Vui lòng thử lại sau."
                            ),
                            headers=headers,
                        ) from exc
                    failure_reason = "provider_rejected"
                    _upload_diag(
                        "final_decision",
                        record.document_id,
                        http_status=502,
                        decision="rejected",
                        reason_code=failure_reason,
                    )
                    raise HTTPException(
                        status_code=502,
                        detail=(
                            "Không thể tải tài liệu lên Cloudflare AI Search."
                        ),
                    ) from exc
                except AISearchUnavailableError as exc:
                    _upload_diag(
                        "provider_upload_exception",
                        record.document_id,
                        **_upload_exception_fields(exc),
                    )
                    # Timeout/mất kết nối/phản hồi mơ hồ: tra cứu exact key
                    # trong cửa sổ giới hạn; nếu chưa thấy item thì giữ
                    # ownership ở trạng thái chờ xác minh thay vì thu hồi.
                    try:
                        verified = await _resolve_upload_item(client, record)
                    except HTTPException as verify_exc:
                        if verify_exc.status_code != 503:
                            raise
                        verified = None
                    if verified is None:
                        pending_verification = True
                        item = _pending_verification_item(record)
                        item_source = "pending_verification"
                    elif _is_terminal_ai_search_status(verified.status):
                        failure_reason = "terminal_indexing_status"
                        _upload_diag(
                            "final_decision",
                            record.document_id,
                            http_status=502,
                            decision="rejected",
                            reason_code=failure_reason,
                        )
                        raise HTTPException(
                            status_code=502,
                            detail=_TERMINAL_INDEXING_DETAIL,
                        ) from exc
                    else:
                        item = _uploaded_item_from_verified(verified, record)
                        item_source = "verified_lookup"
                except AISearchError as exc:
                    _upload_diag(
                        "provider_upload_exception",
                        record.document_id,
                        **_upload_exception_fields(exc),
                    )
                    # Phản hồi provider malformed: fail closed và thu hồi.
                    failure_reason = "malformed_provider_response"
                    _upload_diag(
                        "final_decision",
                        record.document_id,
                        http_status=502,
                        decision="rejected",
                        reason_code=failure_reason,
                    )
                    raise HTTPException(
                        status_code=502,
                        detail=_UPLOAD_VERIFICATION_DETAIL,
                    ) from exc

                provider_metadata_state = getattr(
                    item, "metadata_state", "valid"
                )
                metadata_null_pending = (
                    not pending_verification
                    and provider_metadata_state == "null"
                    and item.status in {"queued", "running", "completed"}
                    and not _is_terminal_ai_search_status(item.status)
                    and isinstance(item.item_id, str)
                    and bool(item.item_id.strip())
                    and item.key == expected_key
                )
                if metadata_null_pending:
                    _upload_diag(
                        "item_validation",
                        record.document_id,
                        source="provider_metadata_null",
                        pending_verification=True,
                        validation_passed=False,
                        **_upload_validation_fields(item, record),
                    )
                    pending_verification = True
                    pending_reason_code = "provider_metadata_null"
                    item = _pending_verification_item(record)
                    item_source = "provider_metadata_null"
                elif (
                    not pending_verification
                    and provider_metadata_state == "invalid"
                    and not _is_terminal_ai_search_status(item.status)
                ):
                    _upload_diag(
                        "item_validation",
                        record.document_id,
                        source=item_source,
                        pending_verification=False,
                        validation_passed=False,
                        **_upload_validation_fields(item, record),
                    )
                    failure_reason = "invalid_provider_metadata"
                    _upload_diag(
                        "final_decision",
                        record.document_id,
                        http_status=502,
                        decision="rejected",
                        reason_code=failure_reason,
                    )
                    raise HTTPException(
                        status_code=502,
                        detail=_UPLOAD_VERIFICATION_DETAIL,
                    )
                else:
                    validation_passed = _uploaded_item_matches(item, record)
                    _upload_diag(
                        "item_validation",
                        record.document_id,
                        source=item_source,
                        pending_verification=pending_verification,
                        validation_passed=validation_passed,
                        **_upload_validation_fields(item, record),
                    )
                if not pending_verification:
                    if _is_terminal_ai_search_status(item.status):
                        failure_reason = "terminal_indexing_status"
                        _upload_diag(
                            "final_decision",
                            record.document_id,
                            http_status=502,
                            decision="rejected",
                            reason_code=failure_reason,
                        )
                        raise HTTPException(
                            status_code=502,
                            detail=_TERMINAL_INDEXING_DETAIL,
                        )
                    if not validation_passed:
                        failure_reason = "item_validation_failed"
                        _upload_diag(
                            "final_decision",
                            record.document_id,
                            http_status=502,
                            decision="rejected",
                            reason_code=failure_reason,
                        )
                        raise HTTPException(
                            status_code=502,
                            detail=_UPLOAD_VERIFICATION_DETAIL,
                        )
        except HTTPException:
            await _revoke_with_diag(
                registry,
                access_token,
                identity,
                record.document_id,
                reason_code=failure_reason,
            )
            raise
        except AISearchConfigError as exc:
            failure_reason = "ai_search_config_error"
            _upload_diag(
                "final_decision",
                record.document_id,
                http_status=503,
                decision="config_error",
                reason_code=failure_reason,
            )
            http_error = HTTPException(
                status_code=503,
                detail="AI Search chưa được cấu hình trên Worker.",
            )
            await _revoke_with_diag(
                registry,
                access_token,
                identity,
                record.document_id,
                reason_code=failure_reason,
            )
            raise http_error from exc
        except PDFValidationError as exc:
            failure_reason = "pdf_validation_failed"
            _upload_diag(
                "final_decision",
                record.document_id,
                http_status=400,
                decision="validation_error",
                reason_code=failure_reason,
            )
            http_error = HTTPException(status_code=400, detail=str(exc))
            await _revoke_with_diag(
                registry,
                access_token,
                identity,
                record.document_id,
                reason_code=failure_reason,
            )
            raise http_error from exc
        except Exception as exc:
            failure_reason = "unexpected_exception"
            _upload_diag(
                "upload_unexpected_exception",
                record.document_id,
                exception_class=type(exc).__name__,
            )
            _upload_diag(
                "final_decision",
                record.document_id,
                http_status=502,
                decision="error",
                reason_code=failure_reason,
            )
            http_error = HTTPException(
                status_code=502,
                detail=_UPLOAD_VERIFICATION_DETAIL,
            )
            await _revoke_with_diag(
                registry,
                access_token,
                identity,
                record.document_id,
                reason_code=failure_reason,
            )
            raise http_error from exc

    response_status = (
        202 if item.status in {"verifying", "queued", "running"} else 200
    )
    final_reason = (
        pending_reason_code
        if pending_verification
        else (
            "upload_accepted_pending"
            if response_status == 202
            else "upload_completed"
        )
    )
    _upload_diag(
        "final_decision",
        record.document_id,
        http_status=response_status,
        decision=(
            "verifying_pending"
            if pending_verification
            else ("accepted_pending" if response_status == 202 else "accepted")
        ),
        reason_code=final_reason,
    )
    _upload_diag(
        "registry_decision",
        record.document_id,
        decision="kept_active",
        reason_code=final_reason,
    )
    return JSONResponse(
        status_code=response_status,
        content={
            "message": _upload_message(item),
            "document_id": record.document_id,
            "document_name": record.document_name,
            "status": item.status,
            "chunk_count": item.chunk_count,
            "searchable": False if pending_verification else item.searchable,
            "retrieval_ready": (
                False if pending_verification else item.retrieval_ready
            ),
            "document_id_filterable": (
                False if pending_verification else item.document_id_filterable
            ),
            "warnings": [warning.to_dict() for warning in item.warnings],
            "document_id_warnings": [
                warning.to_dict() for warning in item.document_id_warnings
            ],
        },
    )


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

    Mỗi trang dùng một truy vấn batch AI Search theo đúng danh sách
    document_id thuộc registry của người dùng đã xác thực.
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

    rows_by_id = {row.document_id: row for row in active_rows}
    items_by_document_id = {}
    try:
        async with AISearchClient.from_env(env) as client:
            item_page = await client.list_items(
                page=1,
                per_page=MAX_DOCUMENTS_PAGE_SIZE,
                metadata_filter={
                    "document_id": {
                        "$in": [row.document_id for row in active_rows]
                    }
                },
                source="builtin",
            )
        for item in item_page.items:
            item_document_id = getattr(item, "document_id", None)
            if not isinstance(item_document_id, str):
                continue
            row = rows_by_id.get(item_document_id)
            if row is None:
                continue
            if not _item_metadata_matches(item, row):
                continue
            items_by_document_id.setdefault(item_document_id, item)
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

    documents: list[dict[str, object]] = []
    for row in active_rows:
        item = items_by_document_id.get(row.document_id)
        if item is None:
            documents.append(
                {
                    "document_id": row.document_id,
                    "document_name": row.document_name,
                    "chunk_count": 0,
                    "status": "verifying",
                    "searchable": False,
                }
            )
            continue
        searchable = (
            item.status == "completed"
            and _item_filterable(item)
            and item.chunks_count > 0
        )
        documents.append(
            {
                "document_id": row.document_id,
                "document_name": row.document_name,
                "chunk_count": item.chunks_count,
                "status": item.status,
                "searchable": searchable,
            }
        )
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


@app.post("/documents/{document_id}/summary")
async def create_document_summary(request: Request, document_id: str):
    """Tạo summary job đã xác thực và dispatch Workflow theo job_id."""
    env = _worker_env(request)
    identity, access_token = await _authenticated_request(request, env)
    await _enforce_rate_limit(env, identity, SUMMARY_JOB_CREATE_ROUTE)

    try:
        canonical_document_id = validate_document_id(document_id)
    except SummaryJobsValidationError as exc:
        raise _missing_document_http() from exc

    async with _registry_session(env) as registry:
        record = await _get_active_owned_record(
            registry, access_token, identity, canonical_document_id
        )
    if record is None:
        raise _missing_document_http()
    if (
        record.document_id != canonical_document_id
        or not _same_owner(record.owner_id, identity.subject)
    ):
        raise HTTPException(
            status_code=502,
            detail="Dữ liệu kho tài liệu không hợp lệ.",
        )

    try:
        async with AISearchClient.from_env(env) as client:
            item, item_state, item_error = await _inspect_verified_item(
                client, record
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

    if item_state == "unavailable":
        raise HTTPException(
            status_code=503,
            detail="Không thể xác minh tài liệu trên Cloudflare AI Search.",
        ) from item_error
    if item_state == "missing":
        raise _missing_document_http()
    if item_state != "ok":
        raise HTTPException(
            status_code=409,
            detail=_SUMMARY_DOCUMENT_NOT_READY_DETAIL,
        )
    if not (
        item.status == "completed"
        and _item_filterable(item)
        and item.chunks_count > 0
    ):
        raise HTTPException(
            status_code=409,
            detail=_SUMMARY_DOCUMENT_NOT_READY_DETAIL,
        )

    async with _summary_jobs_session(env) as jobs:
        job = await jobs.create_queued_job(
            owner_id=identity.subject,
            document_id=record.document_id,
        )
        if (
            not _same_owner(getattr(job, "owner_id", None), identity.subject)
            or getattr(job, "document_id", None) != record.document_id
        ):
            raise HTTPException(
                status_code=502,
                detail=_SUMMARY_UPSTREAM_ERROR_DETAIL,
            )
        try:
            await _dispatch_summary_workflow(env, job)
        except _SummaryWorkflowTerminalError as exc:
            await _mark_summary_job_dispatch_failed(
                jobs,
                job,
                identity,
                error_code=_WORKFLOW_TERMINAL_RECONCILE_CODE,
                from_statuses=("queued", "running"),
            )
            raise HTTPException(
                status_code=503,
                detail=_SUMMARY_DISPATCH_FAILED_DETAIL,
            ) from exc
        except _SummaryWorkflowDispatchError as exc:
            if exc.mark_job_failed:
                await _mark_summary_job_dispatch_failed(
                    jobs, job, identity
                )
            raise HTTPException(
                status_code=503,
                detail=_SUMMARY_DISPATCH_FAILED_DETAIL,
            ) from exc
        content = _summary_job_accepted_dict(job)

    return JSONResponse(
        status_code=202,
        content=content,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/summary-jobs/{job_id}")
async def get_summary_job(request: Request, job_id: str):
    """Đọc trạng thái summary job của chính người dùng bằng RLS."""
    env = _worker_env(request)
    identity, access_token = await _authenticated_request(request, env)
    await _enforce_rate_limit(env, identity, SUMMARY_JOB_GET_ROUTE)

    try:
        canonical_job_id = validate_job_id(job_id)
    except SummaryJobsValidationError as exc:
        raise _missing_summary_job_http() from exc

    async with _summary_jobs_session(env) as jobs:
        job = await jobs.get_owned_job(
            access_token,
            canonical_job_id,
            owner_id=identity.subject,
        )
    if job is None:
        raise _missing_summary_job_http()
    if (
        not _same_owner(getattr(job, "owner_id", None), identity.subject)
        or getattr(job, "job_id", None) != canonical_job_id
    ):
        raise _missing_summary_job_http()

    return JSONResponse(
        content=_summary_job_public_dict(job),
        headers={"Cache-Control": "no-store"},
    )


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
