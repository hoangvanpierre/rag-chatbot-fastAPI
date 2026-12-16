"""Adapter Cloudflare AI Search cho Python Worker.

Module này chỉ chịu trách nhiệm gọi REST API của Cloudflare AI Search:
upload item, liệt kê item và tìm chunk. Không chứa logic sinh câu trả lời,
không đọc/ghi file cục bộ và không dùng ChromaDB.

Cấu hình lấy từ Worker environment:
- CLOUDFLARE_ACCOUNT_ID
- CLOUDFLARE_API_TOKEN
- AI_SEARCH_INSTANCE
- AI_SEARCH_NAMESPACE (mặc định: "default")
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from document_names import (
    build_registry_item_key,
    canonical_document_name,
    is_canonical_document_name,
)
from workers_http import create_async_client

DEFAULT_BASE_URL = "https://api.cloudflare.com/client/v4"
DEFAULT_NAMESPACE = "default"
DEFAULT_TIMEOUT_SECONDS = 30.0

MAX_PDF_SIZE = 4 * 1024 * 1024  # 4 MiB
PDF_SIGNATURE = b"%PDF-"
SIGNATURE_WINDOW = 1024
MAX_UPLOAD_FILENAME_LENGTH = 128

VALID_ITEM_STATUSES = frozenset(
    {"queued", "running", "completed", "error", "skipped", "outdated"}
)
SEARCHABLE_STATUS = "completed"
_STATUS_PRIORITY = {
    "completed": 6,
    "running": 5,
    "queued": 4,
    "error": 3,
    "skipped": 2,
    "outdated": 1,
}

RECOGNIZED_UPLOAD_WARNING_CODES = frozenset(
    {
        "custom_metadata_value_not_indexed",
        "custom_metadata_field_not_filterable",
    }
)

_REQUIRED_ENV_NAMES = (
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_API_TOKEN",
    "AI_SEARCH_INSTANCE",
)


class AISearchError(Exception):
    """Lỗi AI Search đã được làm sạch, không chứa token hay body upstream."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: str | None = None,
        error_code: object | None = None,
        reason_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.error_code = error_code
        self.reason_code = reason_code


class AISearchUnavailableError(AISearchError):
    """Timeout, lỗi kết nối hoặc 408/499/5xx: upload có thể chưa rõ ràng."""


class AISearchRejectedError(AISearchError):
    """AI Search từ chối rõ ràng (4xx hoặc success=false)."""


class AISearchConfigError(AISearchError):
    """Thiếu hoặc sai cấu hình AI Search."""


class PDFValidationError(ValueError):
    """File upload không đáp ứng ràng buộc PDF."""


def _env_get(env: object | None, name: str) -> object | None:
    """Đọc biến môi trường từ dict hoặc object binding của Worker."""
    if env is None:
        return None
    if isinstance(env, Mapping):
        return env.get(name)
    return getattr(env, name, None)


def _clean(value: object | None) -> str:
    if value is None:
        return ""
    return str(value).strip()


@dataclass(frozen=True, slots=True)
class AISearchConfig:
    account_id: str
    api_token: str
    instance: str
    namespace: str = DEFAULT_NAMESPACE
    base_url: str = DEFAULT_BASE_URL

    def __post_init__(self) -> None:
        object.__setattr__(self, "account_id", _clean(self.account_id))
        object.__setattr__(self, "api_token", _clean(self.api_token))
        object.__setattr__(self, "instance", _clean(self.instance))
        object.__setattr__(self, "namespace", _clean(self.namespace) or DEFAULT_NAMESPACE)
        object.__setattr__(self, "base_url", _clean(self.base_url).rstrip("/") or DEFAULT_BASE_URL)

        values = {
            "CLOUDFLARE_ACCOUNT_ID": self.account_id,
            "CLOUDFLARE_API_TOKEN": self.api_token,
            "AI_SEARCH_INSTANCE": self.instance,
        }
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise AISearchConfigError(
                "Thiếu cấu hình AI Search: " + ", ".join(missing)
            )

    @classmethod
    def from_env(cls, env: object | None) -> "AISearchConfig":
        """Tạo cấu hình từ Worker environment, không hardcode credential."""
        return cls(
            account_id=_clean(_env_get(env, "CLOUDFLARE_ACCOUNT_ID")),
            api_token=_clean(_env_get(env, "CLOUDFLARE_API_TOKEN")),
            instance=_clean(_env_get(env, "AI_SEARCH_INSTANCE")),
            namespace=_clean(_env_get(env, "AI_SEARCH_NAMESPACE")) or DEFAULT_NAMESPACE,
        )


def _as_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
    return default


def _as_optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    result = _as_int(value, default=-1)
    return result if result >= 0 else None


def _as_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _as_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


_UPLOAD_DIAG_PREFIX = "[rag-upload-diag]"


def _upload_diag(event: str, **fields: object) -> None:
    """Ghi log chẩn đoán upload có cấu trúc, chỉ gồm trường an toàn."""
    payload: dict[str, object] = {"event": event}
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


def _error_code_from_payload(payload: Mapping[str, Any]) -> int | None:
    errors = payload.get("errors")
    if not isinstance(errors, list):
        return None
    for item in errors:
        if not isinstance(item, Mapping):
            continue
        code = item.get("code")
        if isinstance(code, bool):
            continue
        if isinstance(code, int):
            return code
        if isinstance(code, str):
            text = code.strip()
            if text and len(text) <= 10 and text.isascii() and text.isdigit():
                return int(text)
    return None


def _positive_timeout(value: object) -> float | None:
    """Chuẩn hóa timeout per-request; None giữ timeout mặc định của client."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout phải là số dương hữu hạn")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("timeout phải là số dương hữu hạn")
    return number


def normalize_status(value: object, *, default: str = "error") -> str:
    """Chuẩn hóa trạng thái index; trạng thái lạ không được coi là searchable."""
    status = _clean(value).lower()
    if status in VALID_ITEM_STATUSES:
        return status
    return default


@dataclass(frozen=True, slots=True)
class UploadWarning:
    """Cảnh báo metadata do AI Search trả về sau khi upload.

    Chỉ giữ các trường an toàn và có giới hạn độ dài; không giữ nguyên toàn bộ
    payload upstream để tránh vô tình làm lộ dữ liệu không cần thiết.
    """

    code: str
    field: str | None = None
    expected_type: str | None = None
    affects_document_id: bool = False

    @property
    def recognized(self) -> bool:
        return self.code in RECOGNIZED_UPLOAD_WARNING_CODES

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "field": self.field,
            "expected_type": self.expected_type,
            "affects_document_id": self.affects_document_id,
            "recognized": self.recognized,
        }


def _parse_upload_warnings(value: object) -> list[UploadWarning]:
    """Chuẩn hóa danh sách warnings của POST /items."""
    if not isinstance(value, list):
        return []

    warnings: list[UploadWarning] = []
    for raw in value:
        if not isinstance(raw, Mapping):
            continue
        code = _as_str(raw.get("code"))
        if not code:
            continue
        field_name = _as_str(raw.get("field"))
        expected_type = _as_str(raw.get("expected_type"))
        warnings.append(
            UploadWarning(
                code=code[:128],
                field=field_name[:256] if field_name else None,
                expected_type=expected_type[:64] if expected_type else None,
                affects_document_id=field_name == "document_id",
            )
        )
    return warnings


def sanitize_filename(filename: str | None) -> str:
    """Làm sạch tên file để dùng trong metadata/key, không dùng làm đường dẫn."""
    if not filename:
        return "document.pdf"

    base = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
    base = re.sub(r"[^\w.\- ]", "_", base, flags=re.UNICODE)
    base = base.strip(" .")
    if not base:
        base = "document.pdf"

    if len(base) > MAX_UPLOAD_FILENAME_LENGTH:
        suffix = ".pdf" if base.lower().endswith(".pdf") else ""
        stem = base[: -len(suffix)] if suffix else base
        keep = MAX_UPLOAD_FILENAME_LENGTH - len(suffix)
        base = (stem[:keep].rstrip(" .") or "document") + suffix

    return base


def build_item_key(document_id: str, document_name: str) -> str:
    """Tạo item key duy nhất: UUID + tên file đã sanitize, tối đa 128 ký tự."""
    suffix = ".pdf" if document_name.lower().endswith(".pdf") else ""
    stem = document_name[: -len(suffix)] if suffix else document_name
    prefix = f"{document_id}-"
    available = MAX_UPLOAD_FILENAME_LENGTH - len(prefix) - len(suffix)
    if available < 1:
        return f"{document_id}-document.pdf"[0:MAX_UPLOAD_FILENAME_LENGTH]
    safe_stem = stem[:available].rstrip(" .") or "document"
    return f"{prefix}{safe_stem}{suffix}"


def validate_pdf(filename: str | None, content: bytes) -> str:
    """Kiểm tra extension, kích thước, file rỗng và chữ ký PDF.

    Trả về tên file đã sanitize. Không đọc/ghi filesystem và không dùng pypdf.
    """
    safe_name = sanitize_filename(filename)
    if not safe_name.lower().endswith(".pdf"):
        raise PDFValidationError("Chỉ nhận file PDF (phần mở rộng .pdf)")

    if len(content) > MAX_PDF_SIZE:
        raise PDFValidationError("File quá lớn (tối đa 4 MB)")

    if not content:
        raise PDFValidationError("File rỗng, không có nội dung để xử lý")

    if PDF_SIGNATURE not in content[:SIGNATURE_WINDOW]:
        raise PDFValidationError(
            "Nội dung không phải file PDF hợp lệ (không tìm thấy chữ ký %PDF-)"
        )

    return safe_name


@dataclass(frozen=True, slots=True)
class UploadedItem:
    document_id: str
    document_name: str
    item_id: str
    key: str
    status: str
    chunk_count: int = 0
    metadata: dict[str, Any] | None = field(default_factory=dict)
    error: str | None = None
    warnings: list[UploadWarning] = field(default_factory=list)
    metadata_state: str = "valid"

    @property
    def metadata_is_valid(self) -> bool:
        return self.metadata_state == "valid"

    @property
    def metadata_is_null(self) -> bool:
        return self.metadata_state == "null"

    @property
    def metadata_is_invalid(self) -> bool:
        return self.metadata_state == "invalid"

    @property
    def document_id_warnings(self) -> list[UploadWarning]:
        return [w for w in self.warnings if w.affects_document_id]

    @property
    def document_id_filterable(self) -> bool:
        """False nếu có bất kỳ warning nào liên quan tới document_id."""
        return not any(w.affects_document_id for w in self.warnings)

    @property
    def is_document_id_filterable(self) -> bool:
        return self.document_id_filterable

    @property
    def searchable(self) -> bool:
        """Chỉ completed, filter được và có chunk mới coi là sẵn sàng."""
        return (
            self.status == SEARCHABLE_STATUS
            and self.document_id_filterable
            and self.chunk_count > 0
        )

    @property
    def retrieval_ready(self) -> bool:
        return self.searchable

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "item_id": self.item_id,
            "key": self.key,
            "status": self.status,
            "chunk_count": self.chunk_count,
            "searchable": self.searchable,
            "retrieval_ready": self.retrieval_ready,
            "document_id_filterable": self.document_id_filterable,
            "warnings": [warning.to_dict() for warning in self.warnings],
            "document_id_warnings": [
                warning.to_dict() for warning in self.document_id_warnings
            ],
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


@dataclass(frozen=True, slots=True)
class ItemRecord:
    id: str
    key: str
    status: str
    chunks_count: int
    metadata: dict[str, Any] = field(default_factory=dict)
    file_size: int | None = None
    error: str | None = None
    created_at: str | None = None
    last_seen_at: str | None = None
    source_id: str | None = None
    warnings: list[UploadWarning] = field(default_factory=list)

    @property
    def document_id(self) -> str | None:
        return _as_str(self.metadata.get("document_id"))

    @property
    def document_name(self) -> str | None:
        return _as_str(self.metadata.get("document_name"))

    @property
    def document_id_filterable(self) -> bool:
        return not any(
            warning.affects_document_id for warning in self.warnings
        )

    @property
    def searchable(self) -> bool:
        return (
            self.status == SEARCHABLE_STATUS
            and self.document_id_filterable
            and self.chunks_count > 0
        )

    def to_document(self) -> dict[str, Any]:
        document_id = self.document_id
        if not document_id:
            raise AISearchError("Item AI Search thiếu metadata document_id")
        return {
            "document_id": document_id,
            "document_name": self.document_name or self.key or document_id,
            "chunk_count": self.chunks_count,
            "status": self.status,
            "searchable": self.searchable,
        }

    def __getitem__(self, key: str) -> Any:
        if key in {
            "document_id",
            "document_name",
            "chunk_count",
            "status",
            "searchable",
        }:
            return self.to_document()[key]
        return getattr(self, key)


@dataclass(frozen=True, slots=True)
class ItemPage:
    items: list[ItemRecord]
    page: int
    per_page: int
    total_count: int
    count: int

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> ItemRecord:
        return self.items[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [
                {
                    "document_id": item.document_id,
                    "document_name": item.document_name or item.key or item.id,
                    "chunk_count": item.chunks_count,
                    "status": item.status,
                    "searchable": item.searchable,
                }
                for item in self.items
            ],
            "page": self.page,
            "per_page": self.per_page,
            "total_count": self.total_count,
            "count": self.count,
        }


@dataclass(frozen=True, slots=True)
class SearchChunk:
    text: str
    score: float | None = None
    chunk_id: str | None = None
    document_id: str | None = None
    document_name: str | None = None
    item_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.chunk_id,
            "text": self.text,
            "score": self.score,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "item_key": self.item_key,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


class AISearchClient:
    """Client bất đồng bộ cho Cloudflare AI Search REST API."""

    def __init__(
        self,
        config: AISearchConfig | object | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(config, AISearchConfig):
            config = AISearchConfig.from_env(config)
        self._config = config
        self._owns_client = http_client is None
        self._client = create_async_client(
            http_client=http_client,
            timeout=timeout,
        )

    @classmethod
    def from_env(
        cls,
        env: object | None,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> "AISearchClient":
        return cls(env, http_client=http_client, timeout=timeout)

    @property
    def config(self) -> AISearchConfig:
        return self._config

    async def __aenter__(self) -> "AISearchClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _url(self, suffix: str) -> str:
        account = quote(self._config.account_id, safe="")
        namespace = quote(self._config.namespace, safe="")
        instance = quote(self._config.instance, safe="")
        base = self._config.base_url.rstrip("/")
        return (
            f"{base}/accounts/{account}/ai-search/namespaces/{namespace}"
            f"/instances/{instance}{suffix}"
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._config.api_token}",
            "Accept": "application/json",
        }

    def _redact(self, text: str) -> str:
        token = self._config.api_token
        return text.replace(token, "***") if token else text

    def _error_messages(self, payload: Mapping[str, Any]) -> list[str]:
        messages: list[str] = []
        errors = payload.get("errors")
        if isinstance(errors, list):
            for error in errors:
                if isinstance(error, Mapping):
                    message = error.get("message")
                    if isinstance(message, str) and message.strip():
                        messages.append(message.strip())
                elif isinstance(error, str) and error.strip():
                    messages.append(error.strip())
        direct = payload.get("error")
        if isinstance(direct, str) and direct.strip():
            messages.append(direct.strip())
        return messages

    def _error_from_payload(
        self,
        payload: Mapping[str, Any],
        *,
        status_code: int | None = None,
    ) -> AISearchError:
        messages = self._error_messages(payload)
        detail = "; ".join(messages)[:500] or "không có chi tiết"
        detail = self._redact(detail)
        error_code = _error_code_from_payload(payload)
        if status_code is None:
            return AISearchError(
                f"Cloudflare AI Search báo lỗi: {detail}",
                error_code=error_code,
            )
        return AISearchError(
            f"Cloudflare AI Search trả về lỗi HTTP {status_code}: {detail}",
            status_code=status_code,
            error_code=error_code,
        )

    @staticmethod
    def _safe_retry_after(response: httpx.Response) -> str | None:
        raw = response.headers.get("retry-after")
        if not isinstance(raw, str):
            return None
        value = raw.strip()
        if (
            not value
            or not value.isascii()
            or not value.isdigit()
            or len(value) > 10
        ):
            return None
        return str(int(value))

    def _http_error(
        self,
        response: httpx.Response,
        *,
        reject_429: bool = False,
    ) -> AISearchError:
        payload: Mapping[str, Any] = {}
        try:
            decoded = response.json()
            if isinstance(decoded, Mapping):
                payload = decoded
        except ValueError:
            payload = {}
        error = self._error_from_payload(
            payload, status_code=response.status_code
        )
        if response.status_code == 429 and reject_429:
            return AISearchRejectedError(
                str(error),
                status_code=429,
                retry_after=self._safe_retry_after(response),
                error_code=getattr(error, "error_code", None),
            )
        if response.status_code in {408, 429, 499} or response.status_code >= 500:
            return AISearchUnavailableError(
                str(error),
                status_code=response.status_code,
                error_code=getattr(error, "error_code", None),
            )
        return AISearchRejectedError(
            str(error),
            status_code=response.status_code,
            error_code=getattr(error, "error_code", None),
        )

    def _decode_payload(self, response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise AISearchError(
                "Cloudflare AI Search trả về JSON không hợp lệ.",
                reason_code="provider_invalid_json",
            ) from exc

        if not isinstance(payload, dict):
            raise AISearchError(
                "Cloudflare AI Search trả về cấu trúc JSON không hợp lệ.",
                reason_code="provider_invalid_payload_shape",
            )

        if payload.get("success") is False:
            error = self._error_from_payload(payload)
            raise AISearchRejectedError(
                str(error),
                error_code=getattr(error, "error_code", None),
                reason_code="provider_success_false",
            ) from error

        return payload

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        reject_429: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            response = await self._client.request(
                method, url, headers=self._headers(), **kwargs
            )
        except httpx.TimeoutException as exc:
            raise AISearchUnavailableError(
                "Cloudflare AI Search không phản hồi trong thời gian cho phép."
            ) from exc
        except httpx.HTTPError as exc:
            raise AISearchUnavailableError(
                "Không thể kết nối tới Cloudflare AI Search."
            ) from exc

        if not 200 <= response.status_code < 300:
            raise self._http_error(response, reject_429=reject_429)

        return self._decode_payload(response)

    async def upload_item(
        self,
        filename: str,
        content: bytes,
        *,
        document_id: str | None = None,
        item_key: str | None = None,
        document_name: str | None = None,
        wait_for_completion: bool = False,
    ) -> UploadedItem:
        """Upload một PDF và trả về item đã được gắn document_id duy nhất.

        Worker Task 1.2 truyền document_id lấy từ registry và item_key xác
        định ``{document_id}-document.pdf``. Khi không truyền document_id,
        hành vi cũ (tự sinh UUID) vẫn được giữ cho adapter độc lập.
        """
        safe_name = validate_pdf(filename, content)
        if document_id is None:
            if item_key is not None:
                raise AISearchRejectedError(
                    "item_key chỉ được cung cấp cùng document_id."
                )
            document_id = str(uuid.uuid4())
            item_key = build_item_key(document_id, safe_name)
            metadata_name = (
                document_name if document_name is not None else safe_name
            )
        else:
            try:
                document_id = str(uuid.UUID(document_id))
            except (ValueError, AttributeError, TypeError) as exc:
                raise AISearchRejectedError(
                    "document_id không hợp lệ."
                ) from exc
            expected_key = build_registry_item_key(document_id)
            if item_key is None:
                item_key = expected_key
            elif item_key != expected_key:
                raise AISearchRejectedError(
                    "item_key không khớp với document_id."
                )
            if document_name is None:
                metadata_name = canonical_document_name(filename)
            elif not is_canonical_document_name(document_name):
                raise AISearchRejectedError("document_name không hợp lệ.")
            else:
                metadata_name = document_name

        metadata = {
            "document_id": document_id,
            "document_name": metadata_name,
        }

        data: dict[str, str] = {
            "metadata": json.dumps(metadata, ensure_ascii=False),
        }
        if wait_for_completion:
            data["wait_for_completion"] = "true"

        payload = await self._request_json(
            "POST",
            self._url("/items"),
            reject_429=True,
            data=data,
            files={"file": (item_key, content, "application/pdf")},
        )

        result = payload.get("result")
        result_is_dict = isinstance(result, dict)
        result_has_metadata = result_is_dict and "metadata" in result
        raw_result_metadata = (
            result.get("metadata") if result_is_dict else None
        )
        metadata_is_dict = isinstance(raw_result_metadata, dict)
        if result_has_metadata and raw_result_metadata is None:
            metadata_state = "null"
        elif metadata_is_dict:
            metadata_state = "valid"
        else:
            metadata_state = "invalid"
        _upload_diag(
            "provider_upload_response_received",
            document_id=document_id,
            result_is_dict=result_is_dict,
            result_has_id=result_is_dict and "id" in result,
            result_has_key=result_is_dict and "key" in result,
            result_has_status=result_is_dict and "status" in result,
            result_has_chunks_count=(
                result_is_dict and "chunks_count" in result
            ),
            result_has_metadata=result_has_metadata,
            metadata_is_dict=metadata_is_dict,
            metadata_is_null=metadata_state == "null",
            metadata_state=metadata_state,
            metadata_has_document_id=(
                metadata_is_dict and "document_id" in raw_result_metadata
            ),
            metadata_has_document_name=(
                metadata_is_dict and "document_name" in raw_result_metadata
            ),
        )
        if not result_is_dict:
            raise AISearchError(
                "Cloudflare AI Search trả về kết quả upload không hợp lệ.",
                reason_code="provider_upload_result_not_object",
            )

        if metadata_state == "valid":
            returned_metadata: dict[str, Any] | None = raw_result_metadata
        elif metadata_state == "null":
            returned_metadata = None
        else:
            returned_metadata = {}

        if isinstance(returned_metadata, dict):
            returned_document_id = _as_str(
                returned_metadata.get("document_id")
            )
            returned_name = _as_str(returned_metadata.get("document_name"))
        else:
            returned_document_id = None
            returned_name = None
        error = _as_str(result.get("error"))
        raw_warnings = result.get("warnings")
        if raw_warnings is None:
            raw_warnings = payload.get("warnings")
        warnings = _parse_upload_warnings(raw_warnings)

        return UploadedItem(
            document_id=returned_document_id or "",
            document_name=returned_name or "",
            item_id=_as_str(result.get("id")) or "",
            key=_as_str(result.get("key")) or "",
            status=normalize_status(result.get("status"), default="error"),
            chunk_count=max(0, _as_int(result.get("chunks_count"), 0)),
            metadata=returned_metadata,
            error=error,
            warnings=warnings,
            metadata_state=metadata_state,
        )

    @staticmethod
    def _item_from_dict(data: Mapping[str, Any]) -> ItemRecord:
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        return ItemRecord(
            id=_as_str(data.get("id")) or "",
            key=_as_str(data.get("key")) or "",
            status=normalize_status(data.get("status"), default="error"),
            chunks_count=max(0, _as_int(data.get("chunks_count"), 0)),
            metadata=metadata,
            file_size=_as_optional_int(data.get("file_size")),
            error=_as_str(data.get("error")),
            created_at=_as_str(data.get("created_at")),
            last_seen_at=_as_str(data.get("last_seen_at")),
            source_id=_as_str(data.get("source_id")),
            warnings=_parse_upload_warnings(data.get("warnings")),
        )

    async def list_items(
        self,
        *,
        page: int = 1,
        per_page: int = 20,
        status: str | None = None,
        search: str | None = None,
        item_id: str | None = None,
        key: str | None = None,
        metadata_filter: Mapping[str, Any] | str | None = None,
        source: str | None = "builtin",
        timeout: float | None = None,
    ) -> ItemPage:
        """Liệt kê một trang item; mặc định chỉ lấy source "builtin"."""
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError("page phải là số nguyên >= 1")
        if (
            isinstance(per_page, bool)
            or not isinstance(per_page, int)
            or not 1 <= per_page <= 50
        ):
            raise ValueError("per_page phải nằm trong khoảng 1-50")
        request_timeout = _positive_timeout(timeout)

        params: dict[str, Any] = {"page": page, "per_page": per_page}
        if status is not None:
            normalized = normalize_status(status, default="")
            if not normalized:
                raise ValueError(
                    "status phải là một trong: " + ", ".join(sorted(VALID_ITEM_STATUSES))
                )
            params["status"] = normalized
        if search:
            params["search"] = str(search)
        if item_id:
            params["item_id"] = str(item_id)
        if key:
            params["key"] = str(key)
        if metadata_filter is not None:
            if isinstance(metadata_filter, Mapping):
                params["metadata_filter"] = json.dumps(
                    dict(metadata_filter), separators=(",", ":"), ensure_ascii=False
                )
            elif isinstance(metadata_filter, str) and metadata_filter.strip():
                params["metadata_filter"] = metadata_filter.strip()
            else:
                raise ValueError("metadata_filter phải là dict hoặc JSON string")
        if source is not None:
            source_value = _clean(source)
            if source_value:
                params["source"] = source_value

        request_kwargs: dict[str, Any] = {"params": params}
        if request_timeout is not None:
            request_kwargs["timeout"] = request_timeout
        payload = await self._request_json(
            "GET", self._url("/items"), **request_kwargs
        )

        raw_items = payload.get("result")
        if raw_items is None:
            raw_items = []
        if not isinstance(raw_items, list):
            raise AISearchError(
                "Cloudflare AI Search trả về danh sách item không hợp lệ."
            )

        items = [
            self._item_from_dict(item)
            for item in raw_items
            if isinstance(item, Mapping)
        ]

        result_info = payload.get("result_info")
        if not isinstance(result_info, Mapping):
            result_info = {}

        return ItemPage(
            items=items,
            page=_as_int(result_info.get("page"), page),
            per_page=_as_int(result_info.get("per_page"), per_page),
            total_count=_as_int(result_info.get("total_count"), len(items)),
            count=_as_int(result_info.get("count"), len(items)),
        )

    async def find_item_by_key(
        self,
        key: str,
        *,
        timeout: float | None = None,
    ) -> ItemRecord | None:
        """Tra cứu chính xác một item bằng key + source=builtin (Beta API).

        Chỉ đọc một trang có giới hạn, không fallback sang list toàn bộ.
        Lỗi HTTP/transport của Items List Beta được ném ra dưới dạng
        AISearchError để caller coi là dịch vụ xác minh không khả dụng.
        """
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key không được rỗng")
        normalized_key = key.strip()
        page = await self.list_items(
            page=1,
            per_page=50,
            key=normalized_key,
            source="builtin",
            timeout=timeout,
        )
        matches = [item for item in page.items if item.key == normalized_key]
        if not matches:
            return None
        if len(matches) > 1:
            raise AISearchError(
                "Cloudflare AI Search trả về nhiều item cùng key."
            )
        return matches[0]

    async def list_all_items(
        self,
        *,
        per_page: int = 50,
        status: str | None = None,
        source: str | None = "builtin",
    ) -> list[ItemRecord]:
        """Lấy toàn bộ item qua các trang, có giới hạn an toàn."""
        if (
            isinstance(per_page, bool)
            or not isinstance(per_page, int)
            or not 1 <= per_page <= 50
        ):
            raise ValueError("per_page phải nằm trong khoảng 1-50")

        items: list[ItemRecord] = []
        page = 1
        while page <= 10_000:
            current = await self.list_items(
                page=page,
                per_page=per_page,
                status=status,
                source=source,
            )
            items.extend(current.items)
            if not current.items or len(items) >= current.total_count:
                break
            page += 1
        return items

    async def list_documents(
        self,
        *,
        per_page: int = 50,
        source: str | None = "builtin",
    ) -> dict[str, Any]:
        """Trả về danh sách document theo shape API hiện có của ứng dụng."""
        items = await self.list_all_items(per_page=per_page, source=source)
        documents: dict[str, dict[str, Any]] = {}

        for item in items:
            document_id = item.document_id
            if not document_id:
                continue

            name = item.document_name or item.key or document_id
            current = documents.get(document_id)
            if current is None:
                documents[document_id] = {
                    "document_id": document_id,
                    "document_name": name,
                    "chunk_count": item.chunks_count,
                    "status": item.status,
                    "searchable": item.searchable,
                }
                continue

            current["chunk_count"] += item.chunks_count
            if _STATUS_PRIORITY.get(item.status, 0) > _STATUS_PRIORITY.get(
                current["status"], 0
            ):
                current["status"] = item.status
                current["searchable"] = item.searchable
            if current["document_name"] == document_id and name != document_id:
                current["document_name"] = name

        return {"documents": list(documents.values()), "total": len(documents)}

    async def search_chunks(
        self,
        question: str,
        document_id: str,
        *,
        top_k: int = 5,
    ) -> list[SearchChunk]:
        """Tìm chunk trong đúng một document; không fallback sang toàn bộ instance."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question không được rỗng")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(
                "document_id là bắt buộc để tìm kiếm theo tài liệu"
            )
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= 50
        ):
            raise ValueError("top_k phải nằm trong khoảng 1-50")

        payload = {
            "messages": [
                {"role": "user", "content": question.strip()},
            ],
            "ai_search_options": {
                "retrieval": {
                    "filters": {"document_id": document_id.strip()},
                    "max_num_results": top_k,
                    "retrieval_type": "vector",
                }
            },
        }

        data = await self._request_json("POST", self._url("/search"), json=payload)

        result = data.get("result")
        if result is None:
            return []
        if not isinstance(result, Mapping):
            raise AISearchError(
                "Cloudflare AI Search trả về kết quả tìm kiếm không hợp lệ."
            )

        raw_chunks = result.get("chunks")
        if raw_chunks is None:
            return []
        if not isinstance(raw_chunks, list):
            raise AISearchError(
                "Cloudflare AI Search trả về chunks không hợp lệ."
            )

        chunks: list[SearchChunk] = []
        for raw in raw_chunks:
            if not isinstance(raw, Mapping):
                continue
            text = raw.get("text")
            if not isinstance(text, str):
                continue

            item = raw.get("item")
            if not isinstance(item, Mapping):
                item = {}
            metadata = item.get("metadata")
            if not isinstance(metadata, Mapping):
                metadata = {}

            chunks.append(
                SearchChunk(
                    text=text,
                    score=_as_float(raw.get("score")),
                    chunk_id=_as_str(raw.get("id")),
                    document_id=_as_str(metadata.get("document_id")),
                    document_name=_as_str(metadata.get("document_name")),
                    item_key=_as_str(item.get("key")),
                )
            )
            if len(chunks) >= top_k:
                break

        return chunks


async def upload_item(
    env: object | None,
    filename: str,
    content: bytes,
    *,
    wait_for_completion: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> UploadedItem:
    """Wrapper tiện dụng: upload item từ Worker environment."""
    async with AISearchClient.from_env(env, http_client=http_client) as client:
        return await client.upload_item(
            filename, content, wait_for_completion=wait_for_completion
        )


async def list_items(
    env: object | None,
    *,
    page: int = 1,
    per_page: int = 20,
    status: str | None = None,
    search: str | None = None,
    item_id: str | None = None,
    key: str | None = None,
    metadata_filter: Mapping[str, Any] | str | None = None,
    source: str | None = "builtin",
    http_client: httpx.AsyncClient | None = None,
) -> ItemPage:
    """Wrapper tiện dụng: liệt kê một trang item."""
    async with AISearchClient.from_env(env, http_client=http_client) as client:
        return await client.list_items(
            page=page,
            per_page=per_page,
            status=status,
            search=search,
            item_id=item_id,
            key=key,
            metadata_filter=metadata_filter,
            source=source,
        )


async def list_documents(
    env: object | None,
    *,
    per_page: int = 50,
    source: str | None = "builtin",
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Wrapper tiện dụng: liệt kê document theo shape API hiện có."""
    async with AISearchClient.from_env(env, http_client=http_client) as client:
        return await client.list_documents(per_page=per_page, source=source)


async def search_chunks(
    env: object | None,
    question: str,
    document_id: str,
    *,
    top_k: int = 5,
    http_client: httpx.AsyncClient | None = None,
) -> list[SearchChunk]:
    """Wrapper tiện dụng: tìm chunk trong đúng một document."""
    async with AISearchClient.from_env(env, http_client=http_client) as client:
        return await client.search_chunks(
            question, document_id, top_k=top_k
        )
