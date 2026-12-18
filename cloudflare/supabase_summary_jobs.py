"""Client PostgREST cho bảng ``public.rag_summary_jobs``.

Module giữ tách biệt hai chế độ request:

- Người dùng đã xác thực: publishable key + access token của chính họ, dựa vào
  RLS để chỉ đọc được job thuộc sở hữu.
- Backend/Workflow: secret key mới ``sb_secret_...`` cho cả ``apikey`` và
  ``Authorization``; không bao giờ dùng access token người dùng.

Không module nào ghi log key/token hay trả nguyên body lỗi PostgreSQL/PostgREST.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
import json
import re
import uuid
from typing import Any

import httpx

from document_names import is_canonical_document_name
from supabase_auth import AuthConfigError, SupabaseAuthConfig
from supabase_documents import (
    DocumentRecord,
    DocumentRegistryConfigError,
    validate_publishable_key,
)
from workers_http import create_async_client

TABLE_NAME = "rag_summary_jobs"
DOCUMENTS_TABLE_NAME = "rag_documents"
SELECT_COLUMNS = (
    "job_id,owner_id,document_id,status,stage,progress,"
    "summary_text,citations,error_code,created_at,started_at,"
    "completed_at,updated_at"
)
DOCUMENT_SELECT_COLUMNS = (
    "document_id,owner_id,document_name,created_at,revoked_at"
)
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_RESPONSE_BYTES = 256 * 1024
MAX_ACCESS_TOKEN_LENGTH = 8 * 1024
MAX_STAGE_LENGTH = 64

VALID_JOB_STATUSES = frozenset(
    {"queued", "running", "completed", "failed"}
)
ACTIVE_JOB_STATUSES = frozenset({"queued", "running"})
ERROR_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

_UNSET = object()


class SummaryJobsError(Exception):
    """Lỗi summary jobs đã làm sạch; không chứa token, key hay body upstream."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class SummaryJobsConfigError(SummaryJobsError):
    """Thiếu hoặc sai cấu hình summary jobs trên Worker."""


class SummaryJobsUnauthorizedError(SummaryJobsError):
    """Access token bị từ chối ở lớp xác thực."""


class SummaryJobsForbiddenError(SummaryJobsError):
    """RLS hoặc quyền bảng từ chối thao tác (user-scoped)."""


class SummaryJobsBackendAuthError(SummaryJobsError):
    """Backend secret key bị Supabase từ chối (401/403)."""


class SummaryJobsUnavailableError(SummaryJobsError):
    """Supabase tạm thời không khả dụng hoặc trả dữ liệu không hợp lệ."""


class SummaryJobsValidationError(SummaryJobsError):
    """Tham số đầu vào không hợp lệ trước khi gọi PostgREST."""


class SummaryJobsConflictError(SummaryJobsError):
    """Xung đột job đang hoạt động nhưng không tìm thấy job hiện có."""


def _env_get(env: object | None, name: str) -> object | None:
    if env is None:
        return None
    if isinstance(env, Mapping):
        return env.get(name)
    return getattr(env, name, None)


def _clean(value: object | None) -> str:
    if value is None:
        return ""
    return str(value).strip()


def validate_secret_key(value: object | None) -> str:
    """Chỉ chấp nhận secret key mới ``sb_secret_...`` cho backend.

    Không trim khoảng trắng: key có khoảng trắng đầu/cuối hoặc chen giữa đều
    bị từ chối thay vì được chuẩn hóa ngầm.
    """
    if value is None:
        raise SummaryJobsConfigError("missing_secret_key")
    if not isinstance(value, str):
        raise SummaryJobsConfigError("invalid_secret_key")
    if not value:
        raise SummaryJobsConfigError("missing_secret_key")
    if value != value.strip():
        raise SummaryJobsConfigError("invalid_secret_key")
    key = value
    lowered = key.lower()
    if (
        len(key) < 20
        or len(key) > 512
        or any(character.isspace() for character in key)
        or "service_role" in lowered
        or not key.startswith("sb_secret_")
        or key.startswith("sb_publishable_")
    ):
        raise SummaryJobsConfigError("invalid_secret_key")
    return key


@dataclass(frozen=True, slots=True)
class SupabaseSummaryJobsConfig:
    project_url: str
    publishable_key: str
    secret_key: str = field(repr=False)

    @classmethod
    def from_env(cls, env: object | None) -> "SupabaseSummaryJobsConfig":
        raw_url = _clean(_env_get(env, "SUPABASE_URL"))
        if not raw_url:
            raise SummaryJobsConfigError("missing_supabase_url")
        try:
            project_url = SupabaseAuthConfig.from_project_url(raw_url).project_url
        except AuthConfigError as exc:
            raise SummaryJobsConfigError("invalid_supabase_url") from exc

        try:
            publishable_key = validate_publishable_key(
                _env_get(env, "SUPABASE_PUBLISHABLE_KEY")
            )
        except DocumentRegistryConfigError as exc:
            raise SummaryJobsConfigError(str(exc)) from exc

        secret_key = validate_secret_key(_env_get(env, "SUPABASE_SECRET_KEY"))
        return cls(
            project_url=project_url,
            publishable_key=publishable_key,
            secret_key=secret_key,
        )


def _validate_uuid(value: object, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SummaryJobsValidationError(code)
    try:
        return str(uuid.UUID(value.strip()))
    except (ValueError, AttributeError, TypeError) as exc:
        raise SummaryJobsValidationError(code) from exc


def validate_job_id(value: object) -> str:
    return _validate_uuid(value, "invalid_job_id")


def validate_owner_id(value: object) -> str:
    return _validate_uuid(value, "invalid_owner_id")


def validate_document_id(value: object) -> str:
    return _validate_uuid(value, "invalid_document_id")


def validate_status(value: object) -> str:
    if not isinstance(value, str) or value not in VALID_JOB_STATUSES:
        raise SummaryJobsValidationError("invalid_status")
    return value


def validate_stage(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > MAX_STAGE_LENGTH
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise SummaryJobsValidationError("invalid_stage")
    return value


def validate_progress(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= 100
    ):
        raise SummaryJobsValidationError("invalid_progress")
    return value


def validate_error_code(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or ERROR_CODE_RE.fullmatch(value) is None:
        raise SummaryJobsValidationError("invalid_error_code")
    return value


def validate_citations(value: object) -> list[Any]:
    if not isinstance(value, list):
        raise SummaryJobsValidationError("invalid_citations")
    return list(value)


def _parse_timestamp(
    value: object,
    *,
    required: bool,
    error_cls: type[SummaryJobsError],
    code: str,
) -> str | None:
    if value is None:
        if required:
            raise error_cls(code)
        return None
    if not isinstance(value, str):
        raise error_cls(code)
    text = value.strip()
    if not text:
        raise error_cls(code)
    normalized = (
        text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    )
    try:
        parsed = datetime.fromisoformat(normalized)
    except (ValueError, OverflowError) as exc:
        raise error_cls(code) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise error_cls(code)
    return text


def validate_timestamp(value: object) -> str:
    parsed = _parse_timestamp(
        value,
        required=True,
        error_cls=SummaryJobsValidationError,
        code="invalid_timestamp",
    )
    assert parsed is not None
    return parsed


def _validate_optional_timestamp(value: object) -> str | None:
    return _parse_timestamp(
        value,
        required=False,
        error_cls=SummaryJobsValidationError,
        code="invalid_timestamp",
    )


@dataclass(frozen=True, slots=True)
class SummaryJob:
    job_id: str
    owner_id: str
    document_id: str
    status: str
    stage: str
    progress: int
    summary_text: str | None
    citations: list[Any]
    error_code: str | None
    created_at: str
    started_at: str | None
    completed_at: str | None
    updated_at: str

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_JOB_STATUSES

    @property
    def is_terminal(self) -> bool:
        return self.status in {"completed", "failed"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "owner_id": self.owner_id,
            "document_id": self.document_id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "summary_text": self.summary_text,
            "citations": list(self.citations),
            "error_code": self.error_code,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "updated_at": self.updated_at,
        }

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "document_id": self.document_id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "summary_text": self.summary_text,
            "citations": list(self.citations),
            "error_code": self.error_code,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "updated_at": self.updated_at,
        }


SummaryJobRecord = SummaryJob


def _parse_job_row(
    row: object,
    *,
    expected_job_id: str | None = None,
    expected_owner_id: str | None = None,
    expected_document_id: str | None = None,
) -> SummaryJob:
    if not isinstance(row, Mapping):
        raise SummaryJobsUnavailableError("invalid_job_row")
    try:
        job_id = _validate_uuid(row.get("job_id"), "invalid_job_id")
        owner_id = _validate_uuid(row.get("owner_id"), "invalid_owner_id")
        document_id = _validate_uuid(
            row.get("document_id"), "invalid_document_id"
        )
    except SummaryJobsValidationError as exc:
        raise SummaryJobsUnavailableError("invalid_job_row") from exc

    status = row.get("status")
    if not isinstance(status, str) or status not in VALID_JOB_STATUSES:
        raise SummaryJobsUnavailableError("invalid_job_row")
    try:
        stage = validate_stage(row.get("stage"))
        progress = validate_progress(row.get("progress"))
        citations = validate_citations(row.get("citations"))
        error_code = validate_error_code(row.get("error_code"))
    except SummaryJobsValidationError as exc:
        raise SummaryJobsUnavailableError("invalid_job_row") from exc

    summary_text = row.get("summary_text")
    if summary_text is not None and not isinstance(summary_text, str):
        raise SummaryJobsUnavailableError("invalid_job_row")

    created_at = _parse_timestamp(
        row.get("created_at"),
        required=True,
        error_cls=SummaryJobsUnavailableError,
        code="invalid_job_row",
    )
    updated_at = _parse_timestamp(
        row.get("updated_at"),
        required=True,
        error_cls=SummaryJobsUnavailableError,
        code="invalid_job_row",
    )
    started_at = _parse_timestamp(
        row.get("started_at"),
        required=False,
        error_cls=SummaryJobsUnavailableError,
        code="invalid_job_row",
    )
    completed_at = _parse_timestamp(
        row.get("completed_at"),
        required=False,
        error_cls=SummaryJobsUnavailableError,
        code="invalid_job_row",
    )
    assert created_at is not None and updated_at is not None

    if expected_job_id is not None and job_id != expected_job_id:
        raise SummaryJobsUnavailableError("job_id_mismatch")
    if expected_owner_id is not None and owner_id != expected_owner_id:
        raise SummaryJobsUnavailableError("owner_mismatch")
    if expected_document_id is not None and document_id != expected_document_id:
        raise SummaryJobsUnavailableError("document_mismatch")

    return SummaryJob(
        job_id=job_id,
        owner_id=owner_id,
        document_id=document_id,
        status=status,
        stage=stage,
        progress=progress,
        summary_text=summary_text,
        citations=citations,
        error_code=error_code,
        created_at=created_at,
        started_at=started_at,
        completed_at=completed_at,
        updated_at=updated_at,
    )


def _parse_document_row(
    row: object,
    *,
    expected_document_id: str | None = None,
    expected_owner_id: str | None = None,
) -> DocumentRecord:
    if not isinstance(row, Mapping):
        raise SummaryJobsUnavailableError("invalid_document_row")
    try:
        document_id = _validate_uuid(
            row.get("document_id"), "invalid_document_id"
        )
        owner_id = _validate_uuid(row.get("owner_id"), "invalid_owner_id")
    except SummaryJobsValidationError as exc:
        raise SummaryJobsUnavailableError("invalid_document_row") from exc
    document_name = row.get("document_name")
    if not isinstance(document_name, str) or not is_canonical_document_name(
        document_name
    ):
        raise SummaryJobsUnavailableError("invalid_document_row")
    created_at = _parse_timestamp(
        row.get("created_at"),
        required=False,
        error_cls=SummaryJobsUnavailableError,
        code="invalid_document_row",
    )
    revoked_at = _parse_timestamp(
        row.get("revoked_at"),
        required=False,
        error_cls=SummaryJobsUnavailableError,
        code="invalid_document_row",
    )
    if (
        expected_document_id is not None
        and document_id != expected_document_id
    ):
        raise SummaryJobsUnavailableError("document_mismatch")
    if expected_owner_id is not None and owner_id != expected_owner_id:
        raise SummaryJobsUnavailableError("owner_mismatch")
    return DocumentRecord(
        document_id=document_id,
        owner_id=owner_id,
        document_name=document_name,
        created_at=created_at,
        revoked_at=revoked_at,
    )


def _extract_rows(payload: object) -> list[object]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping) and (
        "job_id" in payload or "document_id" in payload
    ):
        return [payload]
    raise SummaryJobsUnavailableError("invalid_job_response")


class SummaryJobsClient:
    """Client async cho summary jobs với hai chế độ credential tách biệt."""

    def __init__(
        self,
        config: SupabaseSummaryJobsConfig | object | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        if not isinstance(config, SupabaseSummaryJobsConfig):
            config = SupabaseSummaryJobsConfig.from_env(config)
        if max_response_bytes < 1:
            raise ValueError("max_response_bytes phải dương")
        self._config = config
        self._owns_client = http_client is None
        self._max_response_bytes = max_response_bytes
        self._client = create_async_client(
            http_client=http_client,
            timeout=timeout,
            max_response_bytes=max_response_bytes,
        )

    @classmethod
    def from_env(
        cls,
        env: object | None,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> "SummaryJobsClient":
        return cls(
            env,
            http_client=http_client,
            timeout=timeout,
            max_response_bytes=max_response_bytes,
        )

    @property
    def config(self) -> SupabaseSummaryJobsConfig:
        return self._config

    async def __aenter__(self) -> "SummaryJobsClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _table_url(self, table: str = TABLE_NAME) -> str:
        return f"{self._config.project_url}/rest/v1/{table}"

    def _user_headers(self, access_token: object) -> dict[str, str]:
        if not isinstance(access_token, str):
            raise SummaryJobsUnauthorizedError("missing_access_token")
        token = access_token.strip()
        if (
            not token
            or token != access_token
            or len(token) > MAX_ACCESS_TOKEN_LENGTH
            or any(
                character.isspace() or ord(character) < 32
                for character in token
            )
            or token == self._config.secret_key
            or token.startswith("sb_secret_")
        ):
            raise SummaryJobsUnauthorizedError("invalid_access_token")
        return {
            "apikey": self._config.publishable_key,
            "authorization": f"Bearer {token}",
            "accept": "application/json",
        }

    def _backend_headers(self) -> dict[str, str]:
        secret = self._config.secret_key
        return {
            "apikey": secret,
            "authorization": f"Bearer {secret}",
            "accept": "application/json",
        }

    async def _read_limited_body(self, response: httpx.Response) -> bytes:
        declared = response.headers.get("content-length")
        if declared is not None:
            try:
                declared_length = int(declared)
            except (TypeError, ValueError):
                declared_length = -1
            if declared_length > self._max_response_bytes:
                raise SummaryJobsUnavailableError("response_too_large")

        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > self._max_response_bytes:
                raise SummaryJobsUnavailableError("response_too_large")
            body.extend(chunk)
        return bytes(body)

    async def _request(
        self,
        method: str,
        *,
        headers: dict[str, str],
        auth_mode: str = "user",
        table: str = TABLE_NAME,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        prefer: str | None = None,
        allow_conflict: bool = False,
    ) -> tuple[int, Any | None]:
        request_headers = dict(headers)
        if json_body is not None:
            request_headers["content-type"] = "application/json"
        if prefer is not None:
            request_headers["prefer"] = prefer
        request_kwargs: dict[str, Any] = {"headers": request_headers}
        if params is not None:
            request_kwargs["params"] = params
        if json_body is not None:
            request_kwargs["json"] = json_body

        try:
            async with self._client.stream(
                method,
                self._table_url(table),
                **request_kwargs,
            ) as response:
                status = response.status_code
                if status == 409 and allow_conflict:
                    return status, None
                if status == 401:
                    if auth_mode == "backend":
                        raise SummaryJobsBackendAuthError(
                            "backend_unauthorized"
                        )
                    raise SummaryJobsUnauthorizedError("unauthorized")
                if status == 403:
                    if auth_mode == "backend":
                        raise SummaryJobsBackendAuthError(
                            "backend_forbidden"
                        )
                    raise SummaryJobsForbiddenError("forbidden")
                if status == 408 or status == 429 or status >= 500:
                    raise SummaryJobsUnavailableError("upstream_unavailable")
                if not 200 <= status < 300:
                    raise SummaryJobsError("request_rejected")
                content = await self._read_limited_body(response)
        except SummaryJobsError:
            raise
        except httpx.TimeoutException as exc:
            raise SummaryJobsUnavailableError("timeout") from exc
        except httpx.HTTPError as exc:
            raise SummaryJobsUnavailableError("transport") from exc
        except Exception as exc:
            raise SummaryJobsUnavailableError("transport") from exc

        if not content:
            return status, None
        try:
            payload = json.loads(content)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise SummaryJobsUnavailableError("invalid_json") from exc
        return status, payload

    async def get_owned_job(
        self,
        access_token: str,
        job_id: str,
        *,
        owner_id: str | None = None,
    ) -> SummaryJob | None:
        """Đọc một job bằng publishable key + access token người dùng (RLS)."""
        canonical_job_id = validate_job_id(job_id)
        canonical_owner_id = (
            validate_owner_id(owner_id) if owner_id is not None else None
        )
        params = {
            "select": SELECT_COLUMNS,
            "job_id": f"eq.{canonical_job_id}",
            "limit": "1",
        }
        if canonical_owner_id is not None:
            params["owner_id"] = f"eq.{canonical_owner_id}"
        _, payload = await self._request(
            "GET",
            headers=self._user_headers(access_token),
            auth_mode="user",
            params=params,
        )
        rows = _extract_rows(payload)
        if not rows:
            return None
        if len(rows) != 1:
            raise SummaryJobsUnavailableError("ambiguous_job_row")
        return _parse_job_row(
            rows[0],
            expected_job_id=canonical_job_id,
            expected_owner_id=canonical_owner_id,
        )

    async def get_job(
        self,
        job_id: str,
        *,
        expected_owner_id: str | None = None,
        expected_document_id: str | None = None,
    ) -> SummaryJob | None:
        """Đọc một job bằng secret key của backend cho Workflow."""
        canonical_job_id = validate_job_id(job_id)
        canonical_owner_id = (
            validate_owner_id(expected_owner_id)
            if expected_owner_id is not None
            else None
        )
        canonical_document_id = (
            validate_document_id(expected_document_id)
            if expected_document_id is not None
            else None
        )
        params = {
            "select": SELECT_COLUMNS,
            "job_id": f"eq.{canonical_job_id}",
            "limit": "1",
        }
        if canonical_owner_id is not None:
            params["owner_id"] = f"eq.{canonical_owner_id}"
        if canonical_document_id is not None:
            params["document_id"] = f"eq.{canonical_document_id}"
        _, payload = await self._request(
            "GET",
            headers=self._backend_headers(),
            auth_mode="backend",
            params=params,
        )
        rows = _extract_rows(payload)
        if not rows:
            return None
        if len(rows) != 1:
            raise SummaryJobsUnavailableError("ambiguous_job_row")
        return _parse_job_row(
            rows[0],
            expected_job_id=canonical_job_id,
            expected_owner_id=canonical_owner_id,
            expected_document_id=canonical_document_id,
        )

    async def load_job_for_workflow(
        self,
        job_id: str,
        *,
        owner_id: str,
        document_id: str,
    ) -> SummaryJob | None:
        return await self.get_job(
            job_id,
            expected_owner_id=owner_id,
            expected_document_id=document_id,
        )

    async def get_active_job(
        self,
        document_id: str,
        owner_id: str,
    ) -> SummaryJob | None:
        canonical_document_id = validate_document_id(document_id)
        canonical_owner_id = validate_owner_id(owner_id)
        params = {
            "select": SELECT_COLUMNS,
            "owner_id": f"eq.{canonical_owner_id}",
            "document_id": f"eq.{canonical_document_id}",
            "status": "in.(queued,running)",
            "limit": "1",
        }
        _, payload = await self._request(
            "GET",
            headers=self._backend_headers(),
            auth_mode="backend",
            params=params,
        )
        rows = _extract_rows(payload)
        if not rows:
            return None
        if len(rows) != 1:
            raise SummaryJobsUnavailableError("ambiguous_job_row")
        job = _parse_job_row(
            rows[0],
            expected_owner_id=canonical_owner_id,
            expected_document_id=canonical_document_id,
        )
        if job.status not in ACTIVE_JOB_STATUSES:
            raise SummaryJobsUnavailableError("invalid_job_row")
        return job

    async def create_queued_job(
        self,
        owner_id: str,
        document_id: str,
    ) -> SummaryJob:
        canonical_owner_id = validate_owner_id(owner_id)
        canonical_document_id = validate_document_id(document_id)
        json_body = {
            "owner_id": canonical_owner_id,
            "document_id": canonical_document_id,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
        }
        status, payload = await self._request(
            "POST",
            headers=self._backend_headers(),
            auth_mode="backend",
            json_body=json_body,
            prefer="return=representation",
            allow_conflict=True,
        )
        if status == 409:
            existing = await self.get_active_job(
                canonical_document_id, canonical_owner_id
            )
            if existing is None:
                raise SummaryJobsConflictError("active_job_conflict")
            return existing

        rows = _extract_rows(payload)
        if len(rows) != 1:
            raise SummaryJobsUnavailableError("invalid_job_response")
        job = _parse_job_row(
            rows[0],
            expected_owner_id=canonical_owner_id,
            expected_document_id=canonical_document_id,
        )
        if job.status != "queued":
            raise SummaryJobsUnavailableError("invalid_job_response")
        return job

    async def update_job(
        self,
        job_id: str,
        *,
        expected_owner_id: str | None = None,
        expected_document_id: str | None = None,
        status: str | None = None,
        stage: str | None = None,
        progress: int | None = None,
        summary_text: object = _UNSET,
        citations: object = _UNSET,
        error_code: object = _UNSET,
        started_at: object = _UNSET,
        completed_at: object = _UNSET,
        updated_at: object = _UNSET,
        from_statuses: tuple[str, ...] | None = None,
    ) -> SummaryJob | None:
        canonical_job_id = validate_job_id(job_id)
        canonical_owner_id = (
            validate_owner_id(expected_owner_id)
            if expected_owner_id is not None
            else None
        )
        canonical_document_id = (
            validate_document_id(expected_document_id)
            if expected_document_id is not None
            else None
        )

        patch: dict[str, Any] = {}
        if status is not None:
            patch["status"] = validate_status(status)
        if stage is not None:
            patch["stage"] = validate_stage(stage)
        if progress is not None:
            patch["progress"] = validate_progress(progress)
        if summary_text is not _UNSET:
            if summary_text is not None and not isinstance(
                summary_text, str
            ):
                raise SummaryJobsValidationError("invalid_summary_text")
            patch["summary_text"] = summary_text
        if citations is not _UNSET:
            patch["citations"] = validate_citations(citations)
        if error_code is not _UNSET:
            patch["error_code"] = validate_error_code(error_code)
        if started_at is not _UNSET:
            patch["started_at"] = _validate_optional_timestamp(started_at)
        if completed_at is not _UNSET:
            patch["completed_at"] = _validate_optional_timestamp(completed_at)
        if updated_at is not _UNSET:
            patch["updated_at"] = _validate_optional_timestamp(updated_at)

        params = {
            "select": SELECT_COLUMNS,
            "job_id": f"eq.{canonical_job_id}",
        }
        if canonical_owner_id is not None:
            params["owner_id"] = f"eq.{canonical_owner_id}"
        if canonical_document_id is not None:
            params["document_id"] = f"eq.{canonical_document_id}"
        if from_statuses is not None:
            if isinstance(from_statuses, (str, bytes)) or not isinstance(
                from_statuses, (tuple, list, set, frozenset)
            ):
                raise SummaryJobsValidationError("invalid_from_statuses")
            normalized_statuses = tuple(
                validate_status(item) for item in from_statuses
            )
            if not normalized_statuses:
                raise SummaryJobsValidationError("invalid_from_statuses")
            unique_statuses = tuple(dict.fromkeys(normalized_statuses))
            params["status"] = f"in.({','.join(unique_statuses)})"
        if not patch:
            raise SummaryJobsValidationError("empty_update")

        _, payload = await self._request(
            "PATCH",
            headers=self._backend_headers(),
            auth_mode="backend",
            params=params,
            json_body=patch,
            prefer="return=representation",
        )
        rows = _extract_rows(payload)
        if not rows:
            return None
        if len(rows) != 1:
            raise SummaryJobsUnavailableError("ambiguous_job_row")
        job = _parse_job_row(
            rows[0],
            expected_job_id=canonical_job_id,
            expected_owner_id=canonical_owner_id,
            expected_document_id=canonical_document_id,
        )
        if status is not None and job.status != status:
            raise SummaryJobsUnavailableError("invalid_job_response")
        return job

    async def get_source_document(
        self,
        document_id: str,
        *,
        expected_owner_id: str | None = None,
    ) -> DocumentRecord | None:
        canonical_document_id = validate_document_id(document_id)
        canonical_owner_id = (
            validate_owner_id(expected_owner_id)
            if expected_owner_id is not None
            else None
        )
        params = {
            "select": DOCUMENT_SELECT_COLUMNS,
            "document_id": f"eq.{canonical_document_id}",
            "limit": "1",
        }
        if canonical_owner_id is not None:
            params["owner_id"] = f"eq.{canonical_owner_id}"
        _, payload = await self._request(
            "GET",
            headers=self._backend_headers(),
            auth_mode="backend",
            table=DOCUMENTS_TABLE_NAME,
            params=params,
        )
        rows = _extract_rows(payload)
        if not rows:
            return None
        if len(rows) != 1:
            raise SummaryJobsUnavailableError("ambiguous_document_row")
        return _parse_document_row(
            rows[0],
            expected_document_id=canonical_document_id,
            expected_owner_id=canonical_owner_id,
        )

    async def get_document(
        self,
        document_id: str,
        *,
        expected_owner_id: str | None = None,
    ) -> DocumentRecord | None:
        return await self.get_source_document(
            document_id, expected_owner_id=expected_owner_id
        )
