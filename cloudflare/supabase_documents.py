"""Client PostgREST cho registry sở hữu tài liệu ``public.rag_documents``.

Mọi request dùng publishable key + access token của người dùng đã được xác
thực; RLS trong Supabase là ranh giới phân quyền chính. Module không dùng
service-role key, không ghi log token/key và không trả body lỗi upstream.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import uuid
from typing import Any

import httpx

from document_names import is_canonical_document_name
from supabase_auth import AuthConfigError, SupabaseAuthConfig
from workers_http import create_async_client

TABLE_NAME = "rag_documents"
SELECT_COLUMNS = "document_id,owner_id,document_name,created_at,revoked_at"
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_RESPONSE_BYTES = 256 * 1024
MAX_DOCUMENTS_PAGE_SIZE = 50
DEFAULT_DOCUMENTS_PAGE_SIZE = 50


class DocumentRegistryError(Exception):
    """Lỗi registry đã làm sạch; không chứa token, key hay body upstream."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class DocumentRegistryConfigError(DocumentRegistryError):
    """Thiếu hoặc sai cấu hình registry trên Worker."""


class DocumentRegistryUnauthorizedError(DocumentRegistryError):
    """Token bị PostgREST/RLS từ chối ở lớp xác thực."""


class DocumentRegistryForbiddenError(DocumentRegistryError):
    """RLS hoặc quyền bảng từ chối thao tác."""


class DocumentRegistryUnavailableError(DocumentRegistryError):
    """Registry tạm thời không khả dụng hoặc trả dữ liệu không hợp lệ."""


class DocumentRegistryValidationError(DocumentRegistryError):
    """Tham số đầu vào không hợp lệ trước khi gọi PostgREST."""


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


def validate_publishable_key(value: object | None) -> str:
    """Chỉ chấp nhận publishable key công khai; từ chối secret/service_role."""
    key = _clean(value)
    if not key:
        raise DocumentRegistryConfigError("missing_publishable_key")
    lowered = key.lower()
    if (
        len(key) < 20
        or len(key) > 512
        or any(character.isspace() for character in key)
        or key.startswith("sb_secret_")
        or "service_role" in lowered
        or not key.startswith("sb_publishable_")
    ):
        raise DocumentRegistryConfigError("invalid_publishable_key")
    return key


@dataclass(frozen=True, slots=True)
class SupabaseDocumentsConfig:
    project_url: str
    publishable_key: str

    @classmethod
    def from_env(cls, env: object | None) -> "SupabaseDocumentsConfig":
        raw_url = _clean(_env_get(env, "SUPABASE_URL"))
        if not raw_url:
            raise DocumentRegistryConfigError("missing_supabase_url")
        try:
            project_url = SupabaseAuthConfig.from_project_url(raw_url).project_url
        except AuthConfigError as exc:
            raise DocumentRegistryConfigError("invalid_supabase_url") from exc
        publishable_key = validate_publishable_key(
            _env_get(env, "SUPABASE_PUBLISHABLE_KEY")
        )
        return cls(
            project_url=project_url,
            publishable_key=publishable_key,
        )


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    document_id: str
    owner_id: str
    document_name: str
    created_at: str | None
    revoked_at: str | None


@dataclass(frozen=True, slots=True)
class DocumentPage:
    records: list[DocumentRecord]
    page: int
    page_size: int
    has_more: bool
    next_page: int | None


def validate_document_id(value: object) -> str:
    """Chuẩn hóa UUID; từ chối giá trị không phải UUID trước khi gọi PostgREST."""
    if not isinstance(value, str) or not value.strip():
        raise DocumentRegistryValidationError("invalid_document_id")
    try:
        return str(uuid.UUID(value.strip()))
    except (ValueError, AttributeError, TypeError) as exc:
        raise DocumentRegistryValidationError("invalid_document_id") from exc


def _parse_optional_string(value: object, code: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DocumentRegistryUnavailableError(code)
    return value


def _parse_record(row: object) -> DocumentRecord:
    if not isinstance(row, Mapping):
        raise DocumentRegistryUnavailableError("invalid_registry_row")
    document_id = row.get("document_id")
    owner_id = row.get("owner_id")
    document_name = row.get("document_name")
    if not isinstance(document_name, str) or not is_canonical_document_name(
        document_name
    ):
        raise DocumentRegistryUnavailableError("invalid_registry_row")
    try:
        document_id = validate_document_id(document_id)
        owner_id = validate_document_id(owner_id)
    except DocumentRegistryValidationError as exc:
        raise DocumentRegistryUnavailableError("invalid_registry_row") from exc
    return DocumentRecord(
        document_id=document_id,
        owner_id=owner_id,
        document_name=document_name,
        created_at=_parse_optional_string(
            row.get("created_at"), "invalid_registry_row"
        ),
        revoked_at=_parse_optional_string(
            row.get("revoked_at"), "invalid_registry_row"
        ),
    )


def _extract_rows(payload: object) -> list[object]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping) and "document_id" in payload:
        return [payload]
    raise DocumentRegistryUnavailableError("invalid_registry_response")


class DocumentRegistryClient:
    """Client CRUD tối thiểu cho ownership ledger, chạy bằng token người dùng."""

    def __init__(
        self,
        config: SupabaseDocumentsConfig | object | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        if not isinstance(config, SupabaseDocumentsConfig):
            config = SupabaseDocumentsConfig.from_env(config)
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
    ) -> "DocumentRegistryClient":
        return cls(
            env,
            http_client=http_client,
            timeout=timeout,
            max_response_bytes=max_response_bytes,
        )

    @property
    def config(self) -> SupabaseDocumentsConfig:
        return self._config

    async def __aenter__(self) -> "DocumentRegistryClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _url(self) -> str:
        return f"{self._config.project_url}/rest/v1/{TABLE_NAME}"

    def _headers(
        self,
        access_token: str,
        *,
        has_json: bool = False,
        prefer: str | None = None,
    ) -> dict[str, str]:
        if not isinstance(access_token, str) or not access_token.strip():
            raise DocumentRegistryUnauthorizedError("missing_access_token")
        headers = {
            "apikey": self._config.publishable_key,
            "authorization": f"Bearer {access_token}",
            "accept": "application/json",
        }
        if has_json:
            headers["content-type"] = "application/json"
        if prefer:
            headers["prefer"] = prefer
        return headers

    async def _read_limited_body(self, response: httpx.Response) -> bytes:
        declared = response.headers.get("content-length")
        if declared is not None:
            try:
                declared_length = int(declared)
            except (TypeError, ValueError):
                declared_length = -1
            if declared_length > self._max_response_bytes:
                raise DocumentRegistryUnavailableError("response_too_large")

        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > self._max_response_bytes:
                raise DocumentRegistryUnavailableError("response_too_large")
            body.extend(chunk)
        return bytes(body)

    async def _request(
        self,
        method: str,
        *,
        access_token: str,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        prefer: str | None = None,
    ) -> tuple[int, Any | None]:
        headers = self._headers(
            access_token,
            has_json=json_body is not None,
            prefer=prefer,
        )
        request_kwargs: dict[str, Any] = {
            "headers": headers,
            "params": params,
        }
        if json_body is not None:
            request_kwargs["json"] = json_body

        try:
            async with self._client.stream(
                method,
                self._url(),
                **request_kwargs,
            ) as response:
                status = response.status_code
                if status == 401:
                    raise DocumentRegistryUnauthorizedError("unauthorized")
                if status == 403:
                    raise DocumentRegistryForbiddenError("forbidden")
                if status == 429 or status >= 500:
                    raise DocumentRegistryUnavailableError("upstream_unavailable")
                if not 200 <= status < 300:
                    raise DocumentRegistryError("request_rejected")
                content = await self._read_limited_body(response)
        except DocumentRegistryError:
            raise
        except httpx.TimeoutException as exc:
            raise DocumentRegistryUnavailableError("timeout") from exc
        except httpx.HTTPError as exc:
            raise DocumentRegistryUnavailableError("transport") from exc
        except Exception as exc:
            raise DocumentRegistryUnavailableError("transport") from exc

        if not content:
            return status, None
        try:
            payload = json.loads(content)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise DocumentRegistryUnavailableError("invalid_json") from exc
        return status, payload

    async def create_document(
        self,
        access_token: str,
        document_name: str,
    ) -> DocumentRecord:
        if not is_canonical_document_name(document_name):
            raise DocumentRegistryValidationError("invalid_document_name")
        _, payload = await self._request(
            "POST",
            access_token=access_token,
            json_body={"document_name": document_name},
            prefer="return=representation",
        )
        rows = _extract_rows(payload)
        if len(rows) != 1:
            raise DocumentRegistryUnavailableError("invalid_registry_response")
        record = _parse_record(rows[0])
        if record.document_name != document_name or record.revoked_at is not None:
            raise DocumentRegistryUnavailableError("invalid_registry_response")
        return record

    async def get_owned_document(
        self,
        access_token: str,
        document_id: str,
        *,
        owner_id: str | None = None,
        include_revoked: bool = False,
    ) -> DocumentRecord | None:
        canonical_id = validate_document_id(document_id)
        canonical_owner = (
            validate_document_id(owner_id) if owner_id is not None else None
        )
        params = {
            "select": SELECT_COLUMNS,
            "document_id": f"eq.{canonical_id}",
            "limit": "1",
        }
        if canonical_owner is not None:
            params["owner_id"] = f"eq.{canonical_owner}"
        if not include_revoked:
            params["revoked_at"] = "is.null"

        _, payload = await self._request(
            "GET", access_token=access_token, params=params
        )
        rows = _extract_rows(payload)
        if not rows:
            return None
        if len(rows) != 1:
            raise DocumentRegistryUnavailableError("ambiguous_registry_row")
        record = _parse_record(rows[0])
        if canonical_owner is not None and record.owner_id != canonical_owner:
            raise DocumentRegistryUnavailableError("owner_mismatch")
        if not include_revoked and record.revoked_at is not None:
            return None
        return record

    async def list_owned_documents(
        self,
        access_token: str,
        owner_id: str,
        *,
        active_only: bool = True,
        page: int = 1,
        page_size: int = DEFAULT_DOCUMENTS_PAGE_SIZE,
    ) -> DocumentPage:
        canonical_owner = validate_document_id(owner_id)
        if (
            isinstance(page, bool)
            or not isinstance(page, int)
            or page < 1
        ):
            raise DocumentRegistryValidationError("invalid_page")
        if (
            isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or not 1 <= page_size <= MAX_DOCUMENTS_PAGE_SIZE
        ):
            raise DocumentRegistryValidationError("invalid_page_size")

        offset = (page - 1) * page_size
        params = {
            "select": SELECT_COLUMNS,
            "owner_id": f"eq.{canonical_owner}",
            "order": "created_at.desc,document_id.asc",
            "limit": str(page_size + 1),
            "offset": str(offset),
        }
        if active_only:
            params["revoked_at"] = "is.null"
        _, payload = await self._request(
            "GET", access_token=access_token, params=params
        )
        raw_rows = _extract_rows(payload)
        has_more = len(raw_rows) > page_size
        page_rows = raw_rows[:page_size]
        records: list[DocumentRecord] = []
        for raw_row in page_rows:
            record = _parse_record(raw_row)
            if record.owner_id != canonical_owner:
                raise DocumentRegistryUnavailableError("owner_mismatch")
            if active_only and record.revoked_at is not None:
                continue
            records.append(record)
        return DocumentPage(
            records=records,
            page=page,
            page_size=page_size,
            has_more=has_more,
            next_page=page + 1 if has_more else None,
        )

    async def revoke_document(
        self,
        access_token: str,
        document_id: str,
        *,
        owner_id: str,
    ) -> DocumentRecord | None:
        canonical_id = validate_document_id(document_id)
        canonical_owner = validate_document_id(owner_id)
        timestamp = datetime.now(timezone.utc).isoformat()
        params = {
            "select": SELECT_COLUMNS,
            "document_id": f"eq.{canonical_id}",
            "owner_id": f"eq.{canonical_owner}",
            "revoked_at": "is.null",
        }
        _, payload = await self._request(
            "PATCH",
            access_token=access_token,
            params=params,
            json_body={"revoked_at": timestamp},
            prefer="return=representation",
        )
        rows = _extract_rows(payload)
        if not rows:
            return None
        if len(rows) != 1:
            raise DocumentRegistryUnavailableError("ambiguous_revocation")
        record = _parse_record(rows[0])
        if record.owner_id != canonical_owner or record.revoked_at is None:
            raise DocumentRegistryUnavailableError("revocation_not_confirmed")
        return record
