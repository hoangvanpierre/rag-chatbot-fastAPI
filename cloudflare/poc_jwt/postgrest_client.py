"""Minimal Supabase PostgREST client for the local RLS POC.

All real requests use the existing Workers Fetch transport. Tokens are passed
as bearer headers and are never logged or returned by this module's callers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx


class PostgRESTTransportError(RuntimeError):
    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


@dataclass(frozen=True)
class RestResponse:
    status: int
    payload: Any | None
    content_type: str | None
    content_range: str | None
    body_bytes: int
    elapsed_ms: float

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def rows(self) -> list[dict[str, Any]]:
        if isinstance(self.payload, list):
            return [row for row in self.payload if isinstance(row, dict)]
        if isinstance(self.payload, dict):
            return [self.payload]
        return []

    @property
    def error(self) -> dict[str, Any] | None:
        if isinstance(self.payload, dict) and any(
            key in self.payload for key in ("code", "message", "details", "hint")
        ):
            return {
                key: self.payload.get(key)
                for key in ("code", "message", "details", "hint")
                if key in self.payload
            }
        return None


class PostgRESTClient:
    def __init__(
        self,
        *,
        base_url: str,
        apikey: str,
        http_client: httpx.AsyncClient,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._apikey = apikey
        self._client = http_client

    async def request(
        self,
        method: str,
        table: str,
        *,
        access_token: str,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | list[dict[str, Any]] | None = None,
        prefer: str | None = None,
    ) -> RestResponse:
        headers = {
            "apikey": self._apikey,
            "authorization": f"Bearer {access_token}",
            "accept": "application/json",
        }
        if json_body is not None:
            headers["content-type"] = "application/json"
        if prefer:
            headers["prefer"] = prefer

        started = time.perf_counter()
        try:
            response = await self._client.request(
                method,
                f"{self._base_url}/rest/v1/{table}",
                headers=headers,
                params=params,
                json=json_body,
            )
        except httpx.TimeoutException as exc:
            raise PostgRESTTransportError("timeout") from exc
        except Exception as exc:
            raise PostgRESTTransportError("transport") from exc

        payload: Any | None = None
        if response.content:
            try:
                payload = response.json()
            except ValueError:
                payload = None
        return RestResponse(
            status=response.status_code,
            payload=payload,
            content_type=response.headers.get("content-type"),
            content_range=response.headers.get("content-range"),
            body_bytes=len(response.content),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    async def select(
        self,
        table: str,
        *,
        access_token: str,
        columns: str = "*",
        filters: dict[str, str] | None = None,
    ) -> RestResponse:
        params = {"select": columns}
        if filters:
            params.update(filters)
        return await self.request(
            "GET",
            table,
            access_token=access_token,
            params=params,
        )

    async def insert(
        self,
        table: str,
        *,
        access_token: str,
        row: dict[str, Any],
    ) -> RestResponse:
        return await self.request(
            "POST",
            table,
            access_token=access_token,
            json_body=row,
            prefer="return=representation",
        )

    async def update(
        self,
        table: str,
        *,
        access_token: str,
        filters: dict[str, str],
        changes: dict[str, Any],
    ) -> RestResponse:
        return await self.request(
            "PATCH",
            table,
            access_token=access_token,
            params=filters,
            json_body=changes,
            prefer="return=representation",
        )

    async def delete(
        self,
        table: str,
        *,
        access_token: str,
        filters: dict[str, str],
    ) -> RestResponse:
        return await self.request(
            "DELETE",
            table,
            access_token=access_token,
            params=filters,
            prefer="return=representation",
        )
