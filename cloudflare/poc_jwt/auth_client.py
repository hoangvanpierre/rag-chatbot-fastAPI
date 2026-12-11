"""Supabase Auth REST client using the existing Workers Fetch transport.

The client never logs request bodies, passwords, tokens, or API keys. It keeps
upstream status codes instead of raising on HTTP error responses.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx


class AuthTransportError(RuntimeError):
    """Transport-level failure, never containing credentials or tokens."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


@dataclass(frozen=True)
class AuthResponse:
    status: int
    payload: Any | None
    content_type: str | None
    body_bytes: int
    elapsed_ms: float

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def error_code(self) -> str | None:
        if isinstance(self.payload, dict):
            for key in ("error_code", "code", "error"):
                value = self.payload.get(key)
                if isinstance(value, str) and value:
                    return value
        if self.status == 429:
            return "rate_limited"
        if self.status == 401:
            return "unauthorized"
        if self.status == 422:
            return "unprocessable"
        if isinstance(self.payload, dict):
            message = self.payload.get("msg") or self.payload.get("message")
            if isinstance(message, str) and message:
                return "message"
        return None


class AuthClient:
    """Minimal documented Auth REST surface for this POC."""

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

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        access_token: str | None = None,
    ) -> AuthResponse:
        headers = {
            "apikey": self._apikey,
            "accept": "application/json",
        }
        if json_body is not None:
            headers["content-type"] = "application/json"
        if access_token:
            headers["authorization"] = f"Bearer {access_token}"

        started = time.perf_counter()
        try:
            response = await self._client.request(
                method,
                f"{self._base_url}{path}",
                headers=headers,
                json=json_body,
            )
        except httpx.TimeoutException as exc:
            raise AuthTransportError("timeout") from exc
        except Exception as exc:
            raise AuthTransportError("transport") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        payload: Any | None = None
        if response.content:
            try:
                payload = response.json()
            except ValueError:
                payload = None

        return AuthResponse(
            status=response.status_code,
            payload=payload,
            content_type=response.headers.get("content-type"),
            body_bytes=len(response.content),
            elapsed_ms=elapsed_ms,
        )

    async def signup(self, email: str, password: str) -> AuthResponse:
        return await self._request(
            "POST",
            "/signup",
            json_body={"email": email, "password": password},
        )

    async def login(self, email: str, password: str) -> AuthResponse:
        return await self._request(
            "POST",
            "/token?grant_type=password",
            json_body={"email": email, "password": password},
        )

    async def get_user(self, access_token: str) -> AuthResponse:
        return await self._request(
            "GET",
            "/user",
            access_token=access_token,
        )

    async def refresh(self, refresh_token: str) -> AuthResponse:
        return await self._request(
            "POST",
            "/token?grant_type=refresh_token",
            json_body={"refresh_token": refresh_token},
        )

    async def recover(self, email: str) -> AuthResponse:
        return await self._request(
            "POST",
            "/recover",
            json_body={"email": email},
        )

    async def logout(self, access_token: str) -> AuthResponse:
        return await self._request(
            "POST",
            "/logout?scope=local",
            access_token=access_token,
        )

    async def health(self) -> AuthResponse:
        return await self._request("GET", "/health")
