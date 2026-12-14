"""Xác thực Supabase access token (ES256/JWKS) cho Cloudflare Python Worker.

Module này chỉ xác thực chữ ký và claim của access token; không gọi Supabase
Auth REST, không đọc/ghi dữ liệu người dùng và không hardcode khóa bí mật.
Cấu hình lấy từ Worker environment:

- SUPABASE_URL: URL project, ví dụ ``https://<project>.supabase.co``
- SUPABASE_JWT_AUDIENCE (tùy chọn, mặc định ``authenticated``)

JWKS được cache theo isolate với TTL giới hạn, làm mới một lần khi gặp ``kid``
lạ (xoay khóa) và dùng khóa asyncio để chỉ một lần tải JWKS chạy đồng thời.
Mọi lỗi xác thực đều fail closed: token không hợp lệ trả 401, hạ tầng xác thực
không sẵn sàng trả 503.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from workers_http import create_async_client

MAX_TOKEN_BYTES = 8 * 1024
MAX_CLOCK_SKEW_SECONDS = 60
MAX_JWKS_TTL_SECONDS = 10 * 60
DEFAULT_JWKS_TTL_SECONDS = MAX_JWKS_TTL_SECONDS
# Giới hạn tần suất tải JWKS khi gặp kid lạ để tránh bị lợi dụng làm DoS.
MIN_FORCED_REFRESH_INTERVAL_SECONDS = 10.0
MAX_KID_LENGTH = 200
MAX_JWKS_BYTES = 256 * 1024
DEFAULT_AUDIENCE = "authenticated"
JWKS_FETCH_TIMEOUT_SECONDS = 5.0

_ES256_SIGNATURE_BYTES = 64
_ES256_COORDINATE_BYTES = 32
_BASE64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class AuthError(Exception):
    """Lỗi xác thực đã làm sạch; không chứa token, khóa hay body upstream."""


class InvalidTokenError(AuthError):
    """Token không hợp lệ hoặc không vượt qua kiểm tra claim."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class AuthUnavailableError(AuthError):
    """Hạ tầng xác thực (JWKS) không khả dụng; không phải lỗi của token."""

    def __init__(self, code: str = "jwks_unavailable") -> None:
        super().__init__(code)
        self.code = code


class AuthConfigError(AuthError):
    """Thiếu hoặc sai cấu hình xác thực trên Worker."""

    def __init__(self, code: str = "invalid_configuration") -> None:
        super().__init__(code)
        self.code = code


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
class SupabaseAuthConfig:
    """Cấu hình xác thực suy ra từ SUPABASE_URL."""

    project_url: str
    issuer: str
    jwks_url: str
    audience: str = DEFAULT_AUDIENCE

    @classmethod
    def from_env(cls, env: object | None) -> "SupabaseAuthConfig":
        """Tạo cấu hình từ Worker environment."""
        project_url = _clean(_env_get(env, "SUPABASE_URL"))
        if not project_url:
            raise AuthConfigError("missing_supabase_url")
        return cls.from_project_url(
            project_url,
            audience=_env_get(env, "SUPABASE_JWT_AUDIENCE"),
        )

    @classmethod
    def from_project_url(
        cls,
        project_url: str,
        *,
        audience: object | None = None,
    ) -> "SupabaseAuthConfig":
        """Chuẩn hóa project URL và dựng issuer/JWKS URL."""
        raw = _clean(project_url)
        if any(character.isspace() for character in raw):
            raise AuthConfigError("invalid_supabase_url")

        parsed = urlsplit(raw)
        if parsed.scheme != "https" or not parsed.hostname:
            raise AuthConfigError("invalid_supabase_url")
        if parsed.username or parsed.password:
            raise AuthConfigError("invalid_supabase_url")
        if parsed.query or parsed.fragment:
            raise AuthConfigError("invalid_supabase_url")
        if parsed.path not in ("", "/"):
            raise AuthConfigError("invalid_supabase_url")
        try:
            parsed.port
        except ValueError as exc:
            raise AuthConfigError("invalid_supabase_url") from exc

        clean_audience = _clean(audience) or DEFAULT_AUDIENCE
        if len(clean_audience) > 256 or any(
            character.isspace() for character in clean_audience
        ):
            raise AuthConfigError("invalid_audience")

        base_url = f"https://{parsed.netloc.lower()}"
        issuer = f"{base_url}/auth/v1"
        return cls(
            project_url=base_url,
            issuer=issuer,
            jwks_url=f"{issuer}/.well-known/jwks.json",
            audience=clean_audience,
        )


@dataclass(frozen=True, slots=True)
class VerifiedIdentity:
    """Danh tính đã xác thực chữ ký và claim."""

    subject: str
    claims: Mapping[str, Any]
    header: Mapping[str, Any]
    kid: str
    verified_at: float


class ES256Verifier(Protocol):
    """Giao diện tối thiểu để kiểm tra chữ ký ES256."""

    async def verify_es256(
        self,
        jwk: Mapping[str, Any],
        signing_input: bytes,
        signature: bytes,
    ) -> bool: ...


class WebCryptoVerifier:
    """Xác thực ES256 bằng ``crypto.subtle`` của Workers.

    Import JavaScript chỉ diễn ra khi thực sự xác thực, nhờ vậy module vẫn
    import được trong môi trường CPython dùng cho test.
    """

    async def verify_es256(
        self,
        jwk: Mapping[str, Any],
        signing_input: bytes,
        signature: bytes,
    ) -> bool:
        from js import JSON, Uint8Array, crypto  # type: ignore[import-not-found]
        from pyodide.ffi import to_js  # type: ignore[import-not-found]

        # Dict Python chuyển thành JS Map sẽ bị WebCrypto từ chối; JSON.parse
        # tạo object JS thuần.
        jwk_object = JSON.parse(
            json.dumps(dict(jwk), separators=(",", ":"), sort_keys=True)
        )
        import_algorithm = JSON.parse(
            '{"name":"ECDSA","namedCurve":"P-256"}'
        )
        verify_algorithm = JSON.parse('{"name":"ECDSA","hash":"SHA-256"}')

        key = await crypto.subtle.importKey(
            "jwk",
            jwk_object,
            import_algorithm,
            False,
            to_js(["verify"]),
        )
        data = Uint8Array.new(to_js(signing_input))
        raw_signature = Uint8Array.new(to_js(signature))
        result = await crypto.subtle.verify(
            verify_algorithm,
            key,
            raw_signature,
            data,
        )
        return bool(result)


def extract_bearer_token(authorization: str | None) -> str:
    """Tách Bearer token từ header Authorization."""
    if not isinstance(authorization, str) or not authorization.strip():
        raise InvalidTokenError("missing_token")

    parts = authorization.split()
    if len(parts) != 2:
        raise InvalidTokenError("invalid_authorization")
    if parts[0].lower() != "bearer":
        raise InvalidTokenError("invalid_scheme")
    token = parts[1]
    if not token:
        raise InvalidTokenError("missing_token")
    return token


def _b64url_decode(segment: str) -> bytes:
    if not isinstance(segment, str) or not segment:
        raise InvalidTokenError("malformed_token")
    if not _BASE64URL_RE.fullmatch(segment):
        raise InvalidTokenError("malformed_base64url")

    padding = "=" * (-len(segment) % 4)
    try:
        return base64.b64decode(
            segment + padding,
            altchars=b"-_",
            validate=True,
        )
    except (binascii.Error, ValueError) as exc:
        raise InvalidTokenError("malformed_base64url") from exc


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InvalidTokenError("malformed_token")
        result[key] = value
    return result


def _decode_json_object(segment: str) -> dict[str, Any]:
    raw = _b64url_decode(segment)
    try:
        decoded = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        RecursionError,
    ) as exc:
        raise InvalidTokenError("malformed_json") from exc
    if not isinstance(decoded, dict):
        raise InvalidTokenError("malformed_json")
    return decoded


def _numeric_date(value: object) -> float | None:
    """Chuyển NumericDate (giây epoch) sang float hữu hạn an toàn.

    Trả ``None`` cho giá trị không phải số, ``NaN``, ``Infinity``,
    ``-Infinity`` hoặc số quá lớn khiến ``float()`` bị tràn.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(converted):
        return None
    return converted


def _is_p256_coordinate(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if not _BASE64URL_RE.fullmatch(value):
        return False
    try:
        raw = base64.urlsafe_b64decode(
            value + "=" * (-len(value) % 4)
        )
    except (binascii.Error, ValueError):
        return False
    return len(raw) == _ES256_COORDINATE_BYTES


def _useful_jwk(raw_key: Mapping[str, Any]) -> bool:
    """Chỉ chấp nhận public key EC P-256 dùng để xác thực ES256."""
    if "d" in raw_key:
        return False
    if raw_key.get("kty") != "EC" or raw_key.get("crv") != "P-256":
        return False
    if raw_key.get("alg", "ES256") != "ES256":
        return False
    if raw_key.get("use", "sig") != "sig":
        return False
    key_ops = raw_key.get("key_ops")
    if key_ops is not None and (
        not isinstance(key_ops, list) or "verify" not in key_ops
    ):
        return False
    return _is_p256_coordinate(raw_key.get("x")) and _is_p256_coordinate(
        raw_key.get("y")
    )


def _index_jwks(payload: object) -> dict[str, Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        raise AuthUnavailableError()

    raw_keys = payload.get("keys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise AuthUnavailableError()

    indexed: dict[str, Mapping[str, Any]] = {}
    for raw_key in raw_keys:
        if not isinstance(raw_key, Mapping):
            continue
        kid = raw_key.get("kid")
        if (
            not isinstance(kid, str)
            or not kid
            or len(kid) > MAX_KID_LENGTH
        ):
            continue
        if not _useful_jwk(raw_key):
            continue
        if kid in indexed:
            # kid trùng nhau là không an toàn; fail closed thay vì chọn bừa.
            raise AuthUnavailableError()
        indexed[kid] = dict(raw_key)

    if not indexed:
        raise AuthUnavailableError()
    return indexed


class JWKSProvider:
    """Tải JWKS qua transport HTTP của Worker (native Fetch)."""

    def __init__(
        self,
        url: str,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = JWKS_FETCH_TIMEOUT_SECONDS,
        max_bytes: int = MAX_JWKS_BYTES,
    ) -> None:
        self._url = url
        self._http_client = http_client
        self._timeout_seconds = timeout_seconds
        self._max_bytes = max_bytes

    async def __call__(self) -> Mapping[str, Any]:
        client = create_async_client(
            http_client=self._http_client,
            timeout=self._timeout_seconds,
            max_response_bytes=self._max_bytes,
        )
        try:
            async with client.stream(
                "GET",
                self._url,
                headers={"accept": "application/json"},
            ) as response:
                content = await self._read_limited_body(response)
        except AuthUnavailableError:
            raise
        except httpx.HTTPError as exc:
            raise AuthUnavailableError() from exc
        except Exception as exc:
            raise AuthUnavailableError() from exc
        finally:
            if self._http_client is None:
                await client.aclose()

        if not content:
            raise AuthUnavailableError()
        try:
            payload = json.loads(bytes(content))
        except (UnicodeDecodeError, ValueError) as exc:
            raise AuthUnavailableError() from exc
        if not isinstance(payload, Mapping):
            raise AuthUnavailableError()
        return payload

    async def _read_limited_body(self, response: httpx.Response) -> bytearray:
        """Đọc body theo luồng và dừng ngay khi vượt giới hạn byte."""
        if response.status_code != 200:
            raise AuthUnavailableError()

        declared = response.headers.get("content-length")
        if declared is not None:
            try:
                declared_length = int(declared)
            except (TypeError, ValueError):
                declared_length = -1
            if declared_length > self._max_bytes:
                raise AuthUnavailableError()

        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > self._max_bytes:
                raise AuthUnavailableError()
            body.extend(chunk)
        return body


class JWKSCache:
    """Cache JWKS theo TTL, có single-flight và xử lý xoay khóa an toàn."""

    def __init__(
        self,
        provider: Callable[[], Awaitable[Mapping[str, Any]]],
        *,
        ttl_seconds: int = DEFAULT_JWKS_TTL_SECONDS,
        min_refresh_interval_seconds: float = (
            MIN_FORCED_REFRESH_INTERVAL_SECONDS
        ),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        ttl = int(ttl_seconds)
        if ttl < 1:
            ttl = 1
        self._provider = provider
        self._ttl_seconds = min(ttl, MAX_JWKS_TTL_SECONDS)
        interval = float(min_refresh_interval_seconds)
        self._min_refresh_interval = max(0.0, interval)
        self._clock = clock
        self._keys: dict[str, Mapping[str, Any]] | None = None
        self._fetched_at = 0.0
        self._last_attempt_at = float("-inf")
        self._lock_handle: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self.refresh_count = 0

    @property
    def ttl_seconds(self) -> int:
        return self._ttl_seconds

    @property
    def cache_age_seconds(self) -> float:
        if self._keys is None:
            return 0.0
        return max(0.0, self._clock() - self._fetched_at)

    @property
    def is_loaded(self) -> bool:
        return self._keys is not None

    def invalidate(self) -> None:
        """Bỏ cache; lần lấy khóa tiếp theo sẽ tải lại JWKS."""
        self._keys = None
        self._fetched_at = 0.0
        self._last_attempt_at = float("-inf")

    def _fresh(self) -> bool:
        return (
            self._keys is not None
            and (self._clock() - self._fetched_at) < self._ttl_seconds
        )

    def _lookup(self, kid: str) -> Mapping[str, Any] | None:
        return self._keys.get(kid) if self._keys else None

    def _lock_for_current_loop(self) -> asyncio.Lock:
        """Tạo lock theo event loop hiện tại.

        Trong Workers, module sống cùng một event loop. Khi chạy test, mỗi
        ``asyncio.run`` có loop riêng nên lock được tạo lại để không bị bind
        nhầm loop.
        """
        loop = asyncio.get_running_loop()
        if self._lock_handle is None or self._lock_loop is not loop:
            self._lock_handle = asyncio.Lock()
            self._lock_loop = loop
        return self._lock_handle

    async def _refresh(self) -> None:
        self._last_attempt_at = self._clock()
        try:
            payload = await self._provider()
        except AuthUnavailableError:
            raise
        except Exception as exc:
            raise AuthUnavailableError() from exc

        keys = _index_jwks(payload)
        self._keys = keys
        self._fetched_at = self._clock()
        self.refresh_count += 1

    async def get_key(self, kid: str) -> Mapping[str, Any]:
        """Trả về JWK theo kid; tải lại JWKS khi hết TTL hoặc xoay khóa."""
        if not isinstance(kid, str) or not kid or len(kid) > MAX_KID_LENGTH:
            raise InvalidTokenError("missing_kid")

        if self._fresh():
            cached = self._lookup(kid)
            if cached is not None:
                return cached

        async with self._lock_for_current_loop():
            if self._fresh():
                cached = self._lookup(kid)
                if cached is not None:
                    return cached

                # kid lạ có thể do xoay khóa, nhưng phải giới hạn số lần tải
                # để không biến endpoint thành bộ khuếch đại request JWKS.
                if (
                    self._clock() - self._last_attempt_at
                    < self._min_refresh_interval
                ):
                    raise InvalidTokenError("unknown_kid")
                await self._refresh()
            else:
                # Cache trống/hết hạn: nếu lần thử trước vừa thất bại thì
                # không dội thêm request vào JWKS.
                if (
                    self._clock() - self._last_attempt_at
                    < self._min_refresh_interval
                ):
                    raise AuthUnavailableError()
                await self._refresh()

            cached = self._lookup(kid)
            if cached is not None:
                return cached
            raise InvalidTokenError("unknown_kid")


def _audience_matches(audience: object, expected: str) -> bool:
    if isinstance(audience, str):
        return audience == expected
    if isinstance(audience, list) and audience:
        if not all(isinstance(item, str) for item in audience):
            return False
        return expected in audience
    return False


async def verify_jwt(
    token: str,
    *,
    jwks_cache: JWKSCache,
    crypto: ES256Verifier,
    expected_issuer: str,
    expected_audience: str = DEFAULT_AUDIENCE,
    now: float | None = None,
    leeway_seconds: int = MAX_CLOCK_SKEW_SECONDS,
) -> VerifiedIdentity:
    """Xác thực chữ ký trước, sau đó mới kiểm tra claim.

    Thuật toán không bao giờ lấy từ header token; ES256 được cố định.
    """
    if not isinstance(token, str) or not token:
        raise InvalidTokenError("missing_token")
    if len(token.encode("utf-8")) > MAX_TOKEN_BYTES:
        raise InvalidTokenError("token_too_large")

    parts = token.split(".")
    if len(parts) != 3 or not parts[0] or not parts[1]:
        raise InvalidTokenError("malformed_token")

    header = _decode_json_object(parts[0])

    if header.get("alg") != "ES256":
        raise InvalidTokenError("invalid_alg")
    if "typ" in header and header.get("typ") != "JWT":
        raise InvalidTokenError("malformed_token")
    # Không hỗ trợ phần mở rộng bắt buộc (crit), nên từ chối thay vì bỏ qua.
    if "crit" in header:
        raise InvalidTokenError("malformed_token")

    kid = header.get("kid")
    if not isinstance(kid, str) or not kid or len(kid) > MAX_KID_LENGTH:
        raise InvalidTokenError("missing_kid")

    signature = _b64url_decode(parts[2])
    if len(signature) != _ES256_SIGNATURE_BYTES:
        raise InvalidTokenError("invalid_signature")

    jwk = await jwks_cache.get_key(kid)
    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    try:
        signature_ok = await crypto.verify_es256(
            jwk, signing_input, signature
        )
    except AuthUnavailableError:
        raise
    except Exception as exc:
        # Lỗi import/verify của Web Crypto là sự cố khóa hoặc runtime, không
        # phải token sai; trả 503 thay vì 401 để không đánh lừa client.
        raise AuthUnavailableError() from exc
    if signature_ok is not True:
        raise InvalidTokenError("invalid_signature")

    # Claim chỉ được giải mã và đọc sau khi chữ ký đã hợp lệ.
    claims = _decode_json_object(parts[1])
    issuer = claims.get("iss")
    if not isinstance(issuer, str) or issuer != expected_issuer:
        raise InvalidTokenError("invalid_issuer")
    if not _audience_matches(claims.get("aud"), expected_audience):
        raise InvalidTokenError("invalid_audience")
    if claims.get("role") != "authenticated":
        raise InvalidTokenError("invalid_role")
    if claims.get("is_anonymous") is True:
        raise InvalidTokenError("anonymous_not_allowed")

    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject:
        raise InvalidTokenError("missing_subject")
    try:
        parsed_subject = uuid.UUID(subject)
    except (ValueError, AttributeError, TypeError) as exc:
        raise InvalidTokenError("invalid_subject") from exc

    current = time.time() if now is None else float(now)
    skew = max(0, min(int(leeway_seconds), MAX_CLOCK_SKEW_SECONDS))

    expiration = _numeric_date(claims.get("exp"))
    if expiration is None:
        raise InvalidTokenError("invalid_expiry")
    if current > expiration + skew:
        raise InvalidTokenError("expired")

    if "nbf" in claims:
        not_before = _numeric_date(claims.get("nbf"))
        if not_before is None:
            raise InvalidTokenError("invalid_nbf")
        if not_before > current + skew:
            raise InvalidTokenError("not_yet_valid")

    if "iat" in claims:
        issued_at = _numeric_date(claims.get("iat"))
        if issued_at is None:
            raise InvalidTokenError("invalid_issued_at")
        if issued_at > current + skew:
            raise InvalidTokenError("invalid_issued_at")

    return VerifiedIdentity(
        subject=str(parsed_subject),
        claims=claims,
        header=header,
        kid=kid,
        verified_at=current,
    )


async def verify_authorization(
    authorization: str | None,
    *,
    jwks_cache: JWKSCache,
    crypto: ES256Verifier,
    expected_issuer: str,
    expected_audience: str = DEFAULT_AUDIENCE,
    now: float | None = None,
) -> VerifiedIdentity:
    """Xác thực header Authorization dạng Bearer."""
    token = extract_bearer_token(authorization)
    return await verify_jwt(
        token,
        jwks_cache=jwks_cache,
        crypto=crypto,
        expected_issuer=expected_issuer,
        expected_audience=expected_audience,
        now=now,
    )


# Mỗi isolate giữ một cache cho mỗi cặp (JWKS URL, audience). Nhờ vậy TTL và
# single-flight có tác dụng giữa các request, không chỉ trong một request.
_CACHE_REGISTRY: dict[tuple[str, str], JWKSCache] = {}
_WEB_CRYPTO: ES256Verifier = WebCryptoVerifier()


def _cache_for(config: SupabaseAuthConfig) -> JWKSCache:
    cache_key = (config.jwks_url, config.audience)
    cache = _CACHE_REGISTRY.get(cache_key)
    if cache is None:
        cache = JWKSCache(JWKSProvider(config.jwks_url))
        _CACHE_REGISTRY[cache_key] = cache
    return cache


async def authenticate_request(
    authorization: str | None,
    env: object | None,
    *,
    now: float | None = None,
) -> VerifiedIdentity:
    """Xác thực Bearer token của request theo cấu hình Worker.

    Raise ``AuthConfigError``/``AuthUnavailableError`` (503) hoặc
    ``InvalidTokenError`` (401). Không trả hoặc log token.
    """
    config = SupabaseAuthConfig.from_env(env)
    return await verify_authorization(
        authorization,
        jwks_cache=_cache_for(config),
        crypto=_WEB_CRYPTO,
        expected_issuer=config.issuer,
        expected_audience=config.audience,
        now=now,
    )
