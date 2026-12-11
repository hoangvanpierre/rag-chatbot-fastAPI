"""Local-only ES256/JWKS verifier POC for Cloudflare Python Workers.

This module is intentionally isolated from the production Worker. It has no
framework dependency and imports JavaScript only inside the Web Crypto
backend, so the claim/JWKS logic can be tested under CPython as well.

No private keys, secrets, or real Supabase values belong here.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Protocol

MAX_TOKEN_BYTES = 8 * 1024
MAX_CLOCK_SKEW_SECONDS = 60
MAX_JWKS_TTL_SECONDS = 10 * 60
DEFAULT_JWKS_TTL_SECONDS = MAX_JWKS_TTL_SECONDS
MAX_KID_LENGTH = 200

_ES256_SIGNATURE_BYTES = 64
_BASE64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class JWTValidationError(Exception):
    """A token failed a specific validation rule. Never contains token data."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class CryptoBackend(Protocol):
    """Minimal async interface the verifier needs."""

    async def verify_es256(
        self,
        jwk: Mapping[str, Any],
        signing_input: bytes,
        signature: bytes,
    ) -> bool: ...


@dataclass(frozen=True)
class VerifiedIdentity:
    subject: str
    claims: Mapping[str, Any]
    header: Mapping[str, Any]
    kid: str
    verified_at: float


def extract_bearer_token(authorization: str | None) -> str:
    """Parse a Bearer Authorization header without trusting any other scheme."""
    if not isinstance(authorization, str) or not authorization.strip():
        raise JWTValidationError("missing_token")

    parts = authorization.split()
    if len(parts) != 2:
        raise JWTValidationError("invalid_authorization")
    if parts[0].lower() != "bearer":
        raise JWTValidationError("invalid_scheme")
    token = parts[1]
    if not token:
        raise JWTValidationError("missing_token")
    return token


def _b64url_decode(segment: str) -> bytes:
    if not isinstance(segment, str) or not segment:
        raise JWTValidationError("malformed_token")
    if not _BASE64URL_RE.fullmatch(segment):
        raise JWTValidationError("malformed_base64url")

    padding = "=" * (-len(segment) % 4)
    try:
        return base64.b64decode(
            segment + padding,
            altchars=b"-_",
            validate=True,
        )
    except (binascii.Error, ValueError) as exc:
        raise JWTValidationError("malformed_base64url") from exc


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise JWTValidationError("malformed_token")
        result[key] = value
    return result


def _decode_json_object(segment: str) -> dict[str, Any]:
    raw = _b64url_decode(segment)
    try:
        decoded = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise JWTValidationError("malformed_json") from exc
    if not isinstance(decoded, dict):
        raise JWTValidationError("malformed_json")
    return decoded


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _index_jwks(payload: object) -> dict[str, Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        raise JWTValidationError("jwks_unavailable")

    raw_keys = payload.get("keys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise JWTValidationError("jwks_unavailable")

    indexed: dict[str, Mapping[str, Any]] = {}
    for raw_key in raw_keys:
        if not isinstance(raw_key, Mapping):
            continue
        kid = raw_key.get("kid")
        kty = raw_key.get("kty")
        crv = raw_key.get("crv")
        alg = raw_key.get("alg", "ES256")
        if not isinstance(kid, str) or not kid or len(kid) > MAX_KID_LENGTH:
            continue
        if kty != "EC" or crv != "P-256" or alg != "ES256":
            continue
        if kid in indexed:
            # Ambiguous keys are unsafe; fail closed rather than pick one.
            raise JWTValidationError("jwks_unavailable")
        indexed[kid] = raw_key

    if not indexed:
        raise JWTValidationError("jwks_unavailable")
    return indexed


class JWKSCache:
    """Injectable JWKS cache with a hard TTL ceiling and one forced refresh."""

    def __init__(
        self,
        provider: Callable[[], Awaitable[Mapping[str, Any]]],
        *,
        ttl_seconds: int = DEFAULT_JWKS_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        ttl = int(ttl_seconds)
        if ttl < 1:
            ttl = 1
        self._provider = provider
        self._ttl_seconds = min(ttl, MAX_JWKS_TTL_SECONDS)
        self._clock = clock
        self._keys: dict[str, Mapping[str, Any]] | None = None
        self._fetched_at = 0.0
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
        """Drop cached keys without resetting counters (POC diagnostics only)."""
        self._keys = None
        self._fetched_at = 0.0

    async def _refresh(self) -> None:
        try:
            payload = await self._provider()
        except JWTValidationError:
            raise
        except Exception as exc:  # fail closed, never use a partial cache
            raise JWTValidationError("jwks_unavailable") from exc

        self._keys = _index_jwks(payload)
        self._fetched_at = self._clock()
        self.refresh_count += 1

    async def get_key(self, kid: str) -> Mapping[str, Any]:
        expired = (
            self._keys is None
            or self._clock() - self._fetched_at >= self._ttl_seconds
        )
        if expired:
            await self._refresh()

        key = self._keys.get(kid) if self._keys else None
        if key is not None:
            return key

        # Unknown kid: refresh exactly once, then fail closed.
        await self._refresh()
        key = self._keys.get(kid) if self._keys else None
        if key is None:
            raise JWTValidationError("unknown_kid")
        return key


async def verify_jwt(
    token: str,
    *,
    jwks_cache: JWKSCache,
    crypto: CryptoBackend,
    expected_issuer: str,
    expected_audience: str = "authenticated",
    now: float | None = None,
    leeway_seconds: int = MAX_CLOCK_SKEW_SECONDS,
) -> VerifiedIdentity:
    """Verify signature first, then validate claims.

    The token header never selects the verification algorithm; ES256 is fixed.
    """
    if not isinstance(token, str) or not token:
        raise JWTValidationError("missing_token")
    if len(token.encode("utf-8")) > MAX_TOKEN_BYTES:
        raise JWTValidationError("token_too_large")

    parts = token.split(".")
    if len(parts) != 3 or not parts[0] or not parts[1]:
        raise JWTValidationError("malformed_token")

    header = _decode_json_object(parts[0])
    claims = _decode_json_object(parts[1])

    if header.get("alg") != "ES256":
        raise JWTValidationError("invalid_alg")
    if "typ" in header and header.get("typ") != "JWT":
        raise JWTValidationError("malformed_token")

    kid = header.get("kid")
    if not isinstance(kid, str) or not kid or len(kid) > MAX_KID_LENGTH:
        raise JWTValidationError("missing_kid")

    signature = _b64url_decode(parts[2])
    if len(signature) != _ES256_SIGNATURE_BYTES:
        raise JWTValidationError("invalid_signature")

    jwk = await jwks_cache.get_key(kid)
    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    try:
        signature_ok = await crypto.verify_es256(jwk, signing_input, signature)
    except JWTValidationError:
        raise
    except Exception as exc:
        raise JWTValidationError("invalid_signature") from exc
    if signature_ok is not True:
        raise JWTValidationError("invalid_signature")

    # Claims are only read after a valid signature.
    if not isinstance(claims.get("iss"), str) or claims.get("iss") != expected_issuer:
        raise JWTValidationError("invalid_issuer")
    if claims.get("aud") != expected_audience:
        raise JWTValidationError("invalid_audience")
    if claims.get("role") != "authenticated":
        raise JWTValidationError("invalid_role")
    if claims.get("is_anonymous") is True:
        raise JWTValidationError("anonymous_not_allowed")

    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject:
        raise JWTValidationError("missing_subject")
    try:
        parsed_subject = uuid.UUID(subject)
    except (ValueError, AttributeError, TypeError) as exc:
        raise JWTValidationError("invalid_subject") from exc

    current = time.time() if now is None else float(now)
    skew = max(0, min(int(leeway_seconds), MAX_CLOCK_SKEW_SECONDS))

    expiration = claims.get("exp")
    if not _is_number(expiration):
        raise JWTValidationError("invalid_expiry")
    if current > float(expiration) + skew:
        raise JWTValidationError("expired")

    if "nbf" in claims:
        not_before = claims.get("nbf")
        if not _is_number(not_before):
            raise JWTValidationError("invalid_nbf")
        if float(not_before) > current + skew:
            raise JWTValidationError("not_yet_valid")

    if "iat" in claims:
        issued_at = claims.get("iat")
        if not _is_number(issued_at):
            raise JWTValidationError("invalid_issued_at")
        if float(issued_at) > current + skew:
            raise JWTValidationError("invalid_issued_at")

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
    crypto: CryptoBackend,
    expected_issuer: str,
    expected_audience: str = "authenticated",
    now: float | None = None,
) -> VerifiedIdentity:
    token = extract_bearer_token(authorization)
    return await verify_jwt(
        token,
        jwks_cache=jwks_cache,
        crypto=crypto,
        expected_issuer=expected_issuer,
        expected_audience=expected_audience,
        now=now,
    )
