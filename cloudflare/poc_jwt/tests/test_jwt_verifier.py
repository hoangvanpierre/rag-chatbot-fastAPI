"""Isolated unit tests for the JWT POC logic.

These tests use a fake signature backend so they can run under CPython. The
real Web Crypto verification is exercised by the runtime test script.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import pytest

POC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POC_DIR))

from jwt_verifier import (  # noqa: E402
    MAX_JWKS_TTL_SECONDS,
    JWTValidationError,
    JWKSCache,
    extract_bearer_token,
    verify_jwt,
)

FIXTURES = json.loads((POC_DIR / "fixtures" / "generated.json").read_text("utf-8"))
ISSUER = FIXTURES["issuer"]
AUDIENCE = FIXTURES["audience"]
TOKENS = FIXTURES["tokens"]
CASES = FIXTURES["cases"]
JWKS_V1 = FIXTURES["jwks"]["v1"]
JWKS_V2 = FIXTURES["jwks"]["v2"]
FIXTURE_NOW = datetime.fromisoformat(
    FIXTURES["generated_at"].replace("Z", "+00:00")
).timestamp()


def async_test(fn):
    """Run a coroutine test without requiring pytest-asyncio."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


def b64url_json(value: Any) -> str:
    raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def rewrite_payload(token: str, **changes: Any) -> str:
    """Rewrite claims while keeping the original signature (fake crypto only)."""
    header, payload, signature = token.split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    claims.update(changes)
    return f"{header}.{b64url_json(claims)}.{signature}"


class FakeCrypto:
    def __init__(self, result: bool = True) -> None:
        self.result = result
        self.calls = 0

    async def verify_es256(
        self,
        jwk: Mapping[str, Any],
        signing_input: bytes,
        signature: bytes,
    ) -> bool:
        self.calls += 1
        return self.result


class ListProvider:
    def __init__(self, jwks: list[dict[str, Any]]) -> None:
        self._jwks = jwks
        self.calls = 0

    async def __call__(self) -> dict[str, Any]:
        index = min(self.calls, len(self._jwks) - 1)
        self.calls += 1
        return self._jwks[index]


class FailingProvider:
    async def __call__(self) -> dict[str, Any]:
        raise RuntimeError("synthetic JWKS failure")


def make_cache(
    provider: Any,
    *,
    clock=lambda: 0.0,
    ttl: int = 600,
) -> JWKSCache:
    return JWKSCache(provider, ttl_seconds=ttl, clock=clock)


async def expect_error(code: str, token: str, *, crypto=None, cache=None, now=None) -> None:
    with pytest.raises(JWTValidationError) as exc_info:
        await verify_jwt(
            token,
            jwks_cache=cache or make_cache(ListProvider([JWKS_V1])),
            crypto=crypto or FakeCrypto(True),
            expected_issuer=ISSUER,
            expected_audience=AUDIENCE,
            now=FIXTURE_NOW if now is None else now,
        )
    assert exc_info.value.code == code


# --- Bearer header parsing -------------------------------------------------


@pytest.mark.parametrize(
    ("header", "code"),
    [
        (None, "missing_token"),
        ("", "missing_token"),
        ("Bearer", "invalid_authorization"),
        ("Basic abc", "invalid_scheme"),
        ("Bearer a b", "invalid_authorization"),
    ],
)
def test_bearer_header_rejections(header: str | None, code: str) -> None:
    with pytest.raises(JWTValidationError) as exc_info:
        extract_bearer_token(header)
    assert exc_info.value.code == code


def test_bearer_header_accepts_case_insensitive_scheme() -> None:
    assert extract_bearer_token("bearer synthetic-token") == "synthetic-token"
    assert extract_bearer_token("  Bearer   synthetic-token  ") == "synthetic-token"


# --- Positive path ---------------------------------------------------------


@async_test
async def test_valid_token_is_accepted() -> None:
    crypto = FakeCrypto(True)
    identity = await verify_jwt(
        TOKENS["valid"],
        jwks_cache=make_cache(ListProvider([JWKS_V1])),
        crypto=crypto,
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=FIXTURE_NOW,
    )
    assert identity.subject == FIXTURES["subject"]
    assert identity.kid == "poc-key-1"
    assert identity.header["alg"] == "ES256"
    assert crypto.calls == 1


# --- Claim and format rejections -----------------------------------------


CLAIM_CASES = [
    "expired",
    "future_nbf",
    "wrong_issuer",
    "wrong_audience",
    "wrong_role_anon",
    "service_role",
    "anonymous",
    "missing_sub",
    "invalid_subject",
    "alg_none",
    "alg_hs256",
    "missing_kid",
    "malformed_base64url",
    "malformed_json",
]


@pytest.mark.parametrize("case", CLAIM_CASES)
@async_test
async def test_invalid_tokens_are_rejected(case: str) -> None:
    await expect_error(CASES[case], TOKENS[case])


@async_test
async def test_oversized_token_is_rejected_before_parsing() -> None:
    crypto = FakeCrypto(True)
    await expect_error("token_too_large", TOKENS["oversized"], crypto=crypto)
    assert crypto.calls == 0


@pytest.mark.parametrize(
    "case",
    ["valid", "tampered", "invalid_signature"],
)
@async_test
async def test_bad_signature_is_rejected_before_claims(case: str) -> None:
    crypto = FakeCrypto(False)
    await expect_error("invalid_signature", TOKENS[case], crypto=crypto)
    assert crypto.calls == 1


@async_test
async def test_der_signature_is_rejected_by_length_without_crypto_call() -> None:
    crypto = FakeCrypto(True)
    await expect_error("invalid_signature", TOKENS["der_signature"], crypto=crypto)
    assert crypto.calls == 0


@async_test
async def test_algorithm_is_fixed_and_not_taken_from_token() -> None:
    crypto = FakeCrypto(True)
    await expect_error("invalid_alg", TOKENS["alg_hs256"], crypto=crypto)
    assert crypto.calls == 0


@async_test
async def test_signature_is_checked_before_claims() -> None:
    # "expired" also has a bad signature; the verifier must report the
    # signature failure first, never trusting claims from an unverified token.
    await expect_error("invalid_signature", TOKENS["expired"], crypto=FakeCrypto(False))


# --- Clock skew boundaries -------------------------------------------------


@async_test
async def test_clock_skew_allows_small_expiry_overrun_only() -> None:
    now = 1_800_000_000.0
    within_skew = rewrite_payload(
        TOKENS["valid"],
        exp=now - 30,
        iat=now - 300,
    )
    cache = make_cache(ListProvider([JWKS_V1]))
    identity = await verify_jwt(
        within_skew,
        jwks_cache=cache,
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=now,
    )
    assert identity.subject == FIXTURES["subject"]

    beyond_skew = rewrite_payload(
        TOKENS["valid"],
        exp=now - 90,
        iat=now - 300,
    )
    await expect_error(
        "expired",
        beyond_skew,
        cache=make_cache(ListProvider([JWKS_V1])),
        now=now,
    )


@async_test
async def test_clock_skew_allows_small_nbf_overrun_only() -> None:
    now = 1_800_000_000.0
    within_skew = rewrite_payload(
        TOKENS["valid"],
        nbf=now + 30,
        exp=now + 3600,
        iat=now - 300,
    )
    await verify_jwt(
        within_skew,
        jwks_cache=make_cache(ListProvider([JWKS_V1])),
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=now,
    )

    beyond_skew = rewrite_payload(
        TOKENS["valid"],
        nbf=now + 90,
        exp=now + 3600,
        iat=now - 300,
    )
    with pytest.raises(JWTValidationError) as exc_info:
        await verify_jwt(
            beyond_skew,
            jwks_cache=make_cache(ListProvider([JWKS_V1])),
            crypto=FakeCrypto(True),
            expected_issuer=ISSUER,
            expected_audience=AUDIENCE,
            now=now,
        )
    assert exc_info.value.code == "not_yet_valid"


@async_test
async def test_future_iat_is_rejected() -> None:
    now = 1_800_000_000.0
    token = rewrite_payload(
        TOKENS["valid"],
        iat=now + 90,
        exp=now + 3600,
    )
    with pytest.raises(JWTValidationError) as exc_info:
        await verify_jwt(
            token,
            jwks_cache=make_cache(ListProvider([JWKS_V1])),
            crypto=FakeCrypto(True),
            expected_issuer=ISSUER,
            expected_audience=AUDIENCE,
            now=now,
        )
    assert exc_info.value.code == "invalid_issued_at"


# --- JWKS cache and rotation ----------------------------------------------


@async_test
async def test_unknown_kid_refreshes_once_then_rejects() -> None:
    provider = ListProvider([JWKS_V1])
    cache = make_cache(provider)
    crypto = FakeCrypto(True)

    await expect_error("unknown_kid", TOKENS["unknown_kid"], crypto=crypto, cache=cache)

    assert provider.calls == 2
    assert cache.refresh_count == 2
    assert crypto.calls == 0


@async_test
async def test_rotated_key_is_accepted_after_refresh() -> None:
    provider = ListProvider([JWKS_V1, JWKS_V2])
    cache = make_cache(provider)
    crypto = FakeCrypto(True)

    # Prime the cache with v1.
    await cache.get_key("poc-key-1")
    assert provider.calls == 1

    identity = await verify_jwt(
        TOKENS["rotated"],
        jwks_cache=cache,
        crypto=crypto,
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=FIXTURE_NOW,
    )

    assert identity.kid == "poc-key-2"
    assert provider.calls == 2
    assert cache.refresh_count == 2


@async_test
async def test_cache_ttl_expires_and_refetches() -> None:
    now = [1000.0]
    provider = ListProvider([JWKS_V1])
    cache = make_cache(provider, clock=lambda: now[0])

    await cache.get_key("poc-key-1")
    assert provider.calls == 1

    now[0] += 599
    await cache.get_key("poc-key-1")
    assert provider.calls == 1

    now[0] += 2
    await cache.get_key("poc-key-1")
    assert provider.calls == 2


def test_cache_ttl_is_capped_at_ten_minutes() -> None:
    cache = make_cache(ListProvider([JWKS_V1]), ttl=MAX_JWKS_TTL_SECONDS * 10)
    assert cache.ttl_seconds == MAX_JWKS_TTL_SECONDS


@async_test
async def test_jwks_failure_fails_closed() -> None:
    cache = make_cache(FailingProvider())
    await expect_error(
        "jwks_unavailable",
        TOKENS["valid"],
        crypto=FakeCrypto(True),
        cache=cache,
    )


@async_test
async def test_empty_jwks_fails_closed() -> None:
    cache = make_cache(ListProvider([{"keys": []}]))
    await expect_error(
        "jwks_unavailable",
        TOKENS["valid"],
        crypto=FakeCrypto(True),
        cache=cache,
    )


@async_test
async def test_duplicate_kid_fails_closed() -> None:
    duplicate = {"keys": [JWKS_V1["keys"][0], JWKS_V1["keys"][0]]}
    cache = make_cache(ListProvider([duplicate]))
    await expect_error(
        "jwks_unavailable",
        TOKENS["valid"],
        crypto=FakeCrypto(True),
        cache=cache,
    )


@async_test
async def test_non_ec_p256_key_is_not_used() -> None:
    rsa_only = {
        "keys": [
            {
                "kty": "RSA",
                "kid": "poc-key-1",
                "alg": "RS256",
                "use": "sig",
                "n": "synthetic",
                "e": "AQAB",
            }
        ]
    }
    await expect_error(
        "jwks_unavailable",
        TOKENS["valid"],
        crypto=FakeCrypto(True),
        cache=make_cache(ListProvider([rsa_only])),
    )
