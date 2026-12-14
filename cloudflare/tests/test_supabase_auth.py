"""Unit tests cho xác thực Supabase JWT/JWKS của production Worker.

Các test chạy offline: chữ ký ES256 được thay bằng backend giả, còn phần nối
WebCrypto được kiểm tra bằng module ``js`` giả. Không có token, khóa thật hay
request mạng nào tới Supabase.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import supabase_auth  # noqa: E402
from supabase_auth import (  # noqa: E402
    MAX_JWKS_TTL_SECONDS,
    MAX_TOKEN_BYTES,
    AuthConfigError,
    AuthUnavailableError,
    InvalidTokenError,
    JWKSCache,
    JWKSProvider,
    SupabaseAuthConfig,
    WebCryptoVerifier,
    extract_bearer_token,
    verify_authorization,
    verify_jwt,
)

ISSUER = "https://poc-project.supabase.co/auth/v1"
AUDIENCE = "authenticated"
SUBJECT = "0f8fad5b-d9cb-469f-a165-70867728950e"
NOW = 1_800_000_000.0
SIGNATURE = b"s" * 64


def async_test(fn):
    """Chạy coroutine test mà không cần pytest-asyncio."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_json(value: Any) -> str:
    raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
    return b64url(raw)


def coordinate(fill: int) -> str:
    return b64url(bytes([fill]) * 32)


def jwk(kid: str, **overrides: Any) -> dict[str, Any]:
    key = {
        "kty": "EC",
        "crv": "P-256",
        "alg": "ES256",
        "use": "sig",
        "kid": kid,
        "x": coordinate(1),
        "y": coordinate(2),
    }
    key.update(overrides)
    return key


JWKS_V1 = {"keys": [jwk("key-1")]}
JWKS_V2 = {"keys": [jwk("key-2", x=coordinate(3), y=coordinate(4))]}


def default_claims() -> dict[str, Any]:
    return {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "exp": NOW + 3600,
        "iat": NOW - 60,
        "sub": SUBJECT,
        "role": "authenticated",
        "session_id": "b1d3f6d2-6a1e-4a83-9f0f-2f4f4f4f4f4f",
        "is_anonymous": False,
    }


def make_token(
    *,
    claims: Mapping[str, Any] | None = None,
    kid: str = "key-1",
    alg: str = "ES256",
    typ: str | None = "JWT",
    signature: bytes = SIGNATURE,
    omit: tuple[str, ...] = (),
    header_extra: Mapping[str, Any] | None = None,
) -> str:
    payload = default_claims()
    if claims:
        payload.update(claims)
    for name in omit:
        payload.pop(name, None)

    header: dict[str, Any] = {"alg": alg, "kid": kid}
    if typ is not None:
        header["typ"] = typ
    if header_extra:
        header.update(header_extra)

    return (
        f"{b64url_json(header)}.{b64url_json(payload)}."
        f"{b64url(signature)}"
    )


def raw_token(header_json: str, payload_json: str) -> str:
    return (
        f"{b64url(header_json.encode('utf-8'))}."
        f"{b64url(payload_json.encode('utf-8'))}.{b64url(SIGNATURE)}"
    )


DEEP_NESTING_DEPTH = 2998
DEEP_NESTING_KID = "key-1"


def deeply_nested_malformed_array() -> str:
    """Mảng lồng sâu thiếu một dấu đóng.

    Python 3.13 báo RecursionError khi giải mã; Python 3.14 báo
    JSONDecodeError. Cả hai phải được chuẩn hóa thành malformed_json.
    """
    return (
        "[" * DEEP_NESTING_DEPTH
        + "]" * (DEEP_NESTING_DEPTH - 1)
    )


def deeply_nested_json_token(*, in_header: bool) -> str:
    """Token dưới 8 KiB có JSON lồng sâu malformed ở header hoặc claims."""
    nested = deeply_nested_malformed_array()
    if in_header:
        header = (
            '{"alg":"ES256","kid":"' + DEEP_NESTING_KID
            + '","typ":"JWT","x":' + nested + "}"
        )
        payload = "{}"
    else:
        header = (
            '{"alg":"ES256","kid":"' + DEEP_NESTING_KID
            + '","typ":"JWT"}'
        )
        payload = '{"x":' + nested + "}"
    return raw_token(header, payload)


TOKEN_VALID = make_token()
TOKEN_EXPIRED = make_token(
    claims={"exp": NOW - 3600, "iat": NOW - 7200}
)
TOKEN_ROTATED = make_token(kid="key-2")


class FakeCrypto:
    def __init__(self, result: bool = True) -> None:
        self.result = result
        self.calls = 0
        self.jwk: Mapping[str, Any] | None = None
        self.signing_input: bytes | None = None
        self.signature: bytes | None = None

    async def verify_es256(
        self,
        jwk: Mapping[str, Any],
        signing_input: bytes,
        signature: bytes,
    ) -> bool:
        self.calls += 1
        self.jwk = jwk
        self.signing_input = signing_input
        self.signature = signature
        return self.result


class ListProvider:
    """Trả lần lượt từng JWKS trong danh sách, giữ nguyên phần tử cuối."""

    def __init__(self, jwks: list[dict[str, Any]]) -> None:
        self._jwks = jwks
        self.calls = 0

    async def __call__(self) -> dict[str, Any]:
        await asyncio.sleep(0)
        index = min(self.calls, len(self._jwks) - 1)
        self.calls += 1
        return self._jwks[index]


class FailingProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self) -> dict[str, Any]:
        self.calls += 1
        await asyncio.sleep(0)
        raise RuntimeError("synthetic JWKS failure")


class SwitchProvider:
    """Lần đầu trả JWKS, các lần sau lỗi (mô phỏng JWKS outage)."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self) -> dict[str, Any]:
        self.calls += 1
        if self.calls == 1:
            return JWKS_V1
        raise RuntimeError("synthetic JWKS outage")


class FakeClock:
    def __init__(self, value: float = 1000.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class TrackingStream(httpx.AsyncByteStream):
    """Async body stream đếm số chunk đã thực sự được đọc."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.consumed = 0

    async def __aiter__(self):
        for chunk in self._chunks:
            self.consumed += 1
            yield chunk


def make_cache(
    provider: Any,
    *,
    clock: Any = lambda: 0.0,
    ttl: int = 600,
    min_interval: float = supabase_auth.MIN_FORCED_REFRESH_INTERVAL_SECONDS,
) -> JWKSCache:
    return JWKSCache(
        provider,
        ttl_seconds=ttl,
        min_refresh_interval_seconds=min_interval,
        clock=clock,
    )


@pytest.fixture(autouse=True)
def _clear_cache_registry(monkeypatch):
    monkeypatch.setattr(supabase_auth, "_CACHE_REGISTRY", {})


async def expect_error(
    code: str,
    token: str,
    *,
    crypto: FakeCrypto | None = None,
    cache: JWKSCache | None = None,
    now: float = NOW,
) -> None:
    with pytest.raises(InvalidTokenError) as exc_info:
        await verify_jwt(
            token,
            jwks_cache=cache or make_cache(ListProvider([JWKS_V1])),
            crypto=crypto or FakeCrypto(True),
            expected_issuer=ISSUER,
            expected_audience=AUDIENCE,
            now=now,
        )
    assert exc_info.value.code == code


async def expect_unavailable(
    token: str = TOKEN_VALID,
    *,
    cache: JWKSCache,
    crypto: FakeCrypto | None = None,
) -> None:
    with pytest.raises(AuthUnavailableError):
        await verify_jwt(
            token,
            jwks_cache=cache,
            crypto=crypto or FakeCrypto(True),
            expected_issuer=ISSUER,
            expected_audience=AUDIENCE,
            now=NOW,
        )


# --- Cấu hình --------------------------------------------------------------


def test_config_is_derived_from_supabase_url():
    config = SupabaseAuthConfig.from_env(
        {"SUPABASE_URL": "https://Poc-Project.supabase.co/"}
    )
    assert config.project_url == "https://poc-project.supabase.co"
    assert config.issuer == ISSUER
    assert config.jwks_url == (
        "https://poc-project.supabase.co/auth/v1/.well-known/jwks.json"
    )
    assert config.audience == AUDIENCE


def test_config_reads_attribute_style_bindings():
    env = SimpleNamespace(
        SUPABASE_URL="https://poc-project.supabase.co",
        SUPABASE_JWT_AUDIENCE="authenticated",
    )
    config = SupabaseAuthConfig.from_env(env)
    assert config.issuer == ISSUER


def test_config_accepts_custom_audience():
    config = SupabaseAuthConfig.from_project_url(
        "https://example.test", audience="my-audience"
    )
    assert config.audience == "my-audience"
    assert config.jwks_url == (
        "https://example.test/auth/v1/.well-known/jwks.json"
    )


def test_missing_supabase_url_fails_closed():
    with pytest.raises(AuthConfigError):
        SupabaseAuthConfig.from_env({})
    with pytest.raises(AuthConfigError):
        SupabaseAuthConfig.from_env(None)


@pytest.mark.parametrize(
    "url",
    [
        "http://poc-project.supabase.co",
        "https://poc-project.supabase.co/auth/v1",
        "https://poc-project.supabase.co?x=1",
        "https://poc-project.supabase.co#frag",
        "https://user:pass@poc-project.supabase.co",
        "https://",
        "not-a-url",
    ],
)
def test_invalid_supabase_url_is_rejected(url: str):
    with pytest.raises(AuthConfigError):
        SupabaseAuthConfig.from_project_url(url)


# --- Bearer header ---------------------------------------------------------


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
    with pytest.raises(InvalidTokenError) as exc_info:
        extract_bearer_token(header)
    assert exc_info.value.code == code


def test_bearer_header_accepts_case_insensitive_scheme() -> None:
    assert extract_bearer_token("bearer synthetic-token") == (
        "synthetic-token"
    )
    assert extract_bearer_token("  Bearer   synthetic-token  ") == (
        "synthetic-token"
    )


# --- Token hợp lệ ----------------------------------------------------------


@async_test
async def test_valid_token_is_accepted() -> None:
    crypto = FakeCrypto(True)
    cache = make_cache(ListProvider([JWKS_V1]))
    identity = await verify_jwt(
        TOKEN_VALID,
        jwks_cache=cache,
        crypto=crypto,
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=NOW,
    )

    assert identity.subject == SUBJECT
    assert identity.kid == "key-1"
    assert identity.header["alg"] == "ES256"
    assert identity.verified_at == NOW
    assert crypto.calls == 1
    assert crypto.signing_input == (
        TOKEN_VALID.rsplit(".", 1)[0].encode("ascii")
    )
    assert crypto.signature == SIGNATURE
    assert crypto.jwk is not None and crypto.jwk["kid"] == "key-1"


@async_test
async def test_verify_authorization_wraps_bearer_parsing() -> None:
    identity = await verify_authorization(
        f"Bearer {TOKEN_VALID}",
        jwks_cache=make_cache(ListProvider([JWKS_V1])),
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=NOW,
    )
    assert identity.subject == SUBJECT


@async_test
async def test_audience_list_containing_expected_is_accepted() -> None:
    token = make_token(claims={"aud": ["authenticated", "other"]})
    identity = await verify_jwt(
        token,
        jwks_cache=make_cache(ListProvider([JWKS_V1])),
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=NOW,
    )
    assert identity.subject == SUBJECT


# --- Token không hợp lệ ----------------------------------------------------


INVALID_TOKENS = {
    "expired": TOKEN_EXPIRED,
    "wrong_issuer": make_token(claims={"iss": "https://evil.example/auth/v1"}),
    "wrong_audience": make_token(claims={"aud": "service_role"}),
    "audience_list_mismatch": make_token(claims={"aud": ["other"]}),
    "audience_list_not_strings": make_token(claims={"aud": [AUDIENCE, 1]}),
    "wrong_role_anon": make_token(claims={"role": "anon"}),
    "service_role": make_token(claims={"role": "service_role"}),
    "anonymous": make_token(claims={"is_anonymous": True}),
    "missing_sub": make_token(omit=("sub",)),
    "invalid_subject": make_token(claims={"sub": "not-a-uuid"}),
    "missing_exp": make_token(omit=("exp",)),
    "invalid_expiry": make_token(claims={"exp": "tomorrow"}),
    "future_nbf": make_token(claims={"nbf": NOW + 3600}),
    "invalid_nbf": make_token(claims={"nbf": "soon"}),
    "future_iat": make_token(claims={"iat": NOW + 3600}),
    "invalid_iat": make_token(claims={"iat": "yesterday"}),
    "alg_none": make_token(alg="none"),
    "alg_hs256": make_token(alg="HS256"),
    "wrong_typ": make_token(typ="JWE"),
    "crit_header": make_token(header_extra={"crit": ["exp"]}),
    "missing_kid": make_token(kid=""),
    "malformed_token": "only.two",
    "malformed_base64url": f"!!!.{b64url_json(default_claims())}."
    f"{b64url(SIGNATURE)}",
    "malformed_json": f"{b64url(b'{\"alg\":')}.e30.{b64url(SIGNATURE)}",
    "json_array_header": raw_token("[]", json.dumps(default_claims())),
    "duplicate_claim": raw_token(
        json.dumps({"alg": "ES256", "kid": "key-1"}),
        (
            '{"iss":"%s","aud":"authenticated","exp":%d,'
            '"iat":%d,"sub":"%s","role":"authenticated",'
            '"role":"authenticated"}'
        )
        % (ISSUER, NOW + 3600, NOW - 60, SUBJECT),
    ),
    "short_signature": make_token(signature=b"x" * 10),
    "oversized": "A" * 9000,
}

INVALID_CODES = {
    "expired": "expired",
    "wrong_issuer": "invalid_issuer",
    "wrong_audience": "invalid_audience",
    "audience_list_mismatch": "invalid_audience",
    "audience_list_not_strings": "invalid_audience",
    "wrong_role_anon": "invalid_role",
    "service_role": "invalid_role",
    "anonymous": "anonymous_not_allowed",
    "missing_sub": "missing_subject",
    "invalid_subject": "invalid_subject",
    "missing_exp": "invalid_expiry",
    "invalid_expiry": "invalid_expiry",
    "future_nbf": "not_yet_valid",
    "invalid_nbf": "invalid_nbf",
    "future_iat": "invalid_issued_at",
    "invalid_iat": "invalid_issued_at",
    "alg_none": "invalid_alg",
    "alg_hs256": "invalid_alg",
    "wrong_typ": "malformed_token",
    "crit_header": "malformed_token",
    "missing_kid": "missing_kid",
    "malformed_token": "malformed_token",
    "malformed_base64url": "malformed_base64url",
    "malformed_json": "malformed_json",
    "json_array_header": "malformed_json",
    "duplicate_claim": "malformed_token",
    "short_signature": "invalid_signature",
    "oversized": "token_too_large",
}


@pytest.mark.parametrize("case", sorted(INVALID_TOKENS))
@async_test
async def test_invalid_tokens_are_rejected(case: str) -> None:
    await expect_error(INVALID_CODES[case], INVALID_TOKENS[case])


@async_test
async def test_bad_signature_is_rejected_before_claims() -> None:
    crypto = FakeCrypto(False)
    await expect_error("invalid_signature", TOKEN_VALID, crypto=crypto)
    assert crypto.calls == 1


@async_test
async def test_crypto_backend_failure_is_unavailable() -> None:
    class ExplodingCrypto:
        async def verify_es256(self, jwk, signing_input, signature):
            raise RuntimeError("synthetic crypto failure")

    with pytest.raises(AuthUnavailableError):
        await verify_jwt(
            TOKEN_VALID,
            jwks_cache=make_cache(ListProvider([JWKS_V1])),
            crypto=ExplodingCrypto(),
            expected_issuer=ISSUER,
            expected_audience=AUDIENCE,
            now=NOW,
        )


@async_test
async def test_signature_failure_is_reported_before_expiry() -> None:
    await expect_error(
        "invalid_signature", TOKEN_EXPIRED, crypto=FakeCrypto(False)
    )


@async_test
async def test_algorithm_is_fixed_and_not_taken_from_token() -> None:
    crypto = FakeCrypto(True)
    await expect_error(
        "invalid_alg", INVALID_TOKENS["alg_hs256"], crypto=crypto
    )
    assert crypto.calls == 0


@async_test
async def test_oversized_token_is_rejected_before_parsing() -> None:
    crypto = FakeCrypto(True)
    await expect_error(
        "token_too_large", INVALID_TOKENS["oversized"], crypto=crypto
    )
    assert crypto.calls == 0


@async_test
async def test_wrong_signature_length_skips_crypto() -> None:
    crypto = FakeCrypto(True)
    await expect_error(
        "invalid_signature", INVALID_TOKENS["short_signature"], crypto=crypto
    )
    assert crypto.calls == 0


@pytest.mark.parametrize("in_header", [True, False], ids=["header", "claims"])
@async_test
async def test_deeply_nested_json_is_rejected_without_crashing(
    in_header: bool,
) -> None:
    token = deeply_nested_json_token(in_header=in_header)
    assert len(token.encode("utf-8")) <= MAX_TOKEN_BYTES
    if not in_header:
        header_segment = token.split(".")[0]
        header_json = base64.urlsafe_b64decode(
            header_segment + "=" * (-len(header_segment) % 4)
        ).decode("utf-8")
        assert f'"kid":"{DEEP_NESTING_KID}"' in header_json
        assert JWKS_V1["keys"][0]["kid"] == DEEP_NESTING_KID
    crypto = FakeCrypto(True)
    provider = ListProvider([JWKS_V1])
    cache = make_cache(provider)

    with pytest.raises(InvalidTokenError) as exc_info:
        await verify_jwt(
            token,
            jwks_cache=cache,
            crypto=crypto,
            expected_issuer=ISSUER,
            expected_audience=AUDIENCE,
            now=NOW,
        )

    assert exc_info.value.code == "malformed_json"
    if in_header:
        assert provider.calls == 0
        assert crypto.calls == 0
    else:
        assert provider.calls == 1
        assert crypto.calls == 1


# --- NumericDate hardening -------------------------------------------------


@pytest.mark.parametrize(
    ("claim", "value", "code"),
    [
        ("exp", float("nan"), "invalid_expiry"),
        ("exp", float("inf"), "invalid_expiry"),
        ("exp", float("-inf"), "invalid_expiry"),
        ("exp", 10**400, "invalid_expiry"),
        ("nbf", float("nan"), "invalid_nbf"),
        ("nbf", float("inf"), "invalid_nbf"),
        ("nbf", float("-inf"), "invalid_nbf"),
        ("nbf", 10**400, "invalid_nbf"),
        ("iat", float("nan"), "invalid_issued_at"),
        ("iat", float("inf"), "invalid_issued_at"),
        ("iat", float("-inf"), "invalid_issued_at"),
        ("iat", 10**400, "invalid_issued_at"),
    ],
)
@async_test
async def test_non_finite_or_overflow_numeric_date_is_rejected(
    claim: str,
    value: object,
    code: str,
) -> None:
    await expect_error(code, make_token(claims={claim: value}))


@async_test
async def test_finite_float_numeric_dates_are_accepted() -> None:
    token = make_token(
        claims={
            "exp": NOW + 3600.75,
            "nbf": NOW - 120.5,
            "iat": NOW - 60.25,
        }
    )
    identity = await verify_jwt(
        token,
        jwks_cache=make_cache(ListProvider([JWKS_V1])),
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=NOW,
    )
    assert identity.subject == SUBJECT


# --- Độ lệch đồng hồ -------------------------------------------------------


@async_test
async def test_clock_skew_allows_small_expiry_overrun_only() -> None:
    within_skew = make_token(
        claims={"exp": NOW - 30, "iat": NOW - 300}
    )
    identity = await verify_jwt(
        within_skew,
        jwks_cache=make_cache(ListProvider([JWKS_V1])),
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=NOW,
    )
    assert identity.subject == SUBJECT

    beyond_skew = make_token(
        claims={"exp": NOW - 90, "iat": NOW - 300}
    )
    await expect_error("expired", beyond_skew)


@async_test
async def test_clock_skew_allows_small_nbf_overrun_only() -> None:
    within_skew = make_token(claims={"nbf": NOW + 30})
    await verify_jwt(
        within_skew,
        jwks_cache=make_cache(ListProvider([JWKS_V1])),
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=NOW,
    )

    beyond_skew = make_token(claims={"nbf": NOW + 90})
    await expect_error("not_yet_valid", beyond_skew)


# --- Cache, JWKS và xoay khóa ---------------------------------------------


@async_test
async def test_cache_ttl_expires_and_refetches() -> None:
    clock = FakeClock(1000.0)
    provider = ListProvider([JWKS_V1])
    cache = make_cache(provider, clock=clock)

    await cache.get_key("key-1")
    assert provider.calls == 1

    clock.value += 599
    await cache.get_key("key-1")
    assert provider.calls == 1

    clock.value += 2
    await cache.get_key("key-1")
    assert provider.calls == 2


def test_cache_ttl_is_capped_at_ten_minutes() -> None:
    cache = make_cache(ListProvider([JWKS_V1]), ttl=MAX_JWKS_TTL_SECONDS * 10)
    assert cache.ttl_seconds == MAX_JWKS_TTL_SECONDS


@async_test
async def test_unknown_kid_on_empty_cache_refreshes_once_then_rejects() -> None:
    provider = ListProvider([JWKS_V1])
    cache = make_cache(provider)
    crypto = FakeCrypto(True)

    await expect_error(
        "unknown_kid",
        make_token(kid="missing-key"),
        crypto=crypto,
        cache=cache,
    )

    assert provider.calls == 1
    assert cache.refresh_count == 1
    assert crypto.calls == 0


@async_test
async def test_rotated_key_is_accepted_after_throttle_window() -> None:
    clock = FakeClock(1000.0)
    provider = ListProvider([JWKS_V1, JWKS_V2])
    cache = make_cache(provider, clock=clock)

    await cache.get_key("key-1")
    assert provider.calls == 1

    # Ngay sau lần tải trước, kid lạ bị từ chối để tránh DoS JWKS.
    clock.value += 5
    await expect_error(
        "unknown_kid",
        TOKEN_ROTATED,
        cache=cache,
    )
    assert provider.calls == 1

    # Qua cửa sổ giới hạn, JWKS được tải lại một lần và khóa mới được chấp nhận.
    clock.value += 6
    identity = await verify_jwt(
        TOKEN_ROTATED,
        jwks_cache=cache,
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=NOW,
    )
    assert identity.kid == "key-2"
    assert provider.calls == 2
    assert cache.refresh_count == 2


@async_test
async def test_rotated_key_is_accepted_after_ttl_expiry() -> None:
    clock = FakeClock(1000.0)
    provider = ListProvider([JWKS_V1, JWKS_V2])
    cache = make_cache(provider, clock=clock)

    await cache.get_key("key-1")
    clock.value += 601

    identity = await verify_jwt(
        TOKEN_ROTATED,
        jwks_cache=cache,
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=NOW,
    )
    assert identity.kid == "key-2"
    assert provider.calls == 2


@async_test
async def test_unknown_kid_is_retried_after_throttle_not_cached_forever() -> None:
    clock = FakeClock(1000.0)
    provider = ListProvider([JWKS_V1, JWKS_V1, JWKS_V2])
    cache = make_cache(provider, clock=clock)

    await cache.get_key("key-1")
    clock.value += 11
    await expect_error("unknown_kid", TOKEN_ROTATED, cache=cache)
    assert provider.calls == 2

    # Sau cửa sổ giới hạn, khóa mới xuất hiện trong JWKS và được chấp nhận.
    clock.value += 11
    identity = await verify_jwt(
        TOKEN_ROTATED,
        jwks_cache=cache,
        crypto=FakeCrypto(True),
        expected_issuer=ISSUER,
        expected_audience=AUDIENCE,
        now=NOW,
    )
    assert identity.kid == "key-2"
    assert provider.calls == 3


@async_test
async def test_concurrent_initial_load_fetches_jwks_once() -> None:
    provider = ListProvider([JWKS_V1])
    cache = make_cache(provider)

    results = await asyncio.gather(
        *(cache.get_key("key-1") for _ in range(25))
    )

    assert provider.calls == 1
    assert cache.refresh_count == 1
    assert all(key["kid"] == "key-1" for key in results)


@async_test
async def test_concurrent_expired_cache_refreshes_once() -> None:
    clock = FakeClock(1000.0)
    provider = ListProvider([JWKS_V1])
    cache = make_cache(provider, clock=clock)
    await cache.get_key("key-1")
    clock.value += 601

    await asyncio.gather(
        *(cache.get_key("key-1") for _ in range(25))
    )

    assert provider.calls == 2
    assert cache.refresh_count == 2


@async_test
async def test_concurrent_unknown_kid_refreshes_once() -> None:
    clock = FakeClock(1000.0)
    provider = ListProvider([JWKS_V1])
    cache = make_cache(provider, clock=clock)
    await cache.get_key("key-1")
    clock.value += 11

    results = await asyncio.gather(
        *(cache.get_key("key-2") for _ in range(25)),
        return_exceptions=True,
    )

    assert provider.calls == 2
    assert all(
        isinstance(result, InvalidTokenError)
        and result.code == "unknown_kid"
        for result in results
    )


# --- Fail closed khi JWKS không khả dụng -----------------------------------


@async_test
async def test_jwks_failure_fails_closed() -> None:
    provider = FailingProvider()
    cache = make_cache(provider)
    await expect_unavailable(cache=cache)
    assert provider.calls == 1


@async_test
async def test_jwks_failure_is_backed_off() -> None:
    provider = FailingProvider()
    cache = make_cache(provider)

    await expect_unavailable(cache=cache)
    await expect_unavailable(cache=cache)

    assert provider.calls == 1


@async_test
async def test_refresh_failure_does_not_use_stale_keys() -> None:
    clock = FakeClock(1000.0)
    provider = SwitchProvider()
    cache = make_cache(provider, clock=clock)

    await cache.get_key("key-1")
    assert cache.is_loaded is True

    clock.value += 601
    await expect_unavailable(cache=cache)
    assert provider.calls == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"keys": []},
        {"keys": "not-a-list"},
        [],
        "not-a-mapping",
        {"keys": [jwk("key-1"), jwk("key-1")]},
        {
            "keys": [
                jwk(
                    "key-1",
                    kty="RSA",
                    n="synthetic",
                    e="AQAB",
                    alg="RS256",
                )
            ]
        },
        {"keys": [jwk("key-1", crv="P-384")]},
        {"keys": [jwk("key-1", alg="RS256")]},
        {"keys": [jwk("key-1", use="enc")]},
        {"keys": [jwk("key-1", key_ops=["encrypt"])]},
        {"keys": [jwk("key-1", x="short")]},
        {"keys": [jwk("key-1", y="!!!")]},
        {"keys": [jwk("key-1", d="private-material")]},
        {"keys": [{"kty": "EC", "crv": "P-256"}]},
    ],
)
@async_test
async def test_unusable_jwks_fails_closed(payload: Any) -> None:
    cache = make_cache(ListProvider([payload]))
    await expect_unavailable(cache=cache)


@async_test
async def test_invalidate_forces_reload() -> None:
    provider = ListProvider([JWKS_V1])
    cache = make_cache(provider)

    await cache.get_key("key-1")
    cache.invalidate()
    assert cache.is_loaded is False

    await cache.get_key("key-1")
    assert provider.calls == 2


# --- Tải JWKS qua HTTP -----------------------------------------------------


@async_test
async def test_jwks_provider_fetches_json() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["accept"] = request.headers["accept"]
        return httpx.Response(200, json=JWKS_V1)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = JWKSProvider(
        "https://poc-project.supabase.co/auth/v1/.well-known/jwks.json",
        http_client=client,
    )
    try:
        payload = await provider()
    finally:
        await client.aclose()

    assert payload == JWKS_V1
    assert seen["accept"] == "application/json"
    assert seen["url"].endswith("/auth/v1/.well-known/jwks.json")


@pytest.mark.parametrize(
    ("response", "max_bytes"),
    [
        (httpx.Response(503, json={"error": "unavailable"}), 1024),
        (httpx.Response(200, content=b"not-json"), 1024),
        (httpx.Response(200, json=[1, 2, 3]), 1024),
        (httpx.Response(200, json=JWKS_V1), 10),
    ],
)
@async_test
async def test_jwks_provider_failures_are_unavailable(
    response: httpx.Response,
    max_bytes: int,
) -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: response)
    )
    provider = JWKSProvider(
        "https://poc-project.supabase.co/auth/v1/.well-known/jwks.json",
        http_client=client,
        max_bytes=max_bytes,
    )
    try:
        with pytest.raises(AuthUnavailableError):
            await provider()
    finally:
        await client.aclose()


@async_test
async def test_jwks_provider_transport_error_is_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("synthetic", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = JWKSProvider(
        "https://poc-project.supabase.co/auth/v1/.well-known/jwks.json",
        http_client=client,
    )
    try:
        with pytest.raises(AuthUnavailableError):
            await provider()
    finally:
        await client.aclose()


@async_test
async def test_jwks_provider_enforces_limit_while_streaming() -> None:
    stream = TrackingStream([b"x" * 4 for _ in range(10)])
    response = httpx.Response(200, stream=stream)
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: response)
    )
    provider = JWKSProvider(
        "https://poc-project.supabase.co/auth/v1/.well-known/jwks.json",
        http_client=client,
        max_bytes=10,
    )
    try:
        with pytest.raises(AuthUnavailableError):
            await provider()
    finally:
        await client.aclose()

    # Đã đọc quá giới hạn thì dừng, không đọc hết toàn bộ body.
    assert 0 < stream.consumed < 10


@async_test
async def test_jwks_provider_rejects_oversized_length_before_reading() -> None:
    stream = TrackingStream([b"x"])
    response = httpx.Response(
        200,
        headers={"content-length": "9999"},
        stream=stream,
    )
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: response)
    )
    provider = JWKSProvider(
        "https://poc-project.supabase.co/auth/v1/.well-known/jwks.json",
        http_client=client,
        max_bytes=10,
    )
    try:
        with pytest.raises(AuthUnavailableError):
            await provider()
    finally:
        await client.aclose()

    assert stream.consumed == 0


@async_test
async def test_jwks_provider_passes_limit_to_client(monkeypatch) -> None:
    captured: dict[str, object] = {}
    underlying = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=JWKS_V1)
        )
    )

    def fake_create_client(**kwargs):
        captured.update(kwargs)
        return underlying

    monkeypatch.setattr(
        supabase_auth, "create_async_client", fake_create_client
    )
    provider = JWKSProvider(
        "https://poc-project.supabase.co/auth/v1/.well-known/jwks.json",
        max_bytes=1234,
    )

    payload = await provider()

    assert payload == JWKS_V1
    assert captured["http_client"] is None
    assert captured["max_response_bytes"] == 1234


# --- Nối Web Crypto --------------------------------------------------------


@async_test
async def test_webcrypto_backend_uses_subtle_verify(monkeypatch) -> None:
    calls: dict[str, Any] = {}

    class FakeJSON:
        @staticmethod
        def parse(text: str) -> dict[str, Any]:
            calls.setdefault("parsed", []).append(text)
            return {"parsed": text}

    class FakeUint8Array:
        @classmethod
        def new(cls, data: Any) -> tuple[str, Any]:
            return ("u8", data)

    class FakeSubtle:
        async def importKey(
            self,
            fmt: str,
            jwk: Any,
            algorithm: Any,
            extractable: bool,
            usages: Any,
        ) -> str:
            calls["import"] = (
                fmt,
                jwk,
                algorithm,
                extractable,
                usages,
            )
            return "crypto-key"

        async def verify(
            self,
            algorithm: Any,
            key: Any,
            signature: Any,
            data: Any,
        ) -> bool:
            calls["verify"] = (algorithm, key, signature, data)
            return True

    fake_js = types.ModuleType("js")
    fake_js.JSON = FakeJSON
    fake_js.Uint8Array = FakeUint8Array
    fake_js.crypto = SimpleNamespace(subtle=FakeSubtle())

    fake_ffi = types.ModuleType("pyodide.ffi")
    fake_ffi.to_js = lambda value: value
    fake_pyodide = types.ModuleType("pyodide")
    fake_pyodide.ffi = fake_ffi

    monkeypatch.setitem(sys.modules, "js", fake_js)
    monkeypatch.setitem(sys.modules, "pyodide", fake_pyodide)
    monkeypatch.setitem(sys.modules, "pyodide.ffi", fake_ffi)

    verifier = WebCryptoVerifier()
    result = await verifier.verify_es256(
        JWKS_V1["keys"][0], b"signing-input", SIGNATURE
    )

    assert result is True
    assert calls["import"][0] == "jwk"
    assert calls["import"][3] is False
    assert calls["import"][4] == ["verify"]
    assert calls["verify"][1] == "crypto-key"
    assert calls["verify"][2] == ("u8", SIGNATURE)
    assert calls["verify"][3] == ("u8", b"signing-input")
    assert any("namedCurve" in text for text in calls["parsed"])


# --- Ghép cấu hình + cache + verifier -------------------------------------


@async_test
async def test_authenticate_request_uses_env_and_reuses_cache(
    monkeypatch,
) -> None:
    provider = ListProvider([JWKS_V1])
    monkeypatch.setattr(
        supabase_auth, "JWKSProvider", lambda url: provider
    )
    monkeypatch.setattr(
        supabase_auth, "_WEB_CRYPTO", FakeCrypto(True)
    )

    env = {"SUPABASE_URL": "https://poc-project.supabase.co"}
    first = await supabase_auth.authenticate_request(
        f"Bearer {TOKEN_VALID}", env, now=NOW
    )
    second = await supabase_auth.authenticate_request(
        f"Bearer {TOKEN_VALID}", env, now=NOW
    )

    assert first.subject == SUBJECT
    assert second.subject == SUBJECT
    assert provider.calls == 1


@async_test
async def test_authenticate_request_requires_configuration() -> None:
    with pytest.raises(AuthConfigError):
        await supabase_auth.authenticate_request(
            f"Bearer {TOKEN_VALID}", {}
        )


@async_test
async def test_authenticate_request_rejects_invalid_token(
    monkeypatch,
) -> None:
    provider = ListProvider([JWKS_V1])
    monkeypatch.setattr(
        supabase_auth, "JWKSProvider", lambda url: provider
    )
    monkeypatch.setattr(supabase_auth, "_WEB_CRYPTO", FakeCrypto(False))

    with pytest.raises(InvalidTokenError) as exc_info:
        await supabase_auth.authenticate_request(
            f"Bearer {TOKEN_VALID}",
            {"SUPABASE_URL": "https://poc-project.supabase.co"},
            now=NOW,
        )
    assert exc_info.value.code == "invalid_signature"
