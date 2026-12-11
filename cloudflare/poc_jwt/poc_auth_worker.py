"""Local-only POC-2B Worker: Supabase Auth through WorkersFetchTransport.

All real Auth requests happen in this Worker, using the production Fetch
transport. Tokens stay in this Worker's memory; endpoints expose only sanitized
statuses and verification booleans. Never deploy this entrypoint.
"""

from __future__ import annotations

import base64
import json
import secrets
import sys
import time
import uuid
from typing import Any

import httpx
from workers import Response, WorkerEntrypoint

from auth_client import AuthClient, AuthResponse, AuthTransportError
from jwt_verifier import JWTValidationError, JWKSCache, verify_authorization
from webcrypto_backend import WebCryptoBackend
from workers_http import WorkersFetchTransport

PROJECT_URL = "https://voiahqmqyexpymotzrdl.supabase.co"
AUTH_BASE_URL = f"{PROJECT_URL}/auth/v1"
JWKS_URL = f"{PROJECT_URL}/auth/v1/.well-known/jwks.json"
EXPECTED_ISSUER = AUTH_BASE_URL
EXPECTED_AUDIENCE = "authenticated"
MAX_JSON_BODY = 4096
TIMEOUT_SECONDS = 15.0

_SESSION: dict[str, Any] = {}
_SIGNUP_ATTEMPTED = False
_RESUME_MODE = False


def _json_response(payload: Any, status: int = 200) -> Response:
    return Response(
        json.dumps(payload, ensure_ascii=False),
        status=status,
        headers={
            "content-type": "application/json; charset=utf-8",
            "cache-control": "no-store",
            "x-content-type-options": "nosniff",
        },
    )


def _runtime_snapshot() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "implementation": sys.implementation.name,
        "expected_compatibility_flags": [
            "python_workers",
            "fetch_redirect_error",
        ],
    }
    try:
        import pyodide  # type: ignore[import-not-found]

        result["pyodide"] = getattr(pyodide, "__version__", "unknown")
    except Exception:
        result["pyodide"] = "unavailable"
    try:
        from js import crypto  # type: ignore[import-not-found]

        result["crypto_subtle_verify"] = bool(
            hasattr(crypto, "subtle") and hasattr(crypto.subtle, "verify")
        )
    except Exception:
        result["crypto_subtle_verify"] = False
    return result


def _apikey(request) -> str | None:
    value = request.headers.get("apikey")
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value.startswith("sb_publishable_") or len(value) < 20:
        return None
    return value


def _valid_email(value: object) -> bool:
    if not isinstance(value, str):
        return False
    email = value.strip()
    if len(email) > 254 or email.count("@") != 1:
        return False
    local, domain = email.split("@", 1)
    return bool(
        local
        and domain
        and "." in domain
        and not domain.startswith(".")
        and not domain.endswith(".")
    )


def _client(apikey: str) -> tuple[AuthClient, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(
        transport=WorkersFetchTransport(),
        timeout=httpx.Timeout(TIMEOUT_SECONDS),
    )
    return (
        AuthClient(
            base_url=AUTH_BASE_URL,
            apikey=apikey,
            http_client=http_client,
        ),
        http_client,
    )


async def _read_json(request) -> dict[str, Any] | None:
    try:
        text = await request.text()
    except Exception:
        return None
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_JSON_BODY:
        return None
    try:
        value = json.loads(text)
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def _extract_user(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    user = payload.get("user")
    if isinstance(user, dict):
        return user
    if isinstance(payload.get("id"), str):
        return payload
    return None


def _identities(user: dict[str, Any]) -> list[Any] | None:
    value = user.get("identities")
    return value if isinstance(value, list) else None


def _error_code(response: AuthResponse) -> str | None:
    return response.error_code


def _safe_response(response: AuthResponse) -> dict[str, Any]:
    return {
        "status": response.status,
        "ok": response.ok,
        "error": _error_code(response),
        "content_type": response.content_type,
        "body_bytes": response.body_bytes,
        "elapsed_ms": round(response.elapsed_ms, 3),
    }


async def _fetch_jwks() -> tuple[int, Any | None, float]:
    started = time.perf_counter()
    async with httpx.AsyncClient(
        transport=WorkersFetchTransport(),
        timeout=httpx.Timeout(TIMEOUT_SECONDS),
        headers={"accept": "application/json"},
    ) as client:
        response = await client.get(JWKS_URL)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    try:
        payload = response.json()
    except Exception:
        payload = None
    return response.status_code, payload, elapsed_ms


def _key_metadata(key: Any) -> dict[str, Any]:
    if not isinstance(key, dict):
        return {}
    result: dict[str, Any] = {}
    for name in ("kid", "kty", "crv", "alg", "use"):
        if name in key:
            result[name] = key[name]
    if isinstance(key.get("key_ops"), list):
        result["key_ops"] = key["key_ops"]
    for coordinate in ("x", "y"):
        if isinstance(key.get(coordinate), str):
            result[f"{coordinate}_length"] = len(key[coordinate])
    return result


def _is_usable_key(key: Any) -> bool:
    return (
        isinstance(key, dict)
        and key.get("kty") == "EC"
        and key.get("crv") == "P-256"
        and key.get("alg", "ES256") == "ES256"
        and isinstance(key.get("kid"), str)
        and bool(key.get("kid"))
    )


async def _verifier_compatibility(jwks: Any) -> dict[str, Any]:
    if not isinstance(jwks, dict):
        return {"compatible": False, "usable_key_count": 0, "usable_kids": []}

    async def provider() -> dict[str, Any]:
        return jwks

    cache = JWKSCache(provider, ttl_seconds=600)
    raw_keys = jwks.get("keys")
    keys = raw_keys if isinstance(raw_keys, list) else []
    usable: list[str] = []
    errors: list[dict[str, str]] = []
    for key in keys:
        if not _is_usable_key(key):
            continue
        try:
            await cache.get_key(key["kid"])
            usable.append(key["kid"])
        except JWTValidationError as exc:
            errors.append({"error": exc.code})
        except Exception as exc:
            errors.append({"error": type(exc).__name__})
    return {
        "compatible": bool(usable),
        "usable_key_count": len(usable),
        "usable_kids": usable,
        "rejected_keys": errors,
        "ttl_seconds": cache.ttl_seconds,
    }


def _b64url_decode(segment: str) -> bytes:
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


def _unverified_parts(token: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    try:
        header_segment, payload_segment, _ = token.split(".")
        header = json.loads(_b64url_decode(header_segment))
        payload = json.loads(_b64url_decode(payload_segment))
    except Exception:
        return None
    if not isinstance(header, dict) or not isinstance(payload, dict):
        return None
    return header, payload


async def _verify_access_token(access_token: str) -> dict[str, Any]:
    jwks_status, jwks, jwks_ms = await _fetch_jwks()
    if jwks_status != 200 or not isinstance(jwks, dict):
        return {
            "verified": False,
            "error": "jwks_unavailable",
            "jwks_status": jwks_status,
            "jwks_ms": round(jwks_ms, 3),
        }

    async def provider() -> dict[str, Any]:
        return jwks

    cache = JWKSCache(provider, ttl_seconds=600)
    backend = WebCryptoBackend()
    started = time.perf_counter()
    try:
        identity = await verify_authorization(
            f"Bearer {access_token}",
            jwks_cache=cache,
            crypto=backend,
            expected_issuer=EXPECTED_ISSUER,
            expected_audience=EXPECTED_AUDIENCE,
        )
    except JWTValidationError as exc:
        return {
            "verified": False,
            "error": exc.code,
            "jwks_status": jwks_status,
            "jwks_ms": round(jwks_ms, 3),
            "verify_ms": round((time.perf_counter() - started) * 1000.0, 3),
        }
    except Exception as exc:
        return {
            "verified": False,
            "error": "verification_exception",
            "exception": type(exc).__name__,
            "jwks_status": jwks_status,
            "jwks_ms": round(jwks_ms, 3),
        }

    claims = identity.claims
    return {
        "verified": True,
        "alg": identity.header.get("alg"),
        "kid": identity.kid,
        "claim_names": sorted(claims.keys()),
        "claims": {
            key: claims.get(key)
            for key in (
                "iss",
                "aud",
                "role",
                "exp",
                "iat",
                "session_id",
                "is_anonymous",
                "aal",
                "amr",
            )
            if key in claims
        },
        "subject_valid_uuid": True,
        "jwks_status": jwks_status,
        "jwks_ms": round(jwks_ms, 3),
        "verify_ms": round((time.perf_counter() - started) * 1000.0, 3),
        "crypto_import_ms": round(backend.last_import_ms, 3),
        "crypto_verify_ms": round(backend.last_verify_ms, 3),
        "_subject": identity.subject,
    }


async def _readiness(apikey: str) -> dict[str, Any]:
    client, http_client = _client(apikey)
    try:
        health = client.health()
        health_response = await health
    finally:
        await http_client.aclose()

    jwks_status, jwks, jwks_ms = await _fetch_jwks()
    verifier = await _verifier_compatibility(jwks)
    keys = jwks.get("keys") if isinstance(jwks, dict) else []
    metadata = [_key_metadata(k) for k in keys] if isinstance(keys, list) else []

    return {
        "ready": (
            health_response.status == 200
            and jwks_status == 200
            and verifier.get("compatible") is True
        ),
        "publishable_key_format": apikey.startswith("sb_publishable_"),
        "auth_health": _safe_response(health_response),
        "jwks_status": jwks_status,
        "jwks_ms": round(jwks_ms, 3),
        "jwks_keys_count": len(metadata),
        "jwks_keys": metadata,
        "verifier": verifier,
        "runtime": _runtime_snapshot(),
    }


async def _signup(apikey: str, email: str, password: str) -> dict[str, Any]:
    global _SIGNUP_ATTEMPTED
    if _RESUME_MODE:
        return {
            "stop": True,
            "reason": "resume_mode_signup_forbidden",
            "message": "Signup is disabled in resume-existing mode.",
        }
    if _SIGNUP_ATTEMPTED:
        return {
            "stop": True,
            "reason": "signup_already_attempted",
            "message": "Only one signup attempt is permitted.",
        }
    _SIGNUP_ATTEMPTED = True

    client, http_client = _client(apikey)
    try:
        response = await client.signup(email, password)
    finally:
        await http_client.aclose()

    user = _extract_user(response.payload)
    identities = _identities(user) if user else None
    payload = response.payload if isinstance(response.payload, dict) else {}
    session_present = bool(
        payload.get("access_token") or payload.get("session")
    )
    error_code = _error_code(response)
    existing = bool(
        response.status == 422
        and (
            error_code in {"email_exists", "user_already_exists"}
            or "already" in str(payload.get("msg") or payload.get("message") or "").lower()
        )
    )
    ambiguous = (
        not response.ok
        or user is None
        or identities is None
        or len(identities) == 0
        or (not session_present and user.get("email_confirmed_at") is None
            and user.get("confirmation_sent_at") is None)
    )
    confirmation_required = bool(
        response.ok
        and not session_present
        and user is not None
        and user.get("email_confirmed_at") is None
    )

    stop = existing or ambiguous
    result: dict[str, Any] = {
        "stop": stop,
        "existing_or_ambiguous": existing or ambiguous,
        "email_exists": existing,
        "ambiguous_identities": identities is None or len(identities) == 0,
        "status": response.status,
        "ok": response.ok,
        "error": error_code,
        "session_present": session_present,
        "confirmation_required": confirmation_required,
        "user_created": response.ok and user is not None and not existing,
        "identities_count": len(identities) if identities is not None else None,
        "body_bytes": response.body_bytes,
        "elapsed_ms": round(response.elapsed_ms, 3),
    }
    if stop:
        result["reason"] = (
            "email_exists_or_ambiguous"
            if existing
            else "ambiguous_or_failed_signup"
        )
    return result


async def _login_and_verify(apikey: str, email: str, password: str) -> dict[str, Any]:
    if not (_SIGNUP_ATTEMPTED or _RESUME_MODE):
        return {"stop": True, "reason": "signup_not_attempted"}

    client, http_client = _client(apikey)
    try:
        login = await client.login(email, password)
        if not login.ok:
            return {
                "stop": True,
                "stage": "login",
                **_safe_response(login),
            }
        payload = login.payload if isinstance(login.payload, dict) else {}
        access_token = payload.get("access_token")
        refresh_token = payload.get("refresh_token")
        if not isinstance(access_token, str) or not isinstance(refresh_token, str):
            return {
                "stop": True,
                "stage": "login",
                "status": login.status,
                "error": "missing_tokens",
            }

        verification = await _verify_access_token(access_token)
        if not verification.get("verified"):
            return {
                "stop": True,
                "stage": "jwt_verification",
                "login_status": login.status,
                "verification": verification,
            }

        user_response = await client.get_user(access_token)
    finally:
        await http_client.aclose()

    user = _extract_user(user_response.payload)
    user_id = user.get("id") if user else None
    subject = verification.get("_subject")
    verification.pop("_subject", None)

    expires_in = payload.get("expires_in")
    result = {
        "stop": not user_response.ok or not isinstance(user_id, str) or user_id != subject,
        "login_status": login.status,
        "login_ok": login.ok,
        "expires_in": expires_in if isinstance(expires_in, (int, float)) else None,
        "verification": verification,
        "current_user": {
            "status": user_response.status,
            "ok": user_response.ok,
            "error": _error_code(user_response),
            "user_id_matches_subject": bool(
                isinstance(user_id, str) and user_id == subject
            ),
            "email_confirmed": bool(
                user and user.get("email_confirmed_at") is not None
            ),
        },
        "session_stored": False,
    }
    if not result["stop"]:
        _SESSION.update(
            {
                "access_token": access_token,
                "refresh_token": refresh_token,
                "subject": subject,
                "expires_in": expires_in,
            }
        )
        result["session_stored"] = True
    return result


async def _wrong_password(apikey: str, email: str) -> dict[str, Any]:
    wrong = uuid.uuid4().hex + "Aa1!"
    client, http_client = _client(apikey)
    try:
        response = await client.login(email, wrong)
    finally:
        await http_client.aclose()
    payload = response.payload if isinstance(response.payload, dict) else {}
    return {
        "status": response.status,
        "denied": response.status in {400, 401} and not response.ok,
        "error": _error_code(response),
        "tokens_present": bool(payload.get("access_token") or payload.get("refresh_token")),
        "body_bytes": response.body_bytes,
        "elapsed_ms": round(response.elapsed_ms, 3),
    }


async def _refresh(apikey: str) -> dict[str, Any]:
    old_access = _SESSION.get("access_token")
    old_refresh = _SESSION.get("refresh_token")
    if not isinstance(old_access, str) or not isinstance(old_refresh, str):
        return {"stop": True, "error": "no_session"}

    client, http_client = _client(apikey)
    try:
        response = await client.refresh(old_refresh)
    finally:
        await http_client.aclose()

    if not response.ok:
        return {
            "stop": True,
            "stage": "refresh",
            **_safe_response(response),
        }
    payload = response.payload if isinstance(response.payload, dict) else {}
    new_access = payload.get("access_token")
    new_refresh = payload.get("refresh_token")
    if not isinstance(new_access, str) or not isinstance(new_refresh, str):
        return {
            "stop": True,
            "stage": "refresh",
            "status": response.status,
            "error": "malformed_refresh_response",
        }

    verification = await _verify_access_token(new_access)
    if not verification.get("verified"):
        return {
            "stop": True,
            "stage": "refresh_verification",
            "status": response.status,
            "verification": verification,
        }

    verification.pop("_subject", None)
    rotated = new_refresh != old_refresh
    changed_access = new_access != old_access
    _SESSION.update(
        {
            "access_token": new_access,
            "refresh_token": new_refresh,
            "subject": verification.get("claims", {}).get("sub")
            or _SESSION.get("subject"),
            "expires_in": payload.get("expires_in"),
        }
    )
    return {
        "status": response.status,
        "ok": response.ok,
        "refresh_rotated": rotated,
        "access_changed": changed_access,
        "expires_in": payload.get("expires_in")
        if isinstance(payload.get("expires_in"), (int, float))
        else None,
        "verification": verification,
        "session_updated": True,
        "elapsed_ms": round(response.elapsed_ms, 3),
    }


async def _recover(apikey: str, email: str) -> dict[str, Any]:
    client, http_client = _client(apikey)
    try:
        response = await client.recover(email)
    finally:
        await http_client.aclose()
    return {
        "status": response.status,
        "accepted": response.status in {200, 202},
        "ok": response.ok,
        "error": _error_code(response),
        "body_bytes": response.body_bytes,
        "elapsed_ms": round(response.elapsed_ms, 3),
        "limitation": "Recovery email callback and password update were not tested.",
    }


async def _logout(apikey: str) -> dict[str, Any]:
    access = _SESSION.get("access_token")
    if not isinstance(access, str):
        return {"stop": True, "error": "no_session"}
    client, http_client = _client(apikey)
    try:
        response = await client.logout(access)
    finally:
        await http_client.aclose()
    cleared = bool(_SESSION)
    _SESSION.clear()
    return {
        "status": response.status,
        "ok": response.ok,
        "cleared_local_session": cleared,
        "error": _error_code(response),
        "body_bytes": response.body_bytes,
        "elapsed_ms": round(response.elapsed_ms, 3),
        "note": "An already-issued access JWT can remain valid until exp.",
    }


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        global _RESUME_MODE
        without_scheme = request.url.split("://", 1)[-1]
        slash = without_scheme.find("/")
        path = "/" if slash == -1 else without_scheme[slash:].split("?", 1)[0]
        method = str(getattr(request, "method", "GET")).upper()

        if path == "/poc/health" and method == "GET":
            return _json_response(
                {
                    "ok": True,
                    "service": "poc-supabase-auth",
                    "runtime": _runtime_snapshot(),
                    "signup_attempted": _SIGNUP_ATTEMPTED,
                    "session_active": bool(_SESSION),
                    "resume_mode": _RESUME_MODE,
                }
            )

        apikey = _apikey(request)
        if apikey is None:
            return _json_response(
                {"ok": False, "error": "missing_or_invalid_publishable_key"},
                status=400,
            )

        try:
            if path == "/poc/resume" and method == "POST":
                _RESUME_MODE = True
                return _json_response(
                    {
                        "ok": True,
                        "resume_mode": True,
                        "signup_attempted": _SIGNUP_ATTEMPTED,
                    }
                )

            if path == "/poc/readiness" and method == "GET":
                return _json_response(await _readiness(apikey))

            if path == "/poc/signup" and method == "POST":
                body = await _read_json(request)
                email = body.get("email") if body else None
                if (
                    not body
                    or not isinstance(body.get("password"), str)
                    or not _valid_email(email)
                ):
                    return _json_response(
                        {"ok": False, "error": "missing_or_invalid_fields"},
                        status=400,
                    )
                return _json_response(
                    await _signup(apikey, email, body["password"])
                )

            if path == "/poc/login" and method == "POST":
                body = await _read_json(request)
                email = body.get("email") if body else None
                if (
                    not body
                    or not isinstance(body.get("password"), str)
                    or not _valid_email(email)
                ):
                    return _json_response(
                        {"ok": False, "error": "missing_or_invalid_fields"},
                        status=400,
                    )
                return _json_response(
                    await _login_and_verify(apikey, email, body["password"])
                )

            if path == "/poc/wrong-password" and method == "POST":
                body = await _read_json(request)
                email = body.get("email") if body else None
                if not _valid_email(email):
                    return _json_response(
                        {"ok": False, "error": "missing_or_invalid_email"},
                        status=400,
                    )
                return _json_response(await _wrong_password(apikey, email))

            if path == "/poc/refresh" and method == "POST":
                return _json_response(await _refresh(apikey))

            if path == "/poc/recover" and method == "POST":
                body = await _read_json(request)
                email = body.get("email") if body else None
                if not _valid_email(email):
                    return _json_response(
                        {"ok": False, "error": "missing_or_invalid_email"},
                        status=400,
                    )
                return _json_response(await _recover(apikey, email))

            if path == "/poc/logout" and method == "POST":
                return _json_response(await _logout(apikey))
        except AuthTransportError as exc:
            return _json_response(
                {"ok": False, "error": "auth_transport_error", "kind": exc.kind},
                status=502,
            )
        except httpx.HTTPError as exc:
            return _json_response(
                {"ok": False, "error": "transport_error", "exception": type(exc).__name__},
                status=502,
            )
        except Exception as exc:
            return _json_response(
                {"ok": False, "error": "internal_error", "exception": type(exc).__name__},
                status=500,
            )

        return _json_response({"ok": False, "error": "not_found"}, status=404)
