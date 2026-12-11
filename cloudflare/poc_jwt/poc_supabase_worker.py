"""Local-only POC-2A Worker: real Supabase JWKS through WorkersFetchTransport.

Read-only requests only:
  GET https://<project>.supabase.co/auth/v1/.well-known/jwks.json
  GET https://<project>.supabase.co/auth/v1/health

This entrypoint is separate from the production Worker and must not be
deployed. It does not use Supabase API keys or user credentials.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from typing import Any

import httpx
from workers import Response, WorkerEntrypoint

from jwt_verifier import JWTValidationError, JWKSCache
from workers_http import (
    FetchResponseTooLarge,
    WorkersFetchTransport,
)

PROJECT_URL = "https://voiahqmqyexpymotzrdl.supabase.co"
JWKS_URL = f"{PROJECT_URL}/auth/v1/.well-known/jwks.json"
AUTH_HEALTH_URL = f"{PROJECT_URL}/auth/v1/health"

DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
JWKS_TTL_SECONDS = 600

_SELECTED_HEADERS = (
    "content-type",
    "content-length",
    "cache-control",
    "etag",
    "age",
    "date",
    "last-modified",
    "vary",
)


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


async def _get(
    url: str,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
) -> httpx.Response:
    transport = WorkersFetchTransport(max_response_bytes=max_response_bytes)
    async with httpx.AsyncClient(
        transport=transport,
        timeout=httpx.Timeout(timeout_seconds),
        headers={"accept": "application/json"},
    ) as client:
        return await client.get(url)


def _selected_headers(response: httpx.Response) -> dict[str, str]:
    result: dict[str, str] = {}
    for name in _SELECTED_HEADERS:
        value = response.headers.get(name)
        if value is not None:
            result[name] = value
    return result


def _key_metadata(key: Any) -> dict[str, Any]:
    if not isinstance(key, dict):
        return {}
    metadata: dict[str, Any] = {}
    for name in ("kid", "kty", "crv", "alg", "use"):
        if name in key:
            metadata[name] = key[name]
    if isinstance(key.get("key_ops"), list):
        metadata["key_ops"] = key["key_ops"]
    # Lengths only; never expose x/y/n/e values.
    for coordinate in ("x", "y", "n", "e"):
        value = key.get(coordinate)
        if isinstance(value, str):
            metadata[f"{coordinate}_length"] = len(value)
    metadata["has_x5c"] = isinstance(key.get("x5c"), list)
    metadata["has_x5t"] = "x5t" in key
    return metadata


def _is_es256_p256(key: Any) -> bool:
    return (
        isinstance(key, dict)
        and key.get("kty") == "EC"
        and key.get("crv") == "P-256"
        and key.get("alg", "ES256") == "ES256"
        and isinstance(key.get("kid"), str)
        and bool(key.get("kid"))
    )


async def _check_verifier_compatibility(jwks: dict[str, Any]) -> dict[str, Any]:
    """Feed the real public JWKS into the isolated POC-1 cache/verifier index."""

    async def provider() -> dict[str, Any]:
        return jwks

    cache = JWKSCache(provider, ttl_seconds=JWKS_TTL_SECONDS)
    usable: list[str] = []
    errors: list[dict[str, str]] = []

    raw_keys = jwks.get("keys")
    keys = raw_keys if isinstance(raw_keys, list) else []
    for key in keys:
        if not _is_es256_p256(key):
            continue
        kid = key["kid"]
        try:
            await cache.get_key(kid)
            usable.append(kid)
        except JWTValidationError as exc:
            errors.append({"kid": kid, "error": exc.code})
        except Exception as exc:  # never include key material
            errors.append({"kid": kid, "error": type(exc).__name__})

    return {
        "compatible": bool(usable),
        "usable_kids": usable,
        "usable_key_count": len(usable),
        "rejected_keys": errors,
        "cache": {
            "ttl_seconds": cache.ttl_seconds,
            "refresh_count": cache.refresh_count,
        },
        "note": "Structural/key-selection compatibility only; no real JWT was verified.",
    }


async def _jwks_report() -> dict[str, Any]:
    started = time.perf_counter()
    response = await _get(JWKS_URL)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    body = response.content

    try:
        payload = json.loads(body)
    except Exception:
        payload = None

    raw_keys = payload.get("keys") if isinstance(payload, dict) else None
    keys = raw_keys if isinstance(raw_keys, list) else []
    metadata = [_key_metadata(key) for key in keys]

    result: dict[str, Any] = {
        "url": JWKS_URL,
        "status": response.status_code,
        "elapsed_ms": round(elapsed_ms, 3),
        "content_type": response.headers.get("content-type"),
        "body_bytes": len(body),
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "json_object": isinstance(payload, dict),
        "keys_present": isinstance(raw_keys, list),
        "keys_count": len(keys),
        "keys_metadata": metadata,
        "headers": _selected_headers(response),
        "transport": {
            "https": JWKS_URL.startswith("https://"),
            "status_preserved": response.status_code == 200,
            "body_delivered_to_httpx": len(body) > 0,
            "content_type_preserved": response.headers.get("content-type") is not None,
        },
    }

    if isinstance(payload, dict):
        result["verifier"] = await _check_verifier_compatibility(payload)
        result["jwk_field_presence"] = sorted(
            {field for key in keys if isinstance(key, dict) for field in key}
        )
    else:
        result["verifier"] = {
            "compatible": False,
            "usable_kids": [],
            "usable_key_count": 0,
            "rejected_keys": [],
            "note": "JWKS response was not a JSON object.",
        }
        result["blocker"] = "jwks_not_json_object"

    if result["verifier"]["usable_key_count"] == 0:
        result["blocker"] = "no_usable_es256_p256_key"
    return result


async def _auth_health_report() -> dict[str, Any]:
    started = time.perf_counter()
    response = await _get(AUTH_HEALTH_URL)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    body = response.content
    try:
        payload = json.loads(body)
    except Exception:
        payload = None

    safe_payload: Any = None
    if isinstance(payload, dict):
        safe_payload = {
            key: value
            for key, value in payload.items()
            if key
            in {
                "date",
                "name",
                "version",
                "description",
                "status",
                "code",
                "error_code",
                "msg",
                "message",
            }
            and isinstance(value, (str, int, float, bool))
        }
    return {
        "url": AUTH_HEALTH_URL,
        "status": response.status_code,
        "elapsed_ms": round(elapsed_ms, 3),
        "content_type": response.headers.get("content-type"),
        "body_bytes": len(body),
        "json_object": isinstance(payload, dict),
        "json": safe_payload,
        "headers": _selected_headers(response),
    }


async def _transport_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "transport": "WorkersFetchTransport",
        "target_url": JWKS_URL,
    }

    normal = await _get(JWKS_URL)
    report["normal_request"] = {
        "status": normal.status_code,
        "content_type": normal.headers.get("content-type"),
        "body_bytes": len(normal.content),
        "cache_control": normal.headers.get("cache-control"),
        "etag": normal.headers.get("etag"),
        "age": normal.headers.get("age"),
    }

    try:
        await _get(JWKS_URL, max_response_bytes=1)
    except FetchResponseTooLarge as exc:
        report["response_size_limit"] = {
            "raised": True,
            "exception": type(exc).__name__,
        }
    except Exception as exc:
        report["response_size_limit"] = {
            "raised": True,
            "exception": type(exc).__name__,
            "unexpected": True,
        }
    else:
        report["response_size_limit"] = {
            "raised": False,
            "unexpected": True,
        }

    try:
        await _get(JWKS_URL, timeout_seconds=0.0001)
    except httpx.ReadTimeout as exc:
        report["timeout_mapping"] = {
            "mapped": True,
            "exception": type(exc).__name__,
        }
    except httpx.ConnectError as exc:
        report["timeout_mapping"] = {
            "mapped": True,
            "exception": type(exc).__name__,
            "mapping": "transport_failure",
        }
    except Exception as exc:
        report["timeout_mapping"] = {
            "mapped": False,
            "exception": type(exc).__name__,
        }
    else:
        report["timeout_mapping"] = {
            "mapped": False,
            "exception": "none",
            "note": "request completed before the 1ms abort timer",
        }

    report["redirect_policy"] = {
        "source": "cloudflare/workers_http.py",
        "value": "error",
        "runtime_flag": "fetch_redirect_error",
        "without_flag_error": (
            'TypeError: Invalid redirect value. Use "follow" or "manual". '
            'To use "error", enable the fetch_redirect_error compatibility flag.'
        ),
        "note": (
            "Observed locally without the flag; the isolated POC config enables "
            "the flag. No external redirect was called. The existing transport "
            "unit test asserts redirect == 'error'."
        ),
    }
    return report


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        without_scheme = request.url.split("://", 1)[-1]
        slash = without_scheme.find("/")
        path = "/" if slash == -1 else without_scheme[slash:].split("?", 1)[0]

        try:
            if path == "/health":
                return _json_response(
                    {
                        "ok": True,
                        "service": "poc-supabase-jwks",
                        "runtime": _runtime_snapshot(),
                        "project_url": PROJECT_URL,
                    }
                )
            if path == "/jwks":
                return _json_response(await _jwks_report())
            if path == "/auth-health":
                return _json_response(await _auth_health_report())
            if path == "/transport":
                return _json_response(await _transport_report())
        except httpx.HTTPError as exc:
            return _json_response(
                {
                    "ok": False,
                    "error": "transport_error",
                    "exception": type(exc).__name__,
                    "detail": str(exc)[:300],
                },
                status=502,
            )
        except Exception as exc:
            return _json_response(
                {
                    "ok": False,
                    "error": "internal_error",
                    "exception": type(exc).__name__,
                    "detail": str(exc)[:300],
                },
                status=500,
            )

        return _json_response({"ok": False, "error": "not_found"}, status=404)
