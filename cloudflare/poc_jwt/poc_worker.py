"""Local-only POC Worker for ES256/JWKS verification.

This is a separate entrypoint from ``cloudflare/worker.py``. It has no assets,
no AI Search, no OpenRouter, no secrets, and no production routes.

Run locally with:
    npx wrangler dev --cwd cloudflare/poc_jwt --local --port 8799
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from workers import Response, WorkerEntrypoint

from jwt_verifier import (
    JWTValidationError,
    JWKSCache,
    verify_authorization,
)
from poc_jwks import JWKS_V1_JSON, JWKS_V2_JSON
from webcrypto_backend import WebCryptoBackend

EXPECTED_ISSUER = "https://poc-project.supabase.co/auth/v1"
EXPECTED_AUDIENCE = "authenticated"
JWKS_TTL_SECONDS = 600  # 10 minutes, the documented maximum for this POC.

_JWKS_BY_VARIANT: dict[str, str] = {
    "v1": JWKS_V1_JSON,
    "v2": JWKS_V2_JSON,
}
_ACTIVE_VARIANT = "v1"


async def _jwks_provider() -> dict[str, Any]:
    # Synthetic local fixture. No external JWKS endpoint is called.
    return json.loads(_JWKS_BY_VARIANT[_ACTIVE_VARIANT])


_CACHE = JWKSCache(_jwks_provider, ttl_seconds=JWKS_TTL_SECONDS)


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


def _request_path(url: str) -> str:
    without_scheme = url.split("://", 1)[-1]
    slash = without_scheme.find("/")
    if slash == -1:
        return "/"
    path = without_scheme[slash:]
    return path.split("?", 1)[0].split("#", 1)[0]


def _cache_snapshot() -> dict[str, Any]:
    return {
        "active_jwks": _ACTIVE_VARIANT,
        "ttl_seconds": _CACHE.ttl_seconds,
        "loaded": _CACHE.is_loaded,
        "refresh_count": _CACHE.refresh_count,
        "cache_age_seconds": round(_CACHE.cache_age_seconds, 3),
    }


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

        result["crypto_subtle"] = bool(hasattr(crypto, "subtle"))
        result["crypto_subtle_verify"] = bool(
            hasattr(crypto, "subtle") and hasattr(crypto.subtle, "verify")
        )
    except Exception:
        result["crypto_subtle"] = False
        result["crypto_subtle_verify"] = False
    return result


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        path = _request_path(request.url)
        method = getattr(request, "method", "GET")
        method = str(getattr(method, "value", method)).upper()

        if path == "/health" and method == "GET":
            return _json_response(
                {
                    "ok": True,
                    "service": "poc-jwt-es256",
                    "runtime": _runtime_snapshot(),
                    "cache": _cache_snapshot(),
                    "issuer": EXPECTED_ISSUER,
                }
            )

        if path == "/verify" and method == "GET":
            authorization = request.headers.get("authorization")
            backend = WebCryptoBackend()
            started = time.perf_counter()
            try:
                identity = await verify_authorization(
                    authorization,
                    jwks_cache=_CACHE,
                    crypto=backend,
                    expected_issuer=EXPECTED_ISSUER,
                    expected_audience=EXPECTED_AUDIENCE,
                )
            except JWTValidationError as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return _json_response(
                    {
                        "ok": False,
                        "error": exc.code,
                        "verify_ms": round(elapsed_ms, 3),
                        "crypto": {
                            "import_ms": round(backend.last_import_ms, 3),
                            "verify_ms": round(backend.last_verify_ms, 3),
                        },
                        "cache": _cache_snapshot(),
                    },
                    status=401,
                )
            except Exception:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return _json_response(
                    {
                        "ok": False,
                        "error": "internal_error",
                        "verify_ms": round(elapsed_ms, 3),
                        "cache": _cache_snapshot(),
                    },
                    status=500,
                )

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return _json_response(
                {
                    "ok": True,
                    "subject": identity.subject,
                    "kid": identity.kid,
                    "alg": identity.header.get("alg"),
                    "claims": {
                        "iss": identity.claims.get("iss"),
                        "aud": identity.claims.get("aud"),
                        "role": identity.claims.get("role"),
                        "session_id": identity.claims.get("session_id"),
                        "exp": identity.claims.get("exp"),
                    },
                    "verify_ms": round(elapsed_ms, 3),
                    "crypto": {
                        "import_ms": round(backend.last_import_ms, 3),
                        "verify_ms": round(backend.last_verify_ms, 3),
                    },
                    "cache": _cache_snapshot(),
                }
            )

        if path == "/_poc/bench" and method == "GET":
            authorization = request.headers.get("authorization")
            backend = WebCryptoBackend()
            iterations = 100
            started = time.perf_counter()
            try:
                for _ in range(iterations):
                    await verify_authorization(
                        authorization,
                        jwks_cache=_CACHE,
                        crypto=backend,
                        expected_issuer=EXPECTED_ISSUER,
                        expected_audience=EXPECTED_AUDIENCE,
                    )
            except JWTValidationError as exc:
                return _json_response(
                    {"ok": False, "error": exc.code},
                    status=401,
                )
            except Exception:
                return _json_response(
                    {"ok": False, "error": "internal_error"},
                    status=500,
                )
            total_ms = (time.perf_counter() - started) * 1000.0
            return _json_response(
                {
                    "ok": True,
                    "iterations": iterations,
                    "total_ms": round(total_ms, 3),
                    "per_iteration_ms": round(total_ms / iterations, 3),
                    "crypto": {
                        "last_import_ms": round(backend.last_import_ms, 3),
                        "last_verify_ms": round(backend.last_verify_ms, 3),
                    },
                    "cache": _cache_snapshot(),
                }
            )

        if path.startswith("/_poc/jwks/") and method == "POST":
            global _ACTIVE_VARIANT
            variant = path.rsplit("/", 1)[-1]
            if variant not in _JWKS_BY_VARIANT:
                return _json_response(
                    {"ok": False, "error": "unknown_variant"},
                    status=400,
                )
            _ACTIVE_VARIANT = variant
            return _json_response({"ok": True, "cache": _cache_snapshot()})

        if path == "/_poc/cache/invalidate" and method == "POST":
            _CACHE.invalidate()
            return _json_response({"ok": True, "cache": _cache_snapshot()})

        if path == "/_poc/cache" and method == "GET":
            return _json_response({"ok": True, "cache": _cache_snapshot()})

        return _json_response({"ok": False, "error": "not_found"}, status=404)
