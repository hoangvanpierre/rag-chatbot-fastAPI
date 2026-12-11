"""Real Cloudflare Web Crypto backend for the local JWT POC.

The JavaScript import is intentionally lazy so this module can be imported by
CPython tests while the actual cryptographic verification only runs inside the
Workers Pyodide runtime.
"""

from __future__ import annotations

import json
import time
from typing import Any, Mapping


class WebCryptoBackend:
    """ES256 verification using the Workers global ``crypto.subtle``."""

    def __init__(self) -> None:
        self.last_import_ms = 0.0
        self.last_verify_ms = 0.0

    async def verify_es256(
        self,
        jwk: Mapping[str, Any],
        signing_input: bytes,
        signature: bytes,
    ) -> bool:
        # Imported here so CPython unit tests never touch Pyodide globals.
        from js import JSON, Uint8Array, crypto  # type: ignore[import-not-found]
        from pyodide.ffi import to_js  # type: ignore[import-not-found]

        # A Python dict becomes a JS Map through implicit conversion, which
        # WebCrypto rejects. JSON.parse creates a plain JS object instead.
        jwk_object = JSON.parse(json.dumps(dict(jwk), separators=(",", ":")))
        algorithm = JSON.parse('{"name":"ECDSA","namedCurve":"P-256"}')
        verify_algorithm = JSON.parse('{"name":"ECDSA","hash":"SHA-256"}')

        data = Uint8Array.new(to_js(signing_input))
        raw_signature = Uint8Array.new(to_js(signature))

        import_started = time.perf_counter()
        key = await crypto.subtle.importKey(
            "jwk",
            jwk_object,
            algorithm,
            False,
            to_js(["verify"]),
        )
        self.last_import_ms = (time.perf_counter() - import_started) * 1000.0

        verify_started = time.perf_counter()
        result = await crypto.subtle.verify(
            verify_algorithm,
            key,
            raw_signature,
            data,
        )
        self.last_verify_ms = (time.perf_counter() - verify_started) * 1000.0
        return bool(result)
