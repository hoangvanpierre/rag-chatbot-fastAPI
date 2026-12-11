"""Runtime driver for POC-2A: real Supabase JWKS through WorkersFetchTransport.

Only talks to the locally running POC Worker, which itself performs only the
two permitted read-only GET requests. No tokens or key coordinates are printed.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8800"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "tmp" / "supabase-runtime-report.json"


def call(path: str):
    request = urllib.request.Request(BASE + path, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body[:200]}


def main() -> int:
    checks: list[dict] = []

    def check(name: str, passed: bool, detail=None) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        print(f"{'PASS' if passed else 'FAIL'} {name}")

    status, health = call("/health")
    runtime = (health.get("runtime") or {}) if isinstance(health, dict) else {}
    check("health_200", status == 200)
    check("crypto_subtle_verify", runtime.get("crypto_subtle_verify") is True, runtime)
    print("runtime", json.dumps(runtime, sort_keys=True))

    status, jwks = call("/jwks")
    check("jwks_http_200", status == 200 and jwks.get("status") == 200)
    check("jwks_content_type_json", "application/json" in (jwks.get("content_type") or ""))
    check("jwks_is_json_object", jwks.get("json_object") is True)
    check("jwks_keys_non_empty", jwks.get("keys_count", 0) >= 1, jwks.get("keys_count"))
    check("jwks_https", (jwks.get("transport") or {}).get("https") is True)
    check(
        "jwks_status_preserved",
        (jwks.get("transport") or {}).get("status_preserved") is True,
    )
    check(
        "jwks_body_delivered",
        (jwks.get("transport") or {}).get("body_delivered_to_httpx") is True,
    )
    check(
        "jwks_content_type_preserved",
        (jwks.get("transport") or {}).get("content_type_preserved") is True,
    )

    metadata = jwks.get("keys_metadata") or []
    usable_metadata = [
        key
        for key in metadata
        if key.get("kty") == "EC"
        and key.get("crv") == "P-256"
        and key.get("alg") == "ES256"
        and key.get("kid")
    ]
    check("es256_p256_key_present", bool(usable_metadata), usable_metadata)
    check(
        "key_has_verify_ops",
        bool(usable_metadata)
        and all("verify" in (key.get("key_ops") or []) for key in usable_metadata),
    )
    check(
        "no_coordinates_exposed",
        all(not any(field in key for field in ("x", "y", "n", "e")) for key in metadata),
    )

    headers = jwks.get("headers") or {}
    cache_control = headers.get("cache-control") or ""
    check("cache_control_max_age_600", "max-age=600" in cache_control, cache_control)
    check(
        "content_length_header_matches_body",
        headers.get("content-length") == str(jwks.get("body_bytes")),
        {"header": headers.get("content-length"), "body_bytes": jwks.get("body_bytes")},
    )

    verifier = jwks.get("verifier") or {}
    check("poc1_verifier_compatible", verifier.get("compatible") is True, verifier)
    check(
        "poc1_verifier_selected_key",
        verifier.get("usable_key_count", 0) >= 1,
        verifier.get("usable_kids"),
    )

    status, auth_health = call("/auth-health")
    check(
        "auth_health_reachable",
        status == 200
        and auth_health.get("status") in {200, 401, 403}
        and (auth_health.get("body_bytes") or 0) > 0,
        {
            "upstream_status": auth_health.get("status"),
            "json": auth_health.get("json"),
        },
    )

    status, transport = call("/transport")
    normal = transport.get("normal_request") or {}
    size_limit = transport.get("response_size_limit") or {}
    timeout = transport.get("timeout_mapping") or {}
    redirect = transport.get("redirect_policy") or {}
    check("transport_endpoint_200", status == 200)
    check("transport_normal_status", normal.get("status") == 200)
    check("transport_normal_body", (normal.get("body_bytes") or 0) > 0)
    check("transport_size_limit", size_limit.get("raised") is True, size_limit)
    check("transport_timeout_mapped", timeout.get("mapped") is True, timeout)
    check("transport_redirect_error", redirect.get("value") == "error", redirect)
    check(
        "transport_redirect_flag_required",
        redirect.get("runtime_flag") == "fetch_redirect_error",
        redirect,
    )

    passed = sum(1 for item in checks if item["passed"])
    report = {
        "base": BASE,
        "runtime": runtime,
        "checks": checks,
        "passed": passed,
        "failed": len(checks) - passed,
        "jwks": jwks,
        "auth_health": auth_health,
        "transport": transport,
        "note": "No real Supabase JWT was verified; only JWKS structure/key selection.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), "utf-8")
    print(f"\n{passed}/{len(checks)} checks passed")
    print("jwks metadata", json.dumps(metadata, sort_keys=True))
    print("jwks headers", json.dumps(headers, sort_keys=True))
    print("auth health", json.dumps(auth_health.get("json"), sort_keys=True))
    print("report", OUT)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
