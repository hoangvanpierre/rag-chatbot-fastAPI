"""Runtime test driver for the local ES256/JWKS POC.

Talks only to the locally running ``wrangler dev`` server. Never prints
complete tokens or private key material.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

POC_DIR = Path(__file__).resolve().parent
FIXTURES = json.loads((POC_DIR / "fixtures" / "generated.json").read_text("utf-8"))
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8799"
TOKENS = FIXTURES["tokens"]
CASES = FIXTURES["cases"]


def call(path: str, *, authorization: str | None = None, method: str = "GET"):
    request = urllib.request.Request(BASE + path, method=method)
    if authorization is not None:
        request.add_header("Authorization", authorization)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8")
            status = response.status
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        status = exc.code
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        payload = {"raw": body[:200]}
    return status, payload, elapsed_ms


def bearer(token: str) -> str:
    return f"Bearer {token}"


def record(results, name, status, payload, expected_status, expected_error=None):
    actual_error = payload.get("error")
    passed = status == expected_status and (
        expected_error is None or actual_error == expected_error
    )
    results.append(
        {
            "case": name,
            "status": status,
            "error": actual_error,
            "expected_status": expected_status,
            "expected_error": expected_error,
            "passed": passed,
            "verify_ms": payload.get("verify_ms"),
            "import_ms": (payload.get("crypto") or {}).get("import_ms"),
            "crypto_verify_ms": (payload.get("crypto") or {}).get("verify_ms"),
            "refresh_count": (payload.get("cache") or {}).get("refresh_count"),
        }
    )
    print(
        f"{'PASS' if passed else 'FAIL'} {name:24s} "
        f"status={status} error={actual_error or '-'} "
        f"verify_ms={payload.get('verify_ms')}"
    )


def main() -> int:
    results: list[dict] = []

    status, health, _ = call("/health")
    print("health", json.dumps(health.get("runtime"), sort_keys=True))
    if status != 200 or not health.get("runtime", {}).get("crypto_subtle_verify"):
        print("BLOCKER: crypto.subtle.verify is not available")
        return 1

    # Authorization header handling.
    status, payload, _ = call("/verify")
    record(results, "missing_authorization", status, payload, 401, "missing_token")
    status, payload, _ = call("/verify", authorization="Basic abc")
    record(results, "basic_scheme", status, payload, 401, "invalid_scheme")
    status, payload, _ = call("/verify", authorization="Bearer")
    record(
        results,
        "bearer_without_token",
        status,
        payload,
        401,
        "invalid_authorization",
    )
    status, payload, _ = call("/verify", authorization="Bearer a b")
    record(
        results,
        "bearer_extra_part",
        status,
        payload,
        401,
        "invalid_authorization",
    )

    # Fixture matrix (skip the two rotation cases, handled below).
    for name, expected in CASES.items():
        if name in {"rotated", "unknown_kid"}:
            continue
        expected_status = 200 if expected == "ok" else 401
        expected_error = None if expected == "ok" else expected
        status, payload, _ = call("/verify", authorization=bearer(TOKENS[name]))
        record(results, name, status, payload, expected_status, expected_error)

    # Cache hit: a second valid request must not refresh JWKS.
    _, first, _ = call("/verify", authorization=bearer(TOKENS["valid"]))
    _, second, _ = call("/verify", authorization=bearer(TOKENS["valid"]))
    cache_pass = (
        first.get("cache", {}).get("refresh_count")
        == second.get("cache", {}).get("refresh_count")
        and second.get("cache", {}).get("loaded") is True
    )
    results.append({"case": "cache_hit_no_refresh", "passed": cache_pass})
    print(f"{'PASS' if cache_pass else 'FAIL'} cache_hit_no_refresh")

    # Unknown kid triggers exactly one refresh and then fails closed.
    before = call("/verify", authorization=bearer(TOKENS["valid"]))[1]
    before_refreshes = (before.get("cache") or {}).get("refresh_count", 0)
    status, payload, _ = call(
        "/verify", authorization=bearer(TOKENS["unknown_kid"])
    )
    after_refreshes = (payload.get("cache") or {}).get("refresh_count", 0)
    record(results, "unknown_kid", status, payload, 401, "unknown_kid")
    one_refresh = after_refreshes == before_refreshes + 1
    results.append({"case": "unknown_kid_one_refresh", "passed": one_refresh})
    print(
        f"{'PASS' if one_refresh else 'FAIL'} unknown_kid_one_refresh "
        f"({before_refreshes} -> {after_refreshes})"
    )

    # Rotation: switch the synthetic JWKS to v2, then accept the v2 token.
    status, _, _ = call("/_poc/jwks/v2", method="POST")
    if status != 200:
        print("FAIL could not switch synthetic JWKS to v2")
        return 1
    status, payload, _ = call(
        "/verify", authorization=bearer(TOKENS["rotated"])
    )
    record(results, "rotated_after_refresh", status, payload, 200, None)

    # Switch back and confirm the old key is accepted after a refresh.
    status, _, _ = call("/_poc/jwks/v1", method="POST")
    if status != 200:
        print("FAIL could not switch synthetic JWKS back to v1")
        return 1
    status, payload, _ = call("/verify", authorization=bearer(TOKENS["valid"]))
    record(results, "old_key_after_switch_back", status, payload, 200, None)

    # Warm latency samples. Each sample imports the key again; no CryptoKey
    # cache exists in this POC.
    samples = []
    for _ in range(20):
        status, payload, _ = call("/verify", authorization=bearer(TOKENS["valid"]))
        if status != 200:
            print("FAIL latency sample did not verify")
            return 1
        samples.append(
            {
                "verify_ms": float(payload["verify_ms"]),
                "import_ms": float(payload["crypto"]["import_ms"]),
                "crypto_verify_ms": float(payload["crypto"]["verify_ms"]),
            }
        )

    def summary(key):
        values = sorted(sample[key] for sample in samples)
        return {
            "min": round(values[0], 3),
            "median": round(statistics.median(values), 3),
            "p95": round(values[max(0, int(len(values) * 0.95) - 1)], 3),
            "max": round(values[-1], 3),
        }

    latency = {key: summary(key) for key in samples[0]}

    status, bench, _ = call("/_poc/bench", authorization=bearer(TOKENS["valid"]))
    if status != 200:
        print("FAIL benchmark endpoint did not verify")
        return 1
    print(
        "benchmark 100 iterations",
        json.dumps(
            {
                "total_ms": bench.get("total_ms"),
                "per_iteration_ms": bench.get("per_iteration_ms"),
            },
            sort_keys=True,
        ),
    )

    passed = sum(1 for item in results if item.get("passed"))
    report = {
        "generated_at": FIXTURES["generated_at"],
        "runtime": health["runtime"],
        "issuer": health["issuer"],
        "total_cases": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
        "latency_20_warm_samples": latency,
        "benchmark_100_iterations": bench,
        "note": "Local workerd latency is not production CPU time.",
    }
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else POC_DIR / "tmp" / "runtime-report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), "utf-8")
    print(f"\n{passed}/{len(results)} checks passed")
    print("latency", json.dumps(latency, sort_keys=True))
    print(f"report {out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
