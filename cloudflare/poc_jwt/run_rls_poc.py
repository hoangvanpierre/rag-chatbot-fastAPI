"""Interactive local-only POC-3 runner for Supabase PostgREST + RLS.

Run from a real terminal so getpass can read the two passwords without echo.
The SQL setup is manual and is never applied by this runner.

    python poc_jwt/run_rls_poc.py

Prerequisites:
1. Execute poc_jwt/poc_rls_setup.sql in the Supabase SQL Editor.
2. Both approved Auth users must already exist.
"""

from __future__ import annotations

import getpass
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from run_auth_poc import _decode_local_response

POC_DIR = Path(__file__).resolve().parent
TMP_DIR = POC_DIR / "tmp"
RUNTIME_DIR = Path(tempfile.gettempdir()) / "poc_jwt_rls_runtime"
REPORT = TMP_DIR / "rls-runtime-report.json"
SQL_FILE = POC_DIR / "poc_rls_setup.sql"
BASE = "http://127.0.0.1:8812"
CONFIG = "wrangler.poc-rls.jsonc"


class RunError(RuntimeError):
    pass


def _request(
    method: str,
    path: str,
    *,
    apikey: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    headers = {"apikey": apikey, "accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["content-type"] = "application/json"
    request = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.read()
            status = response.status
            content_type = response.headers.get("content-type")
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw = exc.read()
        content_type = exc.headers.get("content-type") if exc.headers else None
    except Exception as exc:
        raise RunError(f"local request failed: {type(exc).__name__}") from exc
    return status, _decode_local_response(status, raw, content_type)


def _start_worker():
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    if not SQL_FILE.exists():
        raise RunError("poc_rls_setup.sql is missing")
    out_handle = (RUNTIME_DIR / "rls-worker.out.log").open("w", encoding="utf-8")
    err_handle = (RUNTIME_DIR / "rls-worker.err.log").open("w", encoding="utf-8")
    npx = "npx.cmd" if os.name == "nt" else "npx"
    process = subprocess.Popen(
        [
            npx,
            "--yes",
            "wrangler",
            "dev",
            "--config",
            CONFIG,
            "--local",
            "--ip",
            "127.0.0.1",
            "--port",
            "8812",
            "--show-interactive-dev-session=false",
            "--log-level",
            "info",
        ],
        cwd=str(POC_DIR),
        stdout=out_handle,
        stderr=err_handle,
    )
    process._poc_log_handles = (out_handle, err_handle)

    deadline = time.time() + 120
    while time.time() < deadline:
        if process.poll() is not None:
            raise RunError("local Worker exited during startup; see temp runtime logs")
        try:
            with urllib.request.urlopen(BASE + "/poc/health", timeout=2) as response:
                if response.status == 200:
                    return process
        except Exception:
            time.sleep(1)
    raise RunError("local Worker did not become ready within 120 seconds")


def _stop_worker(process) -> None:
    if process is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
        else:
            process.terminate()
            process.wait(timeout=10)
    except Exception:
        pass
    for handle in getattr(process, "_poc_log_handles", ()):
        try:
            handle.close()
        except Exception:
            pass


def _read_key() -> str:
    key = os.environ.get("SUPABASE_PUBLISHABLE_KEY", "").strip()
    if not key:
        key = input("Supabase publishable key (sb_publishable_...): ").strip()
    if not key.startswith("sb_publishable_"):
        raise RunError("publishable key must start with sb_publishable_")
    return key


def _read_email(label: str) -> str:
    email = input(f"{label} email: ").strip()
    local, _, domain = email.partition("@")
    if (
        len(email) > 254
        or email.count("@") != 1
        or not local
        or "." not in domain
        or domain.startswith(".")
        or domain.endswith(".")
    ):
        raise RunError(f"{label} email is not valid")
    return email


def _read_password(label: str) -> str:
    password = getpass.getpass(f"{label} password (not echoed): ")
    if not password:
        raise RunError(f"{label} password must not be empty")
    return password


def main() -> int:
    print("POC-3 requires the manual SQL setup in:")
    print(f"  {SQL_FILE}")
    print("Do not continue unless it has been executed in the Supabase SQL Editor.\n")

    api_key = _read_key()
    email_a = _read_email("User A")
    email_b = _read_email("User B")
    if email_a.lower() == email_b.lower():
        raise RunError("User A and User B emails must be different")
    password_a = _read_password("User A")
    password_b = _read_password("User B")
    process = None
    report: dict[str, Any] = {
        "mode": "postgrest_rls",
        "sql_setup": SQL_FILE.name,
        "logins": {},
        "tests": None,
        "logout": None,
        "completed": False,
    }

    try:
        process = _start_worker()
        status, health = _request("GET", "/poc/health", apikey=api_key)
        report["runtime"] = health.get("runtime")
        print(f"Worker health: {status} table={health.get('table')}")
        if status != 200:
            raise RunError("Worker health check failed")

        status, login_a = _request(
            "POST",
            "/poc/login",
            apikey=api_key,
            payload={"slot": "a", "email": email_a, "password": password_a},
        )
        password_a = None
        report["logins"]["a"] = login_a
        print(f"User A login: status={status} ok={login_a.get('ok')} error={login_a.get('error')}")
        if status != 200 or login_a.get("ok") is not True:
            raise RunError("User A login failed; no PostgREST tests attempted")

        status, login_b = _request(
            "POST",
            "/poc/login",
            apikey=api_key,
            payload={"slot": "b", "email": email_b, "password": password_b},
        )
        password_b = None
        report["logins"]["b"] = login_b
        print(f"User B login: status={status} ok={login_b.get('ok')} error={login_b.get('error')}")
        if status != 200 or login_b.get("ok") is not True:
            raise RunError("User B login failed; no PostgREST tests attempted")

        status, tests = _request("POST", "/poc/run-tests", apikey=api_key)
        report["tests"] = tests
        report["completed"] = bool(tests.get("ok"))
        print(f"\nRLS tests: status={status} ok={tests.get('ok')} run_id={tests.get('run_id')}")
        for name, passed in (tests.get("checks") or {}).items():
            print(f"  {'PASS' if passed else 'FAIL'} {name}")
        for name, step in (tests.get("steps") or {}).items():
            print(
                f"  step {name}: status={step.get('status')} ok={step.get('ok')}"
            )
        if status != 200 or tests.get("ok") is not True:
            raise RunError("one or more RLS checks failed")

        print(f"\n{tests.get('note', '')}")
    except RunError as exc:
        report["error"] = str(exc)
        print(f"\nSTOP: {exc}")
    except KeyboardInterrupt:
        report["error"] = "interrupted"
        print("\nInterrupted.")
    finally:
        password_a = None
        password_b = None
        try:
            status, logout = _request("POST", "/poc/logout", apikey=api_key)
            report["logout"] = logout
            print(f"\nLogout: status={status} cleared={logout.get('sessions_cleared')}")
        except Exception as exc:
            report["logout"] = {"ok": False, "error": type(exc).__name__}
        _stop_worker(process)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), "utf-8")
    print(f"\nSanitized report written to {REPORT}")
    return 0 if report.get("completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
