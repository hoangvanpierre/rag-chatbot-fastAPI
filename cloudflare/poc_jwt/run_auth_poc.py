"""Interactive local-only POC-2B controller.

Run from a real terminal so ``getpass`` can read the password without echo:

    python poc_jwt/run_auth_poc.py

The controller starts a local Worker, performs readiness checks, creates one
test account, waits for email confirmation if required, verifies the real JWT,
tests wrong-password rejection, rotates the refresh token, requests recovery,
logs out, and writes only a sanitized report.

It never writes the password, publishable key, access token, refresh token,
confirmation token, or full Auth response body to disk or logs.
"""

from __future__ import annotations

import argparse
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

POC_DIR = Path(__file__).resolve().parent
TMP_DIR = POC_DIR / "tmp"
RUNTIME_DIR = Path(tempfile.gettempdir()) / "poc_jwt_auth_runtime"
MARKER = RUNTIME_DIR / "auth-signup-attempted.json"
LEGACY_MARKER = TMP_DIR / "auth-signup-attempted.json"
REPORT = TMP_DIR / "auth-runtime-report.json"
BASE = "http://127.0.0.1:8810"
CONFIG = "wrangler.poc-auth.jsonc"


class PocError(RuntimeError):
    pass


def _decode_local_response(
    status: int,
    raw: bytes,
    content_type: str | None,
) -> dict[str, Any]:
    """Decode a local Worker response without ever retaining/logging its body."""
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {
            "ok": False,
            "error": "non_json_response",
            "http_status": status,
            "content_type": content_type,
            "body_bytes": len(raw),
        }
    if not isinstance(decoded, dict):
        return {
            "ok": False,
            "error": "non_object_response",
            "http_status": status,
            "content_type": content_type,
            "body_bytes": len(raw),
        }
    return decoded


def _request(
    method: str,
    path: str,
    *,
    apikey: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = None
    headers = {"apikey": apikey, "accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["content-type"] = "application/json"
    request = urllib.request.Request(
        BASE + path,
        data=data,
        headers=headers,
        method=method,
    )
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
        raise PocError(f"local request failed: {type(exc).__name__}") from exc
    return status, _decode_local_response(status, raw, content_type)


def _print_stage(name: str, data: dict[str, Any], keys: tuple[str, ...]) -> None:
    print(f"\n[{name}]")
    for key in keys:
        if key in data:
            print(f"  {key}: {data[key]}")


def _start_worker():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if not (POC_DIR / "workers_http.py").exists():
        raise PocError("poc_jwt/workers_http.py link is missing")
    if not (POC_DIR / "python_modules").exists():
        raise PocError("poc_jwt/python_modules link is missing")

    # Keep Wrangler's own logs outside the watched project tree. Writing them
    # under poc_jwt/tmp triggers a dev-server rebuild and can race requests.
    out = RUNTIME_DIR / "auth-worker.out.log"
    err = RUNTIME_DIR / "auth-worker.err.log"
    out_handle = out.open("w", encoding="utf-8")
    err_handle = err.open("w", encoding="utf-8")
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
            "8810",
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
            raise PocError("local Worker exited during startup; see tmp/auth-worker.*.log")
        try:
            with urllib.request.urlopen(BASE + "/poc/health", timeout=2) as response:
                if response.status == 200:
                    return process
        except Exception:
            time.sleep(1)
    raise PocError("local Worker did not become ready within 120 seconds")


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
        raise PocError("publishable key must start with sb_publishable_")
    return key


def _read_email() -> str:
    email = input("Test account email: ").strip()
    local, _, domain = email.partition("@")
    if (
        len(email) > 254
        or email.count("@") != 1
        or not local
        or "." not in domain
        or domain.startswith(".")
        or domain.endswith(".")
    ):
        raise PocError("a valid test account email is required")
    return email


def _read_password(*, confirm: bool = True) -> str:
    first = getpass.getpass("Test account password (not echoed): ")
    if not first:
        raise PocError("password must not be empty")
    if confirm:
        second = getpass.getpass("Confirm password: ")
        if first != second:
            raise PocError("passwords did not match")
    return first


def signup_allowed(*, resume_existing: bool, marker_exists: bool) -> bool:
    """Resume mode never signs up; otherwise a prior attempt blocks retry."""
    return not resume_existing and not marker_exists


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local-only Supabase Auth POC")
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Skip signup entirely and log in to the existing test account.",
    )
    return parser.parse_args()


def _sanitize(data: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "ok",
        "stop",
        "reason",
        "status",
        "http_status",
        "content_type",
        "accepted",
        "denied",
        "error",
        "kind",
        "confirmation_required",
        "session_present",
        "user_created",
        "email_exists",
        "ambiguous_identities",
        "identities_count",
        "login_status",
        "login_ok",
        "expires_in",
        "session_stored",
        "refresh_rotated",
        "access_changed",
        "session_updated",
        "cleared_local_session",
        "tokens_present",
        "body_bytes",
        "elapsed_ms",
        "verified",
        "alg",
        "kid",
        "claim_names",
        "claims",
        "subject_valid_uuid",
        "jwks_status",
        "jwks_ms",
        "verify_ms",
        "crypto_import_ms",
        "crypto_verify_ms",
        "current_user",
        "verification",
        "runtime",
        "ready",
        "resume_mode",
        "signup_skipped",
        "publishable_key_format",
        "auth_health",
        "jwks_keys_count",
        "jwks_keys",
        "verifier",
        "limitation",
        "note",
    }
    return {key: value for key, value in data.items() if key in allowed}


def main() -> int:
    args = _parse_args()
    resume_existing = args.resume_existing
    marker_exists = MARKER.exists() or LEGACY_MARKER.exists()

    if not resume_existing and marker_exists:
        print(
            "STOP: a signup attempt was already recorded in "
            f"{MARKER.name}. Refusing to create another account."
        )
        return 2
    if resume_existing:
        print("Resume mode: signup will be skipped entirely.")

    api_key = _read_key()
    email = _read_email()
    password = _read_password(confirm=not resume_existing)
    process = None
    report: dict[str, Any] = {
        "mode": "resume_existing" if resume_existing else "signup",
        "resume_existing": resume_existing,
        "signup_skipped": resume_existing,
        "stages": {},
        "account_created": None if resume_existing else False,
        "confirmation_required": None,
    }

    try:
        print("Starting local-only Worker...")
        process = _start_worker()
        status, health = _request("GET", "/poc/health", apikey=api_key)
        if status != 200:
            raise PocError("POC Worker health check failed")
        report["runtime"] = health.get("runtime")
        _print_stage(
            "runtime",
            health,
            ("runtime", "signup_attempted", "session_active", "resume_mode"),
        )

        status, readiness = _request("GET", "/poc/readiness", apikey=api_key)
        report["stages"]["readiness"] = _sanitize(readiness)
        _print_stage(
            "readiness",
            readiness,
            (
                "ready",
                "auth_health",
                "jwks_status",
                "jwks_keys_count",
                "jwks_keys",
                "verifier",
                "runtime",
            ),
        )
        if status != 200 or readiness.get("ready") is not True:
            raise PocError("readiness checks failed; no account operation was attempted")

        if resume_existing:
            status, resume = _request(
                "POST",
                "/poc/resume",
                apikey=api_key,
            )
            report["stages"]["resume_mode"] = _sanitize(resume)
            _print_stage("resume_mode", resume, ("ok", "resume_mode", "error"))
            if status != 200 or resume.get("ok") is not True:
                raise PocError("Worker did not enter resume mode")
        else:
            if not signup_allowed(
                resume_existing=False,
                marker_exists=marker_exists,
            ):
                raise PocError("signup is not permitted; refusing to call /signup")

            # Marker is written before the single signup request. Any retry,
            # even after a network failure, is blocked by design.
            RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            MARKER.write_text(
                json.dumps(
                    {
                        "attempted_at": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        )
                    }
                ),
                "utf-8",
            )
            status, signup = _request(
                "POST",
                "/poc/signup",
                apikey=api_key,
                payload={"email": email, "password": password},
            )
            report["stages"]["signup"] = _sanitize(signup)
            report["account_created"] = bool(signup.get("user_created"))
            report["confirmation_required"] = signup.get("confirmation_required")
            _print_stage(
                "signup",
                signup,
                (
                    "stop",
                    "reason",
                    "status",
                    "http_status",
                    "content_type",
                    "body_bytes",
                    "user_created",
                    "confirmation_required",
                    "session_present",
                    "email_exists",
                    "ambiguous_identities",
                    "identities_count",
                    "error",
                ),
            )
            if status != 200 or signup.get("stop") is True:
                raise PocError("signup stopped; no login was attempted")

            if signup.get("confirmation_required") is True:
                print(
                    "\nCheck the inbox for the approved test email. Open the Supabase "
                    "confirmation email and click the link yourself. Then return here."
                )
                input("Press Enter after you have clicked the confirmation link... ")
            else:
                print("\nSignup reports that email confirmation is not required.")

        status, login = _request(
            "POST",
            "/poc/login",
            apikey=api_key,
            payload={"email": email, "password": password},
        )
        password = None
        report["stages"]["login"] = _sanitize(login)
        _print_stage(
            "login",
            login,
            (
                "stop",
                "login_status",
                "expires_in",
                "verification",
                "current_user",
                "session_stored",
                "error",
            ),
        )
        if status != 200 or login.get("stop") is True:
            raise PocError("password login or JWT verification failed; no retry attempted")

        status, wrong = _request(
            "POST",
            "/poc/wrong-password",
            apikey=api_key,
            payload={"email": email},
        )
        report["stages"]["wrong_password"] = _sanitize(wrong)
        _print_stage("wrong_password", wrong, ("status", "denied", "tokens_present", "error"))
        if wrong.get("denied") is not True:
            report["wrong_password_failure"] = True
            print("WARNING: wrong-password attempt was not denied as expected.")

        status, refresh = _request("POST", "/poc/refresh", apikey=api_key)
        report["stages"]["refresh"] = _sanitize(refresh)
        _print_stage(
            "refresh",
            refresh,
            (
                "stop",
                "status",
                "refresh_rotated",
                "access_changed",
                "session_updated",
                "verification",
                "error",
            ),
        )

        status, recover = _request(
            "POST",
            "/poc/recover",
            apikey=api_key,
            payload={"email": email},
        )
        report["stages"]["recover"] = _sanitize(recover)
        _print_stage("recover", recover, ("status", "accepted", "ok", "error", "limitation"))
        if recover.get("accepted") is not True:
            print("WARNING: recovery request was not accepted.")

        status, logout = _request("POST", "/poc/logout", apikey=api_key)
        report["stages"]["logout"] = _sanitize(logout)
        _print_stage(
            "logout",
            logout,
            ("status", "cleared_local_session", "ok", "error", "note"),
        )

        report["completed"] = True
    except PocError as exc:
        report["error"] = str(exc)
        print(f"\nSTOP: {exc}")
    except KeyboardInterrupt:
        report["error"] = "interrupted"
        print("\nInterrupted; no retry is performed.")
    finally:
        password = None
        _stop_worker(process)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), "utf-8")
    print(f"\nSanitized report written to {REPORT}")
    return 0 if report.get("completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
