"""Local-only POC-3 Worker: Supabase PostgREST + RLS isolation tests.

The Worker logs in the two approved users through Supabase Auth, keeps their
access tokens in memory, and performs synthetic PostgREST operations. Only
sanitized statuses/booleans are returned. Never deploy this entrypoint.
"""

from __future__ import annotations

import json
import sys
import uuid
from typing import Any

import httpx
from workers import Response, WorkerEntrypoint

from auth_client import AuthClient, AuthTransportError
from postgrest_client import PostgRESTClient, PostgRESTTransportError, RestResponse
from workers_http import WorkersFetchTransport

PROJECT_URL = "https://voiahqmqyexpymotzrdl.supabase.co"
TABLE = "poc_rls_items"
TIMEOUT_SECONDS = 15.0
MAX_JSON_BODY = 4096
SLOTS = ("a", "b")

_SESSIONS: dict[str, dict[str, Any]] = {}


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


def _clients(apikey: str) -> tuple[AuthClient, PostgRESTClient, httpx.AsyncClient]:
    http_client = httpx.AsyncClient(
        transport=WorkersFetchTransport(),
        timeout=httpx.Timeout(TIMEOUT_SECONDS),
    )
    auth = AuthClient(
        base_url=f"{PROJECT_URL}/auth/v1",
        apikey=apikey,
        http_client=http_client,
    )
    rest = PostgRESTClient(
        base_url=PROJECT_URL,
        apikey=apikey,
        http_client=http_client,
    )
    return auth, rest, http_client


def _user_object(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    user = payload.get("user")
    if isinstance(user, dict):
        return user
    if isinstance(payload.get("id"), str):
        return payload
    return None


def _first_row(response: RestResponse) -> dict[str, Any] | None:
    rows = response.rows
    return rows[0] if rows else None


def _safe(response: RestResponse) -> dict[str, Any]:
    return {
        "status": response.status,
        "ok": response.ok,
        "error": response.error,
        "content_range": response.content_range,
        "body_bytes": response.body_bytes,
        "elapsed_ms": round(response.elapsed_ms, 3),
    }


async def _login(apikey: str, slot: str, email: str, password: str) -> dict[str, Any]:
    if slot not in SLOTS or not _valid_email(email):
        return {"ok": False, "error": "slot_or_email_invalid"}
    other_slot = "b" if slot == "a" else "a"
    other = _SESSIONS.get(other_slot)
    if other and other.get("email", "").lower() == email.lower():
        return {"ok": False, "error": "distinct_emails_required"}
    auth, _, http_client = _clients(apikey)
    try:
        response = await auth.login(email, password)
        if not response.ok:
            return {
                "ok": False,
                "slot": slot,
                "status": response.status,
                "error": response.error_code,
                "body_bytes": response.body_bytes,
            }
        payload = response.payload if isinstance(response.payload, dict) else {}
        access = payload.get("access_token")
        refresh = payload.get("refresh_token")
        if not isinstance(access, str) or not isinstance(refresh, str):
            return {"ok": False, "slot": slot, "error": "missing_tokens"}
        user_response = await auth.get_user(access)
    finally:
        await http_client.aclose()

    user = _user_object(user_response.payload)
    user_id = user.get("id") if user else None
    if not user_response.ok or not isinstance(user_id, str):
        return {
            "ok": False,
            "slot": slot,
            "error": "user_lookup_failed",
            "user_status": user_response.status,
        }

    _SESSIONS[slot] = {
        "access_token": access,
        "refresh_token": refresh,
        "user_id": user_id,
        "email": email,
    }
    return {
        "ok": True,
        "slot": slot,
        "user_status": user_response.status,
        "user_id_present": True,
    }


async def _run_tests(apikey: str) -> dict[str, Any]:
    a = _SESSIONS.get("a")
    b = _SESSIONS.get("b")
    if not a or not b:
        return {"ok": False, "error": "both_users_must_login"}

    run_id = str(uuid.uuid4())
    a_id = a["user_id"]
    b_id = b["user_id"]
    a_token = a["access_token"]
    b_token = b["access_token"]
    a_label = f"a-{run_id}"
    b_label = f"b-{run_id}"
    forged_label = f"forged-{run_id}"

    _, rest, http_client = _clients(apikey)
    steps: dict[str, Any] = {}
    try:
        a_insert = await rest.insert(
            TABLE,
            access_token=a_token,
            row={"owner_id": a_id, "run_id": run_id, "label": a_label},
        )
        a_row = _first_row(a_insert)
        steps["a_insert_own"] = {**_safe(a_insert), "row_created": a_row is not None}
        if not a_insert.ok or not a_row:
            return {"ok": False, "stage": "a_insert_own", "steps": steps, "run_id": run_id}

        b_insert = await rest.insert(
            TABLE,
            access_token=b_token,
            row={"owner_id": b_id, "run_id": run_id, "label": b_label},
        )
        b_row = _first_row(b_insert)
        steps["b_insert_own"] = {**_safe(b_insert), "row_created": b_row is not None}
        if not b_insert.ok or not b_row:
            return {"ok": False, "stage": "b_insert_own", "steps": steps, "run_id": run_id}

        a_id_value = a_row.get("id")
        b_id_value = b_row.get("id")
        if not isinstance(a_id_value, str) or not isinstance(b_id_value, str):
            return {"ok": False, "stage": "missing_row_ids", "steps": steps, "run_id": run_id}

        a_own = await rest.select(
            TABLE,
            access_token=a_token,
            columns="id,label,run_id",
            filters={"id": f"eq.{a_id_value}"},
        )
        steps["a_read_own"] = {
            **_safe(a_own),
            "rows": len(a_own.rows),
            "own_row_visible": len(a_own.rows) == 1,
        }

        b_own = await rest.select(
            TABLE,
            access_token=b_token,
            columns="id,label,run_id",
            filters={"id": f"eq.{b_id_value}"},
        )
        steps["b_read_own"] = {
            **_safe(b_own),
            "rows": len(b_own.rows),
            "own_row_visible": len(b_own.rows) == 1,
        }

        a_cross = await rest.select(
            TABLE,
            access_token=a_token,
            columns="id,label,run_id",
            filters={"id": f"eq.{b_id_value}"},
        )
        steps["a_cross_select_b"] = {
            **_safe(a_cross),
            "rows": len(a_cross.rows),
            "hidden": len(a_cross.rows) == 0,
        }

        b_cross = await rest.select(
            TABLE,
            access_token=b_token,
            columns="id,label,run_id",
            filters={"id": f"eq.{a_id_value}"},
        )
        steps["b_cross_select_a"] = {
            **_safe(b_cross),
            "rows": len(b_cross.rows),
            "hidden": len(b_cross.rows) == 0,
        }

        a_update_b = await rest.update(
            TABLE,
            access_token=a_token,
            filters={"id": f"eq.{b_id_value}"},
            changes={"label": f"{b_label}-cross-update"},
        )
        b_after_update = await rest.select(
            TABLE,
            access_token=b_token,
            columns="id,label,run_id",
            filters={"id": f"eq.{b_id_value}"},
        )
        b_after_label = _first_row(b_after_update)
        steps["a_cross_update_b"] = {
            **_safe(a_update_b),
            "changed": bool(
                b_after_label and b_after_label.get("label") != b_label
            ),
            "b_row_still_visible": b_after_label is not None,
        }

        a_delete_b = await rest.delete(
            TABLE,
            access_token=a_token,
            filters={"id": f"eq.{b_id_value}"},
        )
        b_after_delete = await rest.select(
            TABLE,
            access_token=b_token,
            columns="id,label,run_id",
            filters={"id": f"eq.{b_id_value}"},
        )
        steps["a_cross_delete_b"] = {
            **_safe(a_delete_b),
            "b_row_exists": _first_row(b_after_delete) is not None,
        }

        forged_insert = await rest.insert(
            TABLE,
            access_token=a_token,
            row={"owner_id": b_id, "run_id": run_id, "label": forged_label},
        )
        forged_check = await rest.select(
            TABLE,
            access_token=b_token,
            columns="id,label,run_id",
            filters={"run_id": f"eq.{run_id}", "label": f"eq.{forged_label}"},
        )
        steps["forged_insert_owner_b"] = {
            **_safe(forged_insert),
            "rejected": not forged_insert.ok,
            "forged_row_visible_to_b": len(forged_check.rows) > 0,
        }
    finally:
        await http_client.aclose()

    checks = {
        "a_insert_own": steps.get("a_insert_own", {}).get("row_created") is True,
        "b_insert_own": steps.get("b_insert_own", {}).get("row_created") is True,
        "a_read_own": steps.get("a_read_own", {}).get("own_row_visible") is True,
        "b_read_own": steps.get("b_read_own", {}).get("own_row_visible") is True,
        "a_cannot_select_b": steps.get("a_cross_select_b", {}).get("hidden") is True,
        "b_cannot_select_a": steps.get("b_cross_select_a", {}).get("hidden") is True,
        "a_cannot_update_b": steps.get("a_cross_update_b", {}).get("changed") is False,
        "a_cannot_delete_b": steps.get("a_cross_delete_b", {}).get("b_row_exists") is True,
        "forged_owner_insert_rejected": (
            steps.get("forged_insert_owner_b", {}).get("rejected") is True
            and steps.get("forged_insert_owner_b", {}).get("forged_row_visible_to_b") is False
        ),
    }
    return {
        "ok": all(checks.values()),
        "run_id": run_id,
        "checks": checks,
        "steps": steps,
        "note": "Synthetic rows were intentionally left in place; no existing data was deleted.",
    }


async def _logout(apikey: str) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for slot in ("a", "b"):
        session = _SESSIONS.get(slot)
        if not session:
            continue
        auth, _, http_client = _clients(apikey)
        try:
            response = await auth.logout(session["access_token"])
        finally:
            await http_client.aclose()
        results[slot] = {
            "status": response.status,
            "ok": response.ok,
            "error": response.error_code,
        }
    _SESSIONS.clear()
    return {"ok": True, "sessions_cleared": True, "results": results}


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        without_scheme = request.url.split("://", 1)[-1]
        slash = without_scheme.find("/")
        path = "/" if slash == -1 else without_scheme[slash:].split("?", 1)[0]
        method = str(getattr(request, "method", "GET")).upper()

        if path == "/poc/health" and method == "GET":
            return _json_response(
                {
                    "ok": True,
                    "service": "poc-supabase-rls",
                    "runtime": _runtime_snapshot(),
                    "sessions_active": {
                        slot: slot in _SESSIONS for slot in ("a", "b")
                    },
                    "table": TABLE,
                }
            )

        apikey = _apikey(request)
        if apikey is None:
            return _json_response(
                {"ok": False, "error": "missing_or_invalid_publishable_key"},
                status=400,
            )

        try:
            if path == "/poc/login" and method == "POST":
                body = await _read_json(request)
                if not body or not isinstance(body.get("password"), str):
                    return _json_response({"ok": False, "error": "missing_fields"}, status=400)
                slot = body.get("slot")
                email = body.get("email")
                if slot not in SLOTS or not _valid_email(email):
                    return _json_response(
                        {"ok": False, "error": "slot_or_email_invalid"},
                        status=400,
                    )
                return _json_response(await _login(apikey, slot, email, body["password"]))

            if path == "/poc/run-tests" and method == "POST":
                return _json_response(await _run_tests(apikey))

            if path == "/poc/logout" and method == "POST":
                return _json_response(await _logout(apikey))
        except AuthTransportError as exc:
            return _json_response(
                {"ok": False, "error": "auth_transport_error", "kind": exc.kind},
                status=502,
            )
        except PostgRESTTransportError as exc:
            return _json_response(
                {"ok": False, "error": "postgrest_transport_error", "kind": exc.kind},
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
