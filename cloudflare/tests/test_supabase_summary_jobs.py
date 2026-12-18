"""Tests offline cho adapter Supabase summary jobs."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from supabase_documents import DocumentRecord  # noqa: E402
from supabase_summary_jobs import (  # noqa: E402
    SummaryJob,
    SummaryJobsBackendAuthError,
    SummaryJobsClient,
    SummaryJobsConfigError,
    SummaryJobsConflictError,
    SummaryJobsError,
    SummaryJobsForbiddenError,
    SummaryJobsUnauthorizedError,
    SummaryJobsUnavailableError,
    SummaryJobsValidationError,
    SupabaseSummaryJobsConfig,
    validate_error_code,
    validate_job_id,
    validate_progress,
    validate_secret_key,
    validate_status,
)

BASE = "https://project.supabase.co"
PURCHASE_KEY = "sb_publishable_test_public_key_1234567890"
SECRET_KEY = "sb_secret_test_secret_key_1234567890"
USER_TOKEN = "synthetic-user-access-token"
OTHER_USER_TOKEN = "synthetic-other-user-token"
OWNER = "0f8fad5b-d9cb-469f-a165-70867728950e"
OTHER_OWNER = "8a7b6c5d-4e3f-4a2b-9c1d-0e1f2a3b4c5d"
DOC_ID = "11111111-1111-4111-8111-111111111111"
OTHER_DOC_ID = "22222222-2222-4222-8222-222222222222"
JOB_ID = "33333333-3333-4333-8333-333333333333"
CREATED_AT = "2026-12-18T00:00:00+00:00"
UPDATED_AT = "2026-12-18T00:05:00+00:00"
STARTED_AT = "2026-12-18T00:01:00+00:00"
COMPLETED_AT = "2026-12-18T00:04:00+00:00"
JOBS_PATH = "/rest/v1/rag_summary_jobs"
DOCUMENTS_PATH = "/rest/v1/rag_documents"


def make_config() -> SupabaseSummaryJobsConfig:
    return SupabaseSummaryJobsConfig(
        project_url=BASE,
        publishable_key=PURCHASE_KEY,
        secret_key=SECRET_KEY,
    )


def job_row(**overrides: Any) -> dict[str, Any]:
    row = {
        "job_id": JOB_ID,
        "owner_id": OWNER,
        "document_id": DOC_ID,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "summary_text": None,
        "citations": [],
        "error_code": None,
        "created_at": CREATED_AT,
        "started_at": None,
        "completed_at": None,
        "updated_at": UPDATED_AT,
    }
    row.update(overrides)
    return row


def document_row(**overrides: Any) -> dict[str, Any]:
    row = {
        "document_id": DOC_ID,
        "owner_id": OWNER,
        "document_name": "report.pdf",
        "created_at": CREATED_AT,
        "revoked_at": None,
    }
    row.update(overrides)
    return row


def run_with_client(handler, action, *, max_response_bytes: int = 4096):
    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http:
            client = SummaryJobsClient(
                make_config(),
                http_client=http,
                max_response_bytes=max_response_bytes,
            )
            return await action(client)

    return asyncio.run(scenario())


class Recorder:
    def __init__(self, response: httpx.Response):
        self.response = response
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response


class TrackingStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks
        self.consumed = 0

    async def __aiter__(self):
        for chunk in self._chunks:
            self.consumed += 1
            yield chunk


def test_config_requires_new_sb_secret_key_and_never_exposes_it():
    config = SupabaseSummaryJobsConfig.from_env(
        {
            "SUPABASE_URL": BASE,
            "SUPABASE_PUBLISHABLE_KEY": PURCHASE_KEY,
            "SUPABASE_SECRET_KEY": SECRET_KEY,
        }
    )
    assert config.project_url == BASE
    assert config.publishable_key == PURCHASE_KEY
    assert config.secret_key == SECRET_KEY
    assert SECRET_KEY not in repr(config)

    for bad_key in (
        None,
        "",
        "short",
        "service_role_legacy_secret_value",
        "eyJhbGciOiJIUzI1NiJ9.c2VydmljZV9yb2xl.c2ln",
        "sb_publishable_test_public_key_1234567890",
        "sb_secret_short",
        "sb_secret_has space_1234567890",
        "sb_secret_service_role_1234567890",
    ):
        with pytest.raises(SummaryJobsConfigError):
            validate_secret_key(bad_key)

    with pytest.raises(SummaryJobsConfigError):
        SupabaseSummaryJobsConfig.from_env(
            {
                "SUPABASE_URL": BASE,
                "SUPABASE_PUBLISHABLE_KEY": PURCHASE_KEY,
                "SUPABASE_SECRET_KEY": "service_role_secret_value_123456",
            }
        )


def test_validate_secret_key_rejects_any_whitespace_without_trimming():
    valid = SECRET_KEY
    bad_values = {
        "leading": " " + valid,
        "trailing": valid + " ",
        "embedded": "sb_secret_test secret_key_1234567890",
        "empty": "",
        "whitespace_only": "   ",
    }
    for label, bad_value in bad_values.items():
        with pytest.raises(SummaryJobsConfigError) as exc_info:
            validate_secret_key(bad_value)
        assert exc_info.value.code in {
            "missing_secret_key",
            "invalid_secret_key",
        }, label
        error_text = str(exc_info.value)
        leaks_value = valid in error_text or (
            bool(bad_value) and bad_value in error_text
        )
        assert leaks_value is False, label

    assert validate_secret_key(valid) == valid

    legacy_service_role = (
        "eyJhbGciOiJIUzI1NiJ9."
        "c2VydmljZV9yb2xl."
        "c2lnbmF0dXJl"
    )
    for label, bad_value in {
        "legacy-service-role": legacy_service_role,
        "legacy-service-role-text": "service_role_secret_value_123456",
        "publishable": PURCHASE_KEY,
    }.items():
        with pytest.raises(SummaryJobsConfigError) as exc_info:
            validate_secret_key(bad_value)
        assert exc_info.value.code == "invalid_secret_key", label
        leaks_value = bad_value in str(exc_info.value)
        assert leaks_value is False, label


def test_user_and_backend_headers_are_strictly_separated():
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "method": request.method,
                "path": request.url.path,
                "apikey": request.headers.get("apikey"),
                "authorization": request.headers.get("authorization"),
                "headers": dict(request.headers),
            }
        )
        if request.method == "GET":
            return httpx.Response(200, json=[])
        return httpx.Response(201, json=[job_row()])

    async def action(client: SummaryJobsClient):
        owned = await client.get_owned_job(
            USER_TOKEN,
            JOB_ID,
            owner_id=OWNER,
        )
        created = await client.create_queued_job(OWNER, DOC_ID)
        return owned, created

    owned, created = run_with_client(handler, action)
    assert owned is None
    assert isinstance(created, SummaryJob)
    assert seen[0]["method"] == "GET"
    assert seen[0]["path"] == JOBS_PATH
    assert seen[0]["apikey"] == PURCHASE_KEY
    assert seen[0]["authorization"] == f"Bearer {USER_TOKEN}"
    assert SECRET_KEY not in json.dumps(seen[0]["headers"])

    assert seen[1]["method"] == "POST"
    assert seen[1]["apikey"] == SECRET_KEY
    assert seen[1]["authorization"] == f"Bearer {SECRET_KEY}"
    assert USER_TOKEN not in json.dumps(seen[1]["headers"])


def test_user_mode_rejects_secret_key_as_access_token_before_network():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=[])

    async def action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsUnauthorizedError):
            await client.get_owned_job(SECRET_KEY, JOB_ID, owner_id=OWNER)

    run_with_client(handler, action)
    assert calls == 0


def test_get_owned_job_uses_user_scoped_filters_and_validates_owner():
    recorder = Recorder(httpx.Response(200, json=[job_row()]))

    async def action(client: SummaryJobsClient):
        return await client.get_owned_job(
            USER_TOKEN,
            JOB_ID,
            owner_id=OWNER,
        )

    job = run_with_client(recorder, action)
    assert job is not None
    assert job.job_id == JOB_ID
    assert job.owner_id == OWNER
    assert job.document_id == DOC_ID
    assert job.to_public_dict()["status"] == "queued"
    request = recorder.requests[0]
    assert request.url.path == JOBS_PATH
    assert request.url.params["job_id"] == f"eq.{JOB_ID}"
    assert request.url.params["owner_id"] == f"eq.{OWNER}"
    assert request.url.params["limit"] == "1"
    assert request.headers["apikey"] == PURCHASE_KEY
    assert request.headers["authorization"] == f"Bearer {USER_TOKEN}"


@pytest.mark.parametrize(
    "bad_row",
    [
        pytest.param(job_row(owner_id=OTHER_OWNER), id="owner-mismatch"),
    ],
)
def test_get_owned_job_rejects_owner_mismatch_safely(bad_row):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[bad_row],
        )

    async def action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsUnavailableError) as exc_info:
            await client.get_owned_job(
                USER_TOKEN, JOB_ID, owner_id=OWNER
            )
        return exc_info.value

    error = run_with_client(handler, action)
    assert error.code == "owner_mismatch"
    assert OTHER_OWNER not in str(error)
    assert USER_TOKEN not in str(error)
    assert SECRET_KEY not in str(error)


@pytest.mark.parametrize(
    "bad_row",
    [
        pytest.param(job_row(status="unknown"), id="status"),
        pytest.param(job_row(progress=101), id="progress"),
        pytest.param(job_row(citations={"not": "array"}), id="citations"),
        pytest.param(job_row(error_code="UPPER BAD"), id="error-code"),
        pytest.param(job_row(created_at="not-a-time"), id="created-at"),
        pytest.param(job_row(updated_at="2026-12-18"), id="naive-time"),
        pytest.param(job_row(job_id="not-a-uuid"), id="job-id"),
        pytest.param(job_row(summary_text=123), id="summary-text"),
    ],
)
def test_malformed_job_rows_fail_closed_without_exposing_body(bad_row):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[bad_row],
        )

    async def action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsUnavailableError) as exc_info:
            await client.get_owned_job(
                USER_TOKEN, JOB_ID, owner_id=OWNER
            )
        return exc_info.value

    error = run_with_client(handler, action)
    assert error.code == "invalid_job_row"
    assert "BAD" not in str(error)


def test_response_size_caps_declared_and_streamed_bytes():
    stream = TrackingStream([b"x"])
    oversized_declared = httpx.Response(
        200,
        headers={"content-length": "9999"},
        stream=stream,
    )

    def declared_handler(request: httpx.Request) -> httpx.Response:
        return oversized_declared

    async def declared_action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsUnavailableError) as exc_info:
            await client.get_owned_job(
                USER_TOKEN, JOB_ID, owner_id=OWNER
            )
        return exc_info.value

    error = run_with_client(
        declared_handler, declared_action, max_response_bytes=10
    )
    assert error.code == "response_too_large"
    assert stream.consumed == 0

    stream = TrackingStream([b"x" * 4 for _ in range(10)])

    def streamed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    error = run_with_client(
        streamed_handler, declared_action, max_response_bytes=10
    )
    assert error.code == "response_too_large"
    assert stream.consumed < 10


@pytest.mark.parametrize(
    ("status", "error_type", "code"),
    [
        (401, SummaryJobsUnauthorizedError, "unauthorized"),
        (403, SummaryJobsForbiddenError, "forbidden"),
        (429, SummaryJobsUnavailableError, "upstream_unavailable"),
        (500, SummaryJobsUnavailableError, "upstream_unavailable"),
        (400, SummaryJobsError, "request_rejected"),
    ],
)
def test_http_errors_are_sanitized(status, error_type, code):
    secret_body = "postgres-raw-secret-detail"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "message": secret_body,
                "details": secret_body,
                "hint": secret_body,
            },
        )

    async def action(client: SummaryJobsClient):
        with pytest.raises(error_type) as exc_info:
            await client.get_owned_job(
                USER_TOKEN, JOB_ID, owner_id=OWNER
            )
        return exc_info.value

    error = run_with_client(handler, action)
    assert error.code == code
    assert secret_body not in str(error)
    assert SECRET_KEY not in str(error)
    assert USER_TOKEN not in str(error)
    if status in {401, 403}:
        assert not isinstance(error, SummaryJobsBackendAuthError)


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (401, "backend_unauthorized"),
        (403, "backend_forbidden"),
    ],
)
def test_backend_secret_auth_failures_are_distinct_and_sanitized(
    status, expected_code
):
    secret_body = "backend-secret-rejected-body"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "message": secret_body,
                "apikey": SECRET_KEY,
                "token": USER_TOKEN,
            },
        )

    async def action(client: SummaryJobsClient):
        operations = [
            lambda: client.create_queued_job(OWNER, DOC_ID),
            lambda: client.update_job(JOB_ID, status="failed"),
            lambda: client.get_job(JOB_ID),
            lambda: client.get_active_job(DOC_ID, OWNER),
            lambda: client.get_source_document(DOC_ID),
        ]
        errors = []
        for operation in operations:
            with pytest.raises(SummaryJobsBackendAuthError) as exc_info:
                await operation()
            errors.append(exc_info.value)
        return errors

    errors = run_with_client(handler, action)
    assert len(errors) == 5
    for error in errors:
        assert error.code == expected_code
        assert not isinstance(error, SummaryJobsUnauthorizedError)
        assert not isinstance(error, SummaryJobsForbiddenError)
        error_text = str(error)
        assert secret_body not in error_text
        assert SECRET_KEY not in error_text
        assert USER_TOKEN not in error_text


def test_timeout_connection_and_invalid_json_are_unavailable():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("secret timeout detail", request=request)

    def connection_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("secret connect detail", request=request)

    async def action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsUnavailableError) as exc_info:
            await client.get_owned_job(
                USER_TOKEN, JOB_ID, owner_id=OWNER
            )
        return exc_info.value

    assert run_with_client(timeout_handler, action).code == "timeout"
    assert run_with_client(connection_handler, action).code == "transport"

    def invalid_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json-secret")

    error = run_with_client(invalid_json_handler, action)
    assert error.code == "invalid_json"
    assert "not-json-secret" not in str(error)


def test_create_queued_job_posts_minimal_body_and_validates_response():
    recorder = Recorder(httpx.Response(201, json=[job_row()]))

    async def action(client: SummaryJobsClient):
        return await client.create_queued_job(OWNER, DOC_ID)

    job = run_with_client(recorder, action)
    assert job.job_id == JOB_ID
    request = recorder.requests[0]
    assert request.method == "POST"
    assert request.url.path == JOBS_PATH
    assert request.headers["apikey"] == SECRET_KEY
    assert request.headers["authorization"] == f"Bearer {SECRET_KEY}"
    assert request.headers["prefer"] == "return=representation"
    assert json.loads(request.content) == {
        "owner_id": OWNER,
        "document_id": DOC_ID,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
    }


def test_create_queued_job_handles_unique_conflict_by_returning_active_job():
    calls: list[httpx.Request] = []
    existing_running = job_row(
        status="running",
        stage="running",
        progress=10,
        started_at=STARTED_AT,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.method == "POST":
            return httpx.Response(
                409,
                json={
                    "code": "23505",
                    "message": "duplicate key value secret-body",
                },
            )
        return httpx.Response(200, json=[existing_running])

    async def action(client: SummaryJobsClient):
        return await client.create_queued_job(OWNER, DOC_ID)

    job = run_with_client(handler, action)
    assert job.job_id == JOB_ID
    assert job.status == "running"
    assert len(calls) == 2
    assert calls[1].method == "GET"
    assert calls[1].url.params["owner_id"] == f"eq.{OWNER}"
    assert calls[1].url.params["document_id"] == f"eq.{DOC_ID}"
    assert calls[1].url.params["status"] == "in.(queued,running)"
    assert calls[1].headers["apikey"] == SECRET_KEY
    assert USER_TOKEN not in json.dumps(dict(calls[1].headers))


def test_create_queued_job_conflict_without_active_job_fails_safely():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(409, json={"code": "23505"})
        return httpx.Response(200, json=[])

    async def action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsConflictError) as exc_info:
            await client.create_queued_job(OWNER, DOC_ID)
        return exc_info.value

    error = run_with_client(handler, action)
    assert error.code == "active_job_conflict"
    assert SECRET_KEY not in str(error)


def test_update_job_sends_conditional_patch_and_validates_result():
    recorder = Recorder(
        httpx.Response(
            200,
            json=[
                job_row(
                    status="failed",
                    stage="failed",
                    error_code="summary_pipeline_not_implemented",
                    started_at=STARTED_AT,
                    completed_at=COMPLETED_AT,
                )
            ],
        )
    )

    async def action(client: SummaryJobsClient):
        return await client.update_job(
            JOB_ID,
            expected_owner_id=OWNER,
            expected_document_id=DOC_ID,
            status="failed",
            stage="failed",
            progress=100,
            error_code="summary_pipeline_not_implemented",
            citations=[{"chunk_id": "c1"}],
            started_at=STARTED_AT,
            completed_at=COMPLETED_AT,
            from_statuses=("queued", "running"),
        )

    job = run_with_client(recorder, action)
    assert job.status == "failed"
    request = recorder.requests[0]
    assert request.method == "PATCH"
    assert request.url.params["job_id"] == f"eq.{JOB_ID}"
    assert request.url.params["owner_id"] == f"eq.{OWNER}"
    assert request.url.params["document_id"] == f"eq.{DOC_ID}"
    assert request.url.params["status"] == "in.(queued,running)"
    assert request.headers["prefer"] == "return=representation"
    assert json.loads(request.content) == {
        "status": "failed",
        "stage": "failed",
        "progress": 100,
        "error_code": "summary_pipeline_not_implemented",
        "citations": [{"chunk_id": "c1"}],
        "started_at": STARTED_AT,
        "completed_at": COMPLETED_AT,
    }


def test_update_job_returns_none_when_conditional_guard_matches_no_rows():
    recorder = Recorder(httpx.Response(200, json=[]))

    async def action(client: SummaryJobsClient):
        return await client.update_job(
            JOB_ID,
            status="failed",
            error_code="summary_pipeline_not_implemented",
            from_statuses=("running",),
        )

    assert run_with_client(recorder, action) is None


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"status": "paused"}, "invalid_status"),
        ({"stage": ""}, "invalid_stage"),
        ({"progress": -1}, "invalid_progress"),
        ({"progress": 101}, "invalid_progress"),
        ({"progress": True}, "invalid_progress"),
        ({"citations": {"a": 1}}, "invalid_citations"),
        ({"error_code": "Bad Code"}, "invalid_error_code"),
        ({"started_at": "not-time"}, "invalid_timestamp"),
        ({"completed_at": "2026-12-18"}, "invalid_timestamp"),
        ({"from_statuses": ("bogus",)}, "invalid_status"),
        ({"from_statuses": ()}, "invalid_from_statuses"),
        ({}, "empty_update"),
    ],
)
def test_update_job_validates_inputs_before_network(kwargs, code):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=[])

    async def action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsValidationError) as exc_info:
            await client.update_job(JOB_ID, **kwargs)
        return exc_info.value

    error = run_with_client(handler, action)
    assert error.code == code
    assert calls == 0


def test_uuid_status_progress_and_error_code_validators():
    assert validate_job_id(JOB_ID.upper()) == JOB_ID
    for value in (None, "", "not-a-uuid", 123):
        with pytest.raises(SummaryJobsValidationError):
            validate_job_id(value)
    assert validate_status("running") == "running"
    with pytest.raises(SummaryJobsValidationError):
        validate_status("cancelled")
    assert validate_progress(0) == 0 and validate_progress(100) == 100
    assert validate_error_code("provider_timeout") == "provider_timeout"
    assert validate_error_code(None) is None
    with pytest.raises(SummaryJobsValidationError):
        validate_error_code("raw postgres message")


def test_load_job_for_workflow_checks_expected_identity():
    good = job_row()
    recorder = Recorder(httpx.Response(200, json=[good]))

    async def good_action(client: SummaryJobsClient):
        return await client.load_job_for_workflow(
            JOB_ID, owner_id=OWNER, document_id=DOC_ID
        )

    job = run_with_client(recorder, good_action)
    assert job is not None
    assert recorder.requests[0].headers["apikey"] == SECRET_KEY
    assert recorder.requests[0].headers["authorization"] == f"Bearer {SECRET_KEY}"
    assert recorder.requests[0].url.params["owner_id"] == f"eq.{OWNER}"
    assert recorder.requests[0].url.params["document_id"] == f"eq.{DOC_ID}"

    mismatch = Recorder(
        httpx.Response(200, json=[job_row(document_id=OTHER_DOC_ID)])
    )

    async def bad_action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsUnavailableError) as exc_info:
            await client.load_job_for_workflow(
                JOB_ID, owner_id=OWNER, document_id=DOC_ID
            )
        return exc_info.value

    error = run_with_client(mismatch, bad_action)
    assert error.code == "document_mismatch"


def test_source_document_read_uses_backend_secret_and_preserves_revoked_state():
    recorder = Recorder(
        httpx.Response(
            200,
            json=[document_row(revoked_at=COMPLETED_AT)],
        )
    )

    async def action(client: SummaryJobsClient):
        return await client.get_source_document(
            DOC_ID, expected_owner_id=OWNER
        )

    record = run_with_client(recorder, action)
    assert isinstance(record, DocumentRecord)
    assert record.document_id == DOC_ID
    assert record.owner_id == OWNER
    assert record.revoked_at == COMPLETED_AT
    request = recorder.requests[0]
    assert request.url.path == DOCUMENTS_PATH
    assert request.headers["apikey"] == SECRET_KEY
    assert request.headers["authorization"] == f"Bearer {SECRET_KEY}"
    assert request.url.params["document_id"] == f"eq.{DOC_ID}"
    assert request.url.params["owner_id"] == f"eq.{OWNER}"


def test_source_document_rejects_owner_mismatch_and_missing_without_network():
    recorder = Recorder(
        httpx.Response(200, json=[document_row(owner_id=OTHER_OWNER)])
    )

    async def action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsUnavailableError) as exc_info:
            await client.get_source_document(
                DOC_ID, expected_owner_id=OWNER
            )
        return exc_info.value

    error = run_with_client(recorder, action)
    assert error.code == "owner_mismatch"

    calls = 0

    def bad_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=[])

    async def invalid_action(client: SummaryJobsClient):
        with pytest.raises(SummaryJobsValidationError):
            await client.get_source_document("not-a-uuid")

    run_with_client(bad_handler, invalid_action)
    assert calls == 0


def test_client_does_not_expose_delete_or_user_write_methods():
    for name in (
        "delete_job",
        "create_job_as_user",
        "update_job_as_user",
        "list_jobs",
        "cancel_job",
    ):
        assert not hasattr(SummaryJobsClient, name)
