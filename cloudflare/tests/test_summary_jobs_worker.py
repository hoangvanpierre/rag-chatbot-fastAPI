"""Tests offline cho API summary jobs và dispatch Workflow."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_workers = types.ModuleType("workers")
_workers_asgi = types.ModuleType("workers.asgi")


class _Default:
    pass


_workers_asgi.entrypoint = lambda app: _Default
_workers.asgi = _workers_asgi
sys.modules["workers"] = _workers
sys.modules["workers.asgi"] = _workers_asgi

import worker  # noqa: E402
import summary_workflow  # noqa: E402
from ai_search import (  # noqa: E402
    AISearchUnavailableError,
    ItemRecord,
    UploadWarning,
)
from document_names import build_registry_item_key  # noqa: E402
from rate_limit import ROUTE_DELTAS  # noqa: E402
from supabase_auth import InvalidTokenError  # noqa: E402
from supabase_documents import (  # noqa: E402
    DocumentRecord,
    DocumentRegistryUnavailableError,
)
from supabase_summary_jobs import (  # noqa: E402
    SummaryJob,
    SummaryJobsBackendAuthError,
    SummaryJobsConfigError,
    SummaryJobsForbiddenError,
    SummaryJobsUnauthorizedError,
    SummaryJobsUnavailableError,
)

USER_A = "0f8fad5b-d9cb-469f-a165-70867728950e"
USER_B = "8a7b6c5d-4e3f-4a2b-9c1d-0e1f2a3b4c5d"
TOKEN_A = "test-user-a-access-token"
TOKEN_B = "test-user-b-access-token"
DOC_ID = "11111111-1111-4111-8111-111111111111"
JOB_ID = "33333333-3333-4333-8333-333333333333"
CREATED_AT = "2026-12-18T00:00:00+00:00"
UPDATED_AT = "2026-12-18T00:05:00+00:00"
STARTED_AT = "2026-12-18T00:01:00+00:00"
COMPLETED_AT = "2026-12-18T00:04:00+00:00"
SECRET_KEY = "sb_secret_test_secret_key_1234567890"


class EnvMiddleware:
    def __init__(self, app, env):
        self.app = app
        self.env = env

    async def __call__(self, scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            scope = dict(scope)
            scope["env"] = self.env
        await self.app(scope, receive, send)


class FakeRateLimiter:
    def __init__(self, *, success: bool = True) -> None:
        self.success = success
        self.calls: list[dict] = []

    async def limit(self, options):
        payload = (
            options
            if isinstance(options, dict)
            else {
                "key": getattr(options, "key", None),
                "delta": getattr(options, "delta", None),
            }
        )
        self.calls.append(payload)
        return SimpleNamespace(success=self.success)


class FakeWorkflowError(Exception):
    def __init__(
        self,
        message: str = "(instance.not_found) Instance does not exist",
        name: str = "WorkflowError",
    ) -> None:
        super().__init__(message)
        self.name = name
        self.message = message


class FakeWorkflowInstance:
    def __init__(
        self,
        status: str = "running",
        status_error: Exception | None = None,
    ) -> None:
        self._status = status
        self._status_error = status_error

    async def status(self):
        if self._status_error is not None:
            raise self._status_error
        return SimpleNamespace(status=self._status)


class FakeWorkflowBinding:
    def __init__(self) -> None:
        self.create_calls: list[dict] = []
        self.get_calls: list[str] = []
        self.create_error: Exception | None = None
        self.create_errors: list[Exception | None] = []
        self.get_error: Exception | None = None
        self.get_returns_none = False
        self.status_error: Exception | None = None
        self.instance_exists = False
        self.instance_status = "running"

    async def create(self, options):
        payload = (
            options
            if isinstance(options, dict)
            else json.loads(json.dumps(options))
        )
        self.create_calls.append(payload)
        if self.create_errors:
            error = self.create_errors.pop(0)
            if error is not None:
                raise error
        if self.create_error is not None:
            raise self.create_error
        return SimpleNamespace(id=payload.get("id"))

    async def get(self, job_id):
        self.get_calls.append(job_id)
        if self.get_error is not None:
            raise self.get_error
        if not self.instance_exists:
            if self.get_returns_none:
                return None
            raise FakeWorkflowError()
        return FakeWorkflowInstance(
            status=self.instance_status,
            status_error=self.status_error,
        )


class FakeRegistryState:
    def __init__(self) -> None:
        self.records = {
            DOC_ID: DocumentRecord(
                document_id=DOC_ID,
                owner_id=USER_A,
                document_name="report.pdf",
                created_at=CREATED_AT,
                revoked_at=None,
            )
        }
        self.get_calls: list[tuple] = []
        self.get_error: Exception | None = None


class FakeRegistrySession:
    def __init__(self, state: FakeRegistryState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def get_owned_document(
        self,
        access_token,
        document_id,
        *,
        owner_id=None,
        include_revoked=False,
    ):
        self.state.get_calls.append(
            (access_token, document_id, owner_id, include_revoked)
        )
        if self.state.get_error is not None:
            raise self.state.get_error
        record = self.state.records.get(document_id)
        if record is None:
            return None
        if owner_id is not None and record.owner_id.lower() != owner_id.lower():
            return None
        if not include_revoked and record.revoked_at is not None:
            return None
        return record


class FakeRegistryClient:
    def __init__(self, state: FakeRegistryState) -> None:
        self.state = state

    def from_env(self, env, **kwargs):
        return FakeRegistrySession(self.state)


class FakeAIState:
    def __init__(self) -> None:
        key = build_registry_item_key(DOC_ID)
        self.items = {
            key: ItemRecord(
                id="item-1",
                key=key,
                status="completed",
                chunks_count=3,
                metadata={
                    "document_id": DOC_ID,
                    "document_name": "report.pdf",
                },
            )
        }
        self.find_calls: list[str] = []
        self.find_error: Exception | None = None


class FakeAISession:
    def __init__(self, state: FakeAIState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def find_item_by_key(self, key, *, timeout=None):
        self.state.find_calls.append(key)
        if self.state.find_error is not None:
            raise self.state.find_error
        return self.state.items.get(key)


class FakeAIClient:
    def __init__(self, state: FakeAIState) -> None:
        self.state = state

    def from_env(self, env):
        return FakeAISession(self.state)


def make_job(**overrides) -> SummaryJob:
    job = SummaryJob(
        job_id=JOB_ID,
        owner_id=USER_A,
        document_id=DOC_ID,
        status="queued",
        stage="queued",
        progress=0,
        summary_text=None,
        citations=[],
        error_code=None,
        created_at=CREATED_AT,
        started_at=None,
        completed_at=None,
        updated_at=UPDATED_AT,
    )
    return replace(job, **overrides)


_UNSET = object()


class FakeSummaryJobsState:
    def __init__(self) -> None:
        self.jobs: dict[str, SummaryJob] = {}
        self.create_calls: list[tuple] = []
        self.get_calls: list[tuple] = []
        self.get_job_calls: list[tuple] = []
        self.update_calls: list[tuple] = []
        self.create_error: Exception | None = None
        self.get_error: Exception | None = None
        self.get_job_error: Exception | None = None
        self.get_result: SummaryJob | None = None
        self.get_job_result: object = _UNSET
        self.update_error: Exception | None = None
        self.update_result: SummaryJob | None = None
        self.update_returns_none = False


class FakeSummaryJobsSession:
    def __init__(self, state: FakeSummaryJobsState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def create_queued_job(self, *, owner_id, document_id):
        self.state.create_calls.append((owner_id, document_id))
        if self.state.create_error is not None:
            raise self.state.create_error
        job = make_job(owner_id=owner_id, document_id=document_id)
        self.state.jobs[job.job_id] = job
        return job

    async def get_owned_job(self, access_token, job_id, *, owner_id=None):
        self.state.get_calls.append((access_token, job_id, owner_id))
        if self.state.get_error is not None:
            raise self.state.get_error
        if self.state.get_result is not None:
            return self.state.get_result
        return self.state.jobs.get(job_id)

    async def get_job(
        self, job_id, *, expected_owner_id=None, expected_document_id=None
    ):
        self.state.get_job_calls.append(
            (job_id, expected_owner_id, expected_document_id)
        )
        if self.state.get_job_error is not None:
            raise self.state.get_job_error
        if self.state.get_job_result is not _UNSET:
            return self.state.get_job_result
        return self.state.jobs.get(job_id)

    async def update_job(self, job_id, **kwargs):
        self.state.update_calls.append((job_id, dict(kwargs)))
        if self.state.update_error is not None:
            raise self.state.update_error
        if self.state.update_result is not None:
            return self.state.update_result
        if self.state.update_returns_none:
            return None
        job = self.state.jobs.get(job_id)
        if job is None:
            return None
        from_statuses = kwargs.get("from_statuses")
        if from_statuses is not None and job.status not in from_statuses:
            return None
        changes = {
            key: value
            for key, value in kwargs.items()
            if key
            not in {
                "expected_owner_id",
                "expected_document_id",
                "from_statuses",
            }
            and value is not None
        }
        updated = replace(job, updated_at=COMPLETED_AT, **changes)
        self.state.jobs[job_id] = updated
        return updated


class FakeSummaryJobsClient:
    def __init__(self, state: FakeSummaryJobsState) -> None:
        self.state = state

    def from_env(self, env, **kwargs):
        return FakeSummaryJobsSession(self.state)


class Runtime:
    def __init__(self, monkeypatch):
        self.registry = FakeRegistryState()
        self.ai = FakeAIState()
        self.jobs = FakeSummaryJobsState()
        self.workflow = FakeWorkflowBinding()
        self.rate_limiter = FakeRateLimiter()
        monkeypatch.setattr(
            worker, "DocumentRegistryClient", FakeRegistryClient(self.registry)
        )
        monkeypatch.setattr(worker, "AISearchClient", FakeAIClient(self.ai))
        monkeypatch.setattr(
            worker, "SummaryJobsClient", FakeSummaryJobsClient(self.jobs)
        )
        self.env = {
            "SUPABASE_URL": "https://project.supabase.co",
            "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_test_public_key_1234567890",
            "SUPABASE_SECRET_KEY": SECRET_KEY,
            "RATE_LIMITER": self.rate_limiter,
            "SUMMARY_WORKFLOW": self.workflow,
        }

    def client(self, env=None, token: str = TOKEN_A) -> TestClient:
        return TestClient(
            EnvMiddleware(worker.app, self.env if env is None else env),
            headers={"Authorization": f"Bearer {token}"},
        )


@pytest.fixture(autouse=True)
def fake_js(monkeypatch):
    module = types.ModuleType("js")

    class FakeJSON:
        @staticmethod
        def parse(value):
            return json.loads(value)

    module.JSON = FakeJSON
    monkeypatch.setitem(sys.modules, "js", module)


@pytest.fixture
def runtime(monkeypatch):
    async def fake_authenticate(authorization, env, *, now=None):
        if authorization == f"Bearer {TOKEN_A}":
            return SimpleNamespace(subject=USER_A)
        if authorization == f"Bearer {TOKEN_B}":
            return SimpleNamespace(subject=USER_B)
        raise InvalidTokenError("invalid_token")

    monkeypatch.setattr(worker, "authenticate_request", fake_authenticate)
    return Runtime(monkeypatch)


def test_create_summary_job_dispatches_workflow_with_minimal_params(runtime):
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 202
    assert response.headers["cache-control"] == "no-store"
    payload = response.json()
    assert payload["job_id"] == JOB_ID
    assert payload["document_id"] == DOC_ID
    assert payload["status"] == "queued"
    assert "summary_text" not in payload
    assert runtime.jobs.create_calls == [(USER_A, DOC_ID)]
    assert runtime.jobs.update_calls == []
    assert len(runtime.workflow.create_calls) == 1
    options = runtime.workflow.create_calls[0]
    assert options == {
        "id": JOB_ID,
        "params": {
            "job_id": JOB_ID,
            "owner_id": USER_A,
            "document_id": DOC_ID,
        },
    }
    serialized = json.dumps(options)
    assert TOKEN_A not in serialized
    assert SECRET_KEY not in serialized
    assert runtime.rate_limiter.calls[0] == {
        "key": USER_A,
        "delta": ROUTE_DELTAS["/documents/{document_id}/summary"],
    }


def test_create_summary_job_ignores_client_supplied_owner_id(runtime):
    with runtime.client() as client:
        response = client.post(
            f"/documents/{DOC_ID}/summary",
            json={
                "owner_id": USER_B,
                "status": "completed",
                "summary_text": "forged",
            },
        )

    assert response.status_code == 202
    assert runtime.jobs.create_calls == [(USER_A, DOC_ID)]
    assert runtime.workflow.create_calls[0]["params"]["owner_id"] == USER_A
    assert SECRET_KEY not in response.text


def test_create_summary_job_rejects_invalid_document_uuid(runtime):
    with runtime.client() as client:
        response = client.post("/documents/not-a-uuid/summary")

    assert response.status_code == 404
    assert runtime.registry.get_calls == []
    assert runtime.ai.find_calls == []
    assert runtime.jobs.create_calls == []


def test_create_summary_job_missing_revoked_or_other_user_document_returns_404(
    runtime,
):
    runtime.registry.records[DOC_ID] = replace(
        runtime.registry.records[DOC_ID], revoked_at=COMPLETED_AT
    )
    with runtime.client() as client:
        revoked = client.post(f"/documents/{DOC_ID}/summary")
    assert revoked.status_code == 404

    runtime.registry.records[DOC_ID] = DocumentRecord(
        DOC_ID, USER_B, "report.pdf", CREATED_AT, None
    )
    with runtime.client() as client:
        other = client.post(f"/documents/{DOC_ID}/summary")
    assert other.status_code == 404

    runtime.registry.records.clear()
    with runtime.client() as client:
        missing = client.post(f"/documents/{DOC_ID}/summary")
    assert missing.status_code == 404

    assert runtime.ai.find_calls == []
    assert runtime.jobs.create_calls == []


@pytest.mark.parametrize(
    "item_overrides",
    [
        {"status": "queued"},
        {"status": "error"},
        {"status": "completed", "chunks_count": 0},
        {
            "status": "completed",
            "warnings": [
                UploadWarning(
                    code="custom_metadata_field_not_filterable",
                    field="document_id",
                    affects_document_id=True,
                )
            ],
        },
    ],
)
def test_create_summary_job_rejects_ai_item_not_ready(
    runtime, item_overrides
):
    key = build_registry_item_key(DOC_ID)
    runtime.ai.items[key] = replace(runtime.ai.items[key], **item_overrides)
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 409
    assert runtime.jobs.create_calls == []
    assert runtime.workflow.create_calls == []


def test_create_summary_job_missing_ai_item_returns_404(runtime):
    runtime.ai.items.clear()
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")
    assert response.status_code == 404
    assert runtime.jobs.create_calls == []


def test_create_summary_job_ai_lookup_unavailable_is_sanitized(runtime):
    runtime.ai.find_error = AISearchUnavailableError(
        "raw upstream secret body"
    )
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")
    assert response.status_code == 503
    assert "raw upstream secret body" not in response.text
    assert runtime.jobs.create_calls == []


def test_create_summary_job_missing_workflow_binding_marks_job_failed(runtime):
    env = dict(runtime.env)
    env.pop("SUMMARY_WORKFLOW")
    with runtime.client(env) as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert "workflow" not in response.text.lower() or "tóm tắt" in response.text
    assert len(runtime.jobs.update_calls) == 1
    job_id, kwargs = runtime.jobs.update_calls[0]
    assert job_id == JOB_ID
    assert kwargs["status"] == "failed"
    assert kwargs["stage"] == "failed"
    assert kwargs["error_code"] == "workflow_dispatch_failed"
    assert kwargs["from_statuses"] == ("queued",)
    assert kwargs["expected_owner_id"] == USER_A
    assert kwargs["expected_document_id"] == DOC_ID
    assert runtime.jobs.jobs[JOB_ID].status == "failed"


def test_create_summary_job_dispatch_failure_without_instance_marks_failed(runtime):
    async def boom(options):
        raise RuntimeError("secret dispatch body")

    runtime.workflow.create = boom
    runtime.workflow.instance_exists = False
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert "secret dispatch body" not in response.text
    assert len(runtime.jobs.update_calls) == 1
    assert runtime.jobs.jobs[JOB_ID].status == "failed"
    assert runtime.jobs.jobs[JOB_ID].error_code == "workflow_dispatch_failed"


def test_create_summary_job_ambiguous_dispatch_checks_instance_id(runtime):
    async def ambiguous_create(options):
        runtime.workflow.create_calls.append(options)
        raise TimeoutError("ambiguous create timeout")

    runtime.workflow.create = ambiguous_create
    runtime.workflow.instance_exists = True
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 202
    assert runtime.workflow.get_calls == [JOB_ID]
    assert runtime.jobs.update_calls == []
    assert runtime.jobs.jobs[JOB_ID].status == "queued"


def test_create_summary_job_ambiguous_dispatch_instance_missing_marks_failed(
    runtime,
):
    async def ambiguous_create(options):
        runtime.workflow.create_calls.append(options)
        raise TimeoutError("ambiguous create timeout")

    runtime.workflow.create = ambiguous_create
    runtime.workflow.instance_exists = False
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert runtime.workflow.create_calls == [
        {
            "id": JOB_ID,
            "params": {
                "job_id": JOB_ID,
                "owner_id": USER_A,
                "document_id": DOC_ID,
            },
        },
        {
            "id": JOB_ID,
            "params": {
                "job_id": JOB_ID,
                "owner_id": USER_A,
                "document_id": DOC_ID,
            },
        },
    ]
    assert runtime.workflow.get_calls == [JOB_ID, JOB_ID]
    assert len(runtime.jobs.update_calls) == 1
    assert runtime.jobs.jobs[JOB_ID].status == "failed"
    assert runtime.jobs.jobs[JOB_ID].error_code == "workflow_dispatch_failed"


@pytest.mark.parametrize(
    "instance_status",
    ["queued", "running", "waiting", "waitingForPause", "paused"],
)
def test_dispatch_create_failure_with_confirmed_non_terminal_instance_is_accepted(
    runtime, instance_status
):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create")]
    runtime.workflow.instance_exists = True
    runtime.workflow.instance_status = instance_status
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 202
    assert len(runtime.workflow.create_calls) == 1
    assert runtime.workflow.create_calls[0]["id"] == JOB_ID
    assert runtime.workflow.get_calls == [JOB_ID]
    assert runtime.jobs.update_calls == []
    assert runtime.jobs.jobs[JOB_ID].status == "queued"
    assert response.json()["status"] == "queued"
    if instance_status == "paused":
        assert response.json()["status"] != "running"
        assert runtime.jobs.jobs[JOB_ID].status != "failed"


@pytest.mark.parametrize("instance_status", ["complete", "errored", "terminated"])
def test_dispatch_confirmed_terminal_instance_reconciles_job_and_fails(
    runtime, instance_status
):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create")]
    runtime.workflow.instance_exists = True
    runtime.workflow.instance_status = instance_status
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert len(runtime.workflow.create_calls) == 1
    assert runtime.workflow.get_calls == [JOB_ID]
    assert len(runtime.jobs.update_calls) == 1
    job_id, kwargs = runtime.jobs.update_calls[0]
    assert job_id == JOB_ID
    assert kwargs["status"] == "failed"
    assert kwargs["stage"] == "failed"
    assert kwargs["error_code"] == "workflow_instance_terminal"
    assert kwargs["from_statuses"] == ("queued", "running")
    assert runtime.jobs.jobs[JOB_ID].status == "failed"
    assert runtime.jobs.jobs[JOB_ID].error_code == "workflow_instance_terminal"


def test_dispatch_definitively_missing_instance_retries_same_deterministic_id(
    runtime,
):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create"), None]
    runtime.workflow.instance_exists = False
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 202
    assert len(runtime.workflow.create_calls) == 2
    assert [
        call["id"] for call in runtime.workflow.create_calls
    ] == [JOB_ID, JOB_ID]
    assert runtime.workflow.get_calls == [JOB_ID]
    assert runtime.jobs.update_calls == []
    assert runtime.jobs.jobs[JOB_ID].status == "queued"


def test_dispatch_guessed_not_found_message_on_runtime_error_is_unknown(
    runtime,
):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create")]
    runtime.workflow.get_error = RuntimeError(
        "workflow instance not found"
    )
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert len(runtime.workflow.create_calls) == 1
    assert runtime.jobs.update_calls == []
    assert runtime.jobs.jobs[JOB_ID].status == "queued"


def test_dispatch_none_from_get_is_unknown_not_confirmed_not_found(
    runtime,
):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create")]
    runtime.workflow.instance_exists = False
    runtime.workflow.get_returns_none = True
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert len(runtime.workflow.create_calls) == 1
    assert runtime.jobs.update_calls == []
    assert runtime.jobs.jobs[JOB_ID].status == "queued"


def test_dispatch_not_found_then_retry_create_success(runtime):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create"), None]
    runtime.workflow.instance_exists = False
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 202
    assert len(runtime.workflow.create_calls) == 2
    assert runtime.workflow.create_calls[0]["id"] == JOB_ID
    assert runtime.workflow.create_calls[1]["id"] == JOB_ID
    assert runtime.jobs.update_calls == []


def test_dispatch_lookup_unknown_does_not_fail_job_or_reuse_random_id(
    runtime,
):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create")]
    runtime.workflow.get_error = TimeoutError("lookup unavailable")
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert len(runtime.workflow.create_calls) == 1
    assert runtime.workflow.create_calls[0]["id"] == JOB_ID
    assert runtime.workflow.get_calls == [JOB_ID]
    assert runtime.jobs.update_calls == []
    assert runtime.jobs.jobs[JOB_ID].status == "queued"
    assert runtime.jobs.jobs[JOB_ID].error_code is None


def test_dispatch_status_failure_is_unknown_and_does_not_fail_job(runtime):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create")]
    runtime.workflow.instance_exists = True
    runtime.workflow.status_error = TimeoutError("status unavailable")
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert runtime.workflow.get_calls == [JOB_ID]
    assert runtime.jobs.update_calls == []
    assert runtime.jobs.jobs[JOB_ID].status == "queued"


@pytest.mark.parametrize("instance_status", ["rollingBack", "unknown"])
def test_dispatch_unknown_status_is_unknown_and_does_not_fail_job(
    runtime, instance_status
):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create")]
    runtime.workflow.instance_exists = True
    runtime.workflow.instance_status = instance_status
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert runtime.workflow.get_calls == [JOB_ID]
    assert runtime.jobs.update_calls == []
    assert runtime.jobs.jobs[JOB_ID].status == "queued"


def _run_reconciliation(runtime, job=None, **kwargs):
    session = FakeSummaryJobsSession(runtime.jobs)
    identity = SimpleNamespace(subject=USER_A)
    target_job = make_job() if job is None else job
    runtime.jobs.jobs.setdefault(JOB_ID, target_job)
    return asyncio.run(
        worker._mark_summary_job_dispatch_failed(
            session, target_job, identity, **kwargs
        )
    )


def test_dispatch_reconciliation_confirmed_failed_after_update(runtime):
    result = _run_reconciliation(runtime)

    assert result.outcome == worker.DISPATCH_RECONCILIATION_CONFIRMED_FAILED
    assert result.error is None
    assert runtime.jobs.jobs[JOB_ID].status == "failed"
    assert runtime.jobs.jobs[JOB_ID].error_code == "workflow_dispatch_failed"
    assert runtime.jobs.get_job_calls == []


def test_dispatch_reconciliation_update_exception_is_not_swallowed(runtime):
    error = SummaryJobsUnavailableError("database down")
    runtime.jobs.update_error = error

    result = _run_reconciliation(runtime)

    assert result.outcome == worker.DISPATCH_RECONCILIATION_UNAVAILABLE
    assert result.error is error
    assert runtime.jobs.jobs[JOB_ID].status == "queued"


@pytest.mark.parametrize("terminal_status", ["completed", "failed"])
def test_dispatch_reconciliation_update_none_reads_back_already_terminal(
    runtime, terminal_status
):
    runtime.jobs.update_returns_none = True
    runtime.jobs.jobs[JOB_ID] = make_job(
        status=terminal_status,
        stage="done",
        summary_text="existing" if terminal_status == "completed" else None,
        error_code="existing" if terminal_status == "failed" else None,
        completed_at=COMPLETED_AT,
    )

    result = _run_reconciliation(runtime)

    assert result.outcome == worker.DISPATCH_RECONCILIATION_ALREADY_TERMINAL
    assert runtime.jobs.get_job_calls == [
        (JOB_ID, USER_A, DOC_ID)
    ]
    assert runtime.jobs.jobs[JOB_ID].status == terminal_status
    assert runtime.jobs.jobs[JOB_ID].error_code == (
        "existing" if terminal_status == "failed" else None
    )


@pytest.mark.parametrize("active_status", ["queued", "running"])
def test_dispatch_reconciliation_update_none_reads_back_active_unconfirmed(
    runtime, active_status
):
    runtime.jobs.update_returns_none = True
    runtime.jobs.jobs[JOB_ID] = make_job(status=active_status)

    result = _run_reconciliation(runtime)

    assert result.outcome == worker.DISPATCH_RECONCILIATION_UNCONFIRMED
    assert runtime.jobs.get_job_calls == [
        (JOB_ID, USER_A, DOC_ID)
    ]
    assert runtime.jobs.jobs[JOB_ID].status == active_status


def test_dispatch_reconciliation_update_none_readback_missing_or_mismatch(
    runtime,
):
    runtime.jobs.update_returns_none = True
    runtime.jobs.get_job_result = None
    result = _run_reconciliation(runtime)
    assert result.outcome == worker.DISPATCH_RECONCILIATION_MISSING_OR_MISMATCH

    runtime.jobs.get_job_result = make_job(owner_id=USER_B)
    result = _run_reconciliation(runtime)
    assert result.outcome == worker.DISPATCH_RECONCILIATION_MISSING_OR_MISMATCH

    runtime.jobs.get_job_result = make_job(document_id=DOC_ID)
    mismatch_job = make_job(owner_id=USER_B)
    result = _run_reconciliation(runtime, job=mismatch_job)
    assert result.outcome == worker.DISPATCH_RECONCILIATION_MISSING_OR_MISMATCH


def test_dispatch_reconciliation_readback_failure_is_database_unavailable(
    runtime,
):
    error = SummaryJobsUnavailableError("readback failed")
    runtime.jobs.update_returns_none = True
    runtime.jobs.get_job_error = error

    result = _run_reconciliation(runtime)

    assert result.outcome == worker.DISPATCH_RECONCILIATION_UNAVAILABLE
    assert result.error is error


def test_dispatch_reconciliation_updated_identity_mismatch_fails_closed(
    runtime,
):
    runtime.jobs.update_result = make_job(owner_id=USER_B)

    result = _run_reconciliation(runtime)

    assert result.outcome == worker.DISPATCH_RECONCILIATION_MISSING_OR_MISMATCH


def test_route_does_not_swallow_dispatch_reconciliation_update_exception(
    runtime,
):
    runtime.jobs.update_error = SummaryJobsUnavailableError(
        "raw database failure secret"
    )
    env = dict(runtime.env)
    env.pop("SUMMARY_WORKFLOW")
    with runtime.client(env) as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert "raw database failure secret" not in response.text
    assert len(runtime.jobs.update_calls) == 1
    assert runtime.jobs.jobs[JOB_ID].status == "queued"


def test_route_terminal_reconciliation_unconfirmed_never_returns_success(
    runtime,
):
    runtime.workflow.create_errors = [TimeoutError("ambiguous create")]
    runtime.workflow.instance_exists = True
    runtime.workflow.instance_status = "errored"
    runtime.jobs.update_returns_none = True

    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert runtime.jobs.get_job_calls == [
        (JOB_ID, USER_A, DOC_ID)
    ]
    assert runtime.jobs.jobs[JOB_ID].status == "queued"


@pytest.mark.parametrize(
    ("exception", "expected"),
    [
        pytest.param(
            FakeWorkflowError(),
            worker.WORKFLOW_LOOKUP_NOT_FOUND,
            id="exact-runtime-not-found",
        ),
        pytest.param(
            FakeWorkflowError(
                message="different error", name="WorkflowError"
            ),
            worker.WORKFLOW_LOOKUP_UNKNOWN,
            id="workflow-error-other-code",
        ),
        pytest.param(
            RuntimeError("(instance.not_found) Instance does not exist"),
            worker.WORKFLOW_LOOKUP_UNKNOWN,
            id="runtime-error-with-guessed-message",
        ),
        pytest.param(
            FakeWorkflowError(
                message="(instance.not_found) Instance does not exist",
                name="Error",
            ),
            worker.WORKFLOW_LOOKUP_UNKNOWN,
            id="wrong-error-name",
        ),
    ],
)
def test_workflow_not_found_requires_exact_runtime_error_identity(
    exception, expected
):
    class Binding:
        async def get(self, job_id):
            raise exception

    result = asyncio.run(
        worker._classify_workflow_instance(Binding(), JOB_ID)
    )
    assert result == expected


def test_workflow_get_none_and_status_errors_are_unknown():
    class NoneBinding:
        async def get(self, job_id):
            return None

    assert asyncio.run(
        worker._classify_workflow_instance(NoneBinding(), JOB_ID)
    ) == worker.WORKFLOW_LOOKUP_UNKNOWN

    class BrokenStatusInstance:
        async def status(self):
            raise FakeWorkflowError()

    class StatusBinding:
        async def get(self, job_id):
            return BrokenStatusInstance()

    assert asyncio.run(
        worker._classify_workflow_instance(StatusBinding(), JOB_ID)
    ) == worker.WORKFLOW_LOOKUP_UNKNOWN


@pytest.mark.parametrize(
    ("workflow_status", "expected"),
    [
        ("queued", worker.WORKFLOW_LOOKUP_ACTIVE),
        ("running", worker.WORKFLOW_LOOKUP_ACTIVE),
        ("waiting", worker.WORKFLOW_LOOKUP_ACTIVE),
        ("waitingForPause", worker.WORKFLOW_LOOKUP_ACTIVE),
        ("paused", worker.WORKFLOW_LOOKUP_ACTIVE),
        ("complete", worker.WORKFLOW_LOOKUP_TERMINAL),
        ("errored", worker.WORKFLOW_LOOKUP_TERMINAL),
        ("terminated", worker.WORKFLOW_LOOKUP_TERMINAL),
        ("rollingBack", worker.WORKFLOW_LOOKUP_UNKNOWN),
        ("unknown", worker.WORKFLOW_LOOKUP_UNKNOWN),
    ],
)
def test_workflow_status_classification_matrix(workflow_status, expected):
    class Instance:
        async def status(self):
            return SimpleNamespace(status=workflow_status)

    class Binding:
        async def get(self, job_id):
            return Instance()

    assert asyncio.run(
        worker._classify_workflow_instance(Binding(), JOB_ID)
    ) == expected


@pytest.mark.parametrize(
    ("backend_code", "status"),
    [
        ("backend_unauthorized", 401),
        ("backend_forbidden", 403),
    ],
)
def test_valid_user_jwt_with_rejected_backend_secret_returns_503(
    runtime, backend_code, status
):
    runtime.jobs.create_error = SummaryJobsBackendAuthError(backend_code)
    with runtime.client() as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail == worker._SUMMARY_SERVICE_UNAVAILABLE_DETAIL
    assert detail != worker._INVALID_TOKEN_DETAIL
    assert detail != worker._SUMMARY_ACCESS_DENIED_DETAIL
    assert SECRET_KEY not in response.text
    assert TOKEN_A not in response.text
    assert runtime.jobs.create_calls == [(USER_A, DOC_ID)]
    assert runtime.workflow.create_calls == []


def test_backend_permission_failure_during_dispatch_reconciliation_returns_503(
    runtime,
):
    runtime.jobs.update_error = SummaryJobsBackendAuthError(
        "backend_forbidden"
    )
    env = dict(runtime.env)
    env.pop("SUMMARY_WORKFLOW")
    with runtime.client(env) as client:
        response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 503
    assert response.json()["detail"] == worker._SUMMARY_DISPATCH_FAILED_DETAIL
    assert "backend_forbidden" not in response.text
    assert SECRET_KEY not in response.text


@pytest.mark.parametrize("method", ["get", "post"])
def test_rejected_user_access_token_still_returns_401(runtime, method):
    with runtime.client(token="bad-user-token") as client:
        if method == "get":
            response = client.get(f"/summary-jobs/{JOB_ID}")
        else:
            response = client.post(f"/documents/{DOC_ID}/summary")

    assert response.status_code == 401
    assert response.json()["detail"] == worker._INVALID_TOKEN_DETAIL
    assert runtime.jobs.get_calls == []
    assert runtime.jobs.create_calls == []
    assert runtime.workflow.create_calls == []


def test_user_scoped_rls_denial_remains_distinct_from_backend_failure(runtime):
    runtime.jobs.get_error = SummaryJobsForbiddenError("forbidden")
    with runtime.client() as client:
        forbidden = client.get(f"/summary-jobs/{JOB_ID}")
    assert forbidden.status_code == 403
    assert forbidden.json()["detail"] == worker._SUMMARY_ACCESS_DENIED_DETAIL

    runtime.jobs.get_error = SummaryJobsUnauthorizedError("unauthorized")
    with runtime.client() as client:
        unauthorized = client.get(f"/summary-jobs/{JOB_ID}")
    assert unauthorized.status_code == 401
    assert unauthorized.json()["detail"] == worker._INVALID_TOKEN_DETAIL

    runtime.jobs.get_error = None
    runtime.jobs.create_error = SummaryJobsBackendAuthError(
        "backend_forbidden"
    )
    with runtime.client() as client:
        backend = client.post(f"/documents/{DOC_ID}/summary")
    assert backend.status_code == 503
    assert backend.json()["detail"] == worker._SUMMARY_SERVICE_UNAVAILABLE_DETAIL
    assert backend.json()["detail"] not in {
        forbidden.json()["detail"],
        unauthorized.json()["detail"],
    }


def test_get_summary_job_returns_public_fields_and_no_store(runtime):
    runtime.jobs.jobs[JOB_ID] = make_job(
        status="completed",
        stage="done",
        progress=100,
        summary_text="Tóm tắt an toàn.",
        citations=[{"chunk_id": "c1"}],
        started_at=STARTED_AT,
        completed_at=COMPLETED_AT,
    )
    with runtime.client() as client:
        response = client.get(f"/summary-jobs/{JOB_ID}")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert runtime.jobs.get_calls == [
        (TOKEN_A, JOB_ID, USER_A)
    ]
    assert runtime.rate_limiter.calls[0] == {
        "key": USER_A,
        "delta": ROUTE_DELTAS["/summary-jobs/{job_id}"],
    }
    payload = response.json()
    assert payload == {
        "job_id": JOB_ID,
        "document_id": DOC_ID,
        "status": "completed",
        "stage": "done",
        "progress": 100,
        "summary_text": "Tóm tắt an toàn.",
        "citations": [{"chunk_id": "c1"}],
        "error_code": None,
        "created_at": CREATED_AT,
        "started_at": STARTED_AT,
        "completed_at": COMPLETED_AT,
        "updated_at": UPDATED_AT,
    }
    assert "owner_id" not in payload
    assert SECRET_KEY not in response.text


def test_get_summary_job_missing_other_user_or_invalid_returns_404(runtime):
    with runtime.client() as client:
        missing = client.get(f"/summary-jobs/{JOB_ID}")
    assert missing.status_code == 404

    runtime.jobs.get_result = make_job(owner_id=USER_B)
    with runtime.client() as client:
        other_owner = client.get(f"/summary-jobs/{JOB_ID}")
    assert other_owner.status_code == 404
    assert other_owner.json()["detail"] == missing.json()["detail"]

    calls_before = len(runtime.jobs.get_calls)
    with runtime.client() as client:
        invalid = client.get("/summary-jobs/not-a-uuid")
    assert invalid.status_code == 404
    assert len(runtime.jobs.get_calls) == calls_before


def test_get_summary_job_unavailable_and_config_fail_safely(runtime):
    runtime.jobs.get_error = SummaryJobsConfigError("missing_secret_key")
    with runtime.client() as client:
        config = client.get(f"/summary-jobs/{JOB_ID}")
    assert config.status_code == 503
    assert "missing_secret_key" not in config.text
    assert SECRET_KEY not in config.text

    runtime.jobs.get_error = SummaryJobsUnavailableError(
        "raw postgres secret body"
    )
    with runtime.client() as client:
        unavailable = client.get(f"/summary-jobs/{JOB_ID}")
    assert unavailable.status_code == 503
    assert "raw postgres secret body" not in unavailable.text


def test_get_summary_job_other_user_uses_user_token_and_owner_filter(runtime):
    runtime.jobs.get_result = None
    with runtime.client(token=TOKEN_B) as client:
        response = client.get(f"/summary-jobs/{JOB_ID}")
    assert response.status_code == 404
    assert runtime.jobs.get_calls == [(TOKEN_B, JOB_ID, USER_B)]


def test_new_route_rate_limit_weights_are_configured():
    assert ROUTE_DELTAS["/documents/{document_id}/summary"] == 5
    assert ROUTE_DELTAS["/summary-jobs/{job_id}"] == 1
    assert set(ROUTE_DELTAS) >= {
        "/documents",
        "/summary-jobs/{job_id}",
        "/documents/{document_id}/summary",
        "/api/search",
        "/upload-pdf",
        "/ask",
    }


def test_wrangler_registers_python_workflow_binding_without_removing_flags():
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "wrangler.jsonc").read_text(
            encoding="utf-8"
        )
    )
    assert config["main"] == "worker.py"
    assert config["compatibility_date"] == "2026-12-09"
    assert "python_workers" in config["compatibility_flags"]
    assert "fetch_redirect_error" in config["compatibility_flags"]
    assert "python_workflows" in config["compatibility_flags"]
    workflows = config["workflows"]
    assert workflows == [
        {
            "name": "summary-workflow",
            "binding": "SUMMARY_WORKFLOW",
            "class_name": "SummaryWorkflow",
        }
    ]
    assert config["assets"]["binding"] == "ASSETS"
    assert config["ratelimits"][0]["name"] == "RATE_LIMITER"


def test_worker_exports_exact_workflow_class_referenced_by_binding():
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "wrangler.jsonc").read_text(
            encoding="utf-8"
        )
    )
    binding = next(
        workflow
        for workflow in config["workflows"]
        if workflow["binding"] == "SUMMARY_WORKFLOW"
    )
    class_name = binding["class_name"]
    assert class_name == "SummaryWorkflow"
    assert getattr(worker, class_name) is summary_workflow.SummaryWorkflow
    assert worker.SummaryWorkflow.__name__ == binding["class_name"]
