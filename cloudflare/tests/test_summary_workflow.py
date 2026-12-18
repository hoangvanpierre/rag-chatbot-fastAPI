"""Tests offline cho SummaryWorkflow (Task 2.2 placeholder)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import summary_workflow  # noqa: E402
from summary_workflow import (  # noqa: E402
    PIPELINE_NOT_IMPLEMENTED_ERROR_CODE,
    NonRetryableError,
    SummaryWorkflow,
    validate_workflow_event,
)
from supabase_documents import DocumentRecord  # noqa: E402
from supabase_summary_jobs import (  # noqa: E402
    SummaryJob,
    SummaryJobsConfigError,
    SummaryJobsForbiddenError,
    SummaryJobsUnauthorizedError,
    SummaryJobsUnavailableError,
    SummaryJobsValidationError,
)

OWNER = "0f8fad5b-d9cb-469f-a165-70867728950e"
OTHER_OWNER = "8a7b6c5d-4e3f-4a2b-9c1d-0e1f2a3b4c5d"
DOC_ID = "11111111-1111-4111-8111-111111111111"
JOB_ID = "33333333-3333-4333-8333-333333333333"
CREATED_AT = "2026-12-18T00:00:00+00:00"
UPDATED_AT = "2026-12-18T00:05:00+00:00"
STARTED_AT = "2026-12-18T00:01:00+00:00"
COMPLETED_AT = "2026-12-18T00:04:00+00:00"
ENV = {
    "SUPABASE_URL": "https://project.supabase.co",
    "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_test_public_key_1234567890",
    "SUPABASE_SECRET_KEY": "sb_secret_test_secret_key_1234567890",
}


def make_job(**overrides) -> SummaryJob:
    job = SummaryJob(
        job_id=JOB_ID,
        owner_id=OWNER,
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


def make_document(**overrides) -> DocumentRecord:
    record = DocumentRecord(
        document_id=DOC_ID,
        owner_id=OWNER,
        document_name="report.pdf",
        created_at=CREATED_AT,
        revoked_at=None,
    )
    return replace(record, **overrides)


def valid_event() -> dict:
    return {
        "payload": {
            "job_id": JOB_ID,
            "owner_id": OWNER,
            "document_id": DOC_ID,
        }
    }


class FakeStep:
    def __init__(self) -> None:
        self.names: list[str] = []

    def do(self, name, depends=None, concurrent=False, config=None):
        def decorator(func):
            async def wrapper():
                self.names.append(name)
                return await func()

            return wrapper

        return decorator


class FakeRetryingStep(FakeStep):
    def __init__(self, retries: int = 1) -> None:
        super().__init__()
        self.retries = retries

    def do(self, name, depends=None, concurrent=False, config=None):
        def decorator(func):
            async def wrapper():
                self.names.append(name)
                for attempt in range(self.retries + 1):
                    try:
                        return await func()
                    except Exception:
                        if attempt >= self.retries:
                            raise

            return wrapper

        return decorator


class FakeJobsState:
    def __init__(self) -> None:
        self.jobs: dict[str, SummaryJob] = {JOB_ID: make_job()}
        self.documents: dict[str, DocumentRecord] = {
            DOC_ID: make_document()
        }
        self.calls: list[tuple] = []
        self.load_error: Exception | None = None
        self.load_failures: list[Exception | None] = []
        self.get_error: Exception | None = None
        self.document_error: Exception | None = None
        self.update_error: Exception | None = None
        self.update_failures: list[Exception | None] = []
        self.update_none_sequence: list[bool] = []
        self.before_update = None
        self.force_update_none = False

    def update_calls(self) -> list[tuple]:
        return [call for call in self.calls if call[0] == "update"]


class FakeJobsSession:
    def __init__(self, state: FakeJobsState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def load_job_for_workflow(self, job_id, *, owner_id, document_id):
        self.state.calls.append(
            ("load", job_id, owner_id, document_id)
        )
        if self.state.load_failures:
            error = self.state.load_failures.pop(0)
            if error is not None:
                raise error
        if self.state.load_error is not None:
            raise self.state.load_error
        return self.state.jobs.get(job_id)

    async def get_job(
        self, job_id, *, expected_owner_id=None, expected_document_id=None
    ):
        self.state.calls.append(
            ("get", job_id, expected_owner_id, expected_document_id)
        )
        if self.state.get_error is not None:
            raise self.state.get_error
        return self.state.jobs.get(job_id)

    async def get_source_document(self, document_id, *, expected_owner_id=None):
        self.state.calls.append(
            ("document", document_id, expected_owner_id)
        )
        if self.state.document_error is not None:
            raise self.state.document_error
        return self.state.documents.get(document_id)

    async def update_job(self, job_id, **kwargs):
        recorded_kwargs = dict(kwargs)
        self.state.calls.append(("update", job_id, recorded_kwargs))
        if self.state.before_update is not None:
            self.state.before_update(job_id, recorded_kwargs)
        if self.state.update_failures:
            error = self.state.update_failures.pop(0)
            if error is not None:
                raise error
        if self.state.update_none_sequence:
            if self.state.update_none_sequence.pop(0):
                return None
        if self.state.update_error is not None:
            raise self.state.update_error
        if self.state.force_update_none:
            return None
        job = self.state.jobs.get(job_id)
        if job is None:
            return None
        kwargs = dict(kwargs)
        from_statuses = kwargs.pop("from_statuses", None)
        if from_statuses is not None and job.status not in from_statuses:
            return None
        expected_owner = kwargs.pop("expected_owner_id", None)
        expected_document = kwargs.pop("expected_document_id", None)
        if expected_owner is not None and job.owner_id != expected_owner:
            raise SummaryJobsUnavailableError("owner_mismatch")
        if (
            expected_document is not None
            and job.document_id != expected_document
        ):
            raise SummaryJobsUnavailableError("document_mismatch")
        changes = {}
        for key, value in kwargs.items():
            if value is None and key in {
                "summary_text",
                "error_code",
                "started_at",
                "completed_at",
                "citations",
            }:
                changes[key] = value
            elif value is not None:
                changes[key] = value
        updated = replace(job, updated_at=COMPLETED_AT, **changes)
        self.state.jobs[job_id] = updated
        return updated


class FakeJobsClientFactory:
    def __init__(self, state: FakeJobsState) -> None:
        self.state = state

    def from_env(self, env, **kwargs):
        return FakeJobsSession(self.state)


def install(monkeypatch, state: FakeJobsState) -> None:
    monkeypatch.setattr(
        summary_workflow,
        "SummaryJobsClient",
        FakeJobsClientFactory(state),
    )


def run_summary_workflow(state: FakeJobsState, event=None):
    workflow = SummaryWorkflow(SimpleNamespace(), ENV)
    step = FakeStep()
    result = asyncio.run(
        workflow.run(valid_event() if event is None else event, step)
    )
    return result, step


def test_workflow_marks_job_failed_with_explicit_pipeline_placeholder(monkeypatch):
    state = FakeJobsState()
    install(monkeypatch, state)

    result, step = run_summary_workflow(state)

    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "mark-summary-pipeline-unavailable",
    ]
    assert result == {
        "job_id": JOB_ID,
        "status": "failed",
        "error_code": PIPELINE_NOT_IMPLEMENTED_ERROR_CODE,
    }
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.stage == "failed"
    assert job.error_code == "summary_pipeline_not_implemented"
    assert job.started_at is not None
    assert job.completed_at is not None
    assert job.summary_text is None
    assert job.citations == []
    updates = state.update_calls()
    assert len(updates) == 2
    assert updates[0][2]["status"] == "running"
    assert updates[0][2]["from_statuses"] == ("queued",)
    assert updates[1][2]["status"] == "failed"
    assert updates[1][2]["from_statuses"] == ("running",)
    assert updates[1][2]["error_code"] == (
        "summary_pipeline_not_implemented"
    )


@pytest.mark.parametrize(
    "event",
    [
        None,
        {},
        {"payload": None},
        {"payload": []},
        {"payload": {"job_id": JOB_ID, "owner_id": OWNER}},
        {
            "payload": {
                "job_id": JOB_ID,
                "owner_id": OWNER,
                "document_id": DOC_ID,
                "access_token": "secret-token",
            }
        },
        {
            "payload": {
                "job_id": "not-a-uuid",
                "owner_id": OWNER,
                "document_id": DOC_ID,
            }
        },
        {
            "payload": {
                "job_id": JOB_ID,
                "owner_id": "not-a-uuid",
                "document_id": DOC_ID,
            }
        },
        {
            "payload": {
                "job_id": JOB_ID,
                "owner_id": OWNER,
                "document_id": "not-a-uuid",
            }
        },
    ],
)
def test_workflow_strictly_validates_event_payload(event):
    with pytest.raises(NonRetryableError) as exc_info:
        validate_workflow_event(event)
    assert str(exc_info.value) == "invalid_workflow_event_payload"
    assert "secret-token" not in str(exc_info.value)


def test_workflow_accepts_event_object_with_payload_attribute():
    event = SimpleNamespace(
        payload={
            "job_id": JOB_ID,
            "owner_id": OWNER,
            "document_id": DOC_ID,
        }
    )
    assert validate_workflow_event(event) == {
        "job_id": JOB_ID,
        "owner_id": OWNER,
        "document_id": DOC_ID,
    }


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_workflow_terminal_jobs_are_safe_and_never_overwritten(
    monkeypatch, status
):
    state = FakeJobsState()
    state.jobs[JOB_ID] = make_job(
        status=status,
        stage="done",
        progress=100,
        summary_text="existing summary" if status == "completed" else None,
        error_code="existing_error" if status == "failed" else None,
        completed_at=COMPLETED_AT,
    )
    install(monkeypatch, state)

    result, step = run_summary_workflow(state)

    assert result == {
        "job_id": JOB_ID,
        "status": status,
        "terminal": True,
    }
    assert step.names == ["load-summary-job"]
    assert state.update_calls() == []
    assert state.jobs[JOB_ID].summary_text == (
        "existing summary" if status == "completed" else None
    )
    assert state.jobs[JOB_ID].error_code == (
        "existing_error" if status == "failed" else None
    )


def test_workflow_retry_from_running_is_idempotent_and_finishes_failed(
    monkeypatch,
):
    state = FakeJobsState()
    state.jobs[JOB_ID] = make_job(
        status="running",
        stage="running",
        progress=25,
        started_at=STARTED_AT,
    )
    install(monkeypatch, state)

    result, step = run_summary_workflow(state)

    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "mark-summary-pipeline-unavailable",
    ]
    assert result["status"] == "failed"
    assert state.jobs[JOB_ID].started_at == STARTED_AT
    assert state.jobs[JOB_ID].error_code == PIPELINE_NOT_IMPLEMENTED_ERROR_CODE
    updates = state.update_calls()
    assert len(updates) == 2
    assert updates[0][2]["from_statuses"] == ("queued",)
    assert updates[1][2]["from_statuses"] == ("running",)


@pytest.mark.parametrize(
    ("document", "expected_error"),
    [
        pytest.param(None, "source_document_missing", id="missing"),
        pytest.param(
            make_document(revoked_at=COMPLETED_AT),
            "source_document_revoked",
            id="revoked",
        ),
        pytest.param(
            make_document(owner_id=OTHER_OWNER),
            "source_document_mismatch",
            id="owner-mismatch",
        ),
    ],
)
def test_workflow_fails_job_for_missing_revoked_or_mismatched_document(
    monkeypatch, document, expected_error
):
    state = FakeJobsState()
    if document is None:
        state.documents.clear()
    else:
        state.documents[DOC_ID] = document
    install(monkeypatch, state)

    result, step = run_summary_workflow(state)

    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "fail-source-document",
    ]
    assert result["status"] == "failed"
    assert result["error_code"] == expected_error
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.stage == "failed"
    assert job.error_code == expected_error
    assert job.summary_text is None
    assert len(state.update_calls()) == 1
    assert state.update_calls()[0][2]["from_statuses"] == (
        "queued",
        "running",
    )


def test_workflow_rejects_job_ownership_or_document_mismatch(monkeypatch):
    state = FakeJobsState()
    state.jobs[JOB_ID] = make_job(owner_id=OTHER_OWNER)
    install(monkeypatch, state)

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow(state)
    assert str(exc_info.value) == "summary_job_mismatch"
    assert state.update_calls() == []
    assert OTHER_OWNER not in str(exc_info.value)

    state = FakeJobsState()
    state.load_error = SummaryJobsUnavailableError("owner_mismatch")
    install(monkeypatch, state)
    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow(state)
    assert str(exc_info.value) == "summary_job_mismatch"


def test_workflow_load_failures_do_not_update_unvalidated_jobs(monkeypatch):
    cases = [
        (
            SummaryJobsConfigError("missing_secret_key"),
            "summary_job_configuration_failed",
        ),
        (
            SummaryJobsUnauthorizedError("unauthorized"),
            "summary_job_authorization_failed",
        ),
        (
            SummaryJobsForbiddenError("forbidden"),
            "summary_job_authorization_failed",
        ),
        (
            SummaryJobsValidationError("invalid_job_id"),
            "summary_job_lookup_failed",
        ),
    ]
    for error, expected_code in cases:
        state = FakeJobsState()
        state.load_error = error
        install(monkeypatch, state)
        with pytest.raises(NonRetryableError) as exc_info:
            run_summary_workflow(state)
        assert str(exc_info.value) == expected_code
        assert state.update_calls() == []
        assert state.jobs[JOB_ID].status == "queued"


def test_workflow_missing_job_is_non_retryable_without_db_update(monkeypatch):
    state = FakeJobsState()
    state.jobs.clear()
    install(monkeypatch, state)
    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow(state)
    assert str(exc_info.value) == "summary_job_not_found"
    assert state.update_calls() == []


def test_workflow_source_document_recheck_failure_does_not_overwrite_terminal(
    monkeypatch,
):
    state = FakeJobsState()
    state.documents.clear()
    install(monkeypatch, state)

    result, _ = run_summary_workflow(state)
    assert result["status"] == "failed"

    state.documents.clear()
    state.jobs[JOB_ID] = make_job(
        status="failed",
        stage="failed",
        error_code="existing_terminal",
        completed_at=COMPLETED_AT,
    )
    result, step = run_summary_workflow(state)
    assert result == {
        "job_id": JOB_ID,
        "status": "failed",
        "terminal": True,
    }
    assert step.names == ["load-summary-job"]
    assert state.jobs[JOB_ID].error_code == "existing_terminal"


def test_workflow_transient_load_failure_remains_retryable_and_does_not_finalize(
    monkeypatch,
):
    state = FakeJobsState()
    state.load_failures = [SummaryJobsUnavailableError("timeout")]
    install(monkeypatch, state)

    with pytest.raises(SummaryJobsUnavailableError):
        run_summary_workflow(state)

    job = state.jobs[JOB_ID]
    assert job.status == "queued"
    assert job.error_code is None
    assert state.update_calls() == []
    assert [call[0] for call in state.calls] == ["load"]


def test_workflow_failure_before_running_after_valid_load_finalizes(
    monkeypatch,
):
    state = FakeJobsState()
    state.document_error = SummaryJobsUnavailableError("timeout")
    install(monkeypatch, state)

    with pytest.raises(SummaryJobsUnavailableError):
        run_summary_workflow(state)

    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.stage == "failed"
    assert job.error_code == "workflow_execution_failed"
    assert job.completed_at is not None
    assert job.summary_text is None
    updates = state.update_calls()
    assert len(updates) == 1
    assert updates[0][2]["from_statuses"] == ("queued", "running")
    assert updates[0][2]["error_code"] == "workflow_execution_failed"


def test_workflow_check_source_step_failure_finalizes_job(
    monkeypatch,
):
    state = FakeJobsState()
    state.document_error = RuntimeError("secret document failure body")
    install(monkeypatch, state)

    with pytest.raises(RuntimeError) as exc_info:
        run_summary_workflow(state)
    assert "secret document failure body" in str(exc_info.value)
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "workflow_execution_failed"
    assert "secret" not in job.error_code
    assert len(state.update_calls()) == 1


def test_workflow_failure_after_running_finalizes_running_job(monkeypatch):
    state = FakeJobsState()
    state.update_failures = [
        None,
        SummaryJobsUnavailableError("timeout"),
    ]
    install(monkeypatch, state)

    with pytest.raises(SummaryJobsUnavailableError):
        run_summary_workflow(state)

    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.stage == "failed"
    assert job.error_code == "summary_pipeline_not_implemented"
    assert job.started_at is not None
    updates = state.update_calls()
    assert len(updates) == 3
    assert updates[0][2]["status"] == "running"
    assert updates[1][2]["status"] == "failed"
    assert updates[1][2]["error_code"] == (
        "summary_pipeline_not_implemented"
    )
    assert updates[2][2]["status"] == "failed"
    assert updates[2][2]["error_code"] == (
        "summary_pipeline_not_implemented"
    )
    assert updates[2][2]["from_statuses"] == ("queued", "running")


def test_workflow_finalization_failure_is_surfaced_and_job_not_pretended(
    monkeypatch,
):
    state = FakeJobsState()
    state.update_failures = [
        None,
        SummaryJobsUnavailableError("timeout"),
        SummaryJobsUnavailableError("finalization_transport"),
    ]
    install(monkeypatch, state)

    with pytest.raises(SummaryJobsUnavailableError) as exc_info:
        run_summary_workflow(state)
    assert getattr(exc_info.value, "code", None) == "finalization_transport"
    job = state.jobs[JOB_ID]
    assert job.status == "running"
    assert job.error_code is None
    assert len(state.update_calls()) == 3


def test_workflow_finalization_only_succeeds_when_update_persists(
    monkeypatch,
):
    state = FakeJobsState()
    state.update_failures = [
        None,
        SummaryJobsUnavailableError("timeout"),
    ]

    def fail_finalization_update(job_id, kwargs):
        if (
            kwargs.get("status") == "failed"
            and kwargs.get("from_statuses") == ("queued", "running")
        ):
            state.force_update_none = True

    state.before_update = fail_finalization_update
    install(monkeypatch, state)

    with pytest.raises(Exception) as exc_info:
        run_summary_workflow(state)
    assert str(exc_info.value) == "summary_job_finalization_failed"
    assert state.jobs[JOB_ID].status == "running"


def test_workflow_transient_step_failure_can_retry_without_premature_failure(
    monkeypatch,
):
    state = FakeJobsState()
    state.load_failures = [
        SummaryJobsUnavailableError("timeout"),
        None,
    ]
    install(monkeypatch, state)

    class RetryingStep(FakeStep):
        async def _retry(self, func):
            first_error = None
            for attempt in range(2):
                try:
                    return await func()
                except Exception as exc:
                    if attempt == 0:
                        first_error = exc
                        continue
                    raise
            raise first_error

        def do(self, name, depends=None, concurrent=False, config=None):
            def decorator(func):
                async def wrapper():
                    self.names.append(name)
                    return await self._retry(func)

                return wrapper

            return decorator

    workflow = SummaryWorkflow(SimpleNamespace(), ENV)
    step = RetryingStep()
    result = asyncio.run(workflow.run(valid_event(), step))

    assert result["status"] == "failed"
    assert result["error_code"] == (
        "summary_pipeline_not_implemented"
    )
    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "mark-summary-pipeline-unavailable",
    ]
    assert state.jobs[JOB_ID].error_code == (
        "summary_pipeline_not_implemented"
    )


def test_workflow_transient_lookup_failure_exhausting_retries_remains_retryable(
    monkeypatch,
):
    state = FakeJobsState()
    state.load_failures = [
        SummaryJobsUnavailableError("timeout"),
        SummaryJobsUnavailableError("timeout"),
    ]
    install(monkeypatch, state)

    class RetryingStep(FakeStep):
        def do(self, name, depends=None, concurrent=False, config=None):
            def decorator(func):
                async def wrapper():
                    self.names.append(name)
                    try:
                        return await func()
                    except Exception:
                        return await func()

                return wrapper

            return decorator

    workflow = SummaryWorkflow(SimpleNamespace(), ENV)
    step = RetryingStep()
    with pytest.raises(SummaryJobsUnavailableError):
        asyncio.run(workflow.run(valid_event(), step))

    assert step.names == ["load-summary-job"]
    assert state.update_calls() == []
    job = state.jobs[JOB_ID]
    assert job.status == "queued"
    assert job.error_code is None


def test_workflow_transient_execution_failure_after_valid_load_is_finalized(
    monkeypatch,
):
    state = FakeJobsState()
    state.document_error = SummaryJobsUnavailableError("timeout")
    install(monkeypatch, state)

    with pytest.raises(SummaryJobsUnavailableError):
        run_summary_workflow(state)

    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "workflow_execution_failed"
    assert len(state.update_calls()) == 1


def test_workflow_failure_finalization_never_overwrites_terminal_job(
    monkeypatch,
):
    state = FakeJobsState()

    def complete_job_before_finalization(job_id, kwargs):
        if kwargs.get("error_code") == "workflow_execution_failed":
            state.jobs[job_id] = make_job(
                status="completed",
                stage="done",
                progress=100,
                summary_text="completed summary",
                completed_at=COMPLETED_AT,
            )

    state.before_update = complete_job_before_finalization
    state.document_error = RuntimeError("document failure")
    install(monkeypatch, state)

    with pytest.raises(RuntimeError):
        run_summary_workflow(state)

    job = state.jobs[JOB_ID]
    assert job.status == "completed"
    assert job.summary_text == "completed summary"
    assert job.error_code is None
    assert job.completed_at == COMPLETED_AT


def run_summary_workflow_with_step(state, step, event=None):
    workflow = SummaryWorkflow(SimpleNamespace(), ENV)
    result = asyncio.run(
        workflow.run(valid_event() if event is None else event, step)
    )
    return result, step


def test_start_transition_none_readback_queued_raises_and_finalizes(
    monkeypatch,
):
    state = FakeJobsState()
    state.update_none_sequence = [True]
    install(monkeypatch, state)
    step = FakeStep()

    with pytest.raises(summary_workflow._SummaryJobTransitionUnconfirmed):
        run_summary_workflow_with_step(state, step)

    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "finalize-summary-job-failure",
    ]
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "workflow_execution_failed"
    updates = state.update_calls()
    assert len(updates) == 2
    assert updates[1][2]["from_statuses"] == ("queued", "running")
    assert updates[1][2]["error_code"] == "workflow_execution_failed"


def test_start_transition_none_readback_running_accepted_as_nonterminal(
    monkeypatch,
):
    state = FakeJobsState()
    state.jobs[JOB_ID] = make_job(
        status="running",
        stage="running",
        started_at=STARTED_AT,
    )
    install(monkeypatch, state)
    step = FakeStep()

    result, _ = run_summary_workflow_with_step(state, step)

    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "mark-summary-pipeline-unavailable",
    ]
    assert result == {
        "job_id": JOB_ID,
        "status": "failed",
        "error_code": "summary_pipeline_not_implemented",
    }
    assert state.jobs[JOB_ID].status == "failed"


@pytest.mark.parametrize(
    ("document_setup", "expected_error"),
    [
        pytest.param(
            "missing",
            "source_document_missing",
            id="missing",
        ),
        pytest.param(
            "revoked",
            "source_document_revoked",
            id="revoked",
        ),
        pytest.param(
            "mismatch",
            "source_document_mismatch",
            id="mismatch",
        ),
    ],
)
@pytest.mark.parametrize("active_status", ["queued", "running"])
def test_source_failure_unconfirmed_readback_finalizes_with_source_code(
    monkeypatch, document_setup, expected_error, active_status
):
    state = FakeJobsState()
    if document_setup == "missing":
        state.documents.clear()
    elif document_setup == "revoked":
        state.documents[DOC_ID] = make_document(revoked_at=COMPLETED_AT)
    else:
        state.documents[DOC_ID] = make_document(owner_id=OTHER_OWNER)
    state.jobs[JOB_ID] = make_job(
        status=active_status,
        started_at=STARTED_AT if active_status == "running" else None,
    )
    state.update_none_sequence = [True]
    install(monkeypatch, state)
    step = FakeStep()

    with pytest.raises(summary_workflow._SummaryJobTransitionUnconfirmed):
        run_summary_workflow_with_step(state, step)

    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "fail-source-document",
        "finalize-summary-job-failure",
    ]
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == expected_error
    updates = state.update_calls()
    assert len(updates) == 2
    assert updates[1][2]["status"] == "failed"
    assert updates[1][2]["error_code"] == expected_error
    assert updates[1][2]["from_statuses"] == ("queued", "running")


def test_source_failure_unconfirmed_retry_then_succeeds(monkeypatch):
    state = FakeJobsState()
    state.documents.clear()
    state.update_none_sequence = [True, False]
    install(monkeypatch, state)
    step = FakeRetryingStep(retries=1)

    result, _ = run_summary_workflow_with_step(state, step)

    assert result == {
        "job_id": JOB_ID,
        "status": "failed",
        "error_code": "source_document_missing",
    }
    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "fail-source-document",
    ]
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "source_document_missing"
    assert len(state.update_calls()) == 2


def test_placeholder_unconfirmed_retry_then_succeeds(monkeypatch):
    state = FakeJobsState()
    state.update_none_sequence = [False, True, False]
    install(monkeypatch, state)
    step = FakeRetryingStep(retries=1)

    result, _ = run_summary_workflow_with_step(state, step)

    assert result == {
        "job_id": JOB_ID,
        "status": "failed",
        "error_code": "summary_pipeline_not_implemented",
    }
    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "mark-summary-pipeline-unavailable",
    ]
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "summary_pipeline_not_implemented"


def test_placeholder_unconfirmed_retry_exhaustion_finalizes_with_pipeline_code(
    monkeypatch,
):
    state = FakeJobsState()
    state.update_none_sequence = [False, True, True]
    install(monkeypatch, state)
    step = FakeRetryingStep(retries=1)

    with pytest.raises(summary_workflow._SummaryJobTransitionUnconfirmed):
        run_summary_workflow_with_step(state, step)

    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "mark-summary-pipeline-unavailable",
        "finalize-summary-job-failure",
    ]
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.stage == "failed"
    assert job.error_code == "summary_pipeline_not_implemented"
    updates = state.update_calls()
    assert len(updates) == 4
    assert updates[-1][2]["status"] == "failed"
    assert updates[-1][2]["error_code"] == (
        "summary_pipeline_not_implemented"
    )
    assert updates[-1][2]["from_statuses"] == ("queued", "running")


@pytest.mark.parametrize("terminal_status", ["completed", "failed"])
def test_source_failure_readback_terminal_preserved_without_overwrite(
    monkeypatch, terminal_status
):
    state = FakeJobsState()
    state.documents.clear()

    def make_terminal(job_id, kwargs):
        if kwargs.get("from_statuses") == ("queued", "running"):
            state.jobs[job_id] = make_job(
                status=terminal_status,
                stage="done",
                summary_text=(
                    "existing summary"
                    if terminal_status == "completed"
                    else None
                ),
                error_code=(
                    "existing_error"
                    if terminal_status == "failed"
                    else None
                ),
                completed_at=COMPLETED_AT,
            )

    state.before_update = make_terminal
    install(monkeypatch, state)
    step = FakeStep()

    result, _ = run_summary_workflow_with_step(state, step)

    assert result == {
        "job_id": JOB_ID,
        "status": terminal_status,
        "error_code": (
            "existing_error" if terminal_status == "failed" else None
        ),
        "terminal": True,
    }
    job = state.jobs[JOB_ID]
    assert job.status == terminal_status
    assert job.completed_at == COMPLETED_AT
    assert job.error_code == (
        "existing_error" if terminal_status == "failed" else None
    )


@pytest.mark.parametrize("terminal_status", ["completed", "failed"])
def test_placeholder_readback_terminal_preserved_without_overwrite(
    monkeypatch, terminal_status
):
    state = FakeJobsState()

    def make_terminal(job_id, kwargs):
        if kwargs.get("from_statuses") == ("running",):
            state.jobs[job_id] = make_job(
                status=terminal_status,
                stage="done",
                summary_text=(
                    "existing summary"
                    if terminal_status == "completed"
                    else None
                ),
                error_code=(
                    "existing_error"
                    if terminal_status == "failed"
                    else None
                ),
                completed_at=COMPLETED_AT,
            )

    state.before_update = make_terminal
    install(monkeypatch, state)
    step = FakeStep()

    result, _ = run_summary_workflow_with_step(state, step)

    assert result == {
        "job_id": JOB_ID,
        "status": terminal_status,
        "error_code": (
            "existing_error" if terminal_status == "failed" else None
        ),
        "terminal": True,
    }
    job = state.jobs[JOB_ID]
    assert job.status == terminal_status
    assert job.completed_at == COMPLETED_AT
    assert job.error_code == (
        "existing_error" if terminal_status == "failed" else None
    )


def test_start_readback_invalid_state_fails_closed_without_update(
    monkeypatch,
):
    state = FakeJobsState()

    def corrupt_state(job_id, kwargs):
        if kwargs.get("from_statuses") == ("queued",):
            state.jobs[job_id] = make_job(status="unexpected")

    state.before_update = corrupt_state
    install(monkeypatch, state)
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "summary_job_invalid_state"
    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
    ]
    assert len(state.update_calls()) == 1
    assert state.jobs[JOB_ID].status == "unexpected"


def test_source_fallback_finalization_persistence_failure_is_surfaced(
    monkeypatch,
):
    state = FakeJobsState()
    state.documents.clear()
    state.update_none_sequence = [True, True]
    install(monkeypatch, state)
    step = FakeStep()

    with pytest.raises(
        summary_workflow._SummaryJobFinalizationError
    ) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "summary_job_finalization_failed"
    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "fail-source-document",
        "finalize-summary-job-failure",
    ]
    assert state.jobs[JOB_ID].status == "queued"
