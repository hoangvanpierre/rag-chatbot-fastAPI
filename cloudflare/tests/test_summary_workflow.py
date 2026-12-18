"""Tests offline cho SummaryWorkflow (Task 2.2 placeholder)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from decimal import Decimal
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_search import (  # noqa: E402
    AISearchUnavailableError,
    ItemChunk,
    ItemChunkPage,
    ItemRecord,
)
from document_names import build_registry_item_key  # noqa: E402
from openrouter import (  # noqa: E402
    GenerationResult,
    OpenRouterError,
    OpenRouterUnavailableError,
)
import summary_workflow  # noqa: E402
from summary_workflow import (  # noqa: E402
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
    "CLOUDFLARE_ACCOUNT_ID": "acct-test",
    "CLOUDFLARE_API_TOKEN": "cf-api-token-test-not-real",
    "AI_SEARCH_INSTANCE": "ai-search-test",
    "OPENROUTER_API_KEY": "sk-or-test-not-real",
}
ITEM_KEY = build_registry_item_key(DOC_ID)
DOCUMENT_NAME = "report.pdf"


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
        self.configs: dict[str, object] = {}
        self.results: dict[str, object] = {}

    def do(self, name, depends=None, concurrent=False, config=None):
        def decorator(func):
            async def wrapper():
                self.names.append(name)
                self.configs[name] = config
                result = await func()
                self.results[name] = result
                return result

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
                self.configs[name] = config
                for attempt in range(self.retries + 1):
                    try:
                        result = await func()
                        self.results[name] = result
                        return result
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
        self.force_none_for_statuses: set[str] = set()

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
        if kwargs.get("status") in self.state.force_none_for_statuses:
            return None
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


def make_ai_chunk(
    index: int,
    *,
    text: str | None = None,
    include_extra_metadata: bool = True,
    **overrides,
) -> ItemChunk:
    metadata = {
        "document_id": DOC_ID,
        "document_name": DOCUMENT_NAME,
    }
    if include_extra_metadata:
        metadata["provider_private_field"] = "không được lưu vào step"
    values = {
        "chunk_id": f"chunk-{index}",
        "text": text if text is not None else f"nội dung chunk {index}",
        "item_key": ITEM_KEY,
        "item_metadata": metadata,
        "metadata_state": "valid",
        "metadata_verified": True,
        "item_timestamp": 1700000000.0 + index,
        "start_byte": index * 100,
        "end_byte": index * 100 + 99,
        "media_start_ms": None,
        "media_end_ms": None,
        "source_media_type": None,
    }
    values.update(overrides)
    return ItemChunk(**values)


def make_ai_item(**overrides) -> ItemRecord:
    values = {
        "id": "item-1",
        "key": ITEM_KEY,
        "status": "completed",
        "chunks_count": 1,
        "metadata": {
            "document_id": DOC_ID,
            "document_name": DOCUMENT_NAME,
        },
        "warnings": [],
    }
    values.update(overrides)
    return ItemRecord(**values)


_DEFAULT_ITEM = object()


class FakeAISearchState:
    def __init__(
        self,
        chunks: list[ItemChunk] | None = None,
        *,
        item: object = _DEFAULT_ITEM,
    ) -> None:
        self.chunks = (
            list(chunks) if chunks is not None else [make_ai_chunk(1)]
        )
        self.item = (
            make_ai_item(chunks_count=len(self.chunks))
            if item is _DEFAULT_ITEM
            else item
        )
        self.lookup_calls: list[str] = []
        self.page_calls: list[dict] = []
        self.lookup_error: Exception | None = None
        self.page_error: Exception | None = None
        self.lookup_failures: list[Exception | None] = []
        self.page_failures: list[Exception | None] = []
        self.page_factory = None


class FakeAISearchSession:
    def __init__(self, state: FakeAISearchState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def find_item_by_key(self, key, *, timeout=None):
        self.state.lookup_calls.append(key)
        if self.state.lookup_failures:
            error = self.state.lookup_failures.pop(0)
            if error is not None:
                raise error
        if self.state.lookup_error is not None:
            raise self.state.lookup_error
        return self.state.item

    async def list_item_chunks_page(
        self,
        item_id,
        item_key,
        document_id,
        document_name=None,
        *,
        offset=0,
        page_size=100,
        limit=None,
        timeout=None,
    ):
        self.state.page_calls.append(
            {
                "item_id": item_id,
                "item_key": item_key,
                "document_id": document_id,
                "document_name": document_name,
                "offset": offset,
                "page_size": page_size,
                "limit": limit,
                "timeout": timeout,
            }
        )
        if self.state.page_failures:
            error = self.state.page_failures.pop(0)
            if error is not None:
                raise error
        if self.state.page_error is not None:
            raise self.state.page_error
        if self.state.page_factory is not None:
            return self.state.page_factory(offset, page_size)
        page_chunks = self.state.chunks[offset : offset + page_size]
        return ItemChunkPage(
            chunks=list(page_chunks),
            offset=offset,
            limit=page_size,
            count=len(page_chunks),
            total=len(self.state.chunks),
        )


class FakeAISearchClientFactory:
    def __init__(self, state: FakeAISearchState) -> None:
        self.state = state

    def from_env(self, env, **kwargs):
        return FakeAISearchSession(self.state)


class FakeOpenRouterState:
    def __init__(
        self,
        *,
        fail_stage: str | None = None,
        fail_error: Exception | None = None,
        reduce_without_markers: bool = False,
        reduce_answer: str | None = None,
        omit_cost_calls: set[int] | None = None,
        omit_cost_details_calls: set[int] | None = None,
        after_complete=None,
    ) -> None:
        self.calls: list[list[dict]] = []
        self.map_calls: list[list[dict]] = []
        self.reduce_calls: list[list[dict]] = []
        self.fail_stage = fail_stage
        self.fail_error = fail_error or OpenRouterUnavailableError(
            "upstream secret response body"
        )
        self.failure_raised = False
        self.reduce_without_markers = reduce_without_markers
        self.reduce_answer = reduce_answer
        self.omit_cost_calls = omit_cost_calls or set()
        self.omit_cost_details_calls = omit_cost_details_calls or set()
        self.after_complete = after_complete


class FakeOpenRouterSession:
    def __init__(self, state: FakeOpenRouterState) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def complete(self, messages, *, max_tokens=None):
        self.state.calls.append(messages)
        user_content = messages[1]["content"]
        is_map = "[CHUNK id=" in user_content
        if is_map:
            self.state.map_calls.append(messages)
        else:
            self.state.reduce_calls.append(messages)
        stage = "map" if is_map else "reduce"
        if (
            self.state.fail_stage == stage
            and not self.state.failure_raised
        ):
            self.state.failure_raised = True
            raise self.state.fail_error
        if is_map:
            answer = f"Tóm tắt Map batch {len(self.state.map_calls)}."
        elif self.state.reduce_answer is not None:
            answer = self.state.reduce_answer
        elif self.state.reduce_without_markers:
            answer = "Tóm tắt Reduce thiếu trích dẫn."
        else:
            markers = re.findall(r"\[\[(M[0-9]+)\]\]", user_content)
            marker = markers[0] if markers else "M0"
            answer = f"Tóm tắt Reduce tổng hợp [[{marker}]]."
        call_index = len(self.state.calls)
        cost = (
            None
            if call_index in self.state.omit_cost_calls
            else Decimal("0.001")
        )
        cost_details = (
            None
            if call_index in self.state.omit_cost_details_calls
            else {"upstream": Decimal("0.0005")}
        )
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
        if cost is not None:
            usage["cost"] = "0.001"
        result = GenerationResult(
            answer=answer,
            model="openrouter/free",
            finish_reason="stop",
            generation_id=f"gen-{call_index}",
            provider="test-provider",
            usage=usage,
            cost=cost,
            cost_details=cost_details,
        )
        if self.state.after_complete is not None:
            self.state.after_complete(stage, call_index)
        return result


class FakeOpenRouterClientFactory:
    def __init__(self, state: FakeOpenRouterState) -> None:
        self.state = state

    def from_env(self, env, **kwargs):
        return FakeOpenRouterSession(self.state)


def install_ai_search(monkeypatch, state: FakeAISearchState) -> None:
    monkeypatch.setattr(
        summary_workflow,
        "AISearchClient",
        FakeAISearchClientFactory(state),
    )


def install_openrouter(monkeypatch, state: FakeOpenRouterState) -> None:
    monkeypatch.setattr(
        summary_workflow,
        "OpenRouterClient",
        FakeOpenRouterClientFactory(state),
    )


def install_pipeline(
    monkeypatch,
    jobs_state: FakeJobsState,
    *,
    search_state: FakeAISearchState | None = None,
    openrouter_state: FakeOpenRouterState | None = None,
):
    install(monkeypatch, jobs_state)
    search_state = search_state or FakeAISearchState()
    openrouter_state = openrouter_state or FakeOpenRouterState()
    install_ai_search(monkeypatch, search_state)
    install_openrouter(monkeypatch, openrouter_state)
    return search_state, openrouter_state


def run_summary_workflow_with_step(state, step, event=None):
    workflow = SummaryWorkflow(SimpleNamespace(), ENV)
    result = asyncio.run(
        workflow.run(valid_event() if event is None else event, step)
    )
    return result, step


def assert_completed_result(
    result,
    *,
    map_calls: int,
    reduce_calls: int,
    terminal: bool = False,
):
    assert result["job_id"] == JOB_ID
    assert result["status"] == "completed"
    assert result.get("terminal", False) is terminal
    usage = result["usage"]
    assert set(usage) == {"map", "reduce"}
    assert usage["map"]["map_calls"] == map_calls
    assert usage["reduce"]["reduce_calls"] == reduce_calls
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return usage


def test_workflow_executes_full_pipeline_and_persists_completed_job(
    monkeypatch,
):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 18)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    result, step = run_summary_workflow(state)

    assert_completed_result(result, map_calls=2, reduce_calls=1)
    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "verify-ai-search-item",
        "retrieve-chunks-page-0",
        "retrieve-chunks-page-1",
        "retrieve-chunks-page-2",
        "retrieve-chunks-page-3",
        "retrieve-chunks-page-4",
        "generate-map-batch-0",
        "generate-map-batch-1",
        "generate-reduce-batch-level-1-batch-0",
        "complete-summary-job",
    ]
    assert search_state.lookup_calls == [ITEM_KEY]
    assert [call["offset"] for call in search_state.page_calls] == [
        0,
        4,
        8,
        12,
        16,
    ]
    assert all(
        call["item_id"] == "item-1"
        and call["item_key"] == ITEM_KEY
        and call["document_id"] == DOC_ID
        and call["document_name"] == DOCUMENT_NAME
        and call["page_size"] == summary_workflow.WORKFLOW_CHUNK_PAGE_SIZE
        for call in search_state.page_calls
    )
    assert len(openrouter_state.map_calls) == 2
    assert len(openrouter_state.reduce_calls) == 1
    for name in (
        "generate-map-batch-0",
        "generate-map-batch-1",
        "generate-reduce-batch-level-1-batch-0",
    ):
        assert step.configs[name] == {"retries": {"limit": 0}}
    job = state.jobs[JOB_ID]
    assert job.status == "completed"
    assert job.stage == "completed"
    assert job.progress == 100
    assert job.summary_text == "Tóm tắt Reduce tổng hợp [[M0]]."
    assert job.error_code is None
    assert job.completed_at is not None
    assert job.started_at is not None
    assert [citation["citation_id"] for citation in job.citations] == [
        "M0",
        "M1",
    ]
    assert [
        provenance["chunk_id"]
        for provenance in job.citations[0]["provenance"]
    ] == [f"chunk-{index}" for index in range(1, 17)]
    assert [
        provenance["chunk_id"]
        for provenance in job.citations[1]["provenance"]
    ] == ["chunk-17"]
    assert all(
        "provider_private_field" not in provenance
        for citation in job.citations
        for provenance in citation["provenance"]
    )
    updates = state.update_calls()
    assert len(updates) == 2
    assert updates[0][2]["status"] == "running"
    assert updates[0][2]["from_statuses"] == ("queued",)
    assert updates[1][2]["status"] == "completed"
    assert updates[1][2]["from_statuses"] == ("running",)
    assert updates[1][2]["expected_owner_id"] == OWNER
    assert updates[1][2]["expected_document_id"] == DOC_ID
    assert updates[1][2]["progress"] == 100
    assert updates[1][2]["summary_text"] == job.summary_text
    assert updates[1][2]["citations"] == job.citations
    assert updates[1][2]["error_code"] is None
    assert updates[1][2]["completed_at"] is not None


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


def test_workflow_retry_from_running_is_idempotent_and_finishes_completed(
    monkeypatch,
):
    state = FakeJobsState()
    state.jobs[JOB_ID] = make_job(
        status="running",
        stage="running",
        progress=25,
        started_at=STARTED_AT,
    )
    install_pipeline(monkeypatch, state)

    result, step = run_summary_workflow(state)

    assert_completed_result(result, map_calls=1, reduce_calls=0)
    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "verify-ai-search-item",
        "retrieve-chunks-page-0",
        "generate-map-batch-0",
        "complete-summary-job",
    ]
    job = state.jobs[JOB_ID]
    assert job.status == "completed"
    assert job.started_at == STARTED_AT
    assert job.error_code is None
    updates = state.update_calls()
    assert len(updates) == 2
    assert updates[0][2]["from_statuses"] == ("queued",)
    assert updates[1][2]["status"] == "completed"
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
    install_pipeline(monkeypatch, state)

    with pytest.raises(SummaryJobsUnavailableError):
        run_summary_workflow(state)

    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.stage == "failed"
    assert job.error_code == "workflow_execution_failed"
    assert job.started_at is not None
    updates = state.update_calls()
    assert len(updates) == 3
    assert updates[0][2]["status"] == "running"
    assert updates[1][2]["status"] == "completed"
    assert updates[2][2]["status"] == "failed"
    assert updates[2][2]["error_code"] == "workflow_execution_failed"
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
    install_pipeline(monkeypatch, state)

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
    install_pipeline(monkeypatch, state)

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
    install_pipeline(monkeypatch, state)
    workflow = SummaryWorkflow(SimpleNamespace(), ENV)
    step = FakeRetryingStep(retries=1)
    result = asyncio.run(workflow.run(valid_event(), step))

    assert_completed_result(result, map_calls=1, reduce_calls=0)
    assert step.names[0] == "load-summary-job"
    assert state.jobs[JOB_ID].status == "completed"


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
    install_pipeline(monkeypatch, state)
    step = FakeStep()

    result, _ = run_summary_workflow_with_step(state, step)

    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "verify-ai-search-item",
        "retrieve-chunks-page-0",
        "generate-map-batch-0",
        "complete-summary-job",
    ]
    assert_completed_result(result, map_calls=1, reduce_calls=0)
    assert state.jobs[JOB_ID].status == "completed"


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


def test_read_only_chunk_retrieval_can_retry_before_generation(
    monkeypatch,
):
    state = FakeJobsState()
    search_state = FakeAISearchState([make_ai_chunk(1)])
    search_state.page_failures = [
        AISearchUnavailableError("secret transient upstream detail"),
        None,
    ]
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeRetryingStep(retries=1)

    result, _ = run_summary_workflow_with_step(state, step)

    assert_completed_result(result, map_calls=1, reduce_calls=0)
    assert len(openrouter_state.map_calls) == 1
    assert state.jobs[JOB_ID].status == "completed"


def test_completion_unconfirmed_exhaustion_finalizes_failed_job(
    monkeypatch,
):
    state = FakeJobsState()
    state.force_none_for_statuses = {"completed"}
    install_pipeline(monkeypatch, state)
    step = FakeRetryingStep(retries=1)

    with pytest.raises(summary_workflow._SummaryJobCompletionUnconfirmed):
        run_summary_workflow_with_step(state, step)

    assert step.names[-2:] == [
        "complete-summary-job",
        "finalize-summary-job-failure",
    ]
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.stage == "failed"
    assert job.error_code == "workflow_execution_failed"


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


def test_completion_readback_terminal_failed_preserved_without_overwrite(
    monkeypatch,
):
    state = FakeJobsState()

    def make_terminal(job_id, kwargs):
        if kwargs.get("from_statuses") == ("running",):
            state.jobs[job_id] = make_job(
                status="failed",
                stage="done",
                summary_text=None,
                error_code="existing_error",
                completed_at=COMPLETED_AT,
            )

    state.before_update = make_terminal
    install_pipeline(monkeypatch, state)
    step = FakeStep()

    result, _ = run_summary_workflow_with_step(state, step)

    assert result == {
        "job_id": JOB_ID,
        "status": "failed",
        "error_code": "existing_error",
        "terminal": True,
    }
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.completed_at == COMPLETED_AT
    assert job.error_code == "existing_error"


def test_completion_readback_terminal_completed_mismatch_not_confirmed(
    monkeypatch,
):
    state = FakeJobsState()

    def make_terminal(job_id, kwargs):
        if kwargs.get("from_statuses") == ("running",):
            state.jobs[job_id] = make_job(
                status="completed",
                stage="done",
                progress=100,
                summary_text="existing summary",
                error_code=None,
                completed_at=COMPLETED_AT,
            )

    state.before_update = make_terminal
    install_pipeline(monkeypatch, state)
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "summary_job_completion_not_confirmed"
    job = state.jobs[JOB_ID]
    assert job.status == "completed"
    assert job.summary_text == "existing summary"
    assert job.completed_at == COMPLETED_AT
    assert job.error_code is None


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


@pytest.mark.parametrize(
    ("item", "expected_code"),
    [
        pytest.param(None, "source_item_missing", id="missing"),
        pytest.param(
            make_ai_item(key="other-item-key"),
            "source_item_mismatch",
            id="wrong-key",
        ),
        pytest.param(
            make_ai_item(id=""),
            "source_item_mismatch",
            id="missing-item-id",
        ),
        pytest.param(
            make_ai_item(
                metadata={
                    "document_id": OTHER_OWNER,
                    "document_name": DOCUMENT_NAME,
                }
            ),
            "source_item_mismatch",
            id="wrong-document-id",
        ),
        pytest.param(
            make_ai_item(
                metadata={
                    "document_id": DOC_ID,
                    "document_name": "other.pdf",
                }
            ),
            "source_item_mismatch",
            id="wrong-document-name",
        ),
        pytest.param(
            make_ai_item(
                warnings=[
                    SimpleNamespace(affects_document_id=True)
                ]
            ),
            "source_item_unfilterable",
            id="unfilterable",
        ),
        pytest.param(
            make_ai_item(status="running"),
            "source_item_not_completed",
            id="non-completed",
        ),
        pytest.param(
            make_ai_item(status="error"),
            "source_item_not_completed",
            id="error-status",
        ),
        pytest.param(
            make_ai_item(chunks_count=0),
            "source_item_no_chunks",
            id="no-chunks",
        ),
        pytest.param(
            make_ai_item(chunks_count=1025),
            "source_item_too_large",
            id="too-many-chunks",
        ),
    ],
)
def test_workflow_rejects_missing_or_unverified_ai_search_item(
    monkeypatch, item, expected_code
):
    state = FakeJobsState()
    search_state = FakeAISearchState([make_ai_chunk(1)], item=item)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    result, step = run_summary_workflow(state)

    assert result == {
        "job_id": JOB_ID,
        "status": "failed",
        "error_code": expected_code,
    }
    assert step.names == [
        "load-summary-job",
        "check-source-document",
        "start-summary-job",
        "verify-ai-search-item",
        "fail-source-item",
    ]
    assert search_state.page_calls == []
    assert openrouter_state.calls == []
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.stage == "failed"
    assert job.error_code == expected_code
    assert job.summary_text is None
    assert job.citations == []
    assert job.completed_at is not None


def test_workflow_ai_search_lookup_failure_is_sanitized(monkeypatch):
    state = FakeJobsState()
    secret = (
        "RAW_PROVIDER_BODY secret-source-text sk-or-secret "
        "cf-api-token-test-not-real"
    )
    search_state = FakeAISearchState([make_ai_chunk(1)])
    search_state.lookup_error = RuntimeError(secret)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow(state)

    assert str(exc_info.value) == "source_item_lookup_failed"
    assert secret not in str(exc_info.value)
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "source_item_lookup_failed"
    assert job.summary_text is None
    assert openrouter_state.calls == []


def test_workflow_chunk_pagination_preserves_order_and_provenance(
    monkeypatch,
):
    state = FakeJobsState()
    chunks = [
        make_ai_chunk(
            1,
            start_byte=0,
            end_byte=99,
            item_timestamp=1700000001.0,
        ),
        make_ai_chunk(
            2,
            start_byte=200,
            end_byte=299,
            media_start_ms=1000,
            media_end_ms=2500,
            source_media_type="audio",
        ),
        make_ai_chunk(3),
        make_ai_chunk(4),
        make_ai_chunk(5),
    ]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    result, step = run_summary_workflow(state)

    assert_completed_result(result, map_calls=1, reduce_calls=0)
    assert [call["offset"] for call in search_state.page_calls] == [0, 4]
    assert len(openrouter_state.map_calls) == 1
    assert openrouter_state.reduce_calls == []
    assert "generate-reduce-batch-level-1-batch-0" not in step.names
    map_content = openrouter_state.map_calls[0][1]["content"]
    positions = [
        map_content.index(f"[CHUNK id=chunk-{index}]")
        for index in range(1, 6)
    ]
    assert positions == sorted(positions)
    for page_name in ("retrieve-chunks-page-0", "retrieve-chunks-page-1"):
        payload = step.results[page_name]
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        assert len(encoded) < 1024 * 1024
        assert "provider_private_field" not in encoded.decode("utf-8")
    job = state.jobs[JOB_ID]
    assert job.summary_text == "Tóm tắt Map batch 1."
    assert len(job.citations) == 1
    citation = job.citations[0]
    assert citation["citation_id"] == "M0"
    assert citation["map_batch_index"] == 0
    provenance = citation["provenance"]
    assert [item["chunk_id"] for item in provenance] == [
        "chunk-1",
        "chunk-2",
        "chunk-3",
        "chunk-4",
        "chunk-5",
    ]
    assert provenance[1]["start_byte"] == 200
    assert provenance[1]["end_byte"] == 299
    assert provenance[1]["media_start_ms"] == 1000
    assert provenance[1]["media_end_ms"] == 2500
    assert provenance[1]["source_media_type"] == "audio"
    assert provenance[0]["item_timestamp"] == 1700000001.0


def test_workflow_rejects_duplicate_chunk_ids_across_pages(monkeypatch):
    state = FakeJobsState()
    first_four = [make_ai_chunk(index) for index in range(1, 5)]
    duplicate = make_ai_chunk(1, text="duplicate text")
    chunks = [*first_four, duplicate]

    def page_factory(offset, page_size):
        page_chunks = first_four if offset == 0 else [duplicate]
        return ItemChunkPage(
            chunks=page_chunks,
            offset=offset,
            limit=page_size,
            count=len(page_chunks),
            total=5,
        )

    search_state = FakeAISearchState(
        chunks,
        item=make_ai_item(chunks_count=5),
    )
    search_state.page_factory = page_factory
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow(state)

    assert str(exc_info.value) == "source_chunks_invalid"
    assert [call["offset"] for call in search_state.page_calls] == [0, 4]
    assert openrouter_state.calls == []
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "source_chunks_invalid"


def test_workflow_rejects_duplicate_chunk_ids_within_page(monkeypatch):
    state = FakeJobsState()
    first = make_ai_chunk(1)
    duplicate = make_ai_chunk(1, text="duplicate text")

    def page_factory(offset, page_size):
        return ItemChunkPage(
            chunks=[first, duplicate],
            offset=offset,
            limit=page_size,
            count=2,
            total=2,
        )

    search_state = FakeAISearchState(
        [first, duplicate],
        item=make_ai_item(chunks_count=2),
    )
    search_state.page_factory = page_factory
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "source_chunks_invalid"
    assert "retrieve-chunks-page-0" not in step.results
    assert openrouter_state.calls == []
    assert state.jobs[JOB_ID].error_code == "source_chunks_invalid"


def test_workflow_rejects_inconsistent_chunk_total(monkeypatch):
    state = FakeJobsState()
    chunk = make_ai_chunk(1)

    def page_factory(offset, page_size):
        return ItemChunkPage(
            chunks=[chunk],
            offset=offset,
            limit=page_size,
            count=1,
            total=3,
        )

    search_state = FakeAISearchState([chunk])
    search_state.page_factory = page_factory
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "source_chunks_incomplete"
    assert "retrieve-chunks-page-0" not in step.results
    assert openrouter_state.calls == []
    assert state.jobs[JOB_ID].error_code == "source_chunks_incomplete"


def test_workflow_rejects_short_non_final_chunk_page(monkeypatch):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 6)]

    def page_factory(offset, page_size):
        if offset == 0:
            page_chunks = chunks[:2]
        else:
            page_chunks = chunks[offset : offset + page_size]
        return ItemChunkPage(
            chunks=page_chunks,
            offset=offset,
            limit=page_size,
            count=len(page_chunks),
            total=len(chunks),
        )

    search_state = FakeAISearchState(chunks)
    search_state.page_factory = page_factory
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "source_chunks_invalid"
    assert [call["offset"] for call in search_state.page_calls] == [0]
    assert "retrieve-chunks-page-0" not in step.results
    assert openrouter_state.calls == []
    assert state.jobs[JOB_ID].error_code == "source_chunks_invalid"


def test_workflow_accepts_final_partial_chunk_page(monkeypatch):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 6)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    result, _ = run_summary_workflow_with_step(state, step)

    assert_completed_result(result, map_calls=1, reduce_calls=0)
    assert [call["offset"] for call in search_state.page_calls] == [0, 4]
    assert step.results["retrieve-chunks-page-0"]["count"] == 4
    assert step.results["retrieve-chunks-page-1"]["count"] == 1
    job = state.jobs[JOB_ID]
    assert [
        item["chunk_id"]
        for item in job.citations[0]["provenance"]
    ] == [f"chunk-{index}" for index in range(1, 6)]


def test_workflow_rejects_inconsistent_chunk_page_offset(monkeypatch):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 9)]

    def page_factory(offset, page_size):
        return ItemChunkPage(
            chunks=chunks[:4],
            offset=offset + 1,
            limit=page_size,
            count=4,
            total=len(chunks),
        )

    search_state = FakeAISearchState(chunks)
    search_state.page_factory = page_factory
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "source_chunks_invalid"
    assert [call["offset"] for call in search_state.page_calls] == [0]
    assert "retrieve-chunks-page-0" not in step.results
    assert openrouter_state.calls == []
    assert state.jobs[JOB_ID].error_code == "source_chunks_invalid"


@pytest.mark.parametrize(
    ("chunk_count", "expected_error"),
    [
        pytest.param(8, None, id="at-page-chunk-budget"),
        pytest.param(9, "source_item_too_large", id="beyond-page-chunk-budget"),
    ],
)
def test_workflow_enforces_max_supported_chunk_budget_before_pages(
    monkeypatch, chunk_count, expected_error
):
    monkeypatch.setattr(summary_workflow, "MAX_WORKFLOW_CHUNK_PAGES", 2)
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, chunk_count + 1)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    if expected_error is None:
        result, _ = run_summary_workflow(state)
        assert_completed_result(result, map_calls=1, reduce_calls=0)
        assert [call["offset"] for call in search_state.page_calls] == [
            0,
            4,
        ]
        assert len(openrouter_state.map_calls) == 1
    else:
        result, step = run_summary_workflow(state)
        assert result == {
            "job_id": JOB_ID,
            "status": "failed",
            "error_code": expected_error,
        }
        assert search_state.page_calls == []
        assert openrouter_state.calls == []
        assert step.names[-1] == "fail-source-item"


@pytest.mark.parametrize(
    ("chunk_count", "expected_error"),
    [
        pytest.param(12, None, id="at-step-budget"),
        pytest.param(
            13, "workflow_step_limit_exceeded", id="beyond-step-budget"
        ),
    ],
)
def test_workflow_enforces_step_budget_before_pages_and_paid_calls(
    monkeypatch, chunk_count, expected_error
):
    monkeypatch.setattr(summary_workflow, "MAX_WORKFLOW_STEPS", 140)
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, chunk_count + 1)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    if expected_error is None:
        result, _ = run_summary_workflow(state)
        assert_completed_result(result, map_calls=1, reduce_calls=0)
        assert [call["offset"] for call in search_state.page_calls] == [
            0,
            4,
            8,
        ]
        assert len(openrouter_state.map_calls) == 1
    else:
        with pytest.raises(NonRetryableError) as exc_info:
            run_summary_workflow(state)
        assert str(exc_info.value) == expected_error
        assert search_state.page_calls == []
        assert openrouter_state.calls == []
        assert state.jobs[JOB_ID].status == "failed"
        assert state.jobs[JOB_ID].error_code == expected_error


def test_workflow_rejects_oversized_individual_chunk_before_persisting_page(
    monkeypatch,
):
    state = FakeJobsState()
    chunk = make_ai_chunk(1, text="x" * 40_000)
    search_state = FakeAISearchState([chunk])
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "source_chunk_too_large"
    assert "retrieve-chunks-page-0" not in step.results
    assert openrouter_state.calls == []
    assert state.jobs[JOB_ID].error_code == "source_chunk_too_large"


def test_workflow_rejects_oversized_serialized_chunk_page(monkeypatch):
    monkeypatch.setattr(summary_workflow, "WORKFLOW_CHUNK_PAGE_SIZE", 50)
    state = FakeJobsState()
    chunks = [
        make_ai_chunk(index, text="x" * 22_000)
        for index in range(1, 51)
    ]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "source_chunks_page_too_large"
    assert "retrieve-chunks-page-0" not in step.results
    assert openrouter_state.calls == []
    assert state.jobs[JOB_ID].error_code == "source_chunks_page_too_large"


def test_workflow_multi_level_reduce_preserves_carry_forward_and_citations(
    monkeypatch,
):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 130)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    map_usage_calls = []
    reduce_usage_calls = []
    real_aggregate_map_usage = summary_workflow.aggregate_map_usage
    real_aggregate_reduce_usage = (
        summary_workflow.aggregate_reduce_usage
    )

    def spy_aggregate_map_usage(results):
        aggregate = real_aggregate_map_usage(results)
        map_usage_calls.append(aggregate)
        return aggregate

    def spy_aggregate_reduce_usage(results):
        aggregate = real_aggregate_reduce_usage(results)
        reduce_usage_calls.append(aggregate)
        return aggregate

    monkeypatch.setattr(
        summary_workflow,
        "aggregate_map_usage",
        spy_aggregate_map_usage,
    )
    monkeypatch.setattr(
        summary_workflow,
        "aggregate_reduce_usage",
        spy_aggregate_reduce_usage,
    )

    result, step = run_summary_workflow(state)

    assert_completed_result(result, map_calls=9, reduce_calls=2)
    assert result["usage"]["map"]["cost"] == "0.009"
    assert result["usage"]["map"]["cost_complete"] is True
    assert result["usage"]["map"]["prompt_tokens"] == 90
    assert result["usage"]["map"]["completion_tokens"] == 45
    assert result["usage"]["map"]["total_tokens"] == 135
    assert result["usage"]["map"]["cost_details"] == {
        "upstream": "0.0045"
    }
    assert result["usage"]["reduce"]["cost"] == "0.002"
    assert result["usage"]["reduce"]["cost_complete"] is True
    assert result["usage"]["reduce"]["prompt_tokens"] == 20
    assert result["usage"]["reduce"]["completion_tokens"] == 10
    assert result["usage"]["reduce"]["total_tokens"] == 30
    assert result["usage"]["reduce"]["cost_details"] == {
        "upstream": "0.0010"
    }
    assert len(openrouter_state.map_calls) == 9
    assert len(openrouter_state.reduce_calls) == 2
    assert "generate-reduce-batch-level-1-batch-0" in step.names
    assert "generate-reduce-batch-level-2-batch-0" in step.names
    assert "generate-reduce-batch-level-1-batch-1" not in step.names
    level1_content = openrouter_state.reduce_calls[0][1]["content"]
    assert "[NGUỒN M0]" in level1_content
    assert "[NGUỒN M7]" in level1_content
    assert "[NGUỒN M8]" not in level1_content
    level2_content = openrouter_state.reduce_calls[1][1]["content"]
    assert "[NGUỒN R1-0]" in level2_content
    assert "[NGUỒN M8]" in level2_content
    job = state.jobs[JOB_ID]
    assert job.status == "completed"
    assert job.summary_text == "Tóm tắt Reduce tổng hợp [[M0]]."
    assert [citation["citation_id"] for citation in job.citations] == [
        f"M{index}" for index in range(9)
    ]
    all_provenance_ids = [
        item["chunk_id"]
        for citation in job.citations
        for item in citation["provenance"]
    ]
    assert all_provenance_ids == [
        f"chunk-{index}" for index in range(1, 130)
    ]
    assert all(
        citation["map_batch_index"] == index
        for index, citation in enumerate(job.citations)
    )
    assert len(map_usage_calls) == 1
    assert map_usage_calls[0].map_calls == 9
    assert map_usage_calls[0].cost == Decimal("0.009")
    assert len(reduce_usage_calls) == 1
    assert reduce_usage_calls[0].reduce_calls == 2
    assert reduce_usage_calls[0].cost == Decimal("0.002")
    for name in (
        "generate-map-batch-0",
        "generate-map-batch-8",
        "generate-reduce-batch-level-1-batch-0",
        "generate-reduce-batch-level-2-batch-0",
    ):
        assert step.configs[name] == {"retries": {"limit": 0}}


def test_single_map_result_passes_through_without_reduce_generation(
    monkeypatch,
):
    state = FakeJobsState()
    chunks = [make_ai_chunk(1)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    result, _ = run_summary_workflow_with_step(state, step)

    assert_completed_result(result, map_calls=1, reduce_calls=0)
    assert result["usage"]["map"]["cost"] == "0.001"
    assert result["usage"]["reduce"]["cost"] == "0"
    assert result["usage"]["reduce"]["cost_complete"] is True
    assert result["usage"]["reduce"]["cost_details"] is None
    assert result["usage"]["reduce"]["cost_details_complete"] is True
    assert len(openrouter_state.map_calls) == 1
    assert openrouter_state.reduce_calls == []
    assert all(
        not name.startswith("generate-reduce")
        for name in step.names
    )
    job = state.jobs[JOB_ID]
    assert job.summary_text == "Tóm tắt Map batch 1."
    assert [citation["citation_id"] for citation in job.citations] == [
        "M0"
    ]
    assert [
        item["chunk_id"]
        for item in job.citations[0]["provenance"]
    ] == ["chunk-1"]


def test_map_generation_failure_is_sanitized_and_no_retry(
    monkeypatch,
):
    state = FakeJobsState()
    secret = (
        "SECRET_SOURCE_TEXT RAW_PROMPT sk-or-test-not-real "
        "raw-upstream-response-body"
    )
    search_state = FakeAISearchState([make_ai_chunk(1)])
    openrouter_state = FakeOpenRouterState(
        fail_stage="map",
        fail_error=OpenRouterUnavailableError(secret),
    )
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "map_generation_failed"
    assert secret not in str(exc_info.value)
    assert len(openrouter_state.map_calls) == 1
    assert step.configs["generate-map-batch-0"] == {
        "retries": {"limit": 0}
    }
    assert step.names[-1] == "finalize-summary-job-failure"
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.stage == "failed"
    assert job.error_code == "map_generation_failed"
    assert job.summary_text is None
    assert job.citations == []
    assert job.completed_at is not None
    assert secret not in job.error_code
    assert secret not in str(job.summary_text)


def test_reduce_generation_failure_is_sanitized_and_no_duplicate_map_calls(
    monkeypatch,
):
    state = FakeJobsState()
    secret = (
        "SECRET_DOCUMENT_TEXT SECRET_PROMPT sk-or-secret-key "
        "raw-reduce-upstream-body"
    )
    chunks = [make_ai_chunk(index) for index in range(1, 18)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState(
        fail_stage="reduce",
        fail_error=OpenRouterError(secret),
    )
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "reduce_generation_failed"
    assert secret not in str(exc_info.value)
    assert len(openrouter_state.map_calls) == 2
    assert len(openrouter_state.reduce_calls) == 1
    assert step.configs[
        "generate-reduce-batch-level-1-batch-0"
    ] == {"retries": {"limit": 0}}
    assert step.names[-1] == "finalize-summary-job-failure"
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "reduce_generation_failed"
    assert job.summary_text is None
    assert job.citations == []
    assert job.completed_at is not None
    assert secret not in job.error_code
    assert secret not in str(job.summary_text)


@pytest.mark.parametrize(
    "reduce_answer",
    [
        pytest.param(None, id="missing-marker"),
        pytest.param("Tóm tắt [[M99]].", id="fabricated-marker"),
        pytest.param("Tóm tắt [[M0]] [[.", id="malformed-marker"),
    ],
)
def test_reduce_rejects_missing_fabricated_or_malformed_citations(
    monkeypatch, reduce_answer
):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 18)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState(
        reduce_without_markers=reduce_answer is None,
        reduce_answer=reduce_answer,
    )
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow(state)

    assert str(exc_info.value) == "reduce_citation_invalid"
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "reduce_citation_invalid"
    assert job.summary_text is None
    assert job.citations == []


def test_completion_update_none_readback_confirms_matching_completed_job(
    monkeypatch,
):
    state = FakeJobsState()

    def complete_during_update(job_id, kwargs):
        if kwargs.get("status") == "completed":
            current = state.jobs[job_id]
            state.jobs[job_id] = replace(
                current,
                status="completed",
                stage="completed",
                progress=100,
                summary_text=kwargs["summary_text"],
                citations=list(kwargs["citations"]),
                error_code=None,
                completed_at=kwargs["completed_at"],
                updated_at=COMPLETED_AT,
            )

    state.before_update = complete_during_update
    install_pipeline(monkeypatch, state)
    step = FakeStep()

    result, _ = run_summary_workflow_with_step(state, step)

    assert_completed_result(
        result, map_calls=1, reduce_calls=0, terminal=True
    )
    assert step.names[-1] == "complete-summary-job"
    job = state.jobs[JOB_ID]
    assert job.status == "completed"
    assert job.stage == "completed"
    assert job.progress == 100
    assert job.summary_text == "Tóm tắt Map batch 1."
    assert job.error_code is None
    assert job.completed_at is not None
    assert job.citations[0]["citation_id"] == "M0"


def test_completion_update_none_active_readback_fails_closed(
    monkeypatch,
):
    state = FakeJobsState()
    state.force_none_for_statuses = {"completed"}
    install_pipeline(monkeypatch, state)
    step = FakeStep()

    with pytest.raises(summary_workflow._SummaryJobCompletionUnconfirmed):
        run_summary_workflow_with_step(state, step)

    assert any(
        call[0] == "get"
        and call[1] == JOB_ID
        and call[2] == OWNER
        and call[3] == DOC_ID
        for call in state.calls
    )
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == "workflow_execution_failed"
    updates = state.update_calls()
    assert updates[1][2]["status"] == "completed"
    assert updates[1][2]["from_statuses"] == ("running",)
    assert updates[2][2]["status"] == "failed"


def test_completion_readback_missing_job_fails_closed_without_fake_success(
    monkeypatch,
):
    state = FakeJobsState()

    def remove_job_during_completion(job_id, kwargs):
        if kwargs.get("status") == "completed":
            state.jobs.pop(job_id, None)

    state.before_update = remove_job_during_completion
    install_pipeline(monkeypatch, state)
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "summary_job_not_found"
    assert "finalize-summary-job-failure" not in step.names
    assert JOB_ID not in state.jobs


def test_durable_step_cache_prevents_duplicate_generation_after_retry(
    monkeypatch,
):
    class CachingStep(FakeStep):
        def __init__(self) -> None:
            super().__init__()
            self.cache: dict[str, object] = {}

        def do(self, name, depends=None, concurrent=False, config=None):
            def decorator(func):
                async def wrapper():
                    self.names.append(name)
                    self.configs[name] = config
                    if name in self.cache:
                        result = self.cache[name]
                        self.results[name] = result
                        return result
                    result = await func()
                    self.cache[name] = result
                    self.results[name] = result
                    return result

                return wrapper

            return decorator

    state = FakeJobsState()
    state.update_failures = [
        None,
        SummaryJobsUnavailableError("completion timeout"),
        SummaryJobsUnavailableError("finalize timeout"),
    ]
    search_state = FakeAISearchState([make_ai_chunk(1)])
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    step = CachingStep()
    workflow = SummaryWorkflow(SimpleNamespace(), ENV)

    with pytest.raises(SummaryJobsUnavailableError):
        asyncio.run(workflow.run(valid_event(), step))

    assert state.jobs[JOB_ID].status == "running"
    assert len(openrouter_state.map_calls) == 1
    assert "generate-map-batch-0" in step.cache
    assert "complete-summary-job" not in step.cache

    result = asyncio.run(workflow.run(valid_event(), step))

    assert_completed_result(result, map_calls=1, reduce_calls=0)
    assert len(openrouter_state.map_calls) == 1
    assert len(openrouter_state.reduce_calls) == 0
    assert state.jobs[JOB_ID].status == "completed"
    assert step.names.count("generate-map-batch-0") == 2


def test_workflow_rejects_reduce_limit_before_paid_generation(monkeypatch):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 34)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )
    from summary_reduce import SummaryReduceConfig

    monkeypatch.setattr(
        summary_workflow,
        "SummaryReduceConfig",
        lambda: SummaryReduceConfig(
            max_units_per_reduce_batch=2,
            max_reduce_calls_per_document=1,
        ),
    )
    step = FakeStep()

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow_with_step(state, step)

    assert str(exc_info.value) == "reduce_call_limit_exceeded"
    assert openrouter_state.calls == []
    assert "generate-map-batch-0" not in step.names
    assert state.jobs[JOB_ID].error_code == "reduce_call_limit_exceeded"


def _mutate_source_document(state: FakeJobsState, mutation: str) -> None:
    if mutation == "revoked":
        state.documents[DOC_ID] = make_document(
            revoked_at=COMPLETED_AT
        )
    elif mutation == "owner_mismatch":
        state.documents[DOC_ID] = make_document(owner_id=OTHER_OWNER)
    else:
        raise AssertionError(f"unknown mutation: {mutation}")


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        pytest.param(
            "revoked", "source_document_revoked", id="revoked"
        ),
        pytest.param(
            "owner_mismatch",
            "source_document_mismatch",
            id="owner-mismatch",
        ),
    ],
)
def test_source_revalidated_before_first_map_generation(
    monkeypatch, mutation, expected_code
):
    state = FakeJobsState()
    chunk = make_ai_chunk(1)
    search_state = FakeAISearchState([chunk])
    mutated = {"done": False}

    def page_factory(offset, page_size):
        if not mutated["done"]:
            mutated["done"] = True
            _mutate_source_document(state, mutation)
        return ItemChunkPage(
            chunks=[chunk],
            offset=offset,
            limit=page_size,
            count=1,
            total=1,
        )

    search_state.page_factory = page_factory
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow(state)

    assert str(exc_info.value) == expected_code
    assert openrouter_state.map_calls == []
    assert openrouter_state.reduce_calls == []
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == expected_code
    assert job.summary_text is None
    assert job.citations == []


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        pytest.param(
            "revoked", "source_document_revoked", id="revoked"
        ),
        pytest.param(
            "owner_mismatch",
            "source_document_mismatch",
            id="owner-mismatch",
        ),
    ],
)
def test_source_revalidated_between_map_and_reduce_generation(
    monkeypatch, mutation, expected_code
):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 18)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    mutated = {"done": False}

    def after_complete(stage, call_index):
        if (
            stage == "map"
            and len(openrouter_state.map_calls) == 2
            and not mutated["done"]
        ):
            mutated["done"] = True
            _mutate_source_document(state, mutation)

    openrouter_state.after_complete = after_complete
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow(state)

    assert str(exc_info.value) == expected_code
    assert len(openrouter_state.map_calls) == 2
    assert openrouter_state.reduce_calls == []
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == expected_code
    assert job.summary_text is None
    assert job.citations == []


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        pytest.param(
            "revoked", "source_document_revoked", id="revoked"
        ),
        pytest.param(
            "owner_mismatch",
            "source_document_mismatch",
            id="owner-mismatch",
        ),
    ],
)
def test_source_revalidated_before_completion_persistence(
    monkeypatch, mutation, expected_code
):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 18)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    mutated = {"done": False}

    def after_complete(stage, call_index):
        if stage == "reduce" and not mutated["done"]:
            mutated["done"] = True
            _mutate_source_document(state, mutation)

    openrouter_state.after_complete = after_complete
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    with pytest.raises(NonRetryableError) as exc_info:
        run_summary_workflow(state)

    assert str(exc_info.value) == expected_code
    assert len(openrouter_state.map_calls) == 2
    assert len(openrouter_state.reduce_calls) == 1
    job = state.jobs[JOB_ID]
    assert job.status == "failed"
    assert job.error_code == expected_code
    assert job.summary_text is None
    assert job.citations == []
    assert all(
        update[2].get("status") != "completed"
        for update in state.update_calls()
    )


def test_source_revalidation_runs_before_each_generation_and_completion(
    monkeypatch,
):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 18)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState()
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    result, _ = run_summary_workflow(state)

    assert_completed_result(result, map_calls=2, reduce_calls=1)
    document_calls = [
        call for call in state.calls if call[0] == "document"
    ]
    assert len(document_calls) == 5
    assert all(
        call[1] == DOC_ID and call[2] == OWNER
        for call in document_calls
    )


def test_workflow_result_usage_preserves_incomplete_cost_metadata(
    monkeypatch,
):
    state = FakeJobsState()
    chunks = [make_ai_chunk(index) for index in range(1, 18)]
    search_state = FakeAISearchState(chunks)
    openrouter_state = FakeOpenRouterState(
        omit_cost_calls={1, 3},
        omit_cost_details_calls={2, 3},
    )
    install_pipeline(
        monkeypatch,
        state,
        search_state=search_state,
        openrouter_state=openrouter_state,
    )

    result, _ = run_summary_workflow(state)
    usage = assert_completed_result(
        result, map_calls=2, reduce_calls=1
    )

    map_usage = usage["map"]
    assert map_usage["prompt_tokens"] == 20
    assert map_usage["completion_tokens"] == 10
    assert map_usage["total_tokens"] == 30
    assert map_usage["cost"] is None
    assert map_usage["cost_complete"] is False
    assert map_usage["known_cost_subtotal"] == "0.001"
    assert map_usage["missing_cost_calls"] == 1
    assert map_usage["cost_details"] is None
    assert map_usage["cost_details_complete"] is False
    assert len(map_usage["generations"]) == 2
    assert map_usage["generations"][0]["cost"] is None
    assert map_usage["generations"][0]["cost_details"] == {
        "upstream": "0.0005"
    }
    assert map_usage["generations"][0]["cost_details_complete"] is True
    assert map_usage["generations"][1]["cost"] == "0.001"
    assert map_usage["generations"][1]["cost_details"] is None
    assert map_usage["generations"][1]["cost_details_complete"] is False

    reduce_usage = usage["reduce"]
    assert reduce_usage["prompt_tokens"] == 10
    assert reduce_usage["completion_tokens"] == 5
    assert reduce_usage["total_tokens"] == 15
    assert reduce_usage["cost"] is None
    assert reduce_usage["cost_complete"] is False
    assert reduce_usage["known_cost_subtotal"] == "0"
    assert reduce_usage["missing_cost_calls"] == 1
    assert reduce_usage["cost_details"] is None
    assert reduce_usage["cost_details_complete"] is False
    assert len(reduce_usage["generations"]) == 1
    assert reduce_usage["generations"][0]["cost"] is None
    assert reduce_usage["generations"][0]["cost_details"] is None

    serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
    usage_serialized = json.dumps(
        usage, ensure_ascii=False, allow_nan=False
    )
    assert "Decimal" not in serialized
    assert "Tóm tắt" not in usage_serialized
    assert "nội dung chunk" not in usage_serialized
    assert "CONTEXT" not in usage_serialized
    assert ENV["OPENROUTER_API_KEY"] not in usage_serialized
    assert ENV["SUPABASE_SECRET_KEY"] not in usage_serialized
