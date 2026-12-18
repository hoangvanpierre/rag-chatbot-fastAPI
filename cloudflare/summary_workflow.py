"""Cloudflare Python Workflow cho tổng hợp tài liệu theo Map-Reduce.

Workflow chịu trách nhiệm điều phối các bước bền vững: xác minh job/tài liệu,
xác minh item AI Search, lấy chunk theo trang, lập kế hoạch và gọi Map/Reduce
đã được phê duyệt, rồi lưu trạng thái hoàn tất. Các bước sinh bằng OpenRouter
chỉ chạy một lần cho mỗi batch và không tự động retry để tránh trùng chi phí.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

try:  # Runtime Workers thật
    from workers import WorkflowEntrypoint
except Exception:  # pragma: no cover - fallback cho CPython/unit test
    class WorkflowEntrypoint:  # type: ignore[no-redef]
        def __init__(self, ctx: object, env: object) -> None:
            self.ctx = ctx
            self.env = env

try:
    from workers.workflows import NonRetryableError
except Exception:  # pragma: no cover - fallback cho CPython/unit test
    class NonRetryableError(Exception):  # type: ignore[no-redef]
        pass

from ai_search import (
    AISearchClient,
    AISearchConfigError,
    AISearchError,
    AISearchUnavailableError,
    ItemChunk,
    ItemChunkPage,
    MAX_ITEM_CHUNKS,
    MAX_ITEM_CHUNK_TOTAL_TEXT_BYTES,
)
from document_names import build_registry_item_key
from openrouter import OpenRouterClient
import summary_map as summary_map_module
from summary_map import (
    InputBudgetExceededError,
    MapResult,
    SummaryMapConfig,
    SummaryMapError,
    aggregate_map_usage,
    generate_map_batch,
    plan_map_batches,
)
from summary_pipeline import (
    SummaryPipelinePayloadError,
    ensure_step_result_size,
    map_error_code,
    reconstruct_chunk_page,
    reconstruct_map_result,
    reconstruct_reduce_result,
    reduce_error_code,
    serialize_chunk_page,
)
from summary_reduce import (
    ReduceDocumentResult,
    SummaryReduceConfig,
    SummaryReduceError,
    aggregate_reduce_usage,
    generate_reduce_batch,
    map_results_to_reduce_units,
    plan_reduce_batches,
    reduce_result_to_unit,
)
from supabase_summary_jobs import (
    SummaryJobsClient,
    SummaryJobsConfigError,
    SummaryJobsError,
    SummaryJobsForbiddenError,
    SummaryJobsUnauthorizedError,
    SummaryJobsValidationError,
    validate_document_id,
    validate_job_id,
    validate_owner_id,
)

PIPELINE_NOT_IMPLEMENTED_ERROR_CODE = "summary_pipeline_not_implemented"
FAILURE_FINALIZATION_ERROR_CODE = "workflow_execution_failed"
SUMMARY_JOB_ACTIVE_STATUSES = frozenset({"queued", "running"})
SUMMARY_JOB_TERMINAL_STATUSES = frozenset({"completed", "failed"})
SUMMARY_JOB_VALID_STATUSES = (
    SUMMARY_JOB_ACTIVE_STATUSES | SUMMARY_JOB_TERMINAL_STATUSES
)
SUMMARY_JOB_TRANSITION_UNCONFIRMED_CODE = (
    "summary_job_transition_unconfirmed"
)
SUMMARY_JOB_COMPLETION_UNCONFIRMED_CODE = (
    "summary_job_completion_unconfirmed"
)
SUMMARY_JOB_COMPLETION_NOT_CONFIRMED_CODE = (
    "summary_job_completion_not_confirmed"
)
COMPLETED_STAGE = "completed"
WORKFLOW_CHUNK_PAGE_SIZE = 4
MAX_WORKFLOW_CHUNK_PAGES = 256
MAX_WORKFLOW_STEPS = 1024
# Ước lượng bao phủ các bước điều khiển/finalization: load, check source,
# start, verify item, complete, finalize và các nhánh fail-source.
WORKFLOW_CONTROL_STEPS = 8
_SINGLE_ATTEMPT_CONFIG = {"retries": {"limit": 0}}
_EVENT_PAYLOAD_KEYS = frozenset({"job_id", "owner_id", "document_id"})
_MISMATCH_LOOKUP_CODES = frozenset(
    {
        "owner_mismatch",
        "document_mismatch",
        "job_id_mismatch",
    }
)
_NON_RETRYABLE_LOOKUP_CODES = _MISMATCH_LOOKUP_CODES | {
    "invalid_job_row",
}
_SKIP_FINALIZATION_CODES = frozenset(
    {
        "invalid_workflow_event_payload",
        "summary_job_not_found",
        "summary_job_mismatch",
        "summary_job_lookup_failed",
        "summary_job_invalid_state",
    }
)

SOURCE_ITEM_MISSING_CODE = "source_item_missing"
SOURCE_ITEM_MISMATCH_CODE = "source_item_mismatch"
SOURCE_ITEM_UNFILTERABLE_CODE = "source_item_unfilterable"
SOURCE_ITEM_NOT_COMPLETED_CODE = "source_item_not_completed"
SOURCE_ITEM_NO_CHUNKS_CODE = "source_item_no_chunks"
SOURCE_ITEM_TOO_LARGE_CODE = "source_item_too_large"
SOURCE_ITEM_LOOKUP_FAILED_CODE = "source_item_lookup_failed"
SOURCE_CHUNKS_INVALID_CODE = "source_chunks_invalid"
SOURCE_CHUNKS_INCOMPLETE_CODE = "source_chunks_incomplete"
SOURCE_CHUNK_TOO_LARGE_CODE = "source_chunk_too_large"
SOURCE_CHUNKS_PAGE_TOO_LARGE_CODE = "source_chunks_page_too_large"
SOURCE_CHUNKS_LOOKUP_FAILED_CODE = "source_chunks_lookup_failed"
WORKFLOW_STEP_LIMIT_CODE = "workflow_step_limit_exceeded"
WORKFLOW_USAGE_INVALID_CODE = "workflow_usage_invalid"


class _SummaryJobFinalizationError(Exception):
    """Không xác nhận được việc lưu trạng thái terminal của job."""


class _SummaryJobTransitionUnconfirmed(Exception):
    """Transition bắt buộc chưa được DB xác nhận; cần retry/finalization."""

    def __init__(self) -> None:
        super().__init__(SUMMARY_JOB_TRANSITION_UNCONFIRMED_CODE)
        self.code = SUMMARY_JOB_TRANSITION_UNCONFIRMED_CODE


class _SummaryJobCompletionUnconfirmed(Exception):
    """Completion chưa được DB xác nhận; không được báo thành công."""

    def __init__(self) -> None:
        super().__init__(SUMMARY_JOB_COMPLETION_UNCONFIRMED_CODE)
        self.code = SUMMARY_JOB_COMPLETION_UNCONFIRMED_CODE


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_payload(event: object) -> Mapping[str, Any]:
    if isinstance(event, Mapping):
        payload = event.get("payload")
    else:
        payload = getattr(event, "payload", None)
    if not isinstance(payload, Mapping):
        raise NonRetryableError("invalid_workflow_event_payload")
    return payload


def validate_workflow_event(event: object) -> dict[str, str]:
    """Chuẩn hóa và kiểm tra chặt payload job_id/owner_id/document_id."""
    payload = _extract_payload(event)
    if set(payload.keys()) != _EVENT_PAYLOAD_KEYS:
        raise NonRetryableError("invalid_workflow_event_payload")
    try:
        job_id = validate_job_id(payload.get("job_id"))
        owner_id = validate_owner_id(payload.get("owner_id"))
        document_id = validate_document_id(payload.get("document_id"))
    except SummaryJobsValidationError:
        raise NonRetryableError("invalid_workflow_event_payload") from None
    return {
        "job_id": job_id,
        "owner_id": owner_id,
        "document_id": document_id,
    }


def _job_summary(job: Any) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "owner_id": job.owner_id,
        "document_id": job.document_id,
        "status": job.status,
        "stage": job.stage,
        "progress": job.progress,
        "error_code": job.error_code,
    }


def _validate_loaded_job(
    job: Any,
    *,
    job_id: str,
    owner_id: str,
    document_id: str,
) -> dict[str, Any]:
    if job is None:
        raise NonRetryableError("summary_job_not_found")
    if (
        job.job_id != job_id
        or job.owner_id != owner_id
        or job.document_id != document_id
    ):
        raise NonRetryableError("summary_job_mismatch")
    summary = _job_summary(job)
    if summary["status"] not in SUMMARY_JOB_VALID_STATUSES:
        raise NonRetryableError("summary_job_invalid_state")
    return summary


def _handle_lookup_error(exc: SummaryJobsError) -> None:
    if isinstance(exc, SummaryJobsConfigError):
        raise NonRetryableError(
            "summary_job_configuration_failed"
        ) from None
    if isinstance(
        exc,
        (SummaryJobsUnauthorizedError, SummaryJobsForbiddenError),
    ):
        raise NonRetryableError(
            "summary_job_authorization_failed"
        ) from None
    if isinstance(exc, SummaryJobsValidationError):
        raise NonRetryableError("summary_job_lookup_failed") from None
    code = getattr(exc, "code", None)
    if code in _MISMATCH_LOOKUP_CODES:
        raise NonRetryableError("summary_job_mismatch") from None
    if code in _NON_RETRYABLE_LOOKUP_CODES:
        raise NonRetryableError("summary_job_lookup_failed") from None
    raise exc


def _should_finalize_failure(exc: BaseException) -> bool:
    if isinstance(exc, NonRetryableError):
        return str(exc) not in _SKIP_FINALIZATION_CODES
    return True


def _max_pages_for_step_budget(
    map_config: SummaryMapConfig,
    reduce_config: SummaryReduceConfig,
) -> int:
    max_pages_by_steps = (
        MAX_WORKFLOW_STEPS
        - 1
        - WORKFLOW_CONTROL_STEPS
        - map_config.max_map_calls_per_document
        - reduce_config.max_reduce_calls_per_document
    )
    return min(
        MAX_WORKFLOW_CHUNK_PAGES,
        max(0, max_pages_by_steps),
    )


def _max_supported_workflow_chunks(
    map_config: SummaryMapConfig,
) -> int:
    return min(
        MAX_ITEM_CHUNKS,
        map_config.max_map_calls_per_document
        * map_config.max_chunks_per_batch,
        MAX_WORKFLOW_CHUNK_PAGES * WORKFLOW_CHUNK_PAGE_SIZE,
    )


def _worst_case_workflow_steps(
    expected_chunks: int,
    map_config: SummaryMapConfig,
    reduce_config: SummaryReduceConfig,
) -> int:
    expected_pages = (
        expected_chunks + WORKFLOW_CHUNK_PAGE_SIZE - 1
    ) // WORKFLOW_CHUNK_PAGE_SIZE
    return (
        expected_pages
        + map_config.max_map_calls_per_document
        + reduce_config.max_reduce_calls_per_document
        + WORKFLOW_CONTROL_STEPS
    )


def _minimum_reduce_calls_and_levels(
    unit_count: int,
    max_units_per_batch: int,
) -> tuple[int, int]:
    """Đếm số call/cấp Reduce tối thiểu khi mọi batch đầy tối đa."""
    if unit_count <= 1:
        return 0, 0
    calls = 0
    levels = 0
    active_units = unit_count
    while active_units > 1:
        full_groups, remainder = divmod(
            active_units, max_units_per_batch
        )
        level_calls = full_groups + (1 if remainder >= 2 else 0)
        calls += level_calls
        next_units = full_groups + (1 if remainder else 0)
        if next_units >= active_units:
            raise ValueError("reduce plan does not make progress")
        active_units = next_units
        levels += 1
    return calls, levels


async def _load_verified_source_document(
    client: Any,
    *,
    document_id: str,
    owner_id: str,
    expected_document_name: str | None = None,
) -> dict[str, Any]:
    try:
        document = await client.get_source_document(
            document_id,
            expected_owner_id=owner_id,
        )
    except SummaryJobsError as exc:
        if getattr(exc, "code", None) in {
            "owner_mismatch",
            "document_mismatch",
        }:
            return {
                "state": "mismatch",
                "error_code": "source_document_mismatch",
            }
        _handle_lookup_error(exc)
        raise AssertionError("unreachable")
    if document is None:
        return {"state": "missing", "error_code": "source_document_missing"}
    if document.document_id != document_id:
        return {"state": "mismatch", "error_code": "source_document_mismatch"}
    if document.owner_id != owner_id:
        return {
            "state": "mismatch",
            "error_code": "source_document_mismatch",
        }
    if document.revoked_at is not None:
        return {"state": "revoked", "error_code": "source_document_revoked"}
    document_name = getattr(document, "document_name", None)
    if not isinstance(document_name, str) or not document_name.strip():
        return {
            "state": "mismatch",
            "error_code": "source_document_mismatch",
        }
    if (
        expected_document_name is not None
        and document_name != expected_document_name
    ):
        return {
            "state": "mismatch",
            "error_code": "source_document_mismatch",
        }
    return {
        "state": "active",
        "error_code": None,
        "document_name": document_name,
    }


def _raise_pipeline_failure(
    failure_state: dict[str, str],
    code: str,
) -> None:
    failure_state["error_code"] = code
    raise NonRetryableError(code) from None


def _item_is_filterable(item: object) -> bool:
    value = getattr(item, "document_id_filterable", None)
    if isinstance(value, bool):
        return value is True
    warnings = getattr(item, "warnings", None)
    if isinstance(warnings, (list, tuple)):
        return not any(
            getattr(warning, "affects_document_id", False) is True
            for warning in warnings
        )
    return False


def _verify_source_item(
    item: object,
    *,
    expected_key: str,
    document_id: str,
    document_name: str,
    map_config: SummaryMapConfig,
) -> dict[str, Any]:
    if item is None:
        return {
            "state": "missing",
            "error_code": SOURCE_ITEM_MISSING_CODE,
        }
    item_id = getattr(item, "id", None)
    metadata = getattr(item, "metadata", None)
    if not isinstance(metadata, Mapping):
        metadata = {}
    provider_document_id = getattr(
        item, "document_id", metadata.get("document_id")
    )
    provider_document_name = getattr(
        item, "document_name", metadata.get("document_name")
    )
    if (
        not isinstance(item_id, str)
        or not item_id.strip()
        or getattr(item, "key", None) != expected_key
        or metadata.get("document_id") != document_id
        or metadata.get("document_name") != document_name
        or provider_document_id != document_id
        or provider_document_name != document_name
    ):
        return {
            "state": "mismatch",
            "error_code": SOURCE_ITEM_MISMATCH_CODE,
        }
    if getattr(item, "status", None) != "completed":
        return {
            "state": "not_completed",
            "error_code": SOURCE_ITEM_NOT_COMPLETED_CODE,
        }
    if not _item_is_filterable(item):
        return {
            "state": "unfilterable",
            "error_code": SOURCE_ITEM_UNFILTERABLE_CODE,
        }
    raw_chunk_count = getattr(item, "chunks_count", None)
    if raw_chunk_count is None:
        raw_chunk_count = getattr(item, "chunk_count", None)
    if (
        isinstance(raw_chunk_count, bool)
        or not isinstance(raw_chunk_count, int)
        or raw_chunk_count <= 0
    ):
        return {
            "state": "no_chunks",
            "error_code": SOURCE_ITEM_NO_CHUNKS_CODE,
        }
    max_chunks = _max_supported_workflow_chunks(map_config)
    if raw_chunk_count > max_chunks:
        return {
            "state": "too_large",
            "error_code": SOURCE_ITEM_TOO_LARGE_CODE,
        }
    return {
        "state": "ready",
        "error_code": None,
        "item_id": item_id,
        "item_key": expected_key,
        "document_id": document_id,
        "document_name": document_name,
        "chunk_count": raw_chunk_count,
    }


def _completion_matches(
    job: Any,
    *,
    final_summary: str,
    citations: list[dict[str, Any]],
) -> bool:
    stage = getattr(job, "stage", None)
    return (
        getattr(job, "status", None) == "completed"
        and isinstance(stage, str)
        and stage not in {"queued", "running", "failed"}
        and getattr(job, "progress", None) == 100
        and getattr(job, "summary_text", None) == final_summary
        and getattr(job, "citations", None) == citations
        and getattr(job, "error_code", None) is None
        and getattr(job, "completed_at", None) is not None
    )


class SummaryWorkflow(WorkflowEntrypoint):
    """Workflow tổng hợp tài liệu: verify → chunks → map → reduce → persist.

    Các generation step dùng tên xác định theo chỉ số batch và cấu hình
    ``retries.limit = 0`` để mỗi lời gọi OpenRouter chỉ chạy đúng một lần.
    Kết quả thành công của từng bước được tuần tự hóa JSON-safe dưới 1 MiB và
    được dựng lại thành đúng kiểu trước khi chuyển sang bước kế tiếp.
    """

    async def run(self, event: object, step: Any):
        payload = validate_workflow_event(event)
        job_id = payload["job_id"]
        owner_id = payload["owner_id"]
        document_id = payload["document_id"]
        map_config = SummaryMapConfig()
        reduce_config = SummaryReduceConfig()
        failure_state = {"error_code": FAILURE_FINALIZATION_ERROR_CODE}

        async def _failed_transition(
            error_code: str,
            *,
            from_statuses: tuple[str, ...],
        ) -> dict[str, Any]:
            try:
                async with SummaryJobsClient.from_env(self.env) as client:
                    updated = await client.update_job(
                        job_id,
                        expected_owner_id=owner_id,
                        expected_document_id=document_id,
                        status="failed",
                        stage="failed",
                        error_code=error_code,
                        completed_at=_utc_now(),
                        from_statuses=from_statuses,
                    )
                    if updated is not None:
                        summary = _validate_loaded_job(
                            updated,
                            job_id=job_id,
                            owner_id=owner_id,
                            document_id=document_id,
                        )
                        if summary["status"] in SUMMARY_JOB_TERMINAL_STATUSES:
                            return {
                                "status": summary["status"],
                                "error_code": summary["error_code"],
                            }
                        raise _SummaryJobTransitionUnconfirmed()
                    current = await client.get_job(
                        job_id,
                        expected_owner_id=owner_id,
                        expected_document_id=document_id,
                    )
                    summary = _validate_loaded_job(
                        current,
                        job_id=job_id,
                        owner_id=owner_id,
                        document_id=document_id,
                    )
                    if summary["status"] in SUMMARY_JOB_TERMINAL_STATUSES:
                        return {
                            "status": summary["status"],
                            "error_code": summary["error_code"],
                            "terminal": True,
                        }
                    raise _SummaryJobTransitionUnconfirmed()
            except SummaryJobsError as exc:
                _handle_lookup_error(exc)
                raise AssertionError("unreachable")

        async def _require_active_source_document() -> None:
            try:
                async with SummaryJobsClient.from_env(self.env) as client:
                    outcome = await _load_verified_source_document(
                        client,
                        document_id=document_id,
                        owner_id=owner_id,
                        expected_document_name=source["document_name"],
                    )
            except NonRetryableError:
                raise
            except SummaryJobsError as exc:
                _handle_lookup_error(exc)
                raise AssertionError("unreachable")
            except Exception:
                failure_state["error_code"] = (
                    FAILURE_FINALIZATION_ERROR_CODE
                )
                raise NonRetryableError(
                    FAILURE_FINALIZATION_ERROR_CODE
                ) from None
            if outcome["state"] != "active":
                failure_state["error_code"] = outcome["error_code"]
                raise NonRetryableError(outcome["error_code"]) from None

        @step.do("load-summary-job")
        async def load_summary_job():
            try:
                async with SummaryJobsClient.from_env(self.env) as client:
                    job = await client.load_job_for_workflow(
                        job_id,
                        owner_id=owner_id,
                        document_id=document_id,
                    )
                    return _validate_loaded_job(
                        job,
                        job_id=job_id,
                        owner_id=owner_id,
                        document_id=document_id,
                    )
            except SummaryJobsError as exc:
                _handle_lookup_error(exc)

        @step.do("check-source-document")
        async def check_source_document():
            try:
                async with SummaryJobsClient.from_env(self.env) as client:
                    return await _load_verified_source_document(
                        client,
                        document_id=document_id,
                        owner_id=owner_id,
                    )
            except SummaryJobsError as exc:
                _handle_lookup_error(exc)
                raise AssertionError("unreachable")

        @step.do("fail-source-document")
        async def fail_source_document():
            failure_state["error_code"] = source["error_code"]
            return await _failed_transition(
                source["error_code"],
                from_statuses=("queued", "running"),
            )

        @step.do("start-summary-job")
        async def start_summary_job():
            try:
                async with SummaryJobsClient.from_env(self.env) as client:
                    updated = await client.update_job(
                        job_id,
                        expected_owner_id=owner_id,
                        expected_document_id=document_id,
                        status="running",
                        stage="running",
                        progress=0,
                        error_code=None,
                        started_at=_utc_now(),
                        from_statuses=("queued",),
                    )
                    if updated is not None:
                        summary = _validate_loaded_job(
                            updated,
                            job_id=job_id,
                            owner_id=owner_id,
                            document_id=document_id,
                        )
                        if summary["status"] == "running":
                            return summary
                        if summary["status"] in SUMMARY_JOB_TERMINAL_STATUSES:
                            return summary
                        raise _SummaryJobTransitionUnconfirmed()
                    current = await client.get_job(
                        job_id,
                        expected_owner_id=owner_id,
                        expected_document_id=document_id,
                    )
                    summary = _validate_loaded_job(
                        current,
                        job_id=job_id,
                        owner_id=owner_id,
                        document_id=document_id,
                    )
                    if summary["status"] == "running":
                        return summary
                    if summary["status"] in SUMMARY_JOB_TERMINAL_STATUSES:
                        return summary
                    raise _SummaryJobTransitionUnconfirmed()
            except SummaryJobsError as exc:
                _handle_lookup_error(exc)

        @step.do("verify-ai-search-item")
        async def verify_ai_search_item():
            expected_key = build_registry_item_key(document_id)
            try:
                async with AISearchClient.from_env(self.env) as client:
                    item = await client.find_item_by_key(expected_key)
            except AISearchUnavailableError:
                raise AISearchUnavailableError(
                    "source_item_lookup_unavailable"
                ) from None
            except AISearchConfigError:
                return {
                    "state": "failed",
                    "error_code": SOURCE_ITEM_LOOKUP_FAILED_CODE,
                }
            except AISearchError:
                return {
                    "state": "failed",
                    "error_code": SOURCE_ITEM_LOOKUP_FAILED_CODE,
                }
            except Exception:
                _raise_pipeline_failure(
                    failure_state, SOURCE_ITEM_LOOKUP_FAILED_CODE
                )
            return _verify_source_item(
                item,
                expected_key=expected_key,
                document_id=document_id,
                document_name=source["document_name"],
                map_config=map_config,
            )

        @step.do("fail-source-item")
        async def fail_source_item():
            return await _failed_transition(
                failure_state["error_code"],
                from_statuses=("queued", "running"),
            )

        @step.do("finalize-summary-job-failure")
        async def finalize_summary_job_failure():
            try:
                async with SummaryJobsClient.from_env(self.env) as client:
                    updated = await client.update_job(
                        job_id,
                        expected_owner_id=owner_id,
                        expected_document_id=document_id,
                        status="failed",
                        stage="failed",
                        error_code=failure_state["error_code"],
                        completed_at=_utc_now(),
                        from_statuses=("queued", "running"),
                    )
                    if updated is not None:
                        summary = _validate_loaded_job(
                            updated,
                            job_id=job_id,
                            owner_id=owner_id,
                            document_id=document_id,
                        )
                        return {
                            "status": summary["status"],
                            "error_code": summary["error_code"],
                        }
                    current = await client.get_job(
                        job_id,
                        expected_owner_id=owner_id,
                        expected_document_id=document_id,
                    )
                    if current is None:
                        raise _SummaryJobFinalizationError(
                            "summary_job_finalization_missing"
                        )
                    summary = _validate_loaded_job(
                        current,
                        job_id=job_id,
                        owner_id=owner_id,
                        document_id=document_id,
                    )
                    if summary["status"] in SUMMARY_JOB_TERMINAL_STATUSES:
                        return {
                            "status": summary["status"],
                            "error_code": summary["error_code"],
                            "terminal": True,
                        }
                    raise _SummaryJobFinalizationError(
                        "summary_job_finalization_failed"
                    )
            except SummaryJobsError as exc:
                _handle_lookup_error(exc)
                raise AssertionError("unreachable")

        def _make_chunk_page_step(
            *,
            page_index: int,
            offset: int,
            expected_total: int,
            item_info: Mapping[str, Any],
        ):
            @step.do(f"retrieve-chunks-page-{page_index}")
            async def retrieve_chunks_page():
                try:
                    async with AISearchClient.from_env(self.env) as client:
                        page_method = getattr(
                            client, "list_item_chunks_page", None
                        )
                        if callable(page_method):
                            page = await page_method(
                                item_info["item_id"],
                                item_info["item_key"],
                                document_id,
                                item_info["document_name"],
                                offset=offset,
                                page_size=WORKFLOW_CHUNK_PAGE_SIZE,
                            )
                        else:
                            legacy_method = getattr(
                                client, "list_item_chunks", None
                            )
                            if not callable(legacy_method):
                                raise AttributeError(
                                    "missing chunk page API"
                                )
                            all_chunks = await legacy_method(
                                item_info["item_id"],
                                item_info["item_key"],
                                document_id,
                                item_info["document_name"],
                            )
                            if not isinstance(all_chunks, (list, tuple)):
                                raise ValueError(
                                    "invalid legacy chunk result"
                                )
                            page_chunks = list(
                                all_chunks[
                                    offset : offset
                                    + WORKFLOW_CHUNK_PAGE_SIZE
                                ]
                            )
                            page = ItemChunkPage(
                                chunks=page_chunks,
                                offset=offset,
                                limit=WORKFLOW_CHUNK_PAGE_SIZE,
                                count=len(page_chunks),
                                total=len(all_chunks),
                            )
                except AISearchUnavailableError:
                    raise AISearchUnavailableError(
                        "source_chunks_unavailable"
                    ) from None
                except AISearchConfigError:
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_LOOKUP_FAILED_CODE
                    )
                except AISearchError:
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_INVALID_CODE
                    )
                except Exception:
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_INVALID_CODE
                    )
                try:
                    page_chunks_raw = page.chunks
                    page_offset = page.offset
                    page_limit = page.limit
                    page_count = page.count
                    page_total = page.total
                except Exception:
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_INVALID_CODE
                    )
                if (
                    not isinstance(page_chunks_raw, (list, tuple))
                    or isinstance(page_offset, bool)
                    or not isinstance(page_offset, int)
                    or page_offset != offset
                    or isinstance(page_limit, bool)
                    or not isinstance(page_limit, int)
                    or page_limit != WORKFLOW_CHUNK_PAGE_SIZE
                    or isinstance(page_count, bool)
                    or not isinstance(page_count, int)
                    or page_count != len(page_chunks_raw)
                    or page_count <= 0
                    or page_count > page_limit
                    or isinstance(page_total, bool)
                    or not isinstance(page_total, int)
                    or offset + page_count > page_total
                ):
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_INVALID_CODE
                    )
                if page_total != expected_total:
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_INCOMPLETE_CODE
                    )
                if (
                    page_count < WORKFLOW_CHUNK_PAGE_SIZE
                    and offset + page_count < expected_total
                ):
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_INVALID_CODE
                    )
                page_chunks = list(page_chunks_raw)
                if any(
                    not isinstance(chunk, ItemChunk)
                    for chunk in page_chunks
                ):
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_INVALID_CODE
                    )
                try:
                    summary_map_module.plan_map_batches(
                        page_chunks,
                        map_config,
                        expected_document_id=document_id,
                        expected_document_name=item_info["document_name"],
                        expected_item_key=item_info["item_key"],
                    )
                except InputBudgetExceededError:
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNK_TOO_LARGE_CODE
                    )
                except SummaryMapError:
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_INVALID_CODE
                    )
                except Exception:
                    _raise_pipeline_failure(
                        failure_state, SOURCE_CHUNKS_INVALID_CODE
                    )
                try:
                    return serialize_chunk_page(
                        page_index=page_index,
                        offset=offset,
                        limit=WORKFLOW_CHUNK_PAGE_SIZE,
                        total=page_total,
                        chunks=page_chunks,
                    )
                except SummaryPipelinePayloadError as exc:
                    code = (
                        SOURCE_CHUNKS_PAGE_TOO_LARGE_CODE
                        if exc.code == "workflow_step_result_too_large"
                        else SOURCE_CHUNKS_INVALID_CODE
                    )
                    _raise_pipeline_failure(failure_state, code)

            return retrieve_chunks_page

        def _make_map_step(batch_snapshot: Any):
            batch_index = getattr(batch_snapshot, "batch_index", None)

            @step.do(
                f"generate-map-batch-{batch_index}",
                config=dict(_SINGLE_ATTEMPT_CONFIG),
            )
            async def generate_map_batch_step():
                await _require_active_source_document()
                try:
                    async with OpenRouterClient.from_env(self.env) as client:
                        result = await generate_map_batch(
                            client, batch_snapshot, map_config
                        )
                    payload = result.to_dict()
                    ensure_step_result_size(payload)
                    return payload
                except SummaryPipelinePayloadError:
                    _raise_pipeline_failure(
                        failure_state, "map_result_invalid"
                    )
                except Exception as exc:
                    _raise_pipeline_failure(
                        failure_state, map_error_code(exc)
                    )

            return generate_map_batch_step

        def _make_reduce_step(batch_snapshot: Any):
            level = getattr(batch_snapshot, "level", None)
            batch_index = getattr(batch_snapshot, "batch_index", None)

            @step.do(
                f"generate-reduce-batch-level-{level}-batch-{batch_index}",
                config=dict(_SINGLE_ATTEMPT_CONFIG),
            )
            async def generate_reduce_batch_step():
                await _require_active_source_document()
                try:
                    async with OpenRouterClient.from_env(self.env) as client:
                        result = await generate_reduce_batch(
                            client,
                            batch_snapshot,
                            config=reduce_config,
                        )
                    payload = result.to_dict()
                    ensure_step_result_size(payload)
                    return payload
                except SummaryPipelinePayloadError:
                    _raise_pipeline_failure(
                        failure_state, "reduce_result_invalid"
                    )
                except Exception as exc:
                    _raise_pipeline_failure(
                        failure_state, reduce_error_code(exc)
                    )

            return generate_reduce_batch_step

        job_validated = False
        try:
            job = await load_summary_job()
            if job["status"] in SUMMARY_JOB_TERMINAL_STATUSES:
                return {
                    "job_id": job_id,
                    "status": job["status"],
                    "terminal": True,
                }
            job_validated = True

            source = await check_source_document()
            if source["state"] != "active":
                outcome = await fail_source_document()
                return {"job_id": job_id, **outcome}

            started = await start_summary_job()
            if started["status"] in SUMMARY_JOB_TERMINAL_STATUSES:
                return {
                    "job_id": job_id,
                    "status": started["status"],
                    "terminal": True,
                }

            item_info = await verify_ai_search_item()
            if item_info["state"] != "ready":
                failure_state["error_code"] = item_info["error_code"]
                outcome = await fail_source_item()
                return {"job_id": job_id, **outcome}

            expected_total = item_info["chunk_count"]
            expected_pages = (
                expected_total + WORKFLOW_CHUNK_PAGE_SIZE - 1
            ) // WORKFLOW_CHUNK_PAGE_SIZE
            worst_case_steps = _worst_case_workflow_steps(
                expected_total, map_config, reduce_config
            )
            max_pages_by_budget = _max_pages_for_step_budget(
                map_config, reduce_config
            )
            if (
                expected_pages > MAX_WORKFLOW_CHUNK_PAGES
                or expected_pages > max_pages_by_budget
                or worst_case_steps >= MAX_WORKFLOW_STEPS
            ):
                _raise_pipeline_failure(
                    failure_state, WORKFLOW_STEP_LIMIT_CODE
                )
            page_step_cap = expected_pages

            chunks: list[ItemChunk] = []
            seen_chunk_ids: set[str] = set()
            total_text_bytes = 0
            offset = 0
            page_index = 0
            while offset < expected_total:
                if page_index >= page_step_cap:
                    _raise_pipeline_failure(
                        failure_state,
                        SOURCE_CHUNKS_INCOMPLETE_CODE,
                    )
                retrieve_page = _make_chunk_page_step(
                    page_index=page_index,
                    offset=offset,
                    expected_total=expected_total,
                    item_info=item_info,
                )
                page_payload = await retrieve_page()
                try:
                    page_chunks = reconstruct_chunk_page(
                        page_payload,
                        expected_page_index=page_index,
                        expected_offset=offset,
                        expected_limit=WORKFLOW_CHUNK_PAGE_SIZE,
                        expected_total=expected_total,
                        expected_item_key=item_info["item_key"],
                        expected_document_id=document_id,
                        expected_document_name=item_info["document_name"],
                    )
                except SummaryPipelinePayloadError as exc:
                    code = (
                        SOURCE_CHUNKS_PAGE_TOO_LARGE_CODE
                        if exc.code == "workflow_step_result_too_large"
                        else SOURCE_CHUNKS_INVALID_CODE
                    )
                    _raise_pipeline_failure(failure_state, code)
                for chunk in page_chunks:
                    if chunk.chunk_id in seen_chunk_ids:
                        _raise_pipeline_failure(
                            failure_state,
                            SOURCE_CHUNKS_INVALID_CODE,
                        )
                    seen_chunk_ids.add(chunk.chunk_id)
                    total_text_bytes += len(chunk.text.encode("utf-8"))
                    if (
                        total_text_bytes
                        > MAX_ITEM_CHUNK_TOTAL_TEXT_BYTES
                    ):
                        _raise_pipeline_failure(
                            failure_state,
                            SOURCE_CHUNKS_INVALID_CODE,
                        )
                    chunks.append(chunk)
                offset += len(page_chunks)
                page_index += 1
            if offset != expected_total or len(chunks) != expected_total:
                _raise_pipeline_failure(
                    failure_state, SOURCE_CHUNKS_INCOMPLETE_CODE
                )

            try:
                map_batches = plan_map_batches(
                    chunks,
                    map_config,
                    expected_document_id=document_id,
                    expected_document_name=item_info["document_name"],
                    expected_item_key=item_info["item_key"],
                )
            except SummaryMapError as exc:
                _raise_pipeline_failure(
                    failure_state, map_error_code(exc)
                )
            except Exception:
                _raise_pipeline_failure(
                    failure_state, "map_generation_failed"
                )
            if not map_batches:
                _raise_pipeline_failure(
                    failure_state, "map_source_invalid"
                )
            if (
                len(map_batches)
                > map_config.max_map_calls_per_document
            ):
                _raise_pipeline_failure(
                    failure_state, "map_call_limit_exceeded"
                )
            if (
                len(map_batches)
                > reduce_config.max_citations_per_result
                or len(chunks)
                > reduce_config.max_provenance_entries_per_result
            ):
                _raise_pipeline_failure(
                    failure_state, "reduce_citation_limit_exceeded"
                )
            try:
                min_reduce_calls, min_reduce_levels = (
                    _minimum_reduce_calls_and_levels(
                        len(map_batches),
                        reduce_config.max_units_per_reduce_batch,
                    )
                )
            except ValueError:
                _raise_pipeline_failure(
                    failure_state, "reduce_no_progress"
                )
            if (
                min_reduce_calls
                > reduce_config.max_reduce_calls_per_document
            ):
                _raise_pipeline_failure(
                    failure_state, "reduce_call_limit_exceeded"
                )
            if min_reduce_levels > reduce_config.max_hierarchy_levels:
                _raise_pipeline_failure(
                    failure_state, "reduce_hierarchy_limit_exceeded"
                )
            worst_case_planned_steps = (
                expected_pages
                + len(map_batches)
                + reduce_config.max_reduce_calls_per_document
                + WORKFLOW_CONTROL_STEPS
            )
            if worst_case_planned_steps >= MAX_WORKFLOW_STEPS:
                _raise_pipeline_failure(
                    failure_state, WORKFLOW_STEP_LIMIT_CODE
                )

            map_results: list[MapResult] = []
            seen_map_indices: set[int] = set()
            for batch in map_batches:
                batch_index = getattr(batch, "batch_index", None)
                if (
                    isinstance(batch_index, bool)
                    or not isinstance(batch_index, int)
                    or batch_index < 0
                    or batch_index in seen_map_indices
                ):
                    _raise_pipeline_failure(
                        failure_state, "map_source_invalid"
                    )
                seen_map_indices.add(batch_index)
                generate_map_step = _make_map_step(batch)
                map_payload = await generate_map_step()
                try:
                    map_result = reconstruct_map_result(
                        map_payload,
                        expected_batch_index=batch_index,
                        expected_document_id=document_id,
                        expected_document_name=item_info["document_name"],
                        expected_item_key=item_info["item_key"],
                    )
                except SummaryPipelinePayloadError:
                    _raise_pipeline_failure(
                        failure_state, "map_result_invalid"
                    )
                map_results.append(map_result)

            map_usage = None
            try:
                map_usage = aggregate_map_usage(map_results)
            except SummaryMapError as exc:
                _raise_pipeline_failure(
                    failure_state, map_error_code(exc)
                )
            except Exception:
                _raise_pipeline_failure(
                    failure_state, "map_result_invalid"
                )

            try:
                units = map_results_to_reduce_units(map_results)
            except SummaryReduceError as exc:
                _raise_pipeline_failure(
                    failure_state, reduce_error_code(exc)
                )
            except Exception:
                _raise_pipeline_failure(
                    failure_state, "reduce_input_invalid"
                )

            reduce_document_result: ReduceDocumentResult | None = None
            reduce_usage = None
            if len(units) == 1:
                try:
                    plan_reduce_batches(
                        units,
                        level=1,
                        config=reduce_config,
                        expected_document_id=document_id,
                        expected_document_name=item_info["document_name"],
                        expected_item_key=item_info["item_key"],
                    )
                    reduce_usage = aggregate_reduce_usage([])
                    reduce_document_result = ReduceDocumentResult(
                        document_id=units[0].document_id,
                        document_name=units[0].document_name,
                        item_key=units[0].item_key,
                        final_summary=units[0].summary,
                        citations=units[0].citations,
                        results=(),
                        usage=reduce_usage,
                        levels=0,
                        pass_through=True,
                    )
                    reduce_document_result.to_dict()
                except SummaryReduceError as exc:
                    _raise_pipeline_failure(
                        failure_state, reduce_error_code(exc)
                    )
            else:
                active_units = list(units)
                all_reduce_results = []
                current_level = 1
                levels_executed = 0
                while len(active_units) > 1:
                    if current_level > reduce_config.max_hierarchy_levels:
                        _raise_pipeline_failure(
                            failure_state,
                            "reduce_hierarchy_limit_exceeded",
                        )
                    try:
                        plan = plan_reduce_batches(
                            active_units,
                            level=current_level,
                            config=reduce_config,
                            expected_document_id=document_id,
                            expected_document_name=item_info["document_name"],
                            expected_item_key=item_info["item_key"],
                        )
                    except SummaryReduceError as exc:
                        _raise_pipeline_failure(
                            failure_state, reduce_error_code(exc)
                        )
                    batches = list(plan.batches)
                    carried_forward = list(plan.carried_forward)
                    if (
                        len(all_reduce_results) + len(batches)
                        > reduce_config.max_reduce_calls_per_document
                    ):
                        _raise_pipeline_failure(
                            failure_state,
                            "reduce_call_limit_exceeded",
                        )
                    if not batches and not carried_forward:
                        _raise_pipeline_failure(
                            failure_state, "reduce_no_progress"
                        )
                    next_units = []
                    seen_reduce_batch_indices: set[int] = set()
                    for batch in batches:
                        level = getattr(batch, "level", None)
                        batch_index = getattr(batch, "batch_index", None)
                        if (
                            isinstance(level, bool)
                            or not isinstance(level, int)
                            or level != current_level
                            or isinstance(batch_index, bool)
                            or not isinstance(batch_index, int)
                            or batch_index < 0
                            or batch_index in seen_reduce_batch_indices
                        ):
                            _raise_pipeline_failure(
                                failure_state, "reduce_input_invalid"
                            )
                        seen_reduce_batch_indices.add(batch_index)
                        generate_reduce_step = _make_reduce_step(batch)
                        reduce_payload = await generate_reduce_step()
                        try:
                            reduce_result = reconstruct_reduce_result(
                                reduce_payload,
                                expected_level=current_level,
                                expected_batch_index=batch_index,
                                expected_document_id=document_id,
                                expected_document_name=item_info["document_name"],
                                expected_item_key=item_info["item_key"],
                                expected_citation_ids=tuple(
                                    batch.allowed_citation_ids
                                ),
                            )
                        except SummaryPipelinePayloadError:
                            _raise_pipeline_failure(
                                failure_state,
                                "reduce_result_invalid",
                            )
                        all_reduce_results.append(reduce_result)
                        try:
                            next_units.append(
                                reduce_result_to_unit(reduce_result)
                            )
                        except SummaryReduceError as exc:
                            _raise_pipeline_failure(
                                failure_state,
                                reduce_error_code(exc),
                            )
                    next_units.extend(carried_forward)
                    if len(next_units) >= len(active_units):
                        _raise_pipeline_failure(
                            failure_state, "reduce_no_progress"
                        )
                    active_units = next_units
                    levels_executed += 1
                    current_level += 1
                final_unit = active_units[0]
                try:
                    reduce_usage = aggregate_reduce_usage(
                        all_reduce_results
                    )
                    reduce_document_result = ReduceDocumentResult(
                        document_id=final_unit.document_id,
                        document_name=final_unit.document_name,
                        item_key=final_unit.item_key,
                        final_summary=final_unit.summary,
                        citations=final_unit.citations,
                        results=tuple(all_reduce_results),
                        usage=reduce_usage,
                        levels=levels_executed,
                        pass_through=False,
                    )
                    reduce_document_result.to_dict()
                except SummaryReduceError as exc:
                    _raise_pipeline_failure(
                        failure_state, reduce_error_code(exc)
                    )
            if reduce_document_result is None:
                _raise_pipeline_failure(
                    failure_state, "reduce_generation_failed"
                )
            if map_usage is None or reduce_usage is None:
                _raise_pipeline_failure(
                    failure_state, WORKFLOW_USAGE_INVALID_CODE
                )
            try:
                usage_payload = {
                    "map": map_usage.to_dict(),
                    "reduce": reduce_usage.to_dict(),
                }
                ensure_step_result_size(usage_payload)
            except SummaryMapError as exc:
                _raise_pipeline_failure(
                    failure_state, map_error_code(exc)
                )
            except SummaryReduceError as exc:
                _raise_pipeline_failure(
                    failure_state, reduce_error_code(exc)
                )
            except SummaryPipelinePayloadError:
                _raise_pipeline_failure(
                    failure_state, WORKFLOW_USAGE_INVALID_CODE
                )
            except Exception:
                _raise_pipeline_failure(
                    failure_state, WORKFLOW_USAGE_INVALID_CODE
                )

            @step.do("complete-summary-job")
            async def complete_summary_job():
                await _require_active_source_document()
                citations = [
                    citation.to_dict()
                    for citation in reduce_document_result.citations
                ]
                try:
                    async with SummaryJobsClient.from_env(self.env) as client:
                        updated = await client.update_job(
                            job_id,
                            expected_owner_id=owner_id,
                            expected_document_id=document_id,
                            status="completed",
                            stage=COMPLETED_STAGE,
                            progress=100,
                            summary_text=(
                                reduce_document_result.final_summary
                            ),
                            citations=citations,
                            error_code=None,
                            completed_at=_utc_now(),
                            from_statuses=("running",),
                        )
                        if updated is not None:
                            summary = _validate_loaded_job(
                                updated,
                                job_id=job_id,
                                owner_id=owner_id,
                                document_id=document_id,
                            )
                            if (
                                summary["status"] == "completed"
                                and _completion_matches(
                                    updated,
                                    final_summary=(
                                        reduce_document_result.final_summary
                                    ),
                                    citations=citations,
                                )
                            ):
                                return {"status": "completed"}
                            if summary["status"] == "failed":
                                return {
                                    "status": "failed",
                                    "error_code": summary["error_code"],
                                    "terminal": True,
                                }
                        current = await client.get_job(
                            job_id,
                            expected_owner_id=owner_id,
                            expected_document_id=document_id,
                        )
                        summary = _validate_loaded_job(
                            current,
                            job_id=job_id,
                            owner_id=owner_id,
                            document_id=document_id,
                        )
                        if summary["status"] == "completed":
                            if _completion_matches(
                                current,
                                final_summary=(
                                    reduce_document_result.final_summary
                                ),
                                citations=citations,
                            ):
                                return {
                                    "status": "completed",
                                    "terminal": True,
                                }
                            _raise_pipeline_failure(
                                failure_state,
                                SUMMARY_JOB_COMPLETION_NOT_CONFIRMED_CODE,
                            )
                        if summary["status"] == "failed":
                            return {
                                "status": "failed",
                                "error_code": summary["error_code"],
                                "terminal": True,
                            }
                        raise _SummaryJobCompletionUnconfirmed()
                except (
                    NonRetryableError,
                    _SummaryJobCompletionUnconfirmed,
                ):
                    raise
                except SummaryJobsError as exc:
                    _handle_lookup_error(exc)
                    raise AssertionError("unreachable")

            outcome = await complete_summary_job()
            result = {"job_id": job_id, **outcome}
            if outcome.get("status") == "completed":
                result["usage"] = usage_payload
            return result
        except Exception as exc:
            if not job_validated or not _should_finalize_failure(exc):
                raise
            try:
                await finalize_summary_job_failure()
            except Exception as final_exc:
                raise final_exc from exc
            raise
