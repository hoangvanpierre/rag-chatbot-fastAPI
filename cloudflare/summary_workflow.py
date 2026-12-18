"""Cloudflare Python Workflow cho tổng hợp tài liệu (Task 2.2).

Task 2.2 chỉ dựng hạ tầng điều phối an toàn và placeholder rõ ràng cho
pipeline chưa được triển khai. Task 3 sẽ thay placeholder bằng map-reduce
và OpenRouter thực tế.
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


class _SummaryJobFinalizationError(Exception):
    """Không xác nhận được việc lưu trạng thái terminal của job."""


class _SummaryJobTransitionUnconfirmed(Exception):
    """Transition bắt buộc chưa được DB xác nhận; cần retry/finalization."""

    def __init__(self) -> None:
        super().__init__(SUMMARY_JOB_TRANSITION_UNCONFIRMED_CODE)
        self.code = SUMMARY_JOB_TRANSITION_UNCONFIRMED_CODE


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


class SummaryWorkflow(WorkflowEntrypoint):
    """Workflow entrypoint tối thiểu cho vòng đời summary job.

    Ranh giới xử lý lỗi:

    - Payload không hợp lệ/không đáng tin: dừng non-retryable trước mọi cập
      nhật database; không dùng identifier chưa xác minh.
    - Không tải/không xác thực được job (thiếu cấu hình, credential không hợp
      lệ, lỗi transport tạm thời, job thiếu hoặc owner/document không khớp):
      không chạy bước finalization và không tuyên bố job đã terminal. Lỗi
      transport tạm thời được ném ra để Workflow runtime retry theo cơ chế
      step của nền tảng. Với lỗi cấu hình/authorization kéo dài, job trong DB
      có thể vẫn ở trạng thái active và cần reconciliation sau khi sửa lỗi.
    - Chỉ khi job đã được tải và xác thực hợp lệ, lỗi thực thi mới đi qua step
      ``finalize-summary-job-failure`` idempotent, conditional từ
      ``queued``/``running`` sang ``failed`` với mã đã làm sạch. Job
      ``completed``/``failed`` không bị ghi đè. Nếu chính bước lưu terminal
      thất bại, lỗi được ném ra thay vì giả vờ đã hoàn tất; job có thể vẫn
      active và cần một lượt reconciliation/retry Workflow riêng.
    """

    async def run(self, event: object, step: Any):
        payload = validate_workflow_event(event)
        job_id = payload["job_id"]
        owner_id = payload["owner_id"]
        document_id = payload["document_id"]
        failure_state = {"error_code": FAILURE_FINALIZATION_ERROR_CODE}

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
            return {"state": "active", "error_code": None}

        @step.do("fail-source-document")
        async def fail_source_document():
            failure_state["error_code"] = source["error_code"]
            try:
                async with SummaryJobsClient.from_env(self.env) as client:
                    updated = await client.update_job(
                        job_id,
                        expected_owner_id=owner_id,
                        expected_document_id=document_id,
                        status="failed",
                        stage="failed",
                        error_code=source["error_code"],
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
                    # queued/running vẫn active: chưa thể kết thúc thành công.
                    raise _SummaryJobTransitionUnconfirmed()
            except SummaryJobsError as exc:
                _handle_lookup_error(exc)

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
                    # Read-back vẫn queued: transition chưa được xác nhận.
                    raise _SummaryJobTransitionUnconfirmed()
            except SummaryJobsError as exc:
                _handle_lookup_error(exc)

        @step.do("mark-summary-pipeline-unavailable")
        async def mark_summary_pipeline_unavailable():
            failure_state["error_code"] = PIPELINE_NOT_IMPLEMENTED_ERROR_CODE
            try:
                async with SummaryJobsClient.from_env(self.env) as client:
                    updated = await client.update_job(
                        job_id,
                        expected_owner_id=owner_id,
                        expected_document_id=document_id,
                        status="failed",
                        stage="failed",
                        error_code=PIPELINE_NOT_IMPLEMENTED_ERROR_CODE,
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
                    # queued/running vẫn active: không báo hoàn tất thành công.
                    raise _SummaryJobTransitionUnconfirmed()
            except SummaryJobsError as exc:
                _handle_lookup_error(exc)

        @step.do("finalize-summary-job-failure")
        async def finalize_summary_job_failure():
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
                    return {
                        "status": updated.status,
                        "error_code": updated.error_code,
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
                if current.status in SUMMARY_JOB_TERMINAL_STATUSES:
                    return {
                        "status": current.status,
                        "error_code": current.error_code,
                        "terminal": True,
                    }
                raise _SummaryJobFinalizationError(
                    "summary_job_finalization_failed"
                )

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

            outcome = await mark_summary_pipeline_unavailable()
            return {"job_id": job_id, **outcome}
        except Exception as exc:
            # Case B: chưa có job hợp lệ được xác thực thì không cập nhật DB.
            if not job_validated or not _should_finalize_failure(exc):
                raise
            try:
                await finalize_summary_job_failure()
            except Exception as final_exc:
                raise final_exc from exc
            raise
