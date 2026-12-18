"""Helper tuần tự hóa/kiểm tra kết quả pipeline Map-Reduce cho Workflow.

Module chỉ chứa logic thuần (không gọi mạng, không đọc/ghi DB) để chuyển các
dataclass đã được phê duyệt thành dữ liệu JSON-safe cho Workflow step result và
dựng lại đúng kiểu trước khi dùng ở bước kế tiếp. Mọi lỗi đều là mã tĩnh đã làm
sạch, không chứa nội dung tài liệu, prompt hay phản hồi upstream.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
import json
import math
import re
from typing import Any

from ai_search import ItemChunk
from openrouter import (
    OpenRouterConfigError,
    OpenRouterError,
)
from summary_map import (
    InvalidMapConfigError,
    InvalidMapGenerationError,
    InvalidSourceChunkError,
    InputBudgetExceededError,
    MapChunkProvenance,
    MapResult,
    MaxMapCallsExceededError,
    OversizedMapOutputError,
    ResultSerializationLimitError,
    SummaryMapError,
    TruncatedMapGenerationError,
    MAX_JSON_SAFE_INTEGER,
)
from summary_reduce import (
    InvalidReduceCitationError,
    InvalidReduceConfigError,
    InvalidReduceGenerationError,
    InvalidReduceInputError,
    InvalidReduceProvenanceError,
    OversizedReduceOutputError,
    ReduceCitation,
    ReduceInputBudgetExceededError,
    ReduceMaxCallsExceededError,
    ReduceMaxLevelsExceededError,
    ReduceNoProgressError,
    ReduceResult,
    ReduceResultSerializationError,
    ReduceCitationLimitError,
    SummaryReduceError,
    TruncatedReduceGenerationError,
)

MAX_WORKFLOW_STEP_RESULT_BYTES = 1024 * 1024
MAX_COST_TEXT_LENGTH = 256
_DECIMAL_TEXT_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")


class SummaryPipelinePayloadError(Exception):
    """Payload của một Workflow step không hợp lệ hoặc vượt giới hạn."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def ensure_step_result_size(
    payload: object,
    *,
    max_bytes: int = MAX_WORKFLOW_STEP_RESULT_BYTES,
) -> int:
    """Bảo đảm payload JSON-safe và có kích thước serialized dưới giới hạn."""
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise SummaryPipelinePayloadError(
            "workflow_step_result_invalid"
        ) from None
    if len(encoded) >= max_bytes:
        raise SummaryPipelinePayloadError(
            "workflow_step_result_too_large"
        )
    return len(encoded)


def _require_mapping(
    value: object,
    *,
    code: str,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SummaryPipelinePayloadError(code)
    return value


def _require_exact_keys(
    data: Mapping[str, Any],
    expected: frozenset[str],
    *,
    code: str,
) -> None:
    if frozenset(data.keys()) != expected:
        raise SummaryPipelinePayloadError(code)


def _require_str(
    value: object,
    *,
    code: str,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise SummaryPipelinePayloadError(code)
    return value


def _require_optional_str(
    value: object,
    *,
    code: str,
) -> str | None:
    if value is None:
        return None
    return _require_str(value, code=code)


def _require_bool(value: object, *, code: str) -> bool:
    if not isinstance(value, bool):
        raise SummaryPipelinePayloadError(code)
    return value


def _require_nonneg_int(
    value: object,
    *,
    code: str,
    maximum: int = MAX_JSON_SAFE_INTEGER,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > maximum
    ):
        raise SummaryPipelinePayloadError(code)
    return value


def _require_optional_nonneg_int(
    value: object,
    *,
    code: str,
) -> int | None:
    if value is None:
        return None
    return _require_nonneg_int(value, code=code)


def _require_optional_timestamp(
    value: object,
    *,
    code: str,
) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SummaryPipelinePayloadError(code)
    try:
        converted = float(value)
    except (OverflowError, ValueError, TypeError):
        raise SummaryPipelinePayloadError(code) from None
    if not math.isfinite(converted):
        raise SummaryPipelinePayloadError(code)
    return value


def _require_cost_text(value: object, *, code: str) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or len(value) > MAX_COST_TEXT_LENGTH
        or _DECIMAL_TEXT_RE.fullmatch(value) is None
    ):
        raise SummaryPipelinePayloadError(code)
    try:
        parsed = Decimal(value)
    except (InvalidOperation, ValueError, OverflowError):
        raise SummaryPipelinePayloadError(code) from None
    if not parsed.is_finite() or parsed < 0:
        raise SummaryPipelinePayloadError(code)
    return value


def _parse_decimal(value: object, *, code: str) -> Decimal | None:
    text = _require_cost_text(value, code=code)
    if text is None:
        return None
    return Decimal(text)


def _parse_cost_details(
    value: object,
    *,
    code: str,
) -> dict[str, Decimal] | None:
    if value is None:
        return None
    data = _require_mapping(value, code=code)
    if len(data) > 128:
        raise SummaryPipelinePayloadError(code)
    details: dict[str, Decimal] = {}
    for key, raw_amount in data.items():
        if not isinstance(key, str) or not key or len(key) > 128:
            raise SummaryPipelinePayloadError(code)
        parsed_amount = _parse_decimal(raw_amount, code=code)
        if parsed_amount is None:
            raise SummaryPipelinePayloadError(code)
        details[key] = parsed_amount
    return details


def serialize_item_chunk(chunk: ItemChunk) -> dict[str, Any]:
    """Tuần tự hóa chunk cần thiết cho Map, bỏ metadata provider dư thừa."""
    code = "source_chunks_invalid"
    if not isinstance(chunk, ItemChunk):
        raise SummaryPipelinePayloadError(code)
    if (
        chunk.metadata_state != "valid"
        or chunk.metadata_verified is not True
    ):
        raise SummaryPipelinePayloadError(code)
    if chunk.source_media_type not in (None, "audio", "video"):
        raise SummaryPipelinePayloadError(code)
    document_id = chunk.document_id
    document_name = chunk.document_name
    if document_id is None or document_name is None:
        raise SummaryPipelinePayloadError(code)
    return {
        "chunk_id": _require_str(chunk.chunk_id, code=code),
        "text": _require_str(chunk.text, code=code),
        "item_key": _require_str(chunk.item_key, code=code),
        "document_id": _require_str(document_id, code=code),
        "document_name": _require_str(document_name, code=code),
        "metadata_state": chunk.metadata_state,
        "metadata_verified": True,
        "item_timestamp": _require_optional_timestamp(
            chunk.item_timestamp, code=code
        ),
        "start_byte": _require_optional_nonneg_int(
            chunk.start_byte, code=code
        ),
        "end_byte": _require_optional_nonneg_int(
            chunk.end_byte, code=code
        ),
        "media_start_ms": _require_optional_nonneg_int(
            chunk.media_start_ms, code=code
        ),
        "media_end_ms": _require_optional_nonneg_int(
            chunk.media_end_ms, code=code
        ),
        "source_media_type": chunk.source_media_type,
    }


_CHUNK_KEYS = frozenset(
    {
        "chunk_id",
        "text",
        "item_key",
        "document_id",
        "document_name",
        "metadata_state",
        "metadata_verified",
        "item_timestamp",
        "start_byte",
        "end_byte",
        "media_start_ms",
        "media_end_ms",
        "source_media_type",
    }
)
_CHUNK_PAGE_KEYS = frozenset(
    {
        "page_index",
        "offset",
        "limit",
        "count",
        "total",
        "next_offset",
        "chunks",
    }
)


def serialize_chunk_page(
    *,
    page_index: int,
    offset: int,
    limit: int,
    total: int,
    chunks: list[ItemChunk],
) -> dict[str, Any]:
    """Tạo và kiểm tra kích thước dữ liệu một trang chunk trước khi lưu."""
    code = "source_chunks_invalid"
    page_index = _require_nonneg_int(page_index, code=code)
    offset = _require_nonneg_int(offset, code=code)
    limit = _require_nonneg_int(limit, code=code)
    total = _require_nonneg_int(total, code=code)
    if not chunks:
        raise SummaryPipelinePayloadError(code)
    serialized_chunks = [serialize_item_chunk(chunk) for chunk in chunks]
    count = len(serialized_chunks)
    if count > limit or offset + count > total:
        raise SummaryPipelinePayloadError(code)
    payload = {
        "page_index": page_index,
        "offset": offset,
        "limit": limit,
        "count": count,
        "total": total,
        "next_offset": offset + count,
        "chunks": serialized_chunks,
    }
    ensure_step_result_size(payload)
    return payload


def reconstruct_item_chunk(
    raw: object,
    *,
    expected_item_key: str,
    expected_document_id: str,
    expected_document_name: str,
) -> ItemChunk:
    """Dựng lại ItemChunk đã xác minh từ payload JSON-safe của trang chunk."""
    code = "source_chunks_invalid"
    data = _require_mapping(raw, code=code)
    _require_exact_keys(data, _CHUNK_KEYS, code=code)
    chunk_id = _require_str(data["chunk_id"], code=code)
    text = _require_str(data["text"], code=code)
    item_key = _require_str(data["item_key"], code=code)
    document_id = _require_str(data["document_id"], code=code)
    document_name = _require_str(data["document_name"], code=code)
    if (
        item_key != expected_item_key
        or document_id != expected_document_id
        or document_name != expected_document_name
    ):
        raise SummaryPipelinePayloadError(code)
    if data["metadata_state"] != "valid":
        raise SummaryPipelinePayloadError(code)
    if data["metadata_verified"] is not True:
        raise SummaryPipelinePayloadError(code)
    source_media_type = data["source_media_type"]
    if source_media_type not in (None, "audio", "video"):
        raise SummaryPipelinePayloadError(code)
    return ItemChunk(
        chunk_id=chunk_id,
        text=text,
        item_key=item_key,
        item_metadata={
            "document_id": document_id,
            "document_name": document_name,
        },
        metadata_state="valid",
        metadata_verified=True,
        item_timestamp=_require_optional_timestamp(
            data["item_timestamp"], code=code
        ),
        start_byte=_require_optional_nonneg_int(
            data["start_byte"], code=code
        ),
        end_byte=_require_optional_nonneg_int(
            data["end_byte"], code=code
        ),
        media_start_ms=_require_optional_nonneg_int(
            data["media_start_ms"], code=code
        ),
        media_end_ms=_require_optional_nonneg_int(
            data["media_end_ms"], code=code
        ),
        source_media_type=source_media_type,
    )


def reconstruct_chunk_page(
    payload: object,
    *,
    expected_page_index: int,
    expected_offset: int,
    expected_limit: int,
    expected_total: int,
    expected_item_key: str,
    expected_document_id: str,
    expected_document_name: str,
) -> list[ItemChunk]:
    """Kiểm tra lại đúng một trang chunk trước khi đưa vào Map."""
    code = "source_chunks_invalid"
    ensure_step_result_size(payload)
    data = _require_mapping(payload, code=code)
    _require_exact_keys(data, _CHUNK_PAGE_KEYS, code=code)
    page_index = _require_nonneg_int(data["page_index"], code=code)
    offset = _require_nonneg_int(data["offset"], code=code)
    limit = _require_nonneg_int(data["limit"], code=code)
    count = _require_nonneg_int(data["count"], code=code)
    total = _require_nonneg_int(data["total"], code=code)
    next_offset = _require_nonneg_int(data["next_offset"], code=code)
    if (
        page_index != expected_page_index
        or offset != expected_offset
        or limit != expected_limit
        or total != expected_total
        or count == 0
        or next_offset != offset + count
        or count > limit
        or next_offset > total
        or (count < limit and next_offset < total)
    ):
        raise SummaryPipelinePayloadError(code)
    raw_chunks = data["chunks"]
    if not isinstance(raw_chunks, list) or len(raw_chunks) != count:
        raise SummaryPipelinePayloadError(code)
    chunks = [
        reconstruct_item_chunk(
            raw_chunk,
            expected_item_key=expected_item_key,
            expected_document_id=expected_document_id,
            expected_document_name=expected_document_name,
        )
        for raw_chunk in raw_chunks
    ]
    return chunks


_PROVENANCE_KEYS = frozenset(
    {
        "chunk_id",
        "item_key",
        "document_id",
        "document_name",
        "metadata_state",
        "metadata_verified",
        "item_timestamp",
        "start_byte",
        "end_byte",
        "media_start_ms",
        "media_end_ms",
        "source_media_type",
    }
)


def _reconstruct_provenance(raw: object, *, code: str) -> MapChunkProvenance:
    data = _require_mapping(raw, code=code)
    _require_exact_keys(data, _PROVENANCE_KEYS, code=code)
    source_media_type = data["source_media_type"]
    if source_media_type not in (None, "audio", "video"):
        raise SummaryPipelinePayloadError(code)
    return MapChunkProvenance(
        chunk_id=_require_str(data["chunk_id"], code=code),
        item_key=_require_str(data["item_key"], code=code),
        document_id=_require_str(data["document_id"], code=code),
        document_name=_require_str(data["document_name"], code=code),
        metadata_state=_require_str(data["metadata_state"], code=code),
        metadata_verified=_require_bool(
            data["metadata_verified"], code=code
        ),
        item_timestamp=_require_optional_timestamp(
            data["item_timestamp"], code=code
        ),
        start_byte=_require_optional_nonneg_int(
            data["start_byte"], code=code
        ),
        end_byte=_require_optional_nonneg_int(
            data["end_byte"], code=code
        ),
        media_start_ms=_require_optional_nonneg_int(
            data["media_start_ms"], code=code
        ),
        media_end_ms=_require_optional_nonneg_int(
            data["media_end_ms"], code=code
        ),
        source_media_type=source_media_type,
    )


_MAP_RESULT_KEYS = frozenset(
    {
        "batch_index",
        "document_id",
        "document_name",
        "item_key",
        "summary",
        "model",
        "finish_reason",
        "generation_id",
        "provider",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost",
        "cost_details",
        "cost_details_complete",
        "provenance",
    }
)


def reconstruct_map_result(
    payload: object,
    *,
    expected_batch_index: int,
    expected_document_id: str,
    expected_document_name: str,
    expected_item_key: str,
) -> MapResult:
    """Dựng lại MapResult có kiểu và chi phí Decimal từ step result."""
    code = "map_result_invalid"
    ensure_step_result_size(payload)
    data = _require_mapping(payload, code=code)
    _require_exact_keys(data, _MAP_RESULT_KEYS, code=code)
    batch_index = _require_nonneg_int(
        data["batch_index"], code=code
    )
    document_id = _require_str(data["document_id"], code=code)
    document_name = _require_str(data["document_name"], code=code)
    item_key = _require_str(data["item_key"], code=code)
    if (
        batch_index != expected_batch_index
        or document_id != expected_document_id
        or document_name != expected_document_name
        or item_key != expected_item_key
    ):
        raise SummaryPipelinePayloadError(code)
    provenance_raw = data["provenance"]
    if not isinstance(provenance_raw, list) or not provenance_raw:
        raise SummaryPipelinePayloadError(code)
    provenance = tuple(
        _reconstruct_provenance(item, code=code)
        for item in provenance_raw
    )
    cost_details = _parse_cost_details(
        data["cost_details"], code=code
    )
    cost_details_complete = _require_bool(
        data["cost_details_complete"], code=code
    )
    if cost_details_complete != (cost_details is not None):
        raise SummaryPipelinePayloadError(code)
    result = MapResult(
        batch_index=batch_index,
        document_id=document_id,
        document_name=document_name,
        item_key=item_key,
        summary=_require_str(data["summary"], code=code),
        model=_require_str(data["model"], code=code),
        finish_reason=_require_optional_str(
            data["finish_reason"], code=code
        ),
        generation_id=_require_optional_str(
            data["generation_id"], code=code
        ),
        provider=_require_optional_str(data["provider"], code=code),
        prompt_tokens=_require_nonneg_int(
            data["prompt_tokens"], code=code
        ),
        completion_tokens=_require_nonneg_int(
            data["completion_tokens"], code=code
        ),
        total_tokens=_require_nonneg_int(
            data["total_tokens"], code=code
        ),
        cost=_parse_decimal(data["cost"], code=code),
        cost_details=cost_details,
        provenance=provenance,
    )
    try:
        result.to_dict()
    except Exception:
        raise SummaryPipelinePayloadError(code) from None
    return result


_CITATION_KEYS = frozenset(
    {"citation_id", "map_batch_index", "provenance"}
)
_REDUCE_RESULT_KEYS = frozenset(
    {
        "level",
        "batch_index",
        "document_id",
        "document_name",
        "item_key",
        "summary",
        "citations",
        "model",
        "finish_reason",
        "generation_id",
        "provider",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost",
        "cost_details",
        "cost_details_complete",
    }
)


def _reconstruct_citation(
    raw: object,
    *,
    code: str,
) -> ReduceCitation:
    data = _require_mapping(raw, code=code)
    _require_exact_keys(data, _CITATION_KEYS, code=code)
    provenance_raw = data["provenance"]
    if not isinstance(provenance_raw, list) or not provenance_raw:
        raise SummaryPipelinePayloadError(code)
    return ReduceCitation(
        citation_id=_require_str(data["citation_id"], code=code),
        map_batch_index=_require_nonneg_int(
            data["map_batch_index"], code=code
        ),
        provenance=tuple(
            _reconstruct_provenance(item, code=code)
            for item in provenance_raw
        ),
    )


def reconstruct_reduce_result(
    payload: object,
    *,
    expected_level: int,
    expected_batch_index: int,
    expected_document_id: str,
    expected_document_name: str,
    expected_item_key: str,
    expected_citation_ids: tuple[str, ...],
) -> ReduceResult:
    """Dựng lại ReduceResult và xác minh citation catalog gốc."""
    code = "reduce_result_invalid"
    ensure_step_result_size(payload)
    data = _require_mapping(payload, code=code)
    _require_exact_keys(data, _REDUCE_RESULT_KEYS, code=code)
    level = _require_nonneg_int(data["level"], code=code)
    batch_index = _require_nonneg_int(
        data["batch_index"], code=code
    )
    document_id = _require_str(data["document_id"], code=code)
    document_name = _require_str(data["document_name"], code=code)
    item_key = _require_str(data["item_key"], code=code)
    if (
        level != expected_level
        or batch_index != expected_batch_index
        or document_id != expected_document_id
        or document_name != expected_document_name
        or item_key != expected_item_key
    ):
        raise SummaryPipelinePayloadError(code)
    citations_raw = data["citations"]
    if not isinstance(citations_raw, list) or not citations_raw:
        raise SummaryPipelinePayloadError(code)
    citations = tuple(
        _reconstruct_citation(item, code=code)
        for item in citations_raw
    )
    if tuple(item.citation_id for item in citations) != tuple(
        expected_citation_ids
    ):
        raise SummaryPipelinePayloadError(code)
    cost_details = _parse_cost_details(
        data["cost_details"], code=code
    )
    cost_details_complete = _require_bool(
        data["cost_details_complete"], code=code
    )
    if cost_details_complete != (cost_details is not None):
        raise SummaryPipelinePayloadError(code)
    result = ReduceResult(
        level=level,
        batch_index=batch_index,
        document_id=document_id,
        document_name=document_name,
        item_key=item_key,
        summary=_require_str(data["summary"], code=code),
        citations=citations,
        model=_require_str(data["model"], code=code),
        finish_reason=_require_optional_str(
            data["finish_reason"], code=code
        ),
        generation_id=_require_optional_str(
            data["generation_id"], code=code
        ),
        provider=_require_optional_str(data["provider"], code=code),
        prompt_tokens=_require_nonneg_int(
            data["prompt_tokens"], code=code
        ),
        completion_tokens=_require_nonneg_int(
            data["completion_tokens"], code=code
        ),
        total_tokens=_require_nonneg_int(
            data["total_tokens"], code=code
        ),
        cost=_parse_decimal(data["cost"], code=code),
        cost_details=cost_details,
    )
    try:
        result.to_dict()
    except Exception:
        raise SummaryPipelinePayloadError(code) from None
    return result


def map_error_code(exc: BaseException) -> str:
    """Ánh xạ lỗi Map/OpenRouter sang mã tĩnh an toàn cho summary job."""
    if isinstance(exc, OpenRouterConfigError):
        return "map_configuration_failed"
    if isinstance(exc, InvalidMapConfigError):
        return "map_configuration_failed"
    if isinstance(exc, InputBudgetExceededError):
        return "map_input_budget_exceeded"
    if isinstance(exc, MaxMapCallsExceededError):
        return "map_call_limit_exceeded"
    if isinstance(exc, InvalidSourceChunkError):
        return "map_source_invalid"
    if isinstance(exc, TruncatedMapGenerationError):
        return "map_generation_truncated"
    if isinstance(exc, OversizedMapOutputError):
        return "map_output_too_large"
    if isinstance(exc, ResultSerializationLimitError):
        return "map_result_invalid"
    if isinstance(exc, (InvalidMapGenerationError, SummaryMapError)):
        return "map_generation_failed"
    if isinstance(exc, OpenRouterError):
        return "map_generation_failed"
    return "map_generation_failed"


def reduce_error_code(exc: BaseException) -> str:
    """Ánh xạ lỗi Reduce/OpenRouter sang mã tĩnh an toàn cho summary job."""
    if isinstance(exc, OpenRouterConfigError):
        return "reduce_configuration_failed"
    if isinstance(exc, InvalidReduceConfigError):
        return "reduce_configuration_failed"
    if isinstance(exc, ReduceInputBudgetExceededError):
        return "reduce_input_budget_exceeded"
    if isinstance(exc, ReduceMaxCallsExceededError):
        return "reduce_call_limit_exceeded"
    if isinstance(exc, ReduceMaxLevelsExceededError):
        return "reduce_hierarchy_limit_exceeded"
    if isinstance(exc, ReduceNoProgressError):
        return "reduce_no_progress"
    if isinstance(exc, ReduceCitationLimitError):
        return "reduce_citation_limit_exceeded"
    if isinstance(exc, InvalidReduceProvenanceError):
        return "reduce_provenance_invalid"
    if isinstance(exc, InvalidReduceCitationError):
        return "reduce_citation_invalid"
    if isinstance(exc, TruncatedReduceGenerationError):
        return "reduce_generation_truncated"
    if isinstance(exc, OversizedReduceOutputError):
        return "reduce_output_too_large"
    if isinstance(exc, ReduceResultSerializationError):
        return "reduce_result_invalid"
    if isinstance(exc, InvalidReduceInputError):
        return "reduce_input_invalid"
    if isinstance(exc, (InvalidReduceGenerationError, SummaryReduceError)):
        return "reduce_generation_failed"
    if isinstance(exc, OpenRouterError):
        return "reduce_generation_failed"
    return "reduce_generation_failed"
