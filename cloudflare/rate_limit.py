"""Adapter cho Cloudflare Workers Rate Limiting binding trong Python Worker.

Module này chỉ gọi binding ``RATE_LIMITER`` đã được cấu hình trong
``wrangler.jsonc``. Khóa giới hạn phải là Supabase subject đã được xác thực từ
JWT; không nhận user ID, email, document ID, IP hay access token từ client.

Các import ``js`` chỉ được thực hiện khi chuyển options sang JavaScript object
để module import được trong môi trường CPython dùng cho unit test.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

RATE_LIMIT_BINDING = "RATE_LIMITER"
MAX_SUBJECT_LENGTH = 256

# Trọng số dùng chung một allowance cho các route tốn kém.
ROUTE_DELTAS = {
    "/documents": 1,
    "/summary-jobs/{job_id}": 1,
    "/documents/{document_id}/summary": 5,
    "/api/search": 4,
    "/upload-pdf": 5,
    "/ask": 10,
}


class RateLimitError(Exception):
    """Lỗi cơ sở đã được làm sạch của rate limiter."""


class RateLimitExceededError(RateLimitError):
    """Người dùng vượt quá allowance hiện tại."""


class RateLimiterUnavailableError(RateLimitError):
    """Binding thiếu, lỗi, hoặc trả về kết quả không hợp lệ."""

    def __init__(self, code: str = "rate_limiter_unavailable") -> None:
        super().__init__(code)
        self.code = code


def _binding_from_env(env: object | None, name: str) -> object | None:
    if env is None:
        return None
    if isinstance(env, Mapping):
        return env.get(name)
    try:
        return getattr(env, name, None)
    except Exception:
        return None


def _validate_subject(user_id: object) -> str:
    if not isinstance(user_id, str):
        raise RateLimiterUnavailableError("invalid_subject")
    if (
        not user_id
        or len(user_id) > MAX_SUBJECT_LENGTH
        or user_id != user_id.strip()
        or any(ord(character) < 32 or character.isspace() for character in user_id)
    ):
        raise RateLimiterUnavailableError("invalid_subject")
    return user_id


def _validate_delta(delta: object) -> int:
    if isinstance(delta, bool) or not isinstance(delta, int) or delta <= 0:
        raise RateLimiterUnavailableError("invalid_delta")
    return delta


def _to_js_options(options: Mapping[str, object]) -> Any:
    """Tạo plain JavaScript object thay vì để Pyodide tạo JavaScript Map."""
    try:
        from js import JSON as js_json  # type: ignore[import-not-found]
    except Exception as exc:
        raise RateLimiterUnavailableError("js_unavailable") from exc
    try:
        serialized = json.dumps(dict(options), separators=(",", ":"))
        return js_json.parse(serialized)
    except Exception as exc:
        raise RateLimiterUnavailableError("options_conversion_failed") from exc


def _result_success(result: object) -> object:
    if isinstance(result, Mapping):
        if "success" not in result:
            raise RateLimiterUnavailableError("invalid_result")
        return result["success"]
    try:
        return result.success
    except Exception as exc:
        raise RateLimiterUnavailableError("invalid_result") from exc


async def enforce_rate_limit(
    env: object | None,
    user_id: object,
    delta: object,
    *,
    binding_name: str = RATE_LIMIT_BINDING,
) -> None:
    """Kiểm tra allowance dùng chung cho một verified Supabase subject.

    Chỉ trả về khi binding trả về ``success is True``. Mọi trường hợp thiếu
    binding, lỗi gọi/chuyển đổi, hoặc kết quả không rõ ràng đều fail closed.
    """
    subject = _validate_subject(user_id)
    weight = _validate_delta(delta)

    binding = _binding_from_env(env, binding_name)
    if binding is None:
        raise RateLimiterUnavailableError("missing_binding")
    try:
        limit_method = binding.limit
    except Exception as exc:
        raise RateLimiterUnavailableError("missing_limit_method") from exc
    if not callable(limit_method):
        raise RateLimiterUnavailableError("missing_limit_method")

    options = _to_js_options({"key": subject, "delta": weight})

    try:
        pending = limit_method(options)
    except Exception as exc:
        raise RateLimiterUnavailableError("limit_call_failed") from exc
    try:
        result = await pending
    except Exception as exc:
        raise RateLimiterUnavailableError("limit_call_failed") from exc

    success = _result_success(result)
    if success is True:
        return
    if success is False:
        raise RateLimitExceededError("rate_limit_exceeded")
    raise RateLimiterUnavailableError("invalid_result")
