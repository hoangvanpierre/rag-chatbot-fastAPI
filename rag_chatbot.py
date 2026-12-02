"""RAG orchestration using OpenRouter's OpenAI-compatible API."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv

from vector_store import search_similar_chunks

load_dotenv()

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip() or "openrouter/free"
OPENROUTER_MAX_TOKENS = int(os.getenv("OPENROUTER_MAX_TOKENS", "768"))
OPENROUTER_TIMEOUT_SECONDS = float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "90"))
ENABLE_QUERY_TRANSLATION = os.getenv(
    "ENABLE_QUERY_TRANSLATION",
    "false",
).strip().lower() in {"1", "true", "yes", "on"}


class LLMAPIError(RuntimeError):
    """Raised when the configured LLM provider cannot return a usable answer."""


def _allowed_model(model_name: str) -> bool:
    """Only the free router or explicit ``:free`` model IDs are permitted."""
    return model_name == "openrouter/free" or model_name.endswith(":free")


def _request_completion(
    messages: list[dict[str, str]],
    *,
    model_name: str | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Call OpenRouter once and return answer plus provider metadata.

    There are deliberately no retries here: a failed request must surface to the
    API layer instead of consuming additional quota.
    """
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise LLMAPIError(
            "Chưa cấu hình OPENROUTER_API_KEY. Hãy thêm API key vào .env."
        )

    selected_model = (
        OPENROUTER_MODEL if model_name is None else model_name
    ).strip()
    if not selected_model:
        raise LLMAPIError("OPENROUTER_MODEL không được để trống.")
    if not _allowed_model(selected_model):
        raise LLMAPIError(
            "Chỉ cho phép model openrouter/free hoặc model ID kết thúc bằng :free."
        )

    payload = {
        "model": selected_model,
        "messages": messages,
        "max_tokens": max_tokens if max_tokens is not None else OPENROUTER_MAX_TOKENS,
        "stream": False,
        "reasoning": {"effort": "none"},
    }
    request = urllib.request.Request(
        OPENROUTER_API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=OPENROUTER_TIMEOUT_SECONDS,
        ) as response:
            status = _response_status(response)
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        # Do not include the upstream body: it can contain vendor internals.
        raise LLMAPIError(
            f"OpenRouter API trả về HTTP {exc.code}."
        ) from exc
    except urllib.error.URLError as exc:
        reason = str(getattr(exc, "reason", "")).lower()
        if isinstance(getattr(exc, "reason", None), TimeoutError) or "timed out" in reason:
            raise LLMAPIError("OpenRouter API timeout.") from exc
        raise LLMAPIError("Không thể kết nối OpenRouter API.") from exc
    except TimeoutError as exc:
        raise LLMAPIError("OpenRouter API timeout.") from exc

    if status != 200:
        raise LLMAPIError(f"OpenRouter API trả về HTTP {status}.")

    try:
        result = json.loads(body)
    except json.JSONDecodeError as exc:
        raise LLMAPIError("OpenRouter trả về JSON không hợp lệ.") from exc

    if not isinstance(result, dict):
        raise LLMAPIError("OpenRouter trả về response không hợp lệ.")

    choices = result.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMAPIError("OpenRouter không trả về lựa chọn câu trả lời.")

    choice = choices[0]
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None

    if isinstance(content, list):
        content = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )

    if not isinstance(content, str) or not content.strip():
        raise LLMAPIError("OpenRouter trả về câu trả lời rỗng.")

    returned_model = result.get("model")
    if not isinstance(returned_model, str) or not returned_model.strip():
        returned_model = selected_model

    usage = result.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    return {
        "answer": content.strip(),
        "model": returned_model.strip(),
        "finish_reason": choice.get("finish_reason"),
        "usage": usage,
    }


def _response_status(response) -> int:
    getcode = getattr(response, "getcode", None)
    if callable(getcode):
        status = getcode()
        if isinstance(status, int):
            return status
    for attribute in ("status", "status_code", "code"):
        status = getattr(response, attribute, None)
        if isinstance(status, int):
            return status
    return 200


def _create_chat_completion(
    messages: list[dict[str, str]],
    *,
    model_name: str | None = None,
    max_tokens: int | None = None,
) -> str:
    """Small compatibility wrapper returning only the answer text."""
    return _request_completion(
        messages,
        model_name=model_name,
        max_tokens=max_tokens,
    )["answer"]


def translate_to_english(text: str) -> str:
    """Optionally translate a non-ASCII query before embedding retrieval.

    Translation is disabled by default. When ``ENABLE_QUERY_TRANSLATION`` is
    enabled, every non-ASCII question costs one extra OpenRouter request and
    consumes additional free-tier quota. If translation fails, retrieval falls
    back to the original question.
    """
    if not isinstance(text, str) or not text.strip():
        return text
    if not ENABLE_QUERY_TRANSLATION:
        return text
    if text.isascii():
        return text

    try:
        return _create_chat_completion(
            [
                {
                    "role": "system",
                    "content": (
                        "Translate the user's text into English. Preserve its "
                        "meaning and technical terms. Output only the translation."
                    ),
                },
                {"role": "user", "content": text},
            ],
            max_tokens=512,
        )
    except LLMAPIError as exc:
        print(f"Cảnh báo: Không dịch được câu hỏi: {exc}")
        return text


def build_rag_prompt(
    question: str,
    document_name: str = None,
    top_k: int = 3,
    *,
    document_id: str | None = None,
) -> str:
    question_for_search = translate_to_english(question)

    relevant_chunks = search_similar_chunks(
        question_for_search,
        top_k=top_k,
        document_name=document_name,
        document_id=document_id,
    )
    context = "\n\n".join(relevant_chunks)

    return f"""Dựa vào đoạn văn bản sau, hãy trả lời câu hỏi.
Nếu thông tin không có trong đoạn văn bản, hãy nói "Tôi không tìm thấy thông tin này trong tài liệu."

Đoạn văn bản:
{context}

Câu hỏi: {question}

Trả lời:"""


def generate_answer_with_model(
    prompt: str,
    model_name: str = OPENROUTER_MODEL,
) -> dict[str, Any]:
    """Generate an answer and return the actual model plus provider metadata.

    Raises:
        LLMAPIError: when OpenRouter fails or returns an empty completion.
    """
    start_time = time.perf_counter()
    result = _request_completion(
        [{"role": "user", "content": prompt}],
        model_name=model_name,
    )
    elapsed = time.perf_counter() - start_time
    result["response_time_seconds"] = round(elapsed, 2)
    return result


def answer_question(
    question: str,
    document_name: str = None,
    *,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Build the RAG prompt and return the complete answer metadata."""
    prompt = build_rag_prompt(
        question,
        document_name,
        document_id=document_id,
    )
    return generate_answer_with_model(prompt, model_name=OPENROUTER_MODEL)


def ask_question(
    question: str,
    document_name: str = None,
    *,
    document_id: str | None = None,
) -> str:
    """Backward-compatible string-returning wrapper around answer_question."""
    return answer_question(
        question,
        document_name,
        document_id=document_id,
    )["answer"]


def compare_models(
    question: str,
    document_name: str = None,
    *,
    document_id: str | None = None,
) -> list[dict]:
    """Backward-compatible single-result comparison endpoint.

    Only the configured free model/router is available, so this must not be
    presented as a genuine multi-model comparison.
    """
    prompt = build_rag_prompt(
        question,
        document_name,
        document_id=document_id,
    )
    return [generate_answer_with_model(prompt, model_name=OPENROUTER_MODEL)]
