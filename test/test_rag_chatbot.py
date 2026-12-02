"""Tests for the OpenRouter client and RAG orchestration.

All HTTP calls are mocked; no real OpenRouter or ChromaDB access is used.
Run: python -m pytest -q test/test_rag_chatbot.py
"""

import io
import json
import urllib.error
from unittest.mock import patch

import pytest

import rag_chatbot


class FakeResponse:
    def __init__(self, payload=None, *, status=200, headers=None, body=None):
        if body is None:
            body = json.dumps(payload if payload is not None else {}).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self._body = body
        self._status = status
        self.headers = headers or {}

    def getcode(self):
        return self._status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _completion(
    content="OpenRouter answer",
    *,
    model="actual/model:free",
    finish_reason="stop",
    usage=None,
):
    return {
        "model": model,
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage
        if usage is not None
        else {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
    }


class _CapturedRequests(list):
    def __init__(self):
        super().__init__()
        self.timeouts = []


def _mock_urlopen(monkeypatch, responses):
    requests = _CapturedRequests()

    def fake_urlopen(request, timeout):
        requests.append(request)
        requests.timeouts.append(timeout)
        response = responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    monkeypatch.setattr(rag_chatbot.urllib.request, "urlopen", fake_urlopen)
    return requests


def _http_error(code, message, body):
    return urllib.error.HTTPError(
        "https://openrouter.ai/api/v1/chat/completions",
        code,
        message,
        {},
        io.BytesIO(body.encode("utf-8")),
    )


@pytest.fixture(autouse=True)
def openrouter_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "unit-test-openrouter-key")
    monkeypatch.setattr(rag_chatbot, "ENABLE_QUERY_TRANSLATION", False)


# ---------------------------------------------------------------------------
# OpenRouter client
# ---------------------------------------------------------------------------

def test_successful_completion_extracts_actual_model_usage_and_finish_reason(monkeypatch):
    requests = _mock_urlopen(monkeypatch, [FakeResponse(_completion())])

    result = rag_chatbot._request_completion(
        [{"role": "user", "content": "Hello"}]
    )

    assert result == {
        "answer": "OpenRouter answer",
        "model": "actual/model:free",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
    }
    assert len(requests) == 1
    request = requests[0]
    payload = json.loads(request.data.decode("utf-8"))
    assert request.full_url == rag_chatbot.OPENROUTER_API_URL
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == (
        f"Bearer {rag_chatbot.os.getenv('OPENROUTER_API_KEY')}"
    )
    assert request.get_header("Content-type") == "application/json"
    assert payload["model"] == rag_chatbot.OPENROUTER_MODEL
    assert payload["messages"] == [{"role": "user", "content": "Hello"}]
    assert payload["stream"] is False
    assert payload["reasoning"] == {"effort": "none"}
    assert payload["max_tokens"] == rag_chatbot.OPENROUTER_MAX_TOKENS


def test_actual_model_can_differ_from_requested_free_router(monkeypatch):
    _mock_urlopen(
        monkeypatch,
        [FakeResponse(_completion(model="some/provider-model:free"))],
    )

    result = rag_chatbot._request_completion(
        [{"role": "user", "content": "Hello"}],
        model_name="openrouter/free",
    )

    assert result["model"] == "some/provider-model:free"


@pytest.mark.parametrize(
    "code",
    [401, 403, 404, 429, 500, 503],
)
def test_openrouter_http_errors_are_reported_without_retry(monkeypatch, code):
    requests = _mock_urlopen(
        monkeypatch,
        [_http_error(code, "upstream failure", '{"detail":"secret upstream detail"}')],
    )

    with pytest.raises(rag_chatbot.LLMAPIError) as exc_info:
        rag_chatbot._request_completion(
            [{"role": "user", "content": "Hello"}]
        )

    assert f"HTTP {code}" in str(exc_info.value)
    assert "secret upstream detail" not in str(exc_info.value)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("timed out"),
        urllib.error.URLError(TimeoutError("timed out")),
        urllib.error.URLError(ConnectionRefusedError("connection refused")),
    ],
    ids=["timeout", "url-timeout", "connection"],
)
def test_timeout_and_connection_errors_are_reported(monkeypatch, failure):
    requests = _mock_urlopen(monkeypatch, [failure])

    with pytest.raises(rag_chatbot.LLMAPIError):
        rag_chatbot._request_completion(
            [{"role": "user", "content": "Hello"}]
        )

    assert len(requests) == 1


@pytest.mark.parametrize(
    "body",
    [
        "not-json",
        json.dumps({"model": "actual/model:free"}),
        json.dumps(_completion("   ")),
        json.dumps({"choices": []}),
    ],
    ids=["malformed-json", "missing-choices", "empty-answer", "empty-choices"],
)
def test_malformed_or_empty_completion_is_rejected(monkeypatch, body):
    _mock_urlopen(monkeypatch, [FakeResponse(body=body, status=200)])

    with pytest.raises(rag_chatbot.LLMAPIError):
        rag_chatbot._request_completion(
            [{"role": "user", "content": "Hello"}]
        )


def test_missing_api_key_fails_before_http(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    requests = _mock_urlopen(monkeypatch, [])

    with pytest.raises(rag_chatbot.LLMAPIError, match="OPENROUTER_API_KEY"):
        rag_chatbot._request_completion(
            [{"role": "user", "content": "Hello"}]
        )

    assert requests == []


@pytest.mark.parametrize("model_name", ["paid/model", "gpt-4o", ""])
def test_non_free_models_are_rejected_before_http(monkeypatch, model_name):
    requests = _mock_urlopen(monkeypatch, [])

    with pytest.raises(rag_chatbot.LLMAPIError):
        rag_chatbot._request_completion(
            [{"role": "user", "content": "Hello"}],
            model_name=model_name,
        )

    assert requests == []


def test_explicit_free_model_is_allowed(monkeypatch):
    requests = _mock_urlopen(
        monkeypatch,
        [FakeResponse(_completion(model="some/model:free"))],
    )

    result = rag_chatbot._request_completion(
        [{"role": "user", "content": "Hello"}],
        model_name="some/model:free",
    )

    assert result["model"] == "some/model:free"
    payload = json.loads(requests[0].data.decode("utf-8"))
    assert payload["model"] == "some/model:free"


# ---------------------------------------------------------------------------
# Translation is opt-in
# ---------------------------------------------------------------------------

def test_translation_disabled_makes_no_second_llm_call():
    with patch("rag_chatbot._create_chat_completion") as mock_completion:
        result = rag_chatbot.translate_to_english("Đây là gì?")

    assert result == "Đây là gì?"
    mock_completion.assert_not_called()


def test_translation_enabled_skips_ascii_question(monkeypatch):
    monkeypatch.setattr(rag_chatbot, "ENABLE_QUERY_TRANSLATION", True)

    with patch("rag_chatbot._create_chat_completion") as mock_completion:
        result = rag_chatbot.translate_to_english("What is this?")

    assert result == "What is this?"
    mock_completion.assert_not_called()


def test_translation_enabled_invokes_second_llm_call(monkeypatch):
    monkeypatch.setattr(rag_chatbot, "ENABLE_QUERY_TRANSLATION", True)

    with patch(
        "rag_chatbot._create_chat_completion",
        return_value="What is this?",
    ) as mock_completion:
        result = rag_chatbot.translate_to_english("Đây là gì?")

    assert result == "What is this?"
    mock_completion.assert_called_once()
    args, kwargs = mock_completion.call_args
    assert args[0][-1]["content"] == "Đây là gì?"
    assert kwargs["max_tokens"] == 512


def test_translation_failure_falls_back_to_original(monkeypatch):
    monkeypatch.setattr(rag_chatbot, "ENABLE_QUERY_TRANSLATION", True)

    with patch(
        "rag_chatbot._create_chat_completion",
        side_effect=rag_chatbot.LLMAPIError("translation unavailable"),
    ):
        result = rag_chatbot.translate_to_english("Đây là gì?")

    assert result == "Đây là gì?"


# ---------------------------------------------------------------------------
# RAG orchestration
# ---------------------------------------------------------------------------

def test_build_rag_prompt_forwards_document_id_and_name():
    with patch("rag_chatbot.translate_to_english", return_value="translated") as mock_translate, \
         patch("rag_chatbot.search_similar_chunks", return_value=["chunk text"]) as mock_search:
        prompt = rag_chatbot.build_rag_prompt(
            "câu hỏi",
            "report.pdf",
            top_k=5,
            document_id="doc-123",
        )

    mock_translate.assert_called_once_with("câu hỏi")
    mock_search.assert_called_once_with(
        "translated",
        top_k=5,
        document_name="report.pdf",
        document_id="doc-123",
    )
    assert "chunk text" in prompt
    assert "câu hỏi" in prompt


def test_build_rag_prompt_keeps_positional_compatibility():
    with patch("rag_chatbot.translate_to_english", return_value="translated"), \
         patch("rag_chatbot.search_similar_chunks", return_value=[]) as mock_search:
        rag_chatbot.build_rag_prompt("question", "legacy.pdf", 2)

    mock_search.assert_called_once_with(
        "translated",
        top_k=2,
        document_name="legacy.pdf",
        document_id=None,
    )


def test_answer_question_forwards_id_and_returns_model_metadata():
    generated = {
        "answer": "ok",
        "model": "actual/model:free",
        "finish_reason": "stop",
        "usage": {"total_tokens": 12},
        "response_time_seconds": 0.2,
    }
    with patch("rag_chatbot.build_rag_prompt", return_value="prompt") as mock_build, \
         patch("rag_chatbot.generate_answer_with_model", return_value=generated) as mock_generate:
        result = rag_chatbot.answer_question(
            "question",
            "report.pdf",
            document_id="doc-123",
        )

    mock_build.assert_called_once_with(
        "question",
        "report.pdf",
        document_id="doc-123",
    )
    mock_generate.assert_called_once_with(
        "prompt",
        model_name=rag_chatbot.OPENROUTER_MODEL,
    )
    assert result == generated


def test_ask_question_remains_string_compatible():
    generated = {
        "answer": "ok",
        "model": "actual/model:free",
        "finish_reason": "stop",
        "usage": {},
        "response_time_seconds": 0.1,
    }
    with patch("rag_chatbot.answer_question", return_value=generated):
        assert rag_chatbot.ask_question("question") == "ok"


def test_ask_question_preserves_positional_document_name():
    generated = {
        "answer": "ok",
        "model": "actual/model:free",
        "finish_reason": "stop",
        "usage": {},
        "response_time_seconds": 0.1,
    }
    with patch("rag_chatbot.answer_question", return_value=generated) as mock_answer:
        rag_chatbot.ask_question("question", "legacy.pdf")

    mock_answer.assert_called_once_with(
        "question",
        "legacy.pdf",
        document_id=None,
    )


def test_compare_models_returns_one_free_model_result():
    result = {
        "answer": "ok",
        "model": "actual/model:free",
        "finish_reason": "stop",
        "usage": {"total_tokens": 12},
        "response_time_seconds": 0.1,
    }
    with patch("rag_chatbot.build_rag_prompt", return_value="prompt") as mock_build, \
         patch("rag_chatbot.generate_answer_with_model", return_value=result) as mock_generate:
        results = rag_chatbot.compare_models(
            "question",
            "report.pdf",
            document_id="doc-123",
        )

    mock_build.assert_called_once_with(
        "question",
        "report.pdf",
        document_id="doc-123",
    )
    mock_generate.assert_called_once_with(
        "prompt",
        model_name=rag_chatbot.OPENROUTER_MODEL,
    )
    assert results == [result]


def test_generate_answer_with_model_adds_latency_to_metadata():
    generated = {
        "answer": "answer",
        "model": "actual/model:free",
        "finish_reason": "stop",
        "usage": {"total_tokens": 3},
    }
    with patch("rag_chatbot._request_completion", return_value=generated):
        result = rag_chatbot.generate_answer_with_model("prompt")

    assert result["model"] == "actual/model:free"
    assert result["answer"] == "answer"
    assert isinstance(result["response_time_seconds"], float)
