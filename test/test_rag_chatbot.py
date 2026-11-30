"""Unit tests for document_id propagation through rag_chatbot.

Gemini and ChromaDB are mocked; no external APIs or persistent DB are used.
Run: python -m pytest -q test/test_rag_chatbot.py
"""

import os
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-real")

import rag_chatbot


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


def test_ask_question_forwards_document_id():
    with patch("rag_chatbot.build_rag_prompt", return_value="prompt") as mock_build, \
         patch("rag_chatbot.generate_answer_with_model", return_value={"answer": "ok"}) as mock_generate:
        answer = rag_chatbot.ask_question(
            "question",
            "report.pdf",
            document_id="doc-123",
        )

    mock_build.assert_called_once_with(
        "question",
        "report.pdf",
        document_id="doc-123",
    )
    mock_generate.assert_called_once_with("prompt", model_name="gemini-2.5-flash")
    assert answer == "ok"


def test_ask_question_preserves_positional_document_name():
    with patch("rag_chatbot.build_rag_prompt", return_value="prompt") as mock_build, \
         patch("rag_chatbot.generate_answer_with_model", return_value={"answer": "ok"}):
        rag_chatbot.ask_question("question", "legacy.pdf")

    mock_build.assert_called_once_with(
        "question",
        "legacy.pdf",
        document_id=None,
    )


def test_compare_models_forwards_document_id():
    with patch("rag_chatbot.build_rag_prompt", return_value="prompt") as mock_build, \
         patch(
             "rag_chatbot.generate_answer_with_model",
             side_effect=[
                 {"model": "gemini-2.5-flash", "answer": "a", "response_time_seconds": 0.1},
                 {"model": "gemini-2.5-flash-lite", "answer": "b", "response_time_seconds": 0.2},
             ],
         ) as mock_generate:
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
    assert [call.kwargs["model_name"] for call in mock_generate.call_args_list] == [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ]
    assert len(results) == 2
