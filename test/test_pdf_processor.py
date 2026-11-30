"""Unit tests for pdf_processor.

Uses mocks only — no real PDF files, no Gemini API, no ChromaDB.
Run: python -m pytest -q test/test_pdf_processor.py
"""

import inspect
from unittest.mock import MagicMock, patch

import pytest

from pdf_processor import chunk_text, extract_text_from_pdf


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_reader(page_texts):
    """Build a fake pypdf reader whose pages return the given texts."""
    reader = MagicMock()
    pages = []
    for text in page_texts:
        page = MagicMock()
        page.extract_text.return_value = text
        pages.append(page)
    reader.pages = pages
    return reader


def _extract(page_texts):
    """Run extract_text_from_pdf against a mocked PDF with the given page texts."""
    reader = _mock_reader(page_texts)
    with patch("pdf_processor.pypdf.PdfReader", return_value=reader) as mock_reader_cls:
        result = extract_text_from_pdf("fake.pdf")
    mock_reader_cls.assert_called_once_with("fake.pdf")
    return result


def _text_of_length(chars: int) -> str:
    """Deterministic text of exactly `chars` characters."""
    base = "The quick brown fox jumps over the lazy dog. "
    return (base * (chars // len(base) + 1))[:chars]


def _reconstruct(chunks, overlap: int) -> str:
    """Rebuild the original text from sliding-window chunks."""
    if not chunks:
        return ""
    return chunks[0] + "".join(c[overlap:] for c in chunks[1:])


# ---------------------------------------------------------------------------
# extract_text_from_pdf
# ---------------------------------------------------------------------------

def test_extracts_text_from_multiple_pages():
    result = _extract(["First page content.", "Second page content."])
    assert result == "First page content.\n\nSecond page content."


def test_skips_pages_returning_none():
    result = _extract(["Hello", None, "World"])
    assert result == "Hello\n\nWorld"


def test_skips_empty_and_whitespace_only_pages():
    result = _extract(["Real content", "", "   ", "\n\t\n", "More content"])
    assert result == "Real content\n\nMore content"


def test_raises_value_error_when_pdf_has_no_text():
    with pytest.raises(ValueError, match="OCR"):
        _extract([None, "", "   "])


def test_raises_value_error_when_pdf_has_no_pages():
    with pytest.raises(ValueError, match="OCR"):
        _extract([])


def test_error_message_explains_scanned_pdfs_need_ocr():
    with pytest.raises(ValueError) as exc_info:
        _extract([None])
    message = str(exc_info.value)
    assert "OCR" in message
    assert "scanned" in message.lower()


# ---------------------------------------------------------------------------
# chunk_text — parameter validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size_raises(chunk_size):
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text("some text", chunk_size=chunk_size, overlap=0)


@pytest.mark.parametrize("overlap", [-1, 10, 11])
def test_invalid_overlap_raises(overlap):
    # overlap must satisfy 0 <= overlap < chunk_size (chunk_size=10 here)
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("some text", chunk_size=10, overlap=overlap)


def test_validation_takes_precedence_over_empty_input():
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text("", chunk_size=0, overlap=0)


def test_overlap_zero_and_max_boundary_are_valid():
    # overlap = 0 and overlap = chunk_size - 1 are both valid
    assert chunk_text("hello world", chunk_size=11, overlap=0) == ["hello world"]
    assert chunk_text("hello world", chunk_size=11, overlap=10) == ["hello world"]


# ---------------------------------------------------------------------------
# chunk_text — empty input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["", "   ", "\n\n\t  \n"])
def test_empty_or_whitespace_only_input_returns_empty_list(text):
    assert chunk_text(text) == []


# ---------------------------------------------------------------------------
# chunk_text — original defaults
# ---------------------------------------------------------------------------

def test_default_parameters_are_preserved():
    signature = inspect.signature(chunk_text)
    assert signature.parameters["chunk_size"].default == 500
    assert signature.parameters["overlap"].default == 50


# ---------------------------------------------------------------------------
# chunk_text — chunk boundaries
# ---------------------------------------------------------------------------

def test_short_text_returns_single_chunk():
    assert chunk_text("Hello world.", chunk_size=500, overlap=50) == ["Hello world."]


def test_default_parameters_split_long_text():
    text = _text_of_length(1300)  # > chunk_size=500
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)


def test_chunks_never_exceed_chunk_size():
    text = _text_of_length(1300)
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_first_chunk_is_the_first_chunk_size_characters():
    text = _text_of_length(1300)
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert chunks[0] == text[:500]


def test_zero_overlap_windows_are_contiguous_non_overlapping_slices():
    text = _text_of_length(1000)
    chunks = chunk_text(text, chunk_size=400, overlap=0)
    assert chunks == [text[0:400], text[400:800], text[800:1000]]


# ---------------------------------------------------------------------------
# chunk_text — overlap
# ---------------------------------------------------------------------------

def test_overlap_between_consecutive_chunks():
    text = _text_of_length(1000)
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    for prev, current in zip(chunks, chunks[1:]):
        assert current[:50] == prev[-50:]


def test_overlap_matches_the_configured_value():
    text = _text_of_length(1000)
    chunks = chunk_text(text, chunk_size=300, overlap=120)
    for prev, current in zip(chunks, chunks[1:]):
        assert current[:120] == prev[-120:]


def test_overlap_zero_produces_no_overlap():
    text = _text_of_length(1000)
    chunks = chunk_text(text, chunk_size=400, overlap=0)
    assert len(chunks) > 1
    offset = 0
    for prev, current in zip(chunks, chunks[1:]):
        offset += len(prev)
        # windows are exactly step=chunk_size apart, so they share no characters
        assert current[:50] == text[offset: offset + 50]


# ---------------------------------------------------------------------------
# chunk_text — text preservation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "chunk_size, overlap, length",
    [
        (500, 50, 1300),   # defaults, multiple chunks
        (200, 50, 1000),   # smaller windows
        (400, 0, 1000),    # no overlap
        (500, 50, 300),    # shorter than one chunk
        (64, 16, 1000),    # tiny windows, long text
    ],
)
def test_all_characters_are_preserved(chunk_size, overlap, length):
    text = _text_of_length(length)
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    assert _reconstruct(chunks, overlap) == text


def test_text_preservation_with_newlines_and_vietnamese():
    text = (
        "Toán học là nền tảng của AI.\n\n"
        "Chương này nói về vector và không gian nhúng.\n\n"
        "Kết luận: AI phụ thuộc rất nhiều vào toán."
    )
    chunks = chunk_text(text, chunk_size=40, overlap=10)
    assert len(chunks) > 1
    assert _reconstruct(chunks, 10) == text
