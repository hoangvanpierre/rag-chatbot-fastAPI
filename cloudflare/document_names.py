"""Chuẩn hóa tên tài liệu và khóa AI Search theo registry UUID.

Quy tắc tên tài liệu ở đây phải khớp chính xác với CHECK constraint của bảng
``public.rag_documents`` trong migration. Khóa AI Search chỉ phụ thuộc vào
``document_id`` do registry sinh, không phụ thuộc tên tài liệu.
"""

from __future__ import annotations

import re
import uuid

CANONICAL_DOCUMENT_NAME_MIN_LENGTH = 5
CANONICAL_DOCUMENT_NAME_MAX_LENGTH = 128
CANONICAL_DOCUMENT_NAME_REGEX = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,123}\.pdf$"
)
_CANONICAL_STEM_MAX_LENGTH = 124
_ALLOWED_ASCII = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
)


def canonical_document_name(filename: str | None) -> str:
    """Chuẩn hóa tên file thành dạng an toàn, xác định, khớp DB constraint."""
    if not isinstance(filename, str) or not filename.strip():
        return "document.pdf"

    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    mapped = "".join(
        character if character in _ALLOWED_ASCII else "_"
        for character in base
    )
    if mapped.lower().endswith(".pdf"):
        stem = mapped[:-4]
    else:
        stem = mapped

    stem = stem.lstrip("._-")
    if not stem:
        stem = "document"

    stem = stem[:_CANONICAL_STEM_MAX_LENGTH].rstrip("._-")
    if not stem:
        stem = "document"
    return f"{stem}.pdf"


def is_canonical_document_name(value: object) -> bool:
    """Kiểm tra tên tài liệu đúng grammar mà CHECK constraint chấp nhận."""
    return (
        isinstance(value, str)
        and CANONICAL_DOCUMENT_NAME_MIN_LENGTH
        <= len(value)
        <= CANONICAL_DOCUMENT_NAME_MAX_LENGTH
        and CANONICAL_DOCUMENT_NAME_REGEX.fullmatch(value) is not None
    )


def build_registry_item_key(document_id: str) -> str:
    """Khóa AI Search xác định chỉ từ UUID của registry."""
    parsed = uuid.UUID(document_id)
    return f"{parsed}-document.pdf"
