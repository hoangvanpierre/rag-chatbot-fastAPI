import pypdf


def extract_text_from_pdf(file_path: str) -> str:
    """Trích xuất text từ PDF, bỏ qua các trang trắng.

    Raises:
        ValueError: nếu toàn bộ PDF không có text nào có thể trích xuất
            (ví dụ PDF dạng ảnh/scanned — cần OCR trước khi xử lý).
    """
    reader = pypdf.PdfReader(file_path)

    pages = []
    for page in reader.pages:
        page_text = page.extract_text()
        if not page_text:
            # Trang trả về None hoặc rỗng → bỏ qua
            continue
        page_text = page_text.strip()
        if page_text:
            # Trang chỉ toàn whitespace → bỏ qua
            pages.append(page_text)

    if not pages:
        raise ValueError(
            "Không tìm thấy text có thể trích xuất trong PDF. "
            "PDF scanned/ảnh có thể cần OCR trước khi xử lý "
            "(No extractable text found. Scanned/image-only PDFs may require OCR)."
        )

    return "\n\n".join(pages)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Chia text bằng sliding window: step = chunk_size - overlap.

    Các window chồng lấp nhau nên mọi ký tự gốc đều được giữ nguyên.
    """
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size phải là số nguyên dương (> 0), nhận được: {chunk_size!r}")
    if not isinstance(overlap, int) or not (0 <= overlap < chunk_size):
        raise ValueError(
            f"overlap phải thỏa 0 <= overlap < chunk_size ({chunk_size}), nhận được: {overlap!r}"
        )
    if not text or not text.strip():
        return []

    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(text), step):
        chunks.append(text[i : i + chunk_size])

        if i + chunk_size >= len(text):
            break

    return chunks
