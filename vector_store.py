import chromadb

DB_PATH = "chrome_db"
COLLECTION_NAME = "pdf_documents"

# Khởi tạo lazy: import module (ví dụ trong test hoặc script phụ) không mở
# persistent database. Test có thể inject một collection cô lập vào biến này.
collection = None


def _get_collection():
    global collection
    if collection is None:
        client = chromadb.PersistentClient(path=DB_PATH)
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return collection


def add_chunks_to_db(chunks: list[str], document_name: str, document_id: str) -> str:
    """Thêm chunks vào ChromaDB với identity của document.

    Args:
        chunks: Nội dung các chunk.
        document_name: Tên file đã sanitize, chỉ dùng để hiển thị/lọc legacy.
        document_id: ID duy nhất do caller sinh ra cho mỗi lần upload.

    Returns:
        document_id đã dùng để lưu.

    Raises:
        ValueError: nếu document_id rỗng hoặc không phải chuỗi.
    """
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id phải là chuỗi không rỗng và duy nhất cho mỗi lần upload")

    ids = [f"{document_id}_chunk_{index}" for index in range(len(chunks))]
    metadatas = [
        {
            "document_id": document_id,
            "document_name": document_name,
            "chunk_index": index,
        }
        for index in range(len(chunks))
    ]

    _get_collection().add(
        documents=chunks,
        ids=ids,
        metadatas=metadatas,
    )

    print(
        f"Đã thêm {len(chunks)} chunks vào ChromaDB cho document "
        f"'{document_name}' (document_id={document_id})"
    )
    return document_id


def search_similar_chunks(
    query: str,
    top_k: int = 3,
    document_name: str | None = None,
    document_id: str | None = None,
) -> list[str]:
    """Tìm top_k chunks giống nhất với query.

    document_id là filter chính. document_name được giữ làm fallback tương
    thích ngược; nếu cả hai được truyền, document_id thắng. Không truyền
    filter nào thì tìm trong tất cả document.
    """
    if document_id:
        where_filter = {"document_id": document_id}
    elif document_name:
        where_filter = {"document_name": document_name}
    else:
        where_filter = None

    results = _get_collection().query(
        query_texts=[query],
        n_results=top_k,
        where=where_filter,
    ) or {}

    documents = results.get("documents") or []
    if not documents:
        return []
    return documents[0] or []
