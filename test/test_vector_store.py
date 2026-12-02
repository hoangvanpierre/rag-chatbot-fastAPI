"""Unit tests for vector_store, using an isolated in-memory ChromaDB collection.

No persistent chrome_db and no external APIs are used.
Run: python -m pytest -q test/test_vector_store.py
"""

import uuid

import chromadb
import pytest
from chromadb.config import Settings

import vector_store

SHARED_FILENAME = "same-name.pdf"


class DeterministicEmbeddingFunction:
    """Embedding giả để test không tải model và không gọi API bên ngoài."""

    def __call__(self, input):
        return [[1.0, 0.0] for _ in input]

    def embed_query(self, input):
        return [[1.0, 0.0] for _ in input]

    @staticmethod
    def name():
        return "test-deterministic"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return DeterministicEmbeddingFunction()

    def is_legacy(self):
        return False

    def default_space(self):
        return "l2"

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]


@pytest.fixture
def isolated_collection(monkeypatch):
    """Inject một collection in-memory, không đụng tới chrome_db."""
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(
        name=f"test_pdf_documents_{uuid.uuid4().hex}",
        embedding_function=DeterministicEmbeddingFunction(),
    )
    monkeypatch.setattr(vector_store, "collection", collection)
    return collection


def _add_two_documents():
    vector_store.add_chunks_to_db(["A0", "A1"], SHARED_FILENAME, "doc-a")
    vector_store.add_chunks_to_db(["B0", "B1"], SHARED_FILENAME, "doc-b")


# ---------------------------------------------------------------------------
# add_chunks_to_db
# ---------------------------------------------------------------------------

def test_add_stores_document_identity_metadata(isolated_collection):
    returned_id = vector_store.add_chunks_to_db(
        ["chunk zero", "chunk one"],
        SHARED_FILENAME,
        "doc-a",
    )

    assert returned_id == "doc-a"

    stored = isolated_collection.get(
        ids=["doc-a_chunk_0", "doc-a_chunk_1"],
        include=["documents", "metadatas"],
    )
    assert stored["ids"] == ["doc-a_chunk_0", "doc-a_chunk_1"]
    assert stored["documents"] == ["chunk zero", "chunk one"]
    assert stored["metadatas"] == [
        {
            "document_id": "doc-a",
            "document_name": SHARED_FILENAME,
            "chunk_index": 0,
        },
        {
            "document_id": "doc-a",
            "document_name": SHARED_FILENAME,
            "chunk_index": 1,
        },
    ]


def test_chunk_ids_are_built_from_document_id_not_filename(isolated_collection):
    vector_store.add_chunks_to_db(["A"], "report.pdf", "doc-a")

    stored = isolated_collection.get(include=["metadatas"])
    assert stored["ids"] == ["doc-a_chunk_0"]
    assert "report.pdf" not in stored["ids"][0]
    assert stored["metadatas"][0]["chunk_index"] == 0


def test_add_requires_document_id(isolated_collection):
    with pytest.raises(TypeError):
        vector_store.add_chunks_to_db(["A"], SHARED_FILENAME)


@pytest.mark.parametrize("document_id", [None, "", "   "])
def test_add_rejects_empty_document_id(isolated_collection, document_id):
    with pytest.raises(ValueError):
        vector_store.add_chunks_to_db(["A"], SHARED_FILENAME, document_id)


# ---------------------------------------------------------------------------
# Two uploads with the same filename
# ---------------------------------------------------------------------------

def test_same_filename_documents_are_independent(isolated_collection):
    _add_two_documents()

    all_stored = isolated_collection.get(include=["metadatas"])
    assert len(all_stored["ids"]) == 4
    assert set(all_stored["ids"]) == {
        "doc-a_chunk_0",
        "doc-a_chunk_1",
        "doc-b_chunk_0",
        "doc-b_chunk_1",
    }
    assert {
        metadata["document_id"] for metadata in all_stored["metadatas"]
    } == {"doc-a", "doc-b"}

    a_docs = vector_store.search_similar_chunks(
        "query", document_id="doc-a", top_k=10
    )
    b_docs = vector_store.search_similar_chunks(
        "query", document_id="doc-b", top_k=10
    )

    assert set(a_docs) == {"A0", "A1"}
    assert set(b_docs) == {"B0", "B1"}
    assert set(a_docs).isdisjoint(b_docs)


# ---------------------------------------------------------------------------
# Document discovery
# ---------------------------------------------------------------------------

def test_list_documents_empty_collection(isolated_collection):
    assert vector_store.list_documents() == []


def test_list_documents_groups_chunks_by_document_id(isolated_collection):
    vector_store.add_chunks_to_db(["A0", "A1", "A2"], "report.pdf", "doc-a")

    documents = vector_store.list_documents()

    assert documents == [
        {
            "document_id": "doc-a",
            "document_name": "report.pdf",
            "chunk_count": 3,
        }
    ]


def test_list_documents_returns_multiple_documents_sorted(isolated_collection):
    vector_store.add_chunks_to_db(["Z0", "Z1"], "zebra.pdf", "doc-z")
    vector_store.add_chunks_to_db(["A0"], "alpha.pdf", "doc-a")
    vector_store.add_chunks_to_db(["B0"], "beta.pdf", "doc-b")

    documents = vector_store.list_documents()

    assert [item["document_name"] for item in documents] == [
        "alpha.pdf",
        "beta.pdf",
        "zebra.pdf",
    ]
    assert sum(item["chunk_count"] for item in documents) == 4


def test_list_documents_keeps_same_filename_documents_separate(isolated_collection):
    vector_store.add_chunks_to_db(["A0", "A1"], SHARED_FILENAME, "doc-a")
    vector_store.add_chunks_to_db(["B0"], SHARED_FILENAME, "doc-b")

    documents = vector_store.list_documents()

    assert len(documents) == 2
    assert documents == [
        {
            "document_id": "doc-a",
            "document_name": SHARED_FILENAME,
            "chunk_count": 2,
        },
        {
            "document_id": "doc-b",
            "document_name": SHARED_FILENAME,
            "chunk_count": 1,
        },
    ]


def test_list_documents_reads_metadata_only(monkeypatch):
    class MetadataOnlyCollection:
        def __init__(self):
            self.include = None

        def get(self, include):
            self.include = include
            return {
                "ids": ["doc-a_chunk_0", "doc-a_chunk_1"],
                "metadatas": [
                    {
                        "document_id": "doc-a",
                        "document_name": "a.pdf",
                        "chunk_index": 0,
                    },
                    {
                        "document_id": "doc-a",
                        "document_name": "a.pdf",
                        "chunk_index": 1,
                    },
                ],
            }

    fake = MetadataOnlyCollection()
    monkeypatch.setattr(vector_store, "collection", fake)

    assert vector_store.list_documents() == [
        {
            "document_id": "doc-a",
            "document_name": "a.pdf",
            "chunk_count": 2,
        }
    ]
    assert fake.include == ["metadatas"]


def test_list_documents_skips_chunks_without_document_id(monkeypatch):
    class LegacyCollection:
        def get(self, include):
            return {
                "ids": ["legacy_chunk_0"],
                "metadatas": [{"document_name": "legacy.pdf"}],
            }

    monkeypatch.setattr(vector_store, "collection", LegacyCollection())

    assert vector_store.list_documents() == []


def test_document_name_filter_remains_backward_compatible(isolated_collection):
    _add_two_documents()

    by_name = vector_store.search_similar_chunks(
        "query", document_name=SHARED_FILENAME, top_k=10
    )

    assert set(by_name) == {"A0", "A1", "B0", "B1"}


def test_document_id_takes_precedence_over_document_name(isolated_collection):
    _add_two_documents()

    result = vector_store.search_similar_chunks(
        "query",
        document_name=SHARED_FILENAME,
        document_id="doc-a",
        top_k=10,
    )

    assert set(result) == {"A0", "A1"}


def test_search_without_filters_searches_all_documents(isolated_collection):
    _add_two_documents()

    result = vector_store.search_similar_chunks("query", top_k=10)

    assert set(result) == {"A0", "A1", "B0", "B1"}


def test_top_k_is_applied_with_filter(isolated_collection):
    vector_store.add_chunks_to_db(["A0", "A1", "A2"], SHARED_FILENAME, "doc-a")

    result = vector_store.search_similar_chunks(
        "query", document_id="doc-a", top_k=2
    )

    assert len(result) == 2
    assert set(result).issubset({"A0", "A1", "A2"})


# ---------------------------------------------------------------------------
# Safe empty results
# ---------------------------------------------------------------------------

def test_search_empty_collection_returns_empty_list(isolated_collection):
    assert vector_store.search_similar_chunks("query") == []


def test_search_with_no_matching_filter_returns_empty_list(isolated_collection):
    _add_two_documents()

    assert vector_store.search_similar_chunks(
        "query", document_id="missing", top_k=10
    ) == []
    assert vector_store.search_similar_chunks(
        "query", document_name="missing.pdf", top_k=10
    ) == []
