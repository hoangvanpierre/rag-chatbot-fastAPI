"""Tests for scripts/migrate_document_ids.py using isolated ChromaDB collections.

No persistent chrome_db and no external APIs are used.
Run: python -m pytest -q test/test_migrate_document_ids.py
"""

import uuid

import chromadb
import pytest
from chromadb.config import Settings

from scripts import migrate_document_ids as migration


class DeterministicEmbeddingFunction:
    def __call__(self, input):
        return [[1.0, 0.0] for _ in input]

    def embed_query(self, input):
        return [[1.0, 0.0] for _ in input]

    @staticmethod
    def name():
        return "migration-test-deterministic"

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
def collection():
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(
        name=f"migration_test_{uuid.uuid4().hex}",
        embedding_function=DeterministicEmbeddingFunction(),
    )


def _add(collection, ids, metadatas=None):
    collection.add(
        documents=[f"document text for {chunk_id}" for chunk_id in ids],
        ids=ids,
        metadatas=metadatas,
    )


def _by_id(collection, include):
    result = collection.get(include=include)
    ids = result["ids"]
    values = {
        field: result.get(field) or [None] * len(ids)
        for field in include
    }
    return {
        chunk_id: {
            field: values[field][index]
            for field in include
        }
        for index, chunk_id in enumerate(ids)
    }


def _embeddings_by_id(collection):
    result = collection.get(include=["embeddings"])
    return {
        chunk_id: [float(value) for value in embedding]
        for chunk_id, embedding in zip(result["ids"], result["embeddings"])
    }


# ---------------------------------------------------------------------------
# ID derivation
# ---------------------------------------------------------------------------

def test_parse_legacy_id_and_underscore_names():
    parsed = migration.parse_legacy_id("my_chunk_report_chunk_3")
    assert parsed is not None
    assert parsed.document_name == "my_chunk_report"
    assert parsed.chunk_index == 3

    assert migration.parse_legacy_id("no-index") is None
    assert migration.parse_legacy_id("doc_chunk_abc") is None
    assert migration.parse_legacy_id("doc_chunk_-1") is None


def test_document_id_is_deterministic_uuid5():
    first = migration.document_id_for("report.pdf")
    second = migration.document_id_for("report.pdf")
    other = migration.document_id_for("other.pdf")

    assert first == second
    assert first != other
    assert uuid.UUID(first).version == 5


# ---------------------------------------------------------------------------
# Dry run and apply
# ---------------------------------------------------------------------------

def test_dry_run_reports_updates_without_modifying(collection):
    ids = ["alpha_chunk_0", "alpha_chunk_1", "beta_chunk_0"]
    _add(collection, ids)
    before_metadata = _by_id(collection, ["metadatas"])["alpha_chunk_0"]["metadatas"]
    before_embeddings = _embeddings_by_id(collection)

    report = migration.migrate_collection(collection, dry_run=True, batch_size=2)

    assert report.total == 3
    assert report.update_plans == 3
    assert report.applied == 0
    assert report.skipped == 0
    assert report.batches == 0
    assert report.malformed == []
    assert report.ambiguous == []
    assert report.count_before == report.count_after == 3
    assert _by_id(collection, ["metadatas"])["alpha_chunk_0"]["metadatas"] == before_metadata
    assert _embeddings_by_id(collection) == before_embeddings


def test_apply_backfills_metadata_without_reembedding(collection):
    ids = ["alpha_chunk_0", "alpha_chunk_1", "beta_chunk_0"]
    _add(collection, ids)
    before_documents = _by_id(collection, ["documents"])
    before_embeddings = _embeddings_by_id(collection)

    report = migration.migrate_collection(collection, dry_run=False, batch_size=2)

    assert report.total == 3
    assert report.update_plans == 3
    assert report.applied == 3
    assert report.batches == 2
    assert report.skipped == 0
    assert report.count_before == report.count_after == 3

    stored = _by_id(collection, ["metadatas"])["alpha_chunk_0"]["metadatas"]
    assert stored["document_id"] == migration.document_id_for("alpha")
    assert stored["document_name"] == "alpha"
    assert stored["chunk_index"] == 0

    beta = collection.get(ids=["beta_chunk_0"], include=["metadatas"])
    assert beta["metadatas"][0] == {
        "document_id": migration.document_id_for("beta"),
        "document_name": "beta",
        "chunk_index": 0,
    }

    # Documents and embeddings are unchanged; only metadata was updated.
    assert _by_id(collection, ["documents"])["alpha_chunk_0"]["documents"] == before_documents["alpha_chunk_0"]["documents"]
    assert _embeddings_by_id(collection) == before_embeddings
    assert collection.get(include=["metadatas"])["ids"] == ids


def test_migration_is_idempotent(collection):
    _add(collection, ["report_chunk_0", "report_chunk_1"])
    first = migration.migrate_collection(collection, dry_run=False)
    metadata_after_first = _by_id(collection, ["metadatas"])
    embeddings_after_first = _embeddings_by_id(collection)

    second = migration.migrate_collection(collection, dry_run=False)

    assert first.update_plans == 2
    assert second.update_plans == 0
    assert second.skipped == 2
    assert second.applied == 0
    assert second.batches == 0
    assert _by_id(collection, ["metadatas"]) == metadata_after_first
    assert _embeddings_by_id(collection) == embeddings_after_first


# ---------------------------------------------------------------------------
# Existing metadata handling
# ---------------------------------------------------------------------------

def test_existing_document_name_is_preserved_and_index_is_derived(collection):
    chunk_id = "Custom Report.pdf_chunk_4"
    _add(
        collection,
        [chunk_id],
        [{"document_name": "Custom Report.pdf"}],
    )

    report = migration.migrate_collection(collection)

    assert report.update_plans == 1
    metadata = collection.get(ids=[chunk_id], include=["metadatas"])["metadatas"][0]
    assert metadata["document_name"] == "Custom Report.pdf"
    assert metadata["chunk_index"] == 4
    assert metadata["document_id"] == migration.document_id_for("Custom Report.pdf")


def test_complete_metadata_is_skipped_unchanged(collection):
    complete = {
        "document_id": str(uuid.uuid4()),
        "document_name": "existing.pdf",
        "chunk_index": 2,
    }
    _add(collection, ["existing_chunk_2"], [complete])

    report = migration.migrate_collection(collection)

    assert report.total == 1
    assert report.update_plans == 0
    assert report.skipped == 1
    assert report.applied == 0
    assert collection.get(ids=["existing_chunk_2"], include=["metadatas"])["metadatas"][0] == complete


def test_invalid_existing_document_id_is_malformed_and_not_complete(collection):
    invalid = {
        "document_id": "not-a-uuid",
        "document_name": "invalid.pdf",
        "chunk_index": 0,
    }
    _add(collection, ["invalid_chunk_0"], [invalid])

    report = migration.migrate_collection(collection)

    assert report.total == 1
    assert report.update_plans == 0
    assert report.skipped == 0
    assert [item["id"] for item in report.malformed] == ["invalid_chunk_0"]
    assert "UUID" in report.malformed[0]["reason"]
    assert collection.get(ids=["invalid_chunk_0"], include=["metadatas"])["metadatas"][0] == invalid


@pytest.mark.parametrize(
    "formatter",
    [str.upper, lambda value: f"{{{value}}}", lambda value: value.replace("-", "")],
    ids=["uppercase", "braces", "no-hyphens"],
)
def test_noncanonical_complete_document_id_is_normalized_and_retrievable(
    collection, formatter
):
    canonical_id = migration.document_id_for("doc.pdf")
    noncanonical_id = formatter(canonical_id)
    assert noncanonical_id != canonical_id

    metadata = {
        "document_id": noncanonical_id,
        "document_name": "doc.pdf",
        "chunk_index": 0,
    }
    _add(collection, ["doc.pdf_chunk_0"], [metadata])
    before_embeddings = _embeddings_by_id(collection)

    report = migration.migrate_collection(collection)

    assert report.update_plans == 1
    assert report.applied == 1
    assert report.skipped == 0
    assert report.ambiguous == []

    stored = collection.get(ids=["doc.pdf_chunk_0"], include=["metadatas"])["metadatas"][0]
    assert stored["document_id"] == canonical_id
    assert _embeddings_by_id(collection) == before_embeddings

    # Retrieval by the canonical UUID finds the migrated record.
    retrieved = collection.get(
        where={"document_id": canonical_id},
        include=["metadatas"],
    )
    assert retrieved["ids"] == ["doc.pdf_chunk_0"]

    # The canonical value is stable and the second run is a no-op.
    second = migration.migrate_collection(collection)
    assert second.update_plans == 0
    assert second.skipped == 1
    assert second.applied == 0


# ---------------------------------------------------------------------------
# Malformed and ambiguous records
# ---------------------------------------------------------------------------

def test_malformed_record_is_reported_and_not_modified(collection):
    _add(collection, ["not-a-legacy-id", "good_chunk_0"])

    report = migration.migrate_collection(collection)

    assert report.update_plans == 1
    assert report.applied == 1
    assert [item["id"] for item in report.malformed] == ["not-a-legacy-id"]
    assert "does not match" in report.malformed[0]["reason"]
    assert collection.get(ids=["not-a-legacy-id"], include=["metadatas"])["metadatas"] == [None]

    good = collection.get(ids=["good_chunk_0"], include=["metadatas"])["metadatas"][0]
    assert good["document_name"] == "good"
    assert good["chunk_index"] == 0


@pytest.mark.parametrize(
    "metadata",
    [
        {"document_name": "different.pdf"},
        {"chunk_index": 3},
    ],
)
def test_conflicting_metadata_is_ambiguous_and_not_modified(collection, metadata):
    _add(collection, ["report.pdf_chunk_0"], [metadata])

    report = migration.migrate_collection(collection)

    assert report.update_plans == 0
    assert report.applied == 0
    assert [item["id"] for item in report.ambiguous] == ["report.pdf_chunk_0"]
    assert collection.get(ids=["report.pdf_chunk_0"], include=["metadatas"])["metadatas"] == [metadata]


def test_duplicate_chunk_indices_are_ambiguous(collection):
    _add(collection, ["doc_chunk_0", "doc_chunk_00"])

    report = migration.migrate_collection(collection)

    assert report.update_plans == 0
    assert report.applied == 0
    assert {item["id"] for item in report.ambiguous} == {"doc_chunk_0", "doc_chunk_00"}
    assert collection.get(include=["metadatas"])["metadatas"] == [None, None]


def test_duplicate_between_two_complete_records_is_reported(collection):
    complete = {
        "document_id": migration.document_id_for("shared.pdf"),
        "document_name": "shared.pdf",
        "chunk_index": 0,
    }
    _add(
        collection,
        ["first_chunk_0", "second_chunk_0"],
        [complete, complete],
    )

    report = migration.migrate_collection(collection)

    assert report.total == 2
    assert report.update_plans == 0
    assert report.applied == 0
    assert report.skipped == 0
    assert {item["id"] for item in report.ambiguous} == {
        "first_chunk_0",
        "second_chunk_0",
    }
    assert all("duplicate effective" in item["reason"] for item in report.ambiguous)
    assert collection.get(include=["metadatas"])["metadatas"] == [complete, complete]


def test_duplicate_with_existing_complete_record_is_ambiguous(collection):
    document_name = "shared.pdf"
    existing = {
        "document_id": migration.document_id_for(document_name),
        "document_name": document_name,
        "chunk_index": 0,
    }
    _add(
        collection,
        ["shared.pdf_chunk_0", "existing_chunk_0"],
        [None, existing],
    )

    report = migration.migrate_collection(collection)

    assert report.update_plans == 0
    assert report.applied == 0
    assert report.skipped == 1
    assert [item["id"] for item in report.ambiguous] == ["shared.pdf_chunk_0"]
    assert "duplicate effective" in report.ambiguous[0]["reason"]

    # The already-complete record is untouched, and the planned update was not applied.
    stored = collection.get(include=["metadatas"])["metadatas"]
    assert stored[0] is None
    assert stored[1] == existing


def test_same_filename_with_different_document_ids_is_not_duplicate(collection):
    document_name = "shared.pdf"
    other_id = str(uuid.uuid4())
    existing = {
        "document_id": other_id,
        "document_name": document_name,
        "chunk_index": 0,
    }
    _add(
        collection,
        ["shared.pdf_chunk_0", "existing_chunk_0"],
        [None, existing],
    )

    report = migration.migrate_collection(collection)

    assert report.update_plans == 1
    assert report.applied == 1
    assert report.skipped == 1
    assert report.ambiguous == []

    migrated = collection.get(ids=["shared.pdf_chunk_0"], include=["metadatas"])["metadatas"][0]
    assert migrated["document_id"] == migration.document_id_for(document_name)
    assert migrated["document_name"] == document_name
    assert migrated["chunk_index"] == 0
    assert collection.get(ids=["existing_chunk_0"], include=["metadatas"])["metadatas"][0] == existing


def test_invalid_metadata_types_are_malformed(collection):
    _add(collection, ["doc_chunk_0"], [{"chunk_index": "not-an-int"}])

    report = migration.migrate_collection(collection)

    assert report.update_plans == 0
    assert [item["id"] for item in report.malformed] == ["doc_chunk_0"]
    assert collection.get(ids=["doc_chunk_0"], include=["metadatas"])["metadatas"] == [
        {"chunk_index": "not-an-int"}
    ]


# ---------------------------------------------------------------------------
# Batching and empty collections
# ---------------------------------------------------------------------------

def test_batch_size_controls_update_batches(collection):
    _add(collection, [f"doc_chunk_{index}" for index in range(5)])

    report = migration.migrate_collection(collection, batch_size=2)

    assert report.total == 5
    assert report.applied == 5
    assert report.batches == 3


def test_empty_collection_is_safe(collection):
    report = migration.migrate_collection(collection, dry_run=False, batch_size=2)

    assert report.total == 0
    assert report.update_plans == 0
    assert report.applied == 0
    assert report.skipped == 0
    assert report.count_before == report.count_after == 0


# ---------------------------------------------------------------------------
# CLI exit codes
# ---------------------------------------------------------------------------

class _FakeClient:
    def __init__(self, collection):
        self.collection = collection

    def get_collection(self, name):
        return self.collection


def _fake_db_path(tmp_path):
    db_path = tmp_path / "fake_db"
    db_path.mkdir()
    (db_path / "chroma.sqlite3").write_bytes(b"")
    return db_path


def _run_cli(monkeypatch, tmp_path, report):
    db_path = _fake_db_path(tmp_path)
    monkeypatch.setattr(
        migration.chromadb,
        "PersistentClient",
        lambda **kwargs: _FakeClient(object()),
    )
    monkeypatch.setattr(
        migration,
        "migrate_collection",
        lambda collection, **kwargs: report,
    )
    return migration.main(["--db-path", str(db_path)])


@pytest.mark.parametrize(
    "report, expected",
    [
        (
            migration.MigrationReport(dry_run=False, count_before=3, count_after=3),
            0,
        ),
        (
            migration.MigrationReport(
                dry_run=False,
                count_before=3,
                count_after=3,
                malformed=[{"id": "bad", "reason": "malformed"}],
            ),
            1,
        ),
        (
            migration.MigrationReport(
                dry_run=False,
                count_before=3,
                count_after=3,
                ambiguous=[{"id": "dupe", "reason": "ambiguous"}],
            ),
            1,
        ),
        (
            migration.MigrationReport(dry_run=False, count_before=3, count_after=2),
            1,
        ),
    ],
    ids=["success", "malformed", "ambiguous", "count_changed"],
)
def test_main_exit_code_reflects_report(monkeypatch, tmp_path, report, expected):
    assert _run_cli(monkeypatch, tmp_path, report) == expected


def test_main_returns_2_for_missing_database_path(tmp_path):
    assert migration.main(["--db-path", str(tmp_path / "missing")]) == 2


def test_main_returns_2_for_directory_without_chroma_database(tmp_path):
    assert migration.main(["--db-path", str(tmp_path)]) == 2


def test_main_returns_2_when_collection_cannot_be_opened(monkeypatch, tmp_path):
    db_path = _fake_db_path(tmp_path)

    class BrokenClient:
        def get_collection(self, name):
            raise RuntimeError("collection missing")

    monkeypatch.setattr(
        migration.chromadb,
        "PersistentClient",
        lambda **kwargs: BrokenClient(),
    )

    assert migration.main(["--db-path", str(db_path)]) == 2
