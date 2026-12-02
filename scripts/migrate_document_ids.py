"""Backfill document identity metadata for legacy ChromaDB chunks.

Legacy records use IDs of the form ``<document_name>_chunk_<index>`` and may
have no metadata (or only ``document_name``). This script adds:

- ``document_id``: deterministic UUID5 for legacy documents
- ``document_name``
- ``chunk_index``

It uses ``collection.update(ids=..., metadatas=...)`` only. Documents and
embeddings are never re-created or re-embedded. Run with ``--dry-run`` first.

Usage:
    python scripts/migrate_document_ids.py --db-path ./chrome_db --dry-run
    python scripts/migrate_document_ids.py --db-path ./chrome_db

No backup is created automatically. Stop the application and back up the
entire database directory yourself before running without ``--dry-run``.
"""

from __future__ import annotations

import argparse
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import chromadb

LEGACY_NAMESPACE = uuid.NAMESPACE_URL
LEGACY_ID_PATTERN = re.compile(r"^(?P<name>.+)_chunk_(?P<index>\d+)$")

STATUS_UPDATE = "update"
STATUS_SKIP = "skip"
STATUS_MALFORMED = "malformed"
STATUS_AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class LegacyIdentity:
    document_name: str
    chunk_index: int


@dataclass
class RecordPlan:
    chunk_id: str
    status: str
    document_id: str | None = None
    document_name: str | None = None
    chunk_index: int | None = None
    metadata: dict[str, Any] | None = None
    reason: str | None = None


@dataclass
class MigrationReport:
    dry_run: bool
    total: int = 0
    update_plans: int = 0
    applied: int = 0
    skipped: int = 0
    batches: int = 0
    count_before: int = 0
    count_after: int = 0
    malformed: list[dict[str, str]] = field(default_factory=list)
    ambiguous: list[dict[str, str]] = field(default_factory=list)


def parse_legacy_id(chunk_id: str) -> LegacyIdentity | None:
    """Parse ``<document_name>_chunk_<index>``; return None if malformed."""
    match = LEGACY_ID_PATTERN.match(chunk_id)
    if match is None:
        return None

    document_name = match.group("name")
    if not document_name.strip():
        return None

    return LegacyIdentity(
        document_name=document_name,
        chunk_index=int(match.group("index")),
    )


def document_id_for(document_name: str) -> str:
    """Return the stable UUID5 used for a legacy document."""
    return str(uuid.uuid5(LEGACY_NAMESPACE, f"legacy-document:{document_name}"))


def _valid_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _canonical_uuid(value: Any) -> str | None:
    """Return a canonical UUID string, or None if value is not a valid UUID."""
    if not isinstance(value, str):
        return None
    try:
        return str(uuid.UUID(value))
    except (AttributeError, TypeError, ValueError):
        return None


def _is_complete(metadata: dict[str, Any]) -> bool:
    return (
        _canonical_uuid(metadata.get("document_id")) is not None
        and _valid_name(metadata.get("document_name"))
        and _valid_index(metadata.get("chunk_index"))
    )


def plan_record(chunk_id: str, metadata: dict[str, Any] | None) -> RecordPlan:
    """Decide what to do with one record without modifying it."""
    meta = dict(metadata or {})

    # Already migrated records are intentionally handled before parsing the ID:
    # new IDs use a UUID prefix and must not be mistaken for legacy names.
    if _is_complete(meta):
        canonical_id = _canonical_uuid(meta["document_id"])
        if meta["document_id"] != canonical_id:
            # Valid but non-canonical UUIDs (uppercase, braces, no hyphens) are
            # normalized even though all identity fields are already present.
            return RecordPlan(
                chunk_id=chunk_id,
                status=STATUS_UPDATE,
                document_id=canonical_id,
                document_name=meta["document_name"],
                chunk_index=meta["chunk_index"],
                metadata={**meta, "document_id": canonical_id},
                reason="normalize non-canonical document_id",
            )
        return RecordPlan(
            chunk_id=chunk_id,
            status=STATUS_SKIP,
            document_id=meta["document_id"],
            document_name=meta["document_name"],
            chunk_index=meta["chunk_index"],
            metadata=meta,
            reason="already has document_id, document_name, and chunk_index",
        )

    parsed = parse_legacy_id(chunk_id)
    if parsed is None:
        return RecordPlan(
            chunk_id=chunk_id,
            status=STATUS_MALFORMED,
            metadata=meta,
            reason="chunk ID does not match <document_name>_chunk_<index>",
        )

    meta_name = meta.get("document_name")
    meta_index = meta.get("chunk_index")

    if meta_name is not None and not isinstance(meta_name, str):
        return RecordPlan(
            chunk_id=chunk_id,
            status=STATUS_MALFORMED,
            metadata=meta,
            reason="document_name metadata is not a string",
        )

    if meta_index is not None and not _valid_index(meta_index):
        return RecordPlan(
            chunk_id=chunk_id,
            status=STATUS_MALFORMED,
            metadata=meta,
            reason="chunk_index metadata is not a non-negative integer",
        )

    if "document_id" in meta:
        existing_id = meta["document_id"]
        if _canonical_uuid(existing_id) is None:
            return RecordPlan(
                chunk_id=chunk_id,
                status=STATUS_MALFORMED,
                metadata=meta,
                reason="document_id metadata is not a valid UUID",
            )
    else:
        existing_id = None

    if _valid_name(meta_name) and meta_name != parsed.document_name:
        return RecordPlan(
            chunk_id=chunk_id,
            status=STATUS_AMBIGUOUS,
            metadata=meta,
            reason=(
                f"document_name metadata ({meta_name!r}) does not match "
                f"ID-derived name ({parsed.document_name!r})"
            ),
        )

    if meta_index is not None and meta_index != parsed.chunk_index:
        return RecordPlan(
            chunk_id=chunk_id,
            status=STATUS_AMBIGUOUS,
            metadata=meta,
            reason=(
                f"chunk_index metadata ({meta_index!r}) does not match "
                f"ID-derived index ({parsed.chunk_index!r})"
            ),
        )

    document_name = meta_name if _valid_name(meta_name) else parsed.document_name
    chunk_index = meta_index if _valid_index(meta_index) else parsed.chunk_index

    document_id = (
        _canonical_uuid(existing_id)
        if existing_id is not None
        else document_id_for(document_name)
    )

    new_metadata = {
        **meta,
        "document_id": document_id,
        "document_name": document_name,
        "chunk_index": chunk_index,
    }

    if new_metadata == meta:
        return RecordPlan(
            chunk_id=chunk_id,
            status=STATUS_SKIP,
            document_id=document_id,
            document_name=document_name,
            chunk_index=chunk_index,
            metadata=meta,
            reason="metadata already complete",
        )

    return RecordPlan(
        chunk_id=chunk_id,
        status=STATUS_UPDATE,
        document_id=document_id,
        document_name=document_name,
        chunk_index=chunk_index,
        metadata=new_metadata,
        reason="backfill missing identity metadata",
    )


def _mark_duplicate_indices(plans: list[RecordPlan]) -> None:
    """Mark planned updates that conflict on effective (document_id, chunk_index).

    Existing complete records participate in the comparison so a planned update
    cannot silently duplicate an already-indexed chunk. Different document IDs
    may legitimately share the same filename.
    """
    groups: dict[tuple[str, int], list[RecordPlan]] = {}
    for plan in plans:
        if plan.status not in (STATUS_UPDATE, STATUS_SKIP):
            continue
        if plan.document_id is None or plan.chunk_index is None:
            continue
        canonical_id = _canonical_uuid(plan.document_id)
        if canonical_id is None:
            continue
        groups.setdefault((canonical_id, plan.chunk_index), []).append(plan)

    for (document_id, chunk_index), duplicates in groups.items():
        if len(duplicates) < 2:
            continue
        ids = ", ".join(plan.chunk_id for plan in duplicates)
        reason = (
            f"duplicate effective (document_id={document_id}, "
            f"chunk_index={chunk_index}) across: {ids}"
        )
        skip_plans = [plan for plan in duplicates if plan.status == STATUS_SKIP]
        for plan in duplicates:
            if plan.status == STATUS_UPDATE:
                plan.status = STATUS_AMBIGUOUS
                plan.reason = reason

        # Two already-complete records with the same effective identity are a
        # data-integrity ambiguity of their own and must be reported.
        if len(skip_plans) > 1:
            for plan in skip_plans:
                plan.status = STATUS_AMBIGUOUS
                plan.reason = reason


def _iter_records(
    collection,
    batch_size: int,
) -> Iterator[tuple[str, dict[str, Any] | None]]:
    """Yield (id, metadata) in batches without loading documents/embeddings."""
    offset = 0
    while True:
        result = collection.get(
            include=["metadatas"],
            limit=batch_size,
            offset=offset,
        )
        ids = result.get("ids") or []
        metadatas = result.get("metadatas") or []
        if not ids:
            break
        if len(ids) != len(metadatas):
            raise RuntimeError("ChromaDB returned a mismatched ids/metadatas batch")
        for chunk_id, metadata in zip(ids, metadatas):
            yield chunk_id, metadata
        if len(ids) < batch_size:
            break
        offset += len(ids)


def _batches(items: list[RecordPlan], batch_size: int) -> Iterable[list[RecordPlan]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def migrate_collection(
    collection,
    *,
    dry_run: bool = False,
    batch_size: int = 100,
) -> MigrationReport:
    """Backfill metadata in an isolated/test collection or a chosen real one."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    report = MigrationReport(dry_run=dry_run, count_before=collection.count())

    plans = [
        plan_record(chunk_id, metadata)
        for chunk_id, metadata in _iter_records(collection, batch_size)
    ]
    report.total = len(plans)

    _mark_duplicate_indices(plans)

    updates = [plan for plan in plans if plan.status == STATUS_UPDATE]
    report.update_plans = len(updates)
    report.skipped = sum(1 for plan in plans if plan.status == STATUS_SKIP)
    report.malformed = [
        {"id": plan.chunk_id, "reason": plan.reason or ""}
        for plan in plans
        if plan.status == STATUS_MALFORMED
    ]
    report.ambiguous = [
        {"id": plan.chunk_id, "reason": plan.reason or ""}
        for plan in plans
        if plan.status == STATUS_AMBIGUOUS
    ]

    if not dry_run:
        for batch in _batches(updates, batch_size):
            collection.update(
                ids=[plan.chunk_id for plan in batch],
                metadatas=[plan.metadata for plan in batch],
            )
            report.applied += len(batch)
            report.batches += 1

    report.count_after = collection.count()
    return report


def format_report(report: MigrationReport) -> str:
    lines = [
        f"Collection count: {report.count_before} -> {report.count_after}",
        f"Records inspected: {report.total}",
        f"Records to update: {report.update_plans}",
        f"Records updated: {report.applied}",
        f"Records skipped: {report.skipped}",
        f"Update batches: {report.batches}",
        f"Malformed records: {len(report.malformed)}",
        f"Ambiguous records: {len(report.ambiguous)}",
    ]
    if report.dry_run:
        lines.append("DRY RUN: no records were modified")
    if report.count_before != report.count_after:
        lines.append("WARNING: collection count changed during migration")

    for label, items in (("MALFORMED", report.malformed), ("AMBIGUOUS", report.ambiguous)):
        for item in items:
            lines.append(f"{label}: {item['id']}: {item['reason']}")
    return "\n".join(lines)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("batch size must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("batch size must be greater than zero")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill document_id/document_name/chunk_index for legacy "
            "ChromaDB chunks. No backup is created automatically."
        )
    )
    parser.add_argument(
        "--db-path",
        required=True,
        help="Existing ChromaDB directory (e.g. ./chrome_db)",
    )
    parser.add_argument(
        "--collection",
        default="pdf_documents",
        help="Collection name (default: pdf_documents)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and report only; do not call collection.update()",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=100,
        help="Number of records per read/update batch (default: 100)",
    )
    args = parser.parse_args(argv)

    db_path = Path(args.db_path)
    if not db_path.is_dir():
        print(f"ERROR: database directory does not exist: {db_path}")
        return 2
    if not (db_path / "chroma.sqlite3").is_file():
        print(f"ERROR: not a ChromaDB directory (missing chroma.sqlite3): {db_path}")
        return 2

    client = chromadb.PersistentClient(path=str(db_path))
    try:
        collection = client.get_collection(name=args.collection)
    except Exception as exc:  # collection missing or unreadable
        print(f"ERROR: cannot open collection {args.collection!r}: {exc}")
        return 2

    report = migrate_collection(
        collection,
        dry_run=args.dry_run,
        batch_size=args.batch_size,
    )
    print(format_report(report))

    if (
        report.count_before != report.count_after
        or report.malformed
        or report.ambiguous
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
