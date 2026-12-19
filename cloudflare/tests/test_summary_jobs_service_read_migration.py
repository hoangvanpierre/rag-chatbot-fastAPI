"""Static contract tests for Task 2.2 additive rag_documents grant migration."""

from __future__ import annotations

import re
from pathlib import Path

MIGRATIONS = (
    Path(__file__).resolve().parents[2] / "supabase" / "migrations"
)
SERVICE_READ_MIGRATION = (
    MIGRATIONS / "20261218000001_rag_documents_service_read.sql"
)
RAG_DOCUMENTS_MIGRATION = MIGRATIONS / "20261215000000_rag_documents.sql"


def normalized(path: Path) -> str:
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("--")
    ]
    return re.sub(r"\s+", " ", " ".join(lines).lower())


def test_service_read_migration_grants_only_select_to_service_role():
    sql = normalized(SERVICE_READ_MIGRATION)

    assert "begin;" in sql
    assert "commit;" in sql
    assert (
        "grant select on table public.rag_documents to service_role"
    ) in sql
    assert sql.count("grant ") == 1
    assert "service_role" in sql
    assert "authenticated" not in sql
    assert "anon" not in sql
    assert "public," not in sql
    assert "grant insert" not in sql
    assert "grant update" not in sql
    assert "grant delete" not in sql
    assert "grant all" not in sql
    assert "insert," not in sql and "update," not in sql
    assert "for insert" not in sql
    assert "for update" not in sql
    assert "for delete" not in sql


def test_service_read_migration_does_not_mutate_schema_or_policies():
    sql = normalized(SERVICE_READ_MIGRATION)

    for forbidden in (
        "alter table",
        "create table",
        "drop table",
        "create policy",
        "alter policy",
        "drop policy",
        "create function",
        "create trigger",
        "create extension",
        "rag_summary_jobs",
        "poc_rls_items",
        "rls_auto_enable",
    ):
        assert forbidden not in sql


def test_original_rag_documents_migration_remains_intact():
    sql = normalized(RAG_DOCUMENTS_MIGRATION)

    assert (
        "revoke all on table public.rag_documents "
        "from public, anon, authenticated, service_role"
    ) in sql
    assert "grant select on table public.rag_documents to authenticated" in sql
    assert (
        "grant insert (document_name) on table public.rag_documents "
        "to authenticated"
    ) in sql
    assert (
        "grant update (revoked_at) on table public.rag_documents "
        "to authenticated"
    ) in sql
    assert "alter table public.rag_documents enable row level security" in sql
    assert "create policy rag_documents_select_own" in sql
    assert "grant select on table public.rag_documents to service_role" not in sql
