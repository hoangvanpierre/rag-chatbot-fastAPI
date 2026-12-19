"""Offline contract tests for the Task 2.1 summary jobs SQL migration."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

MIGRATIONS = (
    Path(__file__).resolve().parents[2] / "supabase" / "migrations"
)
SUMMARY_JOBS_MIGRATION = MIGRATIONS / "20261218000000_rag_summary_jobs.sql"
RAG_DOCUMENTS_MIGRATION = MIGRATIONS / "20261215000000_rag_documents.sql"


def read_sql(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def normalized(path: Path) -> str:
    return re.sub(r"\s+", " ", read_sql(path).lower())


def create_table_body(sql: str, table: str) -> str:
    start = sql.index(f"create table public.{table}")
    end = sql.index(");", start)
    return sql[start:end]


def test_summary_jobs_table_has_required_columns_and_constraints():
    sql = normalized(SUMMARY_JOBS_MIGRATION)
    body = create_table_body(sql, "rag_summary_jobs")

    assert "job_id uuid primary key default gen_random_uuid()" in body
    assert "owner_id uuid not null references auth.users(id) on delete cascade" in body
    assert "document_id uuid not null" in body
    assert (
        "status text not null default 'queued' "
        "check (status in ('queued', 'running', 'completed', 'failed'))"
    ) in body
    assert "stage text not null default 'queued'" in body
    assert "char_length(stage) between 1 and 64" in body
    assert "progress integer not null default 0" in body
    assert "check (progress between 0 and 100)" in body
    assert "summary_text text" in body
    assert "citations jsonb not null default '[]'::jsonb" in body
    assert "check (jsonb_typeof(citations) = 'array')" in body
    assert "error_code text" in body
    assert "error_code ~ '^[a-z][a-z0-9_]{0,63}$'" in body
    assert "created_at timestamptz not null default now()" in body
    assert "started_at timestamptz" in body
    assert "completed_at timestamptz" in body
    assert "updated_at timestamptz not null default now()" in body


def test_cross_document_ownership_mismatch_is_blocked_by_composite_fk():
    sql = normalized(SUMMARY_JOBS_MIGRATION)

    assert (
        "alter table public.rag_documents "
        "add constraint rag_documents_document_owner_unique "
        "unique (document_id, owner_id)"
    ) in sql
    assert (
        "constraint rag_summary_jobs_document_owner_fkey "
        "foreign key (document_id, owner_id) "
        "references public.rag_documents (document_id, owner_id) "
        "on delete cascade"
    ) in sql


def test_owner_listing_and_active_job_indexes_are_defined():
    sql = normalized(SUMMARY_JOBS_MIGRATION)

    assert (
        "create index rag_summary_jobs_owner_created_idx "
        "on public.rag_summary_jobs (owner_id, created_at desc)"
    ) in sql
    assert (
        "create unique index rag_summary_jobs_active_owner_document_idx "
        "on public.rag_summary_jobs (owner_id, document_id) "
        "where status in ('queued', 'running')"
    ) in sql


def test_cross_user_isolation_uses_owner_only_select_policy():
    sql = normalized(SUMMARY_JOBS_MIGRATION)
    policies = re.findall(r"create policy [^;]+;", sql)

    assert "alter table public.rag_summary_jobs enable row level security" in sql
    assert len(policies) == 1
    assert "rag_summary_jobs_select_own" in policies[0]
    assert "for select" in policies[0]
    assert "to authenticated" in policies[0]
    assert "using ((select auth.uid()) = owner_id)" in policies[0]
    assert "for insert" not in policies[0]
    assert "for update" not in policies[0]
    assert "for delete" not in policies[0]


def test_owner_id_is_not_trusted_from_client_or_defaulted_to_auth_uid():
    sql = normalized(SUMMARY_JOBS_MIGRATION)
    body = create_table_body(sql, "rag_summary_jobs")

    assert "default auth.uid()" not in body
    assert "grant insert" not in sql.split("to authenticated", 1)[0]
    assert "insert into public.rag_summary_jobs" not in sql


def test_authenticated_users_have_no_write_or_delete_privileges():
    sql = normalized(SUMMARY_JOBS_MIGRATION)

    assert (
        "revoke all on table public.rag_summary_jobs "
        "from public, anon, authenticated, service_role"
    ) in sql
    assert "grant select on table public.rag_summary_jobs to authenticated" in sql
    assert re.search(
        r"grant [^;]*(insert|update|delete)[^;]*to authenticated", sql
    ) is None
    assert re.search(
        r"create policy [^;]*on public\.rag_summary_jobs [^;]*"
        r"to authenticated[^;]*for (insert|update|delete)",
        sql,
    ) is None
    assert "for delete" not in sql


def test_service_role_has_only_select_insert_update_and_never_delete():
    sql = normalized(SUMMARY_JOBS_MIGRATION)

    assert (
        "grant select, insert, update on table public.rag_summary_jobs "
        "to service_role"
    ) in sql
    assert re.search(r"grant [^;]*delete[^;]*to service_role", sql) is None
    assert re.search(r"grant delete", sql) is None
    assert "for delete" not in sql


def test_migration_does_not_touch_unrelated_security_objects_or_extensions():
    sql = normalized(SUMMARY_JOBS_MIGRATION)

    assert "create extension" not in sql
    assert "poc_rls_items" not in sql
    assert "rls_auto_enable" not in sql
    assert "drop policy" not in sql
    assert "drop table" not in sql
    assert "drop function" not in sql


def test_existing_rag_documents_ownership_and_revocation_rules_remain_intact():
    sql = normalized(RAG_DOCUMENTS_MIGRATION)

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
    assert "new.revoked_at is null" in sql
    assert "old.revoked_at is not null" in sql

    new_sql = normalized(SUMMARY_JOBS_MIGRATION)
    assert "rag_documents_select_own" not in new_sql
    assert "rag_documents_enforce_revocation" not in new_sql


def test_updated_at_trigger_is_scoped_and_not_callable_by_clients():
    sql = normalized(SUMMARY_JOBS_MIGRATION)

    assert "create trigger rag_summary_jobs_touch_updated_at" in sql
    assert (
        "before update on public.rag_summary_jobs"
    ) in sql
    assert "new.updated_at := pg_catalog.now()" in sql
    assert (
        "revoke all on function public.rag_summary_jobs_touch_updated_at() "
        "from public, anon, authenticated"
    ) in sql
    assert "grant execute on function" not in sql


@pytest.mark.parametrize(
    "forbidden",
    [
        "insert into public.rag_documents",
        "update public.rag_documents",
        "delete from public.rag_documents",
        "grant delete",
        "for delete",
    ],
)
def test_summary_jobs_migration_does_not_mutate_registry_data_or_grant_delete(
    forbidden,
):
    sql = normalized(SUMMARY_JOBS_MIGRATION)
    assert forbidden not in sql
