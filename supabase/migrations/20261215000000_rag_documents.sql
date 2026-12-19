-- Task 1.2 production migration draft for review/application outside the Worker.
-- Do not execute as part of the offline test suite.
--
-- Immutable ownership ledger for Cloudflare AI Search documents.
-- Does not reuse poc_* tables and does not backfill ownership from AI Search.
-- document_id and owner_id are server-generated and immutable.
-- revoked_at is a one-way tombstone: NULL -> NOT NULL, never cleared.
-- document_name must match cloudflare/document_names.py canonicalization.

begin;

create table public.rag_documents (
  document_id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid()
    references auth.users(id) on delete cascade,
  document_name text not null
    check (
      char_length(document_name) between 5 and 128
      and document_name ~ '^[A-Za-z0-9][A-Za-z0-9._-]{0,123}[.]pdf$'
    ),
  created_at timestamptz not null default now(),
  revoked_at timestamptz
);

create index rag_documents_owner_active_idx
  on public.rag_documents (owner_id, created_at desc)
  where revoked_at is null;

alter table public.rag_documents enable row level security;

-- Least privilege: no anonymous/service-role table privileges.
revoke all on table public.rag_documents
  from public, anon, authenticated, service_role;

-- Authenticated users may:
--   * read their own rows,
--   * reserve a row with only document_name (server generates id/owner),
--   * set revoked_at on their own active row.
-- No UPDATE grant for document_id, owner_id, document_name, or created_at.
-- No DELETE grant or policy in Task 1.2.
grant select on table public.rag_documents to authenticated;
grant insert (document_name) on table public.rag_documents to authenticated;
grant update (revoked_at) on table public.rag_documents to authenticated;

create policy rag_documents_select_own
  on public.rag_documents
  for select
  to authenticated
  using ((select auth.uid()) = owner_id);

create policy rag_documents_insert_own
  on public.rag_documents
  for insert
  to authenticated
  with check ((select auth.uid()) = owner_id);

create policy rag_documents_revoke_own
  on public.rag_documents
  for update
  to authenticated
  using (
    (select auth.uid()) = owner_id
    and revoked_at is null
  )
  with check (
    (select auth.uid()) = owner_id
    and revoked_at is not null
  );

-- Defense in depth: immutable columns and one-way revocation tombstone.
-- Caller supplies a non-null placeholder/current timestamp; server time wins.
create or replace function public.rag_documents_enforce_revocation()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
  if new.document_id is distinct from old.document_id
     or new.owner_id is distinct from old.owner_id
     or new.document_name is distinct from old.document_name
     or new.created_at is distinct from old.created_at then
    raise exception 'immutable registry columns cannot be changed';
  end if;

  if old.revoked_at is not null then
    raise exception 'revoked_at cannot be changed after revocation';
  end if;

  if new.revoked_at is null then
    raise exception 'revoked_at cannot be cleared';
  end if;

  new.revoked_at := pg_catalog.now();
  return new;
end;
$$;

-- Trigger functions are not application-callable RPCs; do not grant EXECUTE
-- to authenticated. The trigger mechanism invokes the function internally.
revoke all on function public.rag_documents_enforce_revocation()
  from public, anon, authenticated;

create trigger rag_documents_enforce_revocation
  before update on public.rag_documents
  for each row execute function public.rag_documents_enforce_revocation();

commit;
