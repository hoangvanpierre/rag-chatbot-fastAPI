-- Task 2.1 production migration draft for review/application outside the Worker.
-- Do not execute as part of the offline test suite.
--
-- Summary jobs for immutable document registry rows.
-- owner_id is never trusted from end users: authenticated clients can only
-- SELECT their own jobs, and writes are performed by service_role.
-- Document ownership consistency is enforced by a composite foreign key
-- against rag_documents(document_id, owner_id).
-- Active jobs are unique per (owner_id, document_id).

begin;

-- rag_documents.document_id is already the primary key, so this additional
-- unique constraint does not change ownership or revocation rules; it exists
-- so PostgreSQL can enforce the composite ownership foreign key below.
alter table public.rag_documents
  add constraint rag_documents_document_owner_unique
  unique (document_id, owner_id);

create table public.rag_summary_jobs (
  job_id uuid primary key default gen_random_uuid(),
  owner_id uuid not null
    references auth.users(id) on delete cascade,
  document_id uuid not null,
  status text not null default 'queued'
    check (status in ('queued', 'running', 'completed', 'failed')),
  stage text not null default 'queued'
    check (char_length(stage) between 1 and 64),
  progress integer not null default 0
    check (progress between 0 and 100),
  summary_text text,
  citations jsonb not null default '[]'::jsonb
    check (jsonb_typeof(citations) = 'array'),
  error_code text
    check (
      error_code is null
      or error_code ~ '^[a-z][a-z0-9_]{0,63}$'
    ),
  created_at timestamptz not null default now(),
  started_at timestamptz,
  completed_at timestamptz,
  updated_at timestamptz not null default now(),
  constraint rag_summary_jobs_document_owner_fkey
    foreign key (document_id, owner_id)
    references public.rag_documents (document_id, owner_id)
    on delete cascade
);

create index rag_summary_jobs_owner_created_idx
  on public.rag_summary_jobs (owner_id, created_at desc);

create unique index rag_summary_jobs_active_owner_document_idx
  on public.rag_summary_jobs (owner_id, document_id)
  where status in ('queued', 'running');

alter table public.rag_summary_jobs enable row level security;

-- Least privilege: start from no table privileges for every client role.
revoke all on table public.rag_summary_jobs
  from public, anon, authenticated, service_role;

-- Authenticated users may only read their own jobs.
-- No INSERT/UPDATE/DELETE grant or policy is provided to authenticated.
grant select on table public.rag_summary_jobs to authenticated;

create policy rag_summary_jobs_select_own
  on public.rag_summary_jobs
  for select
  to authenticated
  using ((select auth.uid()) = owner_id);

-- Backend workflow needs SELECT, INSERT, and UPDATE only; never DELETE.
grant select, insert, update on table public.rag_summary_jobs
  to service_role;

-- Keep updated_at current on every backend UPDATE.
create or replace function public.rag_summary_jobs_touch_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
  new.updated_at := pg_catalog.now();
  return new;
end;
$$;

revoke all on function public.rag_summary_jobs_touch_updated_at()
  from public, anon, authenticated;

create trigger rag_summary_jobs_touch_updated_at
  before update on public.rag_summary_jobs
  for each row execute function public.rag_summary_jobs_touch_updated_at();

commit;
