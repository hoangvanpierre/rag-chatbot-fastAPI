-- POC-3: Supabase PostgREST + RLS tenant-isolation setup.
-- Run manually in the Supabase SQL Editor for project voiahqmqyexpymotzrdl.
-- This file is intentionally NOT executed by the POC runner.
--
-- It creates only new public tables prefixed poc_. It does not modify existing
-- tables, data, Auth settings, or signing keys.

begin;

create table if not exists public.poc_rls_items (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id) on delete cascade,
  run_id uuid not null,
  label text not null,
  created_at timestamptz not null default now()
);

create index if not exists poc_rls_items_owner_idx
  on public.poc_rls_items (owner_id);

create index if not exists poc_rls_items_run_idx
  on public.poc_rls_items (run_id);

alter table public.poc_rls_items enable row level security;

-- Idempotent policy replacement for the POC table only.
drop policy if exists poc_rls_items_select_own on public.poc_rls_items;
drop policy if exists poc_rls_items_insert_own on public.poc_rls_items;
drop policy if exists poc_rls_items_update_own on public.poc_rls_items;
drop policy if exists poc_rls_items_delete_own on public.poc_rls_items;

create policy poc_rls_items_select_own
  on public.poc_rls_items
  for select
  to authenticated
  using ((select auth.uid()) = owner_id);

create policy poc_rls_items_insert_own
  on public.poc_rls_items
  for insert
  to authenticated
  with check ((select auth.uid()) = owner_id);

create policy poc_rls_items_update_own
  on public.poc_rls_items
  for update
  to authenticated
  using ((select auth.uid()) = owner_id)
  with check ((select auth.uid()) = owner_id);

create policy poc_rls_items_delete_own
  on public.poc_rls_items
  for delete
  to authenticated
  using ((select auth.uid()) = owner_id);

-- Least privilege for PostgREST access.
-- Anonymous and service-role clients receive no table privileges.
-- Authenticated users can access only rows permitted by RLS.
revoke all on table public.poc_rls_items
  from public, anon, authenticated, service_role;

grant select, insert, update, delete
  on table public.poc_rls_items
  to authenticated;

commit;