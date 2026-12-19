-- Task 2.2 additive migration draft for review/application outside the Worker.
-- Do not execute as part of the offline test suite.
--
-- The Summary Workflow uses the backend secret key to re-check that a source
-- document still exists, belongs to the expected owner, and is not revoked.
-- Grant SELECT only; do not grant INSERT, UPDATE, or DELETE and do not alter
-- existing ownership policies, grants, or the revocation trigger.

begin;

grant select on table public.rag_documents to service_role;

commit;
