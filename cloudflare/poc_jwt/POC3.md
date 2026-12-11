# POC-3: Supabase PostgREST + RLS tenant isolation

Local-only proof of concept. It creates synthetic rows in a new `poc_`-prefixed
table and verifies that two authenticated users cannot read or modify each
other's rows. It never uses a service-role key or `SECURITY DEFINER`.

## 1. Apply the SQL manually

Open the Supabase Dashboard for `rag-chatbot-fastAPI` and run the entire contents
of:

```text
cloudflare/poc_jwt/poc_rls_setup.sql
```

in the **SQL Editor**. Do not run it through the POC runner. It creates only:

- `public.poc_rls_items`
- indexes on `owner_id` and `run_id`
- RLS policies for `authenticated`
- least-privilege grants for `authenticated`

It does not modify existing tables, data, Auth settings, or signing keys.

## 2. Run the interactive test

Open a real terminal so `getpass` can read both passwords without echo:

```powershell
cd D:\rag-chatbot\cloudflare
.\.wrangler\test-venv\Scripts\python.exe poc_jwt\run_rls_poc.py
```

The runner will:

1. Start a local-only Worker on `127.0.0.1:8812`.
2. Prompt for the `sb_publishable_...` key.
3. Prompt for the two User A/User B email addresses.
4. Prompt for the two existing account passwords with `getpass`.
4. Log in both users through Supabase Auth.
5. Create one synthetic row for each user with a shared `run_id`.
6. Verify own-row insert/read and cross-user SELECT/UPDATE/DELETE isolation.
7. Attempt a forged `owner_id` insert and verify it is rejected.
8. Log out both sessions with local scope.
9. Stop the Worker and write `tmp/rls-runtime-report.json`.

No Signup or Admin API call is made. No existing row is deleted. Synthetic rows
are intentionally left in place and share a generated `run_id`.

## 3. Users

- User A: `user-a@example.com`
- User B: `user-b@example.com`

The Worker accepts only slots `a`/`b`, requires valid email addresses, and
rejects using the same email for both users. Passwords and access tokens remain
in memory and are never returned to the runner or written to disk.

## 4. Checks

| Check | Expected |
|---|---|
| A inserts own row | `2xx`, row returned |
| B inserts own row | `2xx`, row returned |
| A reads own row | 1 row |
| B reads own row | 1 row |
| A selects B's row | 0 rows |
| B selects A's row | 0 rows |
| A updates B's row | B's label unchanged |
| A deletes B's row | B's row still exists |
| A inserts with `owner_id = B` | rejected; not visible to B |

## 5. Security notes

- All PostgREST requests use the user access token and the publishable key.
- RLS is the primary isolation boundary; the runner also checks data after
  cross-user update/delete attempts.
- No service-role/secret key is used.
- No `SECURITY DEFINER` function is used.
- The Worker and runner never log passwords, JWTs, refresh tokens, or Auth
  response bodies.
- The local Worker logs live outside the watched project tree to avoid the
  Wrangler dev-server reload issue found in POC-2B.
