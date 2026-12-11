# POC-2B: real Supabase Auth integration

Local-only and interactive. It creates **one** test account for the approved
address and exercises Auth REST through the production `WorkersFetchTransport`
inside the local Python Workers runtime.

## Prerequisite

You need the current Supabase **publishable** key (`sb_publishable_...`). It is
public client configuration, but the controller prompts for it so it is not
stored in this repository. Do not use the legacy `anon` key and do not provide a
secret/service-role key.

## Run

Open a real terminal so `getpass` can read the password without echo:

```powershell
cd D:\rag-chatbot\cloudflare
.\.wrangler\test-venv\Scripts\python.exe poc_jwt\run_auth_poc.py
```

If the test account already exists (for example after a previous ambiguous
signup response), use resume mode. It **never calls Signup**:

```powershell
cd D:\rag-chatbot\cloudflare
.\.wrangler\test-venv\Scripts\python.exe poc_jwt\run_auth_poc.py --resume-existing
```

The controller:

1. Prompts for the publishable key.
2. Prompts for the test account email.
3. Prompts for the test account password twice using `getpass`.
4. Starts a local-only Worker on `127.0.0.1:8810`.
5. Runs Auth health, real JWKS, key-selection, and POC-1 verifier readiness checks.
6. Writes a signup-attempt marker, then performs exactly one signup
   (signup mode only; `--resume-existing` skips this entirely).
7. If confirmation is required, asks you to click the email link yourself, then
   waits for Enter (signup mode only).
8. Performs one password login and verifies the real access JWT signature and claims.
9. Performs one wrong-password attempt.
10. Rotates the refresh token once and verifies the new access JWT.
11. Sends one recovery request.
12. Logs out with local scope and clears all in-memory tokens.
13. Stops the Worker and writes a sanitized report to `tmp/auth-runtime-report.json`.

## Hard stops

- An existing/ambiguous signup, `email_exists`, empty identities, a failed
  readiness check, or a failed login stops the flow.
- The signup marker prevents a second attempt after any signup request. Resume
  mode ignores the marker and never calls Signup.
- No automatic retry of signup, login, refresh, recovery, or logout.
- No Auth settings, SMTP, templates, Site URL, or redirect allowlist changes.
- No Admin API, database, schema, RLS, or Cloudflare changes.

## Previous 503 / `non_json_response` finding

Wrangler's own stdout/stderr logs were redirected into `poc_jwt/tmp`, which is
inside the watched project tree. The first log write triggered a dev-server
rebuild while `/poc/signup` was in flight. The local HTTP layer returned `503`
with an empty body, which the controller reported as `non_json_response`; the
upstream signup had already created the account.

Runtime logs and the signup marker now live outside the watched tree in the
user's temporary directory. Signup diagnostics also record local HTTP status,
Content-Type, and body length without retaining response bodies.

## Privacy

- Passwords are read only via `getpass`, sent only to the loopback Worker, held
  in memory, and cleared after login.
- Access and refresh tokens remain in Worker memory and are never returned to
  the controller or written to disk.
- The report contains statuses, claim names, safe claim values, booleans, and
  latencies. It does not contain the publishable key, password, tokens,
  confirmation links, email bodies, or full Auth response bodies.
- `.env` and `.dev.vars` are never read.

## Limitation

A recovery email may be delivered, but the recovery callback and password update
are not completed or tested here.
