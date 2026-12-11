# POC-2A: real Supabase JWKS through WorkersFetchTransport

Local-only POC. It performs only these read-only GET requests:

- `https://voiahqmqyexpymotzrdl.supabase.co/auth/v1/.well-known/jwks.json`
- `https://voiahqmqyexpymotzrdl.supabase.co/auth/v1/health`

No Supabase keys, user tokens, signup/login, writes, or settings changes are used.

## Files

| File | Purpose |
|---|---|
| `poc_supabase_worker.py` | Local Worker entrypoint; `/jwks`, `/auth-health`, `/transport`, `/health` |
| `wrangler.poc-supabase.jsonc` | Isolated local config; no routes/deploy |
| `run_supabase_runtime_tests.py` | Calls the local Worker and writes `tmp/supabase-runtime-report.json` |
| `workers_http.py` | Hard link to `../workers_http.py`; the production transport is reused unchanged |

## Run

From `cloudflare/poc_jwt`:

```powershell
npx wrangler dev --config wrangler.poc-supabase.jsonc --local --ip 127.0.0.1 --port 8800 --show-interactive-dev-session=false
```

In another shell:

```powershell
..\.wrangler\test-venv\Scripts\python.exe .\run_supabase_runtime_tests.py http://127.0.0.1:8800
```

Do not use `pywrangler dev`; it runs `pywrangler sync`.

## Important runtime finding

The production transport sets `redirect: "error"`. Local workerd
`1.20261208.1` rejects that value unless the `fetch_redirect_error`
compatibility flag is enabled. The isolated POC config enables the flag:

```jsonc
"compatibility_flags": ["python_workers", "fetch_redirect_error"]
```

The production `cloudflare/wrangler.jsonc` does **not** currently include this
flag. That needs to be resolved before relying on the production transport.
This POC did not modify the production config.

## Existing transport evidence

The existing production transport unit test suite passes:

```text
24 passed in 0.41s
```

It asserts that the native Fetch request uses `redirect == "error"`.
