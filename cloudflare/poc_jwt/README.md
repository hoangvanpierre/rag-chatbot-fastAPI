# Local-only POC: ES256/JWKS verification in Python Workers

This directory is an isolated proof of concept for verifying Supabase-style
ES256 access tokens inside Cloudflare's Python Workers runtime using
`crypto.subtle` through Pyodide.

It does **not** modify or import the production Worker, and it must not be
deployed. No real Supabase project, user, credential, or `.env`/`.dev.vars`
value is used.

## Files

| File | Purpose |
|---|---|
| `poc_worker.py` | Separate local Worker entrypoint; `/health`, `/verify`, local cache controls, benchmark |
| `jwt_verifier.py` | Header/claim/JWKS validation and cache; no production imports |
| `webcrypto_backend.py` | Real `crypto.subtle` ES256 verification via Pyodide FFI |
| `wrangler.poc.jsonc` | Local-only Worker config, `workers_dev: false`, `preview_urls: false` |
| `fixtures/generate.mjs` | Node built-in crypto key/JWT/JWKS generator; writes no private keys |
| `fixtures/generated.json` | Synthetic public JWKS and tokens used by the tests |
| `poc_jwks.py` | Generated public JWKS constants imported by the Worker |
| `tests/test_jwt_verifier.py` | CPython unit tests for parsing, claims, cache, and rotation logic |
| `run_runtime_tests.py` | Calls the locally running Worker and records actual Web Crypto results |
| `tmp/runtime-report.json` | Latest runtime test/latency report |

`python_modules` is a Windows junction to `../python_modules` so the POC uses
the existing vendored `workers` SDK. Nothing is copied or installed.

## Run locally

From this directory:

```powershell
node .\fixtures\generate.mjs

# Only needed if the junction is missing:
# cmd /c mklink /J python_modules ..\python_modules

npx wrangler dev --config wrangler.poc.jsonc --local --ip 127.0.0.1 --port 8799 --show-interactive-dev-session=false
```

Then, in another shell:

```powershell
..\.wrangler\test-venv\Scripts\python.exe -m pytest .\tests -q
..\.wrangler\test-venv\Scripts\python.exe .\run_runtime_tests.py http://127.0.0.1:8799
```

Do **not** use `pywrangler dev`: that wrapper runs `pywrangler sync`
automatically. Use `npx wrangler dev` directly, as above.

## Security boundaries

- The Node generator keeps private keys only in memory and writes only public
  JWKs plus synthetic tokens.
- Neither the Worker nor the test driver logs complete tokens or key material.
- The POC has no secrets, bindings, assets, AI Search, OpenRouter, or database.
- Local workerd latency is not production Cloudflare CPU time.
- This POC is not merged into production and is not deployed.
