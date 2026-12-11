# Security hardening — `rag-chatbot-cloudflare`

This document records the security posture of the Cloudflare Python Worker and
the remaining production-readiness work.

> **Status: Cloudflare Access is NOT enabled or configured.**
> No Access application, rate limiting binding, WAF rule, or deployment was
> created as part of this audit. Do not treat this Worker as production-ready
> until the items below are completed.

## 1. Secrets and error handling

- API credentials are read only from Worker bindings/secrets:
  - `CLOUDFLARE_ACCOUNT_ID`
  - `CLOUDFLARE_API_TOKEN`
  - `AI_SEARCH_INSTANCE`
  - `AI_SEARCH_NAMESPACE`
  - `OPENROUTER_API_KEY`
  - `OPENROUTER_MODEL`, `OPENROUTER_MAX_TOKENS`, `OPENROUTER_TIMEOUT_SECONDS`
- No credential is hardcoded, logged, returned to clients, or placed in an
  exception message.
- `GET /api/ai-search/status` returns only `{"configured": boolean}`. It does
  not reveal the instance name, namespace, account ID, or token.
- AI Search and OpenRouter adapters map upstream failures to safe error
  classes. Worker routes return generic messages:
  - `503` for missing configuration or temporarily unavailable providers
  - `504` for OpenRouter timeouts
  - `502` for other upstream failures or malformed generation
- Raw upstream response bodies are never included in client responses.
- `FastAPI(..., debug=False)` is set so internal exception traces are not
  returned to clients.
- No application logging writes request bodies, prompts, answers, or
  credentials.

## 2. Request security

- **Upload body cap:** `POST /upload-pdf` is limited to `4 MiB + 64 KiB`
  (`4,259,840` bytes) to allow for multipart overhead. The middleware counts
  actual streamed bytes, including when `Content-Length` is missing,
  understated, or split across chunks.
- **JSON body cap:** `POST /ask` and `POST /api/search` are limited to **32 KiB**
  of actual request bytes. Oversized `Content-Length` is rejected immediately;
  missing or understated lengths are counted while streaming. The limit is
  enforced before JSON parsing and returns `413`.
- **PDF validation:** extension, non-empty content, `%PDF-` signature within
  the first 1024 bytes, and a maximum PDF size of 4 MiB are enforced before
  sending data to AI Search. The Worker does not write PDFs to persistent or
  application-managed temporary files.
- **JSON content type:** `POST /ask` and `POST /api/search` require
  `application/json` (or an `application/*+json` media type). Other content
  types receive `415`.
- **Question length:** both `/ask` and `/api/search` reject questions longer
  than 4,000 characters with `422`.
- **Origin handling:** browser POST requests with an `Origin` header must be
  same-origin (`scheme://host` matches the Worker request). Cross-origin
  browser POSTs receive `403`. Requests without an `Origin` header (CLI,
  server-to-server) are allowed and must be protected by Cloudflare Access.
- **No CORS:** no permissive CORS headers are emitted. The UI is served by the
  same Worker origin.
- **Document identity:** `document_name` is accepted only for legacy request
  compatibility. Retrieval and generation use the supplied `document_id`;
  client-supplied names never select a different document.

## 3. Response security headers

Every HTTP response, including API errors and static assets, includes:

| Header | Value |
|---|---|
| `X-Content-Type-Options` | `nosniff` |
| `X-Frame-Options` | `DENY` |
| `Referrer-Policy` | `strict-origin-when-cross-origin` |
| `Permissions-Policy` | `accelerometer=(), camera=(), geolocation=(), gyroscope=(), magnetometer=(), microphone=(), payment=(), usb=()` |

No Content-Security-Policy is currently added. The existing frontend has
external CSS/JS and no inline scripts, but CSP was left for a dedicated review
to avoid breaking UI behavior in this hardening pass.

## 4. Access readiness — required before production

Cloudflare Access must protect this Worker. The following is guidance only; it
has **not** been configured.

1. **Enable Cloudflare Zero Trust.** Access requires a Zero Trust account.
2. **Create a self-hosted Access application** for the Worker hostname(s):
   - the custom production hostname, if any
   - the `workers.dev` hostname or disable it
   - preview and version-preview URLs, or disable public preview access
3. **Protect production and preview deployments.** A preview URL that bypasses
   Access is a production bypass. Cover every hostname that can run this Worker.
4. **Use an explicit Allow policy** for approved email identities (or an
   approved IdP group). Default-deny everything else. Do not use a broad
   “everyone” policy.
5. **Protect all paths**, including:
   - `/`
   - `/static/*`
   - `/upload-pdf`
   - `/documents`
   - `/api/*`
   - `/ask`
6. **Do not expose a public bypass hostname.** Do not create an alternate
   hostname, direct origin, or preview URL that is not behind Access.
7. Consider requiring Access service tokens for automation and validating
   `Cf-Access-Jwt-Assertion` at the Worker for defense in depth.

**Preview URLs:** `wrangler.jsonc` sets `preview_urls: false`, so version-preview
URLs are not enabled. The production `workers.dev` hostname and any custom
hostname remain separate surfaces and must be disabled or protected by Access
before production.

**Access must be enabled before production.** Do not create or configure the
Access application yet; this section records the minimum production gate.

## 5. Rate limiting and cost controls

Cloudflare’s native Workers Rate Limiting binding (`ratelimits`) is available
for Worker code, but **no binding is configured** and no paid service was added.

Evaluation:

- Useful as a coarse, best-effort protection for expensive routes such as
  `POST /upload-pdf` and `POST /ask`.
- Limits are **per Cloudflare location**, approximate, and eventually
  consistent. Requests can exceed the configured threshold while local counts
  synchronize.
- It is **not a strict global quota** and must not be described as one.
- A practical future configuration would use a stable key derived from the
  authenticated Access identity (not raw IP addresses) and weighted `delta`
  values so `/ask` consumes more allowance than cheaper routes.
- Strict global limits would require a Durable Object counter (or another
  strongly consistent store), which is intentionally out of scope here.
- Combine rate limiting with Cloudflare Access, upstream AI Search/OpenRouter
  quotas, monitoring, and `429` handling. Do not rely on the Worker binding
  alone to control cost.

No `ratelimits` binding is declared in `wrangler.jsonc` because it would require
production configuration and a live rate-limit namespace.

## 6. Cloudflare-specific frontend

The Worker now serves its own frontend copy from `cloudflare/static/`:

- `cloudflare/static/index.html`
- `cloudflare/static/style.css`
- `cloudflare/static/app.js`

The Cloudflare copy enforces a **4 MiB** client-side upload limit
(`MAX_FILE_SIZE = 4 * 1024 * 1024`) and displays “Tối đa 4 MB” in the upload UI.
`wrangler.jsonc` points `assets.directory` at `./static` while preserving the
`ASSETS` binding, `run_worker_first: true`, and route priority.

The shared root `../static/` files and the local FastAPI application are
unchanged and retain their existing 10 MB behavior. The Cloudflare and local
frontends are intentionally separate copies.

## 7. Remaining limitations

- Cloudflare Access is **not enabled**; the Worker has no user authentication.
  Access must be enabled before production.
- No WAF custom rules, Turnstile, or bot protection are configured.
- No Workers Rate Limiting binding is configured; there is no strict global
  quota.
- No CSP is set.
- PDF validation checks structure/signature only; AI Search performs the actual
  indexing. Malware scanning is not present.
- Version-preview URLs are disabled via `preview_urls: false`, but the
  production `workers.dev`/custom hostname must still be disabled or protected
  by Access before production.
- Live AI Search/OpenRouter behavior and real outbound networking have not been
  exercised against production services in this audit.
- The root local frontend still has a 10 MB limit; that is intentional for the
  separate local FastAPI application.
