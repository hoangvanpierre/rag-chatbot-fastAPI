# Security hardening — `rag-chatbot-cloudflare`

This document records the security posture of the Cloudflare Python Worker and
the remaining production-readiness work.

> **Status: Cloudflare Access is enabled at the edge.**
> The dashboard Access application protects the Worker hostname(s) before
> requests reach the Worker. It is **not** the same control as the
> application-level Supabase JWT verification described below, and it does not
> provide document-level ownership: RAG ownership enforcement is still pending.
>
> The Access policy is managed in the Cloudflare dashboard, is not defined in
> this repository, and was not changed by this task.

## 1. Secrets and error handling

- API credentials are read only from Worker bindings/secrets:
  - `CLOUDFLARE_ACCOUNT_ID`
  - `CLOUDFLARE_API_TOKEN`
  - `AI_SEARCH_INSTANCE`
  - `AI_SEARCH_NAMESPACE`
  - `OPENROUTER_API_KEY`
  - `OPENROUTER_MODEL`, `OPENROUTER_MAX_TOKENS`, `OPENROUTER_TIMEOUT_SECONDS`
  - `SUPABASE_URL`, `SUPABASE_JWT_AUDIENCE`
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
  server-to-server) are allowed by this check and rely on the edge Cloudflare
  Access policy for identity.
- **No CORS:** no permissive CORS headers are emitted. The UI is served by the
  same Worker origin.
- **Document identity:** `document_name` is accepted only for legacy request
  compatibility. Retrieval and generation use the supplied `document_id`;
  client-supplied names never select a different document.

## 3. Supabase JWT authentication

`GET /api/auth/me` verifies a Supabase **access token** (asymmetric `ES256`)
locally in the Worker and returns only the verified subject:

```json
{"user_id": "<uuid>"}
```

Configuration is read from Worker bindings only (no credential in source):

| Binding | Required | Meaning |
|---|---|---|
| `SUPABASE_URL` | yes | `https://<project>.supabase.co` (public project URL) |
| `SUPABASE_JWT_AUDIENCE` | no | expected `aud`, default `authenticated` |

Verification rules:

- Requires `Authorization: Bearer <token>`; other schemes or formats get `401`.
- The algorithm is fixed to `ES256` and never taken from the token header. The
  `kid` selects an EC P-256 public key from
  `<SUPABASE_URL>/auth/v1/.well-known/jwks.json`.
- The signature is checked before any claim. Claims must have the exact `iss`
  (`<SUPABASE_URL>/auth/v1`), the expected `aud`, `role = authenticated`,
  `is_anonymous != true`, a UUID `sub`, and `exp` (60 s clock leeway), plus
  `nbf`/`iat` when present.
- `exp`, `nbf`, and `iat` must be finite NumericDate values. `NaN`,
  `Infinity`, `-Infinity`, and values that overflow float conversion are
  rejected as invalid claims.
- Tokens over 8 KiB, malformed base64url/JSON, duplicate JSON keys, and `crit`
  headers fail closed. Unusable JWKs (non-EC/non-P-256 keys, private key
  material, wrong algorithm/use/key_ops, or malformed coordinates) are ignored;
  the JWKS fails closed when no usable key remains or when duplicate usable
  `kid` values exist.
- JWKS is fetched with the production `WorkersFetchTransport` (redirects
  disabled), cached per isolate for at most 10 minutes, and refreshed under a
  single-flight `asyncio.Lock`. The 256 KiB JWKS response cap is enforced while
  streaming: the Workers transport stops buffering at the cap, and the provider
  also rejects oversized `Content-Length` or chunked bodies before parsing. An
  unknown `kid` triggers at most one refresh; refreshes are throttled to one per
  10 seconds per isolate to avoid using the endpoint as a JWKS request
  amplifier. A failed refresh never falls back to stale keys.
- Errors never include the token, JWKS URL, or upstream body. Invalid or
  expired tokens return `401` with `WWW-Authenticate: Bearer`; missing/invalid
  configuration and unavailable JWKS return `503`.

Ownership enforcement is intentionally **not** applied to RAG endpoints yet.
`/upload-pdf`, `/documents`, `/api/search`, and `/ask` keep their previous
behavior; a later task will authorize document access using the verified ID.

Cloudflare Access is the outer edge gate. A caller that passes Access still
needs a valid Supabase access token for `GET /api/auth/me`; Access does not
issue or validate that token.

## 4. Response security headers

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

## 5. Cloudflare Access at the edge

Cloudflare Access is already enabled for this Worker in the Cloudflare
dashboard. It is the outer, edge-level gate: a browser or service that does not
pass the Access policy is stopped before the Worker runs. The Access
application, policies, and identity provider are dashboard-managed and are not
defined in `wrangler.jsonc`.

This is intentionally separate from Supabase JWT authentication:

| Layer | Scope | What it proves |
|---|---|---|
| Cloudflare Access | Edge, Worker hostname(s) | The request passed the dashboard Access policy (for example, an allowed email or IdP group). |
| Supabase JWT (`GET /api/auth/me`) | Worker route | The caller presented a valid, unexpired Supabase access token; the Worker has a verified user UUID. |

Neither layer currently authorizes individual RAG documents. The verified
Supabase ID is not yet used to restrict `/upload-pdf`, `/documents`,
`/api/search`, or `/ask`; that ownership work is a separate task.

Dashboard-managed checks (not changed by this task):

1. Confirm every hostname that can run this Worker is covered: the custom
   production hostname, the `workers.dev` hostname (or disable it), and any
   preview/version URLs.
2. Keep an explicit Allow policy for approved identities or an approved IdP
   group. Default-deny everything else; do not use a broad “everyone” policy.
3. Keep Access protection on all paths, including:
   - `/`
   - `/static/*`
   - `/upload-pdf`
   - `/documents`
   - `/api/*`
   - `/ask`
4. Do not expose an alternate hostname, direct origin, or preview URL that
   bypasses Access.
5. For automation, use Access service tokens and consider validating
   `Cf-Access-Jwt-Assertion` at the Worker for defense in depth. The Worker does
   **not** validate that header today.

**Preview URLs:** `wrangler.jsonc` sets `preview_urls: false`, so version-preview
URLs are not enabled. This does not remove the `workers.dev` or custom hostname
from scope; both must remain covered by the dashboard Access policy or be
disabled.

Access protects the edge. It does not replace the Supabase JWT check on
`GET /api/auth/me`, and it does not decide which RAG documents a Supabase user
may access.

## 6. Rate limiting and cost controls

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
  edge Access identity or the verified Supabase user ID (not raw IP addresses)
  and weighted `delta` values so `/ask` consumes more allowance than cheaper
  routes.
- Strict global limits would require a Durable Object counter (or another
  strongly consistent store), which is intentionally out of scope here.
- Combine rate limiting with Cloudflare Access, upstream AI Search/OpenRouter
  quotas, monitoring, and `429` handling. Do not rely on the Worker binding
  alone to control cost.

No `ratelimits` binding is declared in `wrangler.jsonc` because it would require
production configuration and a live rate-limit namespace.

## 7. Cloudflare-specific frontend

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

## 8. Remaining limitations

- Cloudflare Access is enabled at the edge, but the Worker does not validate
  `Cf-Access-Jwt-Assertion` itself and does not use the Access identity for
  authorization. The Access application/policy is dashboard-managed and is not
  part of this repository.
- Supabase JWT auth currently protects only `GET /api/auth/me`. RAG endpoints
  remain reachable by callers allowed through the edge layer and still have no
  per-user document ownership enforcement.
- Access identity and Supabase identity are independent; the Worker does not
  map an Access email to a Supabase `sub`.
- No WAF custom rules, Turnstile, or bot protection are configured.
- No Workers Rate Limiting binding is configured; there is no strict global
  quota.
- No CSP is set.
- PDF validation checks structure/signature only; AI Search performs the actual
  indexing. Malware scanning is not present.
- Version-preview URLs are disabled via `preview_urls: false`, but the
  production `workers.dev`/custom hostname must still be covered by the
  dashboard Access policy or disabled.
- Live AI Search/OpenRouter behavior and real outbound networking have not been
  exercised against production services in this audit.
- JWT verification logic and the Web Crypto FFI are covered by offline tests
  with a fake signature backend and a fake `js` module. Local runtime smoke
  tests against Supabase confirmed a valid access token returned HTTP 200 with
  the expected `user_id`, and a token with a modified signature returned HTTP
  401. These local smoke results are not production deployment readiness
  evidence; the Worker still needs the operational checks above and production
  monitoring before rollout.
- A newly rotated signing key can be rejected for up to 10 seconds after the
  previous JWKS fetch because refreshes are throttled. Clients retrying after
  that window succeed without a Worker redeploy.
- The root local frontend still has a 10 MB limit; that is intentional for the
  separate local FastAPI application.
