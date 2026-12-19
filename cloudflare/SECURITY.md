# Security hardening — `rag-chatbot-cloudflare`

This document records the security posture of the Cloudflare Python Worker and
the remaining production-readiness work.

> **Status: Cloudflare Access is enabled at the edge.**
> The dashboard Access application protects the Worker hostname(s) before
> requests reach the Worker. It is **not** the same control as the
> application-level Supabase JWT verification described below, and it does not
> provide document-level ownership.
>
> Task 1.2 adds backend Supabase RLS ownership enforcement for the RAG routes,
> and Task 1.3 adds Supabase Auth sign-in/sign-up, session handling, and Bearer
> token attachment in the Cloudflare frontend. Deployment still requires
> Supabase Auth redirect URL configuration for the Worker origin and staging
> verification of the browser auth flows described below.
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
  - `SUPABASE_PUBLISHABLE_KEY` (publishable key only; never a service-role/secret key)
  - `SUPABASE_SECRET_KEY` (new `sb_secret_...` backend secret only; never accepted
    in user-scoped requests and never forwarded to clients)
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

### Public auth configuration endpoint

`GET /api/auth/config` is the only new unauthenticated endpoint. It validates
`SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` with the existing Supabase
configuration validation and returns exactly:

```json
{"supabase_url": "...", "supabase_publishable_key": "..."}
```

It sets `Cache-Control: no-store`, returns a generic `503` for missing or
invalid configuration, and never returns service-role keys, secret keys, JWTs,
or any other Worker environment bindings.

### Access token verification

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

### Document ownership registry (Task 1.2)

`POST /upload-pdf`, `GET /documents`, `POST /api/search`, and `POST /ask` now
require a valid Supabase access token. Ownership is enforced in Supabase
Postgres, not in AI Search metadata:

- `public.rag_documents` is an immutable ownership ledger with server-generated
  `document_id`, `owner_id` defaulted from `auth.uid()`, and a monotonic
  `revoked_at` tombstone (`NULL` to non-`NULL` only; never cleared).
- PostgREST calls use the user's verified access token plus the publishable
  key. No service-role key is used. RLS scopes rows to `auth.uid()`; users can
  only insert `document_name`, select their own rows, and revoke their own
  active row.
- The AI Search item key is deterministic from the registry UUID:
  `{document_id}-document.pdf`. Uploads use a preallocated registry ID and
  require exact item lookup via the AI Search Items List Beta API (`key` +
  `source=builtin`), exact key/metadata `document_id` + `document_name` match,
  and per-chunk `document_id` verification. Items List failures are treated as
  unavailable, never skipped or replaced by unbounded listing.
- Uploads reserve the registry row before AI Search. Definite AI Search
  rejection (other 4xx responses and `success=false`) revokes immediately;
  timeout/connection/ambiguous outcomes (408, 429, 499, 5xx, timeout,
  connection loss) use a bounded exact-key lookup with a small retry (at most 3 attempts,
  50 ms delay) before deciding whether to revoke. Accepted uploads retry missing
  exact-key visibility the same way. The **3-attempt, 50 ms window is
  provisional** until staging measures actual AI Search read-after-write
  visibility latency; staging must validate and tune this retry window before
  production relies on it. Success requires exact metadata, filterability, and
  an item not in a terminal status. If verification or revocation cannot be
  confirmed, the request returns an error and never reports success. Physical
  AI Search DELETE is not part of Task 1.2; logical isolation remains complete
  through the registry/tombstone and verification.
- Terminal AI Search statuses (`error`, `skipped`, `outdated`) are treated as
  failed uploads: the registry row is revoked and no ordinary upload success
  is returned. Terminal or non-searchable items cannot be searched or chatted.
- `GET /documents` is bounded to `page_size=50` by default/max (50 sequential
  exact-key verifications per request, no unbounded parallel lookups). It
  accepts `page` (>=1) and `page_size` (1..50) and returns explicit
  `pagination: {page, page_size, has_more, next_page}` alongside
  `{documents, total}`; no silent truncation after a hidden page cap. `total`
  is the number of verified documents returned on the current page, not a
  global total. `has_more` / `next_page` indicate additional active owned
  registry candidates beyond the current page, not necessarily additional
  verified AI Search documents.
- Revoked, unregistered, legacy, missing, ambiguous, and metadata-mismatched
  items are excluded. Legacy AI Search documents are never automatically
  assigned or backfilled.
### Summary jobs API and Cloudflare Workflow (Task 2.2)

- **Database boundary:** `supabase/migrations/20261218000000_rag_summary_jobs.sql`
  creates `public.rag_summary_jobs` with RLS enabled, owner-only `SELECT` for
  `authenticated`, and no user `INSERT`, `UPDATE`, or `DELETE` privileges or
  policies. `service_role` receives only `SELECT`, `INSERT`, and `UPDATE`; no
  `DELETE`. A composite foreign key enforces that `(document_id, owner_id)`
  matches the immutable `rag_documents` ledger, and a partial unique index
  prevents duplicate active (`queued`/`running`) jobs per owner/document.
- **Additive service read migration:**
  `supabase/migrations/20261218000001_rag_documents_service_read.sql` grants only
  `SELECT` on `public.rag_documents` to `service_role` so the Workflow can
  re-check document ownership/revocation. It does not modify ownership policies,
  the revocation trigger, or existing grants, and does not grant writes.
- **Strict credential separation:** `cloudflare/supabase_summary_jobs.py`
  validates that `SUPABASE_SECRET_KEY` uses the new `sb_secret_...` format and
  rejects legacy `service_role` keys, JWTs, publishable keys, short keys, and
  whitespace. User-scoped reads send `apikey: SUPABASE_PUBLISHABLE_KEY` with the
  verified user's `Authorization: Bearer <access token>`. Backend operations
  send `apikey` and `Authorization` as the secret key only; they never accept or
  forward a user JWT. Responses are size-capped and errors expose only fixed
  sanitized codes, never PostgREST bodies, tokens, or the secret key.
- **Job creation API:** `POST /documents/{document_id}/summary` requires a
  verified JWT, uses rate-limit weight `5`, validates the document UUID, checks
  user-scoped registry ownership and `revoked_at IS NULL`, verifies the exact AI
  Search item is `completed`, filterable, and has chunks, and rejects items that
  are not ready. The Worker ignores any client-supplied `owner_id` and creates
  jobs only with the authenticated JWT subject. Concurrent duplicate creation is
  resolved through the partial unique index by returning the existing active
  job. Responses return HTTP `202` with a minimal job representation and
  `Cache-Control: no-store`.
- **Workflow dispatch:** only `job_id`, `owner_id`, and `document_id` are sent in
  Workflow parameters; access tokens, secrets, prompts, and document contents
  are never included. The deterministic Workflow instance ID is `job_id` and is
  reused for every bounded retry. Dispatch reconciliation recognizes all
  documented non-terminal workflow states (`queued`, `running`, `waiting`,
  `waitingForPause`, `paused`) as existing instances; paused instances are never
  reported as actively executing and are not failed merely for being paused.
  Terminal instances (`complete`, `errored`, `terminated`) are reconciled
  conditionally against active DB jobs without overwriting terminal rows.
  Definitive not-found requires the installed runtime's `WorkflowError` with
  `instance.not_found`; ambiguous lookup results leave the DB job active and
  never trigger a new instance. Dispatch-failure reconciliation does not swallow
  database update exceptions and reads back unconfirmed updates to distinguish
  confirmed failure, already-terminal, active-unconfirmed, missing/mismatched,
  and unavailable states; generic client-safe errors are preserved.
- **Job status API:** `GET /summary-jobs/{job_id}` requires a verified JWT, uses
  low-cost rate-limit weight `1`, queries with the publishable key plus the
  user's access token so RLS applies, and additionally validates the returned
  `owner_id` and `job_id`. Missing jobs and jobs belonging to another user both
  return `404` with the same generic detail. Responses include status, stage,
  progress, summary text, citations, sanitized error code, and timestamps with
  `Cache-Control: no-store`. No list, cancel, or history route is added.
- **Workflow safety:** `SummaryWorkflow` strictly validates the event payload
  keys/UUIDs before any DB access; invalid/untrusted events perform no database
  updates. Job load failures distinguish configuration, authorization, transient
  transport, missing job, and owner/document mismatch; transient lookup failures
  remain retryable, and configuration/authorization failures explicitly do not
  claim finalization because the existing DB job may remain active until the
  underlying problem is fixed and reconciliation runs. Only after a valid job is
  loaded does an execution failure use the durable `finalize-summary-job-failure`
  step, which conditionally transitions `queued`/`running` to `failed` with
  sanitized `workflow_execution_failed`, never overwrites `completed`/`failed`,
  and surfaces finalization persistence failures instead of pretending success.
  Required transitions that return `None` are read back and retried through
  Workflow step retries when the job is still active; the Workflow never returns
  a successful result while a required transition remains unconfirmed. Fallback
  finalization preserves source-document error codes and
  `summary_pipeline_not_implemented`.
  The Workflow re-checks that the source document exists, belongs to the expected
  owner, is not revoked, and uses stable named awaited `step.do` steps. Because
  the Task 3 map-reduce and OpenRouter pipeline is not implemented yet, the
  Workflow explicitly transitions the job to `failed` with
  `error_code = summary_pipeline_not_implemented` instead of leaving it
  `running`, fabricating a summary, or reporting success. No tokens, secrets,
  document contents, or generated summaries are logged.

### Frontend Supabase Auth session flow (Task 1.3)

`cloudflare/static/index.html` loads the pinned Supabase JavaScript SDK v2 UMD
build (`@supabase/supabase-js@2.120.1`) before `app.js`. The frontend fetches
`GET /api/auth/config`, creates one Supabase client using browser session
persistence, automatic token refresh, and URL session detection, and subscribes
to `onAuthStateChange` (`INITIAL_SESSION`, `SIGNED_IN`, `SIGNED_OUT`,
`TOKEN_REFRESHED`, `USER_UPDATED`) with a synchronous callback; asynchronous
work is deferred outside the callback.

- On initial restoration the frontend obtains the current session via
  `supabase.auth.getSession()`. Without a session it shows the auth UI and makes
  no protected RAG requests. With a session it calls `GET /api/auth/me` with
  `Authorization: Bearer <access_token>`, requires the returned `user_id` to
  match `session.user.id`, and only then shows the application and loads
  documents.
- Every protected frontend API request (`GET /documents`, `POST /upload-pdf`,
  `POST /ask`) obtains the current session through `getSession()` and attaches
  `Authorization: Bearer <access_token>`. Requests use same-origin relative
  Worker paths only; access tokens are never attached to CDN or Supabase Auth
  requests, and multipart uploads do not manually set Content-Type.
- On user identity change or sign-out, the frontend immediately invalidates
  in-flight work/aborts protected requests, clears documents, pagination,
  selection, upload/chat state, and chat messages, and does not load documents
  until the new session passes `/api/auth/me`. A `TOKEN_REFRESHED` event for the
  same user does not clear documents or chat UI. Late responses from an old
  session are ignored and cannot modify the current account's UI.
- The frontend uses `signUp` with
  `emailRedirectTo: window.location.origin + "/"`, `signInWithPassword`, and
  `signOut({ scope: "local" })`. It does not log passwords, access tokens,
  refresh tokens, or session objects. Supabase JS manages session persistence
  automatically through its default browser storage (`localStorage`), enabled
  by `persistSession: true`; the frontend does not implement separate custom
  token-storage logic or manually write session data to storage.
- `/documents` pagination requests `page`/`page_size`, uses
  `pagination.has_more`/`next_page`, appends unique documents for Load More,
  resets on account changes/sign-out, and refreshes page 1 after upload.

Deployment still requires Supabase Auth redirect URL configuration for the
Worker origin and staging verification of browser sign-up/email confirmation,
session restoration, token refresh, sign-out, and two-user document isolation.
Cloudflare Access is the outer edge gate; it is separate from Supabase Auth and
is not a substitute for the Supabase access token. A caller that passes Access
still needs a valid Supabase access token for `GET /api/auth/me` and the
protected RAG routes; Access does not issue or validate that token.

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

Neither layer establishes AI Search ownership by itself. The backend uses the
verified Supabase ID with the Supabase RLS document registry to restrict
`/upload-pdf`, `/documents`, `/api/search`, and `/ask`, and the frontend attaches
the verified Supabase session token to protected Worker calls. Access identity
and Supabase identity remain independent; deployment still requires Supabase
redirect URL configuration and staging verification of the browser auth flow.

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

Cloudflare’s native Workers Rate Limiting binding (`ratelimits`) is configured
in `wrangler.jsonc` as `RATE_LIMITER` with namespace ID `"1001"` and simple
configuration `limit: 60`, `period: 60` (60 weighted units per 60-second window
per user, per Cloudflare location). No paid service, Durable Object, or extra
database is added.

- The rate-limit key is the verified Supabase JWT subject (`identity.subject`)
  produced by `_authenticated_request()`. It is never derived from a
  client-provided user ID, email address, document ID, IP address, or access
  token.
- The protected routes share one weighted allowance and the same key/binding:
  `GET /documents` has weight `1`, `GET /summary-jobs/{job_id}` weight `1`,
  `POST /api/search` weight `4`, `POST /documents/{document_id}/summary` weight
  `5`, `POST /upload-pdf` weight `5`, and `POST /ask` weight `10`. The limiter
  runs after JWT authentication/verification and before registry, AI Search,
  summary-job persistence/dispatch, upload, retrieval, or OpenRouter work.
- A false `success` result returns HTTP `429` with a generic Vietnamese JSON
  detail message. A missing binding, malformed result, JavaScript conversion
  failure, or rejected/failed `.limit()` call fails closed with a generic
  Vietnamese HTTP `503`. Responses do not expose user IDs, internal keys,
  binding values, exception text, upstream details, or invented `Retry-After`
  values.
- `GET /api/auth/me`, `GET /api/health`, `GET /api/auth/config`,
  `GET /api/ai-search/status`, and static asset routes are not rate-limited by
  this binding.
- Limits are **approximate, per Cloudflare location, and eventually
  consistent**. Requests can exceed the configured threshold while local counts
  synchronize. This is **not a strict global quota**, daily limit, or monthly
  usage budget.
- Weighted decisions use the count before the call: an allowed request can
  cross the threshold with its `delta`, and denied calls do not increment the
  count.
- Existing body-limit/content-type middleware reads and caps request bodies
  before route handlers, so this route-level placement does not prevent the
  capped body read/parsing. Authentication and JWKS verification also occur
  before the limiter and are not rate-limited by this placement.
- Strict global limits would require a Durable Object counter or another
  strongly consistent store, which is intentionally out of scope. Combine rate
  limiting with Cloudflare Access, Supabase RLS ownership, upstream AI Search
  and OpenRouter quotas, monitoring, and `429` handling. Do not rely on the
  Worker binding alone to control cost. Cloudflare Rate Limiting, Cloudflare
  Access, and Supabase RLS remain distinct controls.
- Namespace ID `1001` must be confirmed unique within the user’s Cloudflare
  account before deployment; reuse of the same namespace ID shares counters
  across Workers for the same key within a Cloudflare location. Workers Rate
  Limiting bindings are not currently visible in the Cloudflare dashboard, so
  monitor Worker `429`/`503` responses through observability rather than a
  dashboard binding view.

## 7. Cloudflare-specific frontend

The Worker now serves its own frontend copy from `cloudflare/static/`:

- `cloudflare/static/index.html`
- `cloudflare/static/style.css`
- `cloudflare/static/app.js`

The Cloudflare copy enforces a **4 MiB** client-side upload limit
(`MAX_FILE_SIZE = 4 * 1024 * 1024`) and displays “Tối đa 4 MB” in the upload UI.
It uses the pinned Supabase JavaScript SDK v2 UMD CDN build and the auth/session
flow described in Section 3; Supabase JS manages session persistence through
its default browser storage (`localStorage`) with `persistSession: true`, while
the frontend does not implement separate custom token-storage logic or manually
write session data to storage. `wrangler.jsonc` points `assets.directory` at
`./static` while preserving the `ASSETS` binding, `run_worker_first: true`, and
route priority.

The shared root `../static/` files and the local FastAPI application are
unchanged and retain their existing 10 MB behavior. The Cloudflare and local
frontends are intentionally separate copies.

## 8. Remaining limitations

- Cloudflare Access is enabled at the edge, but the Worker does not validate
  `Cf-Access-Jwt-Assertion` itself and does not use the Access identity for
  authorization. The Access application/policy is dashboard-managed and is not
  part of this repository.
- Supabase JWT auth and RLS ownership protect `GET /api/auth/me` and the four
  RAG routes, and the frontend attaches Supabase session Bearer tokens. Live
  browser flows (email confirmation, session restoration, auto-refresh,
  sign-out, two-user isolation) have not been exercised against a live
  Supabase project in the offline test environment and require staging
  verification plus Supabase redirect URL configuration before deployment.
- The frontend auth/config tests are offline static/script checks; a manual
  browser smoke test with real Supabase Auth is still required before
  production rollout.
- Physical cleanup of legacy/unregistered AI Search items and failed physical
  uploads is deferred; logical isolation is enforced by the registry and
  verification, while AI Search Items List/DELETE Beta behavior and metadata
  filterability require staging verification.
- AI Search read-after-write visibility latency has not been measured. The
  3-attempt, 50 ms exact-key retry window is provisional; staging must measure
  actual latency and validate or tune the retry window before production
  reliance.
- The RLS migrations (`20261215000000_rag_documents.sql`,
  `20261218000000_rag_summary_jobs.sql`, and
  `20261218000001_rag_documents_service_read.sql`) are review/application
  artifacts under `supabase/migrations/` and were not executed by the test
  suite; staging verification with two real users is required before production
  rollout.
- Summary job execution is infrastructure-only in Task 2.2: the Workflow
  deliberately marks jobs `failed` with `summary_pipeline_not_implemented` until
  Task 3 implements the map-reduce/OpenRouter pipeline. Cloudflare Workflow
  binding behavior and dispatch ambiguity handling are covered offline with
  mocked bindings/transports and still require staging verification.
- Access identity and Supabase identity are independent; the Worker does not
  map an Access email to a Supabase `sub`.
- No WAF custom rules, Turnstile, or bot protection are configured.
- Workers Rate Limiting is configured as a best-effort, per-location control;
  it is approximate, eventually consistent, and is not a strict global quota or
  daily/monthly usage budget. Namespace ID `1001` uniqueness within the
  Cloudflare account must be confirmed before deployment.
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
