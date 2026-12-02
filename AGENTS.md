# AGENTS.md

RAG chatbot over uploaded PDFs: FastAPI + ChromaDB (local, persistent) + Google Gemini (`google-genai`) + pypdf. Small codebase, 5 root modules, no packaging/CI/lint config.

## Commands

Windows, from repo root. A `venv/` already exists.

```bash
venv/Scripts/activate                     # or: venv/Scripts/python.exe <cmd>
pip install -r requirements.txt
uvicorn main:app --reload                 # needs .env with GEMINI_API_KEY
```

Tests (pytest is in `venv/` but not in `requirements.txt`):

```bash
venv/Scripts/python.exe -m pytest -q test/test_pdf_processor.py test/test_vector_store.py \
  test/test_upload.py test/test_rag_chatbot.py test/test_migrate_document_ids.py
```

**Gotcha — never run bare `pytest`/`pytest test/`.** `test/test_pdf.py`, `test/test_prompt.py`, and `test/test_rag.py` are manual scratch scripts, not tests: their module-level code reads a local PDF and calls Gemini/ChromaDB at import/collection time, so they fail or make real API calls. Name the five real suites explicitly. There is no `conftest.py`, so each real test file sets `os.environ.setdefault("GEMINI_API_KEY", "test-key-not-real")` before importing app modules.

Docker:

```bash
docker build -t rag-chatbot .
docker run -p 8000:8000 --env-file .env rag-chatbot
```

Data migration (legacy chunks lacking `document_id`; stop the app and back up `chrome_db/` first — no automatic backup):

```bash
python scripts/migrate_document_ids.py --db-path ./chrome_db --dry-run
python scripts/migrate_document_ids.py --db-path ./chrome_db --batch-size 100
```

## Architecture

`main.py` (FastAPI) → `pdf_processor.py` (extract + chunk) → `vector_store.py` (ChromaDB) → `rag_chatbot.py` (Gemini).

Request flow for questions: question → `translate_to_english` → `search_similar_chunks` (filtered) → prompt containing retrieved chunks + **original** question → Gemini. Translation exists only to match the English embedding model (`all-MiniLM-L6-v2` default); answers still come back in the user's language. The prompt is Vietnamese and instructs the model to answer "Tôi không tìm thấy thông tin này trong tài liệu." when context lacks the answer.

Endpoints (all in `main.py`):

- `POST /upload-pdf` — multipart file; returns `document_name` + server-generated `document_id` (UUID4).
- `POST /ask` — `{question, document_name?, document_id?}`.
- `POST /compare-models` — same body; runs `gemini-2.5-flash` and `gemini-2.5-flash-lite`, returns per-model answer + `response_time_seconds`.
- `GET /` — health message.

## Document identity (non-obvious)

Every upload gets a fresh UUID4 `document_id`, so uploading the same filename twice creates independent documents. ChromaDB chunk IDs are `{document_id}_chunk_{index}` (never derived from the filename). Metadata per chunk: `document_id`, `document_name` (sanitized display name), `chunk_index`.

`search_similar_chunks` filter precedence: `document_id` > `document_name` > no filter (all documents). Keep this precedence and the `document_name` fallback for backward compatibility. The Pydantic validator on `QuestionRequest.document_id` normalizes and rejects invalid UUIDs with 422 before any handler runs.

`vector_store.collection` is deliberately a module-global `None`, initialized lazily by `_get_collection()`. Do not eagerly create a `PersistentClient` at import: tests `monkeypatch.setattr(vector_store, "collection", <ephemeral collection>)` and an import-time client would touch `chrome_db/`.

## Upload security constraints

`main.py` is hardened; preserve these when editing:

- `RequestBodyLimitMiddleware` caps the whole HTTP body (10 MB) for `POST /upload-pdf` only, before multipart parsing. It honors `Content-Length` but also counts bytes for chunked bodies (and when the header understates the size).
- `sanitize_filename` is for **metadata only**; the temp file is always `data/<uuid4hex>.pdf`. Never build paths from the client filename.
- Endpoint re-checks size (`MAX_FILE_SIZE`) as defense in depth, streams in 64 KB pieces, rejects empty files, and requires the `%PDF-` signature within the first 1024 bytes.
- `finally` closes the upload and deletes the temp file; tests assert `data/` is empty after both success and failure.

## Testing patterns

- Mock at the module under test: `patch("main.extract_text_from_pdf")`, `patch("main.add_chunks_to_db")`, `patch("rag_chatbot.translate_to_english")`, etc. No real PDFs, Gemini calls, or persistent DB in tests.
- ChromaDB tests use `chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))` plus a `DeterministicEmbeddingFunction` implementing `__call__`, `embed_query`, `name`, `get_config`, `build_from_config`, `is_legacy`, `default_space`, `supported_spaces`. Reuse this pattern for new vector-store tests.
- API tests use `fastapi.testclient.TestClient`; ASGI middleware is also exercised directly with hand-built scope/receive/send in `test/test_upload.py`.
- Migration tests import `scripts/migrate_document_ids.py` (hence `test/__init__.py` and `scripts/` being importable from the repo root) and verify metadata/embeddings are untouched.

## Conventions / gotchas

- Comments, docstrings, and user-facing strings are Vietnamese; identifiers and code structure are English. Match the surrounding language.
- Use modern type hints (`str | None`, `list[str]`) — Docker image is Python 3.12; local venv is newer. Avoid `typing.Optional`.
- Gemini errors are caught per call (`errors.ServerError` then `errors.APIError`) and converted to Vietnamese user messages; `translate_to_english` falls back to the original question. Keep both per-model in `/compare-models` so one failure doesn't abort the comparison.
- `chunk_text` defaults are `chunk_size=500`, `overlap=50` with `0 <= overlap < chunk_size` validation; a test asserts the defaults stay 500/50.
- Persistent DB path is `chrome_db/` (`DB_PATH` in `vector_store.py`), **not** `chroma_db/`. `.gitignore` excludes both, but `.dockerignore` only excludes `chroma_db/`, so a local `chrome_db/` gets copied into Docker builds.
- The bilingual README documents endpoints without `document_id`; it lags the code, so trust the source/tests over it.
- Free-tier Gemini allows ~20 requests/min for `gemini-2.5-flash`; `/compare-models` uses 2 calls per request.
