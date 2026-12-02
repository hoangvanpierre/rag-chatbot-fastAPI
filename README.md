# RAG Chatbot with FastAPI

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about uploaded PDF documents. It combines a FastAPI backend, a local ChromaDB vector store, OpenRouter for answer generation, and a vanilla HTML/CSS/JavaScript chat interface.

This is a locally run portfolio project. It is not a production deployment and does not claim guaranteed or unlimited access to free models.

🇻🇳 [Đọc bằng Tiếng Việt](#rag-chatbot-với-fastapi)

## Features

- **PDF upload with validation** — accepts `.pdf` files, checks the `%PDF-` signature, rejects empty files, enforces a 10 MB request/file limit, streams the upload to a server-generated temporary path, and removes the temporary file afterwards.
- **PDF text extraction and chunking** — extracts text with pypdf and splits it into overlapping chunks for retrieval.
- **Unique document identity** — every successful upload creates a UUID4 `document_id`. Chunks are stored with `document_id`, `document_name`, and `chunk_index` metadata.
- **Document library** — lists stored documents through `GET /documents`, including names and chunk counts, and allows the UI to select one document.
- **Document-isolated retrieval** — retrieval can be filtered by `document_id`; `document_name` remains a backward-compatible fallback. Without either filter, all documents are searched.
- **Grounded question answering** — the prompt instructs the model to answer from retrieved context and say when the information is not present.
- **Response metadata** — `/ask` returns the answer, the actual model selected by OpenRouter, latency, and token usage when provided by the provider.
- **Optional query translation** — disabled by default. When enabled, non-ASCII questions are translated to English before embedding retrieval; this adds one extra OpenRouter request and additional quota/latency.
- **Error handling** — failed or unusable LLM responses are returned as a generic HTTP 502 from the API rather than exposed as successful answers or raw upstream details.
- **Session-only browser history** — the chat UI keeps messages in browser memory only. Each question is retrieved independently; there is no conversational memory.
- **Dockerized local setup** — Docker Compose runs the API and UI together with isolated local data directories.

## Architecture

```
Browser chat UI (vanilla HTML/CSS/JavaScript)
    │
    │ POST /ask { question, document_id? }
    ▼
FastAPI /ask
    │
    ▼
ChromaDB similarity search
(filtered by document_id when provided)
    │
    ▼
RAG prompt: retrieved chunks + original question
    │
    ▼
OpenRouter Chat Completions API
(configured free router or explicit :free model)
    │
    ▼
Answer + actual model + latency + usage
    │
    ▼
Browser UI
```

PDF ingestion flow:

```
PDF Upload
    │
    ▼
FastAPI validation (extension, size, empty file, %PDF- signature)
    │
    ▼
pypdf text extraction
    │
    ▼
Overlapping chunking
    │
    ▼
ChromaDB storage with document_id, document_name, chunk_index
```

`openrouter/free` is a router: it may select different underlying models for different requests. The API returns the actual `model` reported by OpenRouter, and the UI displays that value. The configured `OPENROUTER_MODEL` only allows `openrouter/free` or an explicit model ID ending in `:free`.

The current implementation runs locally through Docker Compose and stores data in local directories. A Cloudflare deployment is not implemented.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| LLM provider | OpenRouter Chat Completions API |
| Vector database | ChromaDB (local, persistent) |
| PDF parsing | pypdf |
| API framework | FastAPI |
| Web server | Uvicorn |
| Frontend | Vanilla HTML, CSS, JavaScript |
| Containerization | Docker and Docker Compose |
| Configuration | python-dotenv and environment variables |

## Local Setup

### Prerequisites

- Python 3.12 for local development
- Docker Desktop for the Docker Compose workflow
- An OpenRouter API key from [OpenRouter](https://openrouter.ai/keys)

### 1. Clone the repository

```powershell
git clone https://github.com/hoangvanpierre/rag-chatbot-fastAPI.git
cd rag-chatbot-fastAPI
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If you use another shell, activate the same virtual environment with its platform-specific command.

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Create `.env` from the example

```powershell
Copy-Item .env.example .env
```

Open `.env` and set your OpenRouter configuration. Never commit `.env`.

### 5. Configure OpenRouter

At minimum:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openrouter/free
```

`OPENROUTER_MODEL` must be either `openrouter/free` or an explicit model ID ending in `:free`.

### 6. Start with Docker Compose

```powershell
docker compose up --build -d
```

Access:

- Chat UI: [http://localhost:8001/](http://localhost:8001/)
- API documentation: [http://localhost:8001/docs](http://localhost:8001/docs)
- Document list: [http://localhost:8001/documents](http://localhost:8001/documents)

The Compose file keeps the container's `/app/chrome_db` and `/app/data` mapped to the repository's isolated Docker test data directories. The original local `chrome_db` directory is not mounted into Docker.

Stop the container without deleting its data:

```powershell
docker compose down
```

Do not use `docker compose down -v` unless you intentionally want to remove the isolated data volumes.

### Local development without Docker

From the repository root:

```powershell
python -m uvicorn main:app --reload
```

Then open `http://127.0.0.1:8000/`. This local process uses the configured local ChromaDB path and is separate from the Docker Compose data directories.

## Environment Variables

Values below match `.env.example` and the current application defaults.

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | Required; no default | Server-side OpenRouter API key |
| `OPENROUTER_MODEL` | `openrouter/free` | Free router or an explicit model ID ending in `:free` |
| `OPENROUTER_MAX_TOKENS` | `768` | Maximum completion tokens requested from OpenRouter |
| `OPENROUTER_TIMEOUT_SECONDS` | `90` | Per-request timeout for OpenRouter |
| `ENABLE_QUERY_TRANSLATION` | `false` | Enables an additional translation request for non-ASCII questions |

When `ENABLE_QUERY_TRANSLATION=true`, each non-ASCII question can make two OpenRouter calls: one for translation and one for the final answer. This increases latency and consumes additional quota.

Secrets belong only in the server-side `.env` file. `.env` is ignored by Git and must not be committed.

## API Endpoints

### `POST /upload-pdf`

Uploads and indexes one PDF as a new document.

```bash
curl -X POST "http://localhost:8001/upload-pdf" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_document.pdf;type=application/pdf"
```

Validation:
- Required `.pdf` extension
- Maximum 10 MB body/file size, including multipart overhead
- Non-empty file
- `%PDF-` signature within the first 1024 bytes
- Extractable text (scanned PDFs may require OCR)

Response:

```json
{
  "message": "Đã xử lý your_document.pdf, tạo 58 chunks",
  "document_name": "your_document.pdf",
  "document_id": "e7e2c0a0-5f99-4f72-9a5a-2d2a7c3e1b44"
}
```

### `GET /documents`

Lists indexed documents and their chunk counts.

```bash
curl "http://localhost:8001/documents"
```

Response:

```json
{
  "documents": [
    {
      "document_id": "e7e2c0a0-5f99-4f72-9a5a-2d2a7c3e1b44",
      "document_name": "your_document.pdf",
      "chunk_count": 58
    }
  ],
  "total": 1
}
```

Records without a `document_id` (legacy chunks from before the identity migration) are not listed.

### `POST /ask`

Answers a question using retrieved context. `document_id` is the recommended document filter; `document_name` remains supported as a backward-compatible fallback. If both are supplied, `document_id` takes precedence.

```bash
curl -X POST "http://localhost:8001/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the role of mathematics in AI?",
    "document_id": "e7e2c0a0-5f99-4f72-9a5a-2d2a7c3e1b44"
  }'
```

Invalid UUID values are rejected with HTTP 422.

Response:

```json
{
  "answer": "Mathematics provides tools to understand and improve AI systems...",
  "model": "some-provider/model:free",
  "response_time_seconds": 1.42,
  "usage": {
    "prompt_tokens": 812,
    "completion_tokens": 96,
    "total_tokens": 908
  }
}
```

The actual `model` is the value returned by OpenRouter and may differ from request to request when using `openrouter/free`.

### `POST /compare-models`

Compatibility endpoint. It currently runs the configured free model once and returns one result; it is not a true multi-model comparison yet.

```bash
curl -X POST "http://localhost:8001/compare-models" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the role of mathematics in AI?",
    "document_id": "e7e2c0a0-5f99-4f72-9a5a-2d2a7c3e1b44"
  }'
```

Response shape:

```json
{
  "question": "What is the role of mathematics in AI?",
  "results": [
    {
      "answer": "Mathematics provides tools to understand and improve AI systems...",
      "model": "some-provider/model:free",
      "finish_reason": "stop",
      "usage": {
        "prompt_tokens": 812,
        "completion_tokens": 96,
        "total_tokens": 908
      },
      "response_time_seconds": 1.42
    }
  ]
}
```

### `GET /docs`

FastAPI provides interactive OpenAPI documentation at:

```text
http://localhost:8001/docs
```

### `GET /`

Serves the browser chat interface. It is an HTML application, not a JSON API endpoint.

## Key Engineering Decisions

- **Chunking with overlap** — overlapping windows preserve text near chunk boundaries. Current defaults are `chunk_size=500` and `overlap=50`.
- **Stable document identity** — each upload gets a new UUID4 `document_id`, so uploading the same filename twice creates independent documents. Chunk IDs are based on `document_id` and `chunk_index`, never the filename alone.
- **Metadata-scoped retrieval** — chunks store `document_id`, `document_name`, and `chunk_index`. Filter precedence is `document_id` → `document_name` → all documents.
- **Grounded prompt** — the model is explicitly told to answer from retrieved context and to state when the answer is not found.
- **Free-model guard** — only the free router or explicit `:free` model IDs are accepted. The client never retries automatically and does not silently fall back to a paid model.
- **Provider metadata** — the actual model, finish reason, token usage, and response time are extracted; `/ask` exposes the model, latency, and usage fields required by the UI.
- **Optional translation** — translation is disabled by default to avoid an unnecessary second LLM call. Queries can still retrieve directly; enabling translation is a deliberate quality/quota trade-off.
- **Safe API errors** — upstream LLM failures become a generic HTTP 502. API keys and raw upstream error bodies are not returned to the browser.
- **Upload hardening** — the server generates temporary filenames, limits the entire request body, validates PDF content, and cleans up temporary files on success and failure.
- **Isolated Docker data** — Docker Compose uses separate local data directories instead of mounting the original ChromaDB directory.

## Deployment Scope

The current app runs locally through Uvicorn or Docker Compose, with local ChromaDB persistence. There is no Cloudflare Worker, Pages, hosted vector database, authentication layer, or other production deployment implemented. Cloudflare or another hosted deployment would be a future enhancement, not a current feature.

## Known Limitations

- **Free-model availability and rate limits** — `openrouter/free` and free model IDs depend on OpenRouter availability and rate limits. Failures such as 429 or 5xx responses become HTTP 502 and are not automatically retried.
- **No guaranteed free/unlimited access** — free routing does not guarantee a particular model, throughput, or cost-free availability.
- **Translation is opt-in** — when disabled, Vietnamese questions are used directly for English-centric embedding retrieval. When enabled, translation adds one request and extra quota/latency.
- **English-centric embeddings** — ChromaDB's default local embedding model is primarily English-oriented, so non-English retrieval can be less consistent even when translation is enabled.
- **No conversational memory** — each question is retrieved and answered independently. The browser keeps messages only for display in the current tab.
- **Single-model comparison endpoint** — `/compare-models` returns one configured free-model result and should not be presented as a genuine multi-model benchmark yet.
- **Legacy data** — chunks without `document_id` are skipped by `/documents` and cannot be targeted by the identity filter until migrated with the repository's migration script.

## Possible Improvements

- Support additional file types such as DOCX, TXT, and scanned images via OCR.
- Add streaming responses for lower perceived latency.
- Add multi-turn conversation context while keeping retrieval explicit.
- Add a real multi-model comparison flow.
- Use a hosted multilingual embedding model for better retrieval quality.
- Add authentication, per-user document isolation, and deployment-level rate limits.
- Evaluate a future hosted deployment; this is not currently implemented.

---

# RAG Chatbot với FastAPI

Một chatbot RAG trả lời câu hỏi dựa trên nội dung file PDF được upload. Project kết hợp backend FastAPI, vector store ChromaDB cục bộ, OpenRouter để sinh câu trả lời và giao diện chat HTML/CSS/JavaScript thuần.

Đây là project portfolio chạy cục bộ, không phải hệ thống production và không cam kết luôn có model miễn phí hoặc unlimited.

🇬🇧 [Read in English](#rag-chatbot-with-fastapi)

## Tính năng

- **Upload PDF có kiểm tra** — chỉ nhận file `.pdf`, kiểm tra chữ ký `%PDF-`, từ chối file rỗng, giới hạn request/file 10 MB, dùng đường dẫn tạm do server sinh ra và xóa file tạm sau khi xử lý.
- **Trích xuất và chunk PDF** — dùng pypdf để lấy text và chia thành các chunk chồng lấp.
- **Document ID duy nhất** — mỗi lần upload thành công tạo UUID4 `document_id`; metadata của chunk gồm `document_id`, `document_name`, `chunk_index`.
- **Danh sách tài liệu** — `GET /documents` trả về tên và số chunk; giao diện cho phép chọn một tài liệu.
- **Retrieval theo tài liệu** — lọc theo `document_id`; `document_name` được giữ làm fallback tương thích ngược. Không truyền filter nào thì tìm trong tất cả tài liệu.
- **Trả lời có grounding** — prompt yêu cầu model trả lời dựa trên context và nói rõ khi không tìm thấy thông tin.
- **Metadata phản hồi** — `/ask` trả về câu trả lời, model thực tế do OpenRouter chọn, thời gian phản hồi và token usage nếu provider cung cấp.
- **Dịch câu hỏi tùy chọn** — mặc định tắt. Khi bật, câu hỏi không phải ASCII được dịch sang tiếng Anh trước khi retrieval, làm tăng thêm một request OpenRouter và tiêu tốn thêm quota.
- **Xử lý lỗi** — lỗi LLM không được trả về như câu trả lời thành công; API trả HTTP 502 chung và không lộ chi tiết upstream hoặc API key.
- **Lịch sử chat chỉ trong phiên** — UI chỉ giữ tin nhắn trong bộ nhớ trình duyệt. Mỗi câu hỏi được retrieval độc lập, không có conversational memory.
- **Docker Compose cục bộ** — chạy API và UI cùng với các thư mục dữ liệu Docker riêng.

## Kiến trúc

```
Giao diện chat (HTML/CSS/JavaScript thuần)
    │
    │ POST /ask { question, document_id? }
    ▼
FastAPI /ask
    │
    ▼
Tìm kiếm tương đồng ChromaDB
(lọc theo document_id nếu có)
    │
    ▼
Prompt RAG: chunk liên quan + câu hỏi gốc
    │
    ▼
OpenRouter Chat Completions API
(free router hoặc model ID :free do cấu hình)
    │
    ▼
Câu trả lời + model thực tế + latency + usage
    │
    ▼
Giao diện trình duyệt
```

Luồng ingest PDF:

```
Upload PDF
    │
    ▼
FastAPI kiểm tra (extension, size, file rỗng, chữ ký %PDF-)
    │
    ▼
pypdf trích xuất text
    │
    ▼
Chunking có overlap
    │
    ▼
Lưu ChromaDB với document_id, document_name, chunk_index
```

`openrouter/free` là router: model thực tế có thể thay đổi giữa các request. API trả về `model` thực tế do OpenRouter báo lại và UI hiển thị giá trị đó. `OPENROUTER_MODEL` chỉ cho phép `openrouter/free` hoặc model ID kết thúc bằng `:free`.

Ứng dụng hiện chạy cục bộ qua Docker Compose và lưu dữ liệu trong các thư mục local. Chưa có deployment Cloudflare.

## Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Ngôn ngữ | Python 3.12 |
| LLM provider | OpenRouter Chat Completions API |
| Vector database | ChromaDB (local, persistent) |
| Đọc PDF | pypdf |
| API framework | FastAPI |
| Web server | Uvicorn |
| Frontend | HTML, CSS, JavaScript thuần |
| Đóng gói | Docker và Docker Compose |
| Cấu hình | python-dotenv và environment variables |

## Cài đặt cục bộ

### Yêu cầu

- Python 3.12 nếu chạy trực tiếp
- Docker Desktop nếu dùng Docker Compose
- OpenRouter API key từ [OpenRouter](https://openrouter.ai/keys)

### 1. Clone repository

```powershell
git clone https://github.com/hoangvanpierre/rag-chatbot-fastAPI.git
cd rag-chatbot-fastAPI
```

### 2. Tạo và kích hoạt virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Cài dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Tạo `.env` từ file mẫu

```powershell
Copy-Item .env.example .env
```

Mở `.env` và điền cấu hình OpenRouter. Không commit `.env`.

### 5. Cấu hình OpenRouter

Tối thiểu:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openrouter/free
```

`OPENROUTER_MODEL` phải là `openrouter/free` hoặc model ID kết thúc bằng `:free`.

### 6. Chạy bằng Docker Compose

```powershell
docker compose up --build -d
```

Truy cập:

- Chat UI: [http://localhost:8001/](http://localhost:8001/)
- API docs: [http://localhost:8001/docs](http://localhost:8001/docs)
- Danh sách tài liệu: [http://localhost:8001/documents](http://localhost:8001/documents)

Compose mount `/app/chrome_db` và `/app/data` vào các thư mục dữ liệu Docker test riêng trong repository. Thư mục `chrome_db` gốc trên máy không được mount vào container.

Dừng container mà không xóa dữ liệu:

```powershell
docker compose down
```

Không dùng `docker compose down -v` trừ khi thực sự muốn xóa dữ liệu Docker test.

### Chạy local không dùng Docker

Từ thư mục repository:

```powershell
python -m uvicorn main:app --reload
```

Mở `http://127.0.0.1:8000/`. Process local dùng ChromaDB local và tách biệt với dữ liệu Docker Compose.

## Environment Variables

| Biến | Mặc định | Mục đích |
|---|---|---|
| `OPENROUTER_API_KEY` | Bắt buộc, không có default | API key OpenRouter, chỉ lưu server-side |
| `OPENROUTER_MODEL` | `openrouter/free` | Free router hoặc model ID kết thúc bằng `:free` |
| `OPENROUTER_MAX_TOKENS` | `768` | Số token completion tối đa |
| `OPENROUTER_TIMEOUT_SECONDS` | `90` | Timeout mỗi request OpenRouter |
| `ENABLE_QUERY_TRANSLATION` | `false` | Bật request dịch bổ sung cho câu hỏi không phải ASCII |

Khi `ENABLE_QUERY_TRANSLATION=true`, mỗi câu hỏi không phải ASCII có thể tạo hai request OpenRouter: một để dịch và một để trả lời. Điều này làm tăng latency và tiêu tốn thêm quota.

Không commit `.env`; file này đã được Git ignore.

## API Endpoints

### `POST /upload-pdf`

Upload và index một PDF thành document mới.

```bash
curl -X POST "http://localhost:8001/upload-pdf" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_document.pdf;type=application/pdf"
```

Kiểm tra:
- Phần mở rộng `.pdf`
- Request/file tối đa 10 MB, bao gồm multipart overhead
- File không rỗng
- Chữ ký `%PDF-` trong 1024 byte đầu
- Có text trích xuất được; PDF scanned có thể cần OCR

Response:

```json
{
  "message": "Đã xử lý your_document.pdf, tạo 58 chunks",
  "document_name": "your_document.pdf",
  "document_id": "e7e2c0a0-5f99-4f72-9a5a-2d2a7c3e1b44"
}
```

### `GET /documents`

Liệt kê tài liệu và số chunk.

```bash
curl "http://localhost:8001/documents"
```

Response:

```json
{
  "documents": [
    {
      "document_id": "e7e2c0a0-5f99-4f72-9a5a-2d2a7c3e1b44",
      "document_name": "your_document.pdf",
      "chunk_count": 58
    }
  ],
  "total": 1
}
```

Các chunk legacy không có `document_id` sẽ không xuất hiện cho đến khi được migrate bằng script migration của repository.

### `POST /ask`

Trả lời câu hỏi dựa trên context. Nên dùng `document_id`; `document_name` vẫn được hỗ trợ làm fallback. Nếu truyền cả hai, `document_id` được ưu tiên.

```bash
curl -X POST "http://localhost:8001/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Toán học đóng vai trò gì trong AI?",
    "document_id": "e7e2c0a0-5f99-4f72-9a5a-2d2a7c3e1b44"
  }'
```

UUID không hợp lệ trả HTTP 422.

Response:

```json
{
  "answer": "Toán học cung cấp các công cụ để hiểu và cải thiện hệ thống AI...",
  "model": "some-provider/model:free",
  "response_time_seconds": 1.42,
  "usage": {
    "prompt_tokens": 812,
    "completion_tokens": 96,
    "total_tokens": 908
  }
}
```

`model` là model thực tế OpenRouter trả về và có thể khác nhau giữa các request khi dùng `openrouter/free`.

### `POST /compare-models`

Endpoint tương thích; hiện chạy một lần với model free đã cấu hình và trả về một kết quả, chưa phải so sánh nhiều model thực sự.

```bash
curl -X POST "http://localhost:8001/compare-models" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Toán học đóng vai trò gì trong AI?",
    "document_id": "e7e2c0a0-5f99-4f72-9a5a-2d2a7c3e1b44"
  }'
```

Response:

```json
{
  "question": "Toán học đóng vai trò gì trong AI?",
  "results": [
    {
      "answer": "Toán học cung cấp các công cụ để hiểu và cải thiện hệ thống AI...",
      "model": "some-provider/model:free",
      "finish_reason": "stop",
      "usage": {
        "prompt_tokens": 812,
        "completion_tokens": 96,
        "total_tokens": 908
      },
      "response_time_seconds": 1.42
    }
  ]
}
```

### `GET /docs`

Tài liệu OpenAPI tương tác:

```text
http://localhost:8001/docs
```

### `GET /`

Trả về giao diện chat HTML, không phải JSON API.

## Các quyết định kỹ thuật đáng chú ý

- **Chunking có overlap** — cửa sổ chồng lấp giúp không mất text ở ranh giới chunk. Mặc định hiện tại là `chunk_size=500`, `overlap=50`.
- **Document identity ổn định** — mỗi upload tạo UUID4 `document_id`; upload cùng tên file vẫn tạo document độc lập. Chunk ID dựa trên `document_id` và `chunk_index`, không chỉ dựa trên filename.
- **Retrieval theo metadata** — chunk lưu `document_id`, `document_name`, `chunk_index`. Thứ tự ưu tiên filter là `document_id` → `document_name` → tất cả tài liệu.
- **Prompt grounding** — model được yêu cầu trả lời từ context và nói rõ khi không tìm thấy.
- **Chỉ dùng model free** — chỉ chấp nhận free router hoặc model ID kết thúc bằng `:free`; không tự retry và không tự fallback sang model trả phí.
- **Metadata từ provider** — model thực tế, finish reason, usage và thời gian phản hồi được trích xuất; `/ask` trả các field cần cho UI.
- **Dịch tùy chọn** — mặc định tắt để tránh request LLM thừa. Bật translation là lựa chọn có chủ đích cho chất lượng retrieval, đổi lại quota và latency.
- **Lỗi API an toàn** — lỗi upstream trả HTTP 502 chung; không trả API key hay body lỗi thô cho browser.
- **Upload hardening** — server tự sinh tên file tạm, giới hạn toàn bộ request body, kiểm tra PDF và cleanup file tạm.
- **Dữ liệu Docker tách biệt** — Docker Compose dùng các thư mục dữ liệu local riêng, không mount ChromaDB gốc.

## Phạm vi triển khai

Ứng dụng hiện chạy cục bộ bằng Uvicorn hoặc Docker Compose với ChromaDB lưu local. Chưa có Cloudflare Worker, Pages, hosted vector database, authentication hoặc deployment production nào được triển khai. Cloudflare hoặc hosted deployment chỉ là hướng phát triển tương lai.

## Hạn chế đã biết

- **Khả dụng và rate limit của free model** — `openrouter/free` và các model `:free` phụ thuộc OpenRouter. Lỗi 429/5xx được trả thành HTTP 502 và không tự retry.
- **Không đảm bảo miễn phí/unlimited** — free router không đảm bảo một model cố định, throughput hay chi phí.
- **Translation là opt-in** — khi tắt, câu hỏi tiếng Việt được dùng trực tiếp cho embedding thiên tiếng Anh. Khi bật, có thêm request và quota/latency.
- **Embedding thiên tiếng Anh** — embedding model local mặc định của ChromaDB thiên về tiếng Anh; retrieval đa ngôn ngữ có thể không ổn định bằng tiếng Anh.
- **Không có conversational memory** — mỗi câu hỏi được retrieval độc lập; UI chỉ giữ tin nhắn trong tab hiện tại.
- **`/compare-models` hiện chỉ có một kết quả** — chưa phải benchmark nhiều model thực sự.
- **Dữ liệu legacy** — chunk không có `document_id` bị bỏ qua bởi `/documents` và không thể filter theo identity cho đến khi migrate bằng script trong repository.

## Hướng cải thiện tiếp theo

- Hỗ trợ thêm DOCX, TXT và ảnh scanned qua OCR.
- Streaming response để giảm độ trễ cảm nhận.
- Bổ sung multi-turn context trong khi vẫn giữ retrieval tường minh.
- Xây dựng so sánh nhiều model thực sự.
- Dùng embedding model hosted đa ngôn ngữ tốt hơn.
- Bổ sung authentication, cô lập tài liệu theo user và rate limit ở deployment.
- Đánh giá hosted deployment trong tương lai; hiện chưa triển khai.
