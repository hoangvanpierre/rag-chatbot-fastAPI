from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from pathlib import Path
import os
import re
import tempfile
import uuid
from pdf_processor import extract_text_from_pdf, chunk_text
from vector_store import add_chunks_to_db, list_documents
from rag_chatbot import LLMAPIError, answer_question, compare_models

app = FastAPI(title = "RAG Chatbot API")
STATIC_DIR = Path(__file__).resolve().parent / "static"

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(LLMAPIError)
async def llm_api_error_handler(request, exc):
    """Không trả chi tiết upstream/API key ra client."""
    return JSONResponse(
        status_code=502,
        content={"detail": "Không thể hoàn tất yêu cầu do lỗi từ dịch vụ AI."},
    )


# --- Upload constraints ---
MAX_FILE_SIZE = 10 * 1024 * 1024            # 10 MB
MAX_REQUEST_BODY_SIZE = 10 * 1024 * 1024    # 10 MB cho toàn bộ HTTP body (gồm multipart overhead)
READ_CHUNK_SIZE = 64 * 1024                 # đọc file theo từng phần 64 KB
PDF_SIGNATURE = b"%PDF-"                    # chữ ký PDF phải nằm trong 1024 byte đầu
SIGNATURE_WINDOW = 1024
TEMP_DIR = "data"                           # nơi đặt file tạm (tên do server sinh ra)


class RequestBodyLimitMiddleware:
    """Chặn request body vượt giới hạn trước khi endpoint xử lý file.

    Chỉ áp dụng cho POST tới đúng path upload. Nếu có Content-Length thì từ
    chối ngay; nếu không (hoặc header không đáng tin) thì đọc body vào file
    tạm có giới hạn bộ nhớ và đếm byte. Chỉ khi body hợp lệ mới gọi app, nên
    handler upload không bao giờ thấy request quá lớn.
    """

    def __init__(self, app, max_body_size: int, path: str = "/upload-pdf"):
        self.app = app
        self.max_body_size = max_body_size
        self.path = path.rstrip("/") or "/"

    async def __call__(self, scope, receive, send):
        if not self._matches(scope):
            await self.app(scope, receive, send)
            return

        declared_length = self._declared_content_length(scope)
        if declared_length is not None and declared_length > self.max_body_size:
            await self._send_413(scope, receive, send)
            return

        # Giữ tối đa 1 MB trong RAM; phần còn lại (tới giới hạn) ghi ra đĩa.
        body_file = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
        try:
            received = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                received += len(chunk)
                if received > self.max_body_size:
                    await self._send_413(scope, receive, send)
                    return
                if chunk:
                    body_file.write(chunk)
                if not message.get("more_body", False):
                    break

            body_file.seek(0)
            replay_finished = False

            async def replay_receive():
                nonlocal replay_finished
                if not replay_finished:
                    chunk = body_file.read(READ_CHUNK_SIZE)
                    if chunk:
                        return {"type": "http.request", "body": chunk, "more_body": True}
                    replay_finished = True
                    return {"type": "http.request", "body": b"", "more_body": False}
                return await receive()

            await self.app(scope, replay_receive, send)
        finally:
            body_file.close()

    def _matches(self, scope) -> bool:
        return (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and (scope.get("path") or "").rstrip("/") == self.path
        )

    @staticmethod
    def _declared_content_length(scope) -> int | None:
        """Trả về Content-Length lớn nhất hợp lệ, hoặc None nếu không có."""
        lengths = []
        for name, value in scope.get("headers", []):
            if name.lower() != b"content-length":
                continue
            try:
                length = int(value)
            except (TypeError, ValueError):
                continue
            if length >= 0:
                lengths.append(length)
        return max(lengths) if lengths else None

    def _body_limit_detail(self) -> str:
        limit_mb = self.max_body_size / (1024 * 1024)
        return f"Request body quá lớn (tối đa {limit_mb:g} MB, gồm multipart overhead)"

    async def _send_413(self, scope, receive, send):
        response = JSONResponse(
            status_code=413,
            content={"detail": self._body_limit_detail()},
        )
        await response(scope, receive, send)


app.add_middleware(
    RequestBodyLimitMiddleware,
    max_body_size=MAX_REQUEST_BODY_SIZE,
    path="/upload-pdf",
)


def sanitize_filename(filename: str | None) -> str:
    """Làm sạch tên file upload để dùng làm metadata (không bao giờ dùng làm đường dẫn).

    - Bỏ mọi thành phần đường dẫn (`/`, `\\`)
    - Chỉ giữ ký tự an toàn, không cho ký tự điều khiển
    """
    if not filename:
        return ""
    # Bỏ mọi phần đường dẫn (platform-independent)
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    # Chỉ giữ ký tự an toàn: chữ, số, dấu chấm, gạch nối, khoảng trắng
    base = re.sub(r"[^\w.\- ]", "_", base)
    # Không cho file ẩn / tên toàn dấu chấm
    base = base.strip(" .")
    return base


class QuestionRequest(BaseModel):
    question: str
    document_name: str | None = None  # Optional - backward-compatible filter
    document_id: str | None = None    # Optional - UUID của document cụ thể

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, value: str | None) -> str | None:
        """Chuẩn hóa UUID và trả 422 nếu client gửi ID không hợp lệ."""
        if value is None:
            return None
        if isinstance(value, uuid.UUID):
            return str(value)
        try:
            return str(uuid.UUID(value))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("document_id phải là UUID hợp lệ") from exc

class AnswerResponse(BaseModel):
    answer: str
    model: str
    response_time_seconds: float
    usage: dict = Field(default_factory=dict)

class CompareModelsResponse(BaseModel):
    question: str
    results: list[dict]

class DocumentSummary(BaseModel):
    document_id: str
    document_name: str
    chunk_count: int

class DocumentsResponse(BaseModel):
    documents: list[DocumentSummary]
    total: int

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    temp_path: str | None = None
    try:
        # 1. Validate tên file + phần mở rộng .pdf (không phân biệt hoa/thường)
        original_name = sanitize_filename(file.filename)
        if not original_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Chỉ nhận file PDF (phần mở rộng .pdf)")

        os.makedirs(TEMP_DIR, exist_ok=True)
        # 2. Tên file trên server do server sinh ra (UUID) — không bao giờ
        #    dùng filename do client gửi để tạo đường dẫn
        temp_path = os.path.join(TEMP_DIR, f"{uuid.uuid4().hex}.pdf")

        # 3. Đọc file theo từng chunk, enforce giới hạn 10 MB
        total_size = 0
        header = b""
        with open(temp_path, "wb") as buffer:
            while True:
                piece = await file.read(READ_CHUNK_SIZE)
                if not piece:
                    break
                if total_size == 0:
                    header = piece
                total_size += len(piece)
                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(status_code=413, detail="File quá lớn (tối đa 10 MB)")
                buffer.write(piece)

        # 4. File rỗng?
        if total_size == 0:
            raise HTTPException(status_code=400, detail="File rỗng, không có nội dung để xử lý")

        # 5. Chữ ký PDF phải nằm trong 1024 byte đầu
        if PDF_SIGNATURE not in header[:SIGNATURE_WINDOW]:
            raise HTTPException(
                status_code=400,
                detail="Nội dung không phải file PDF hợp lệ (không tìm thấy chữ ký %PDF-)",
            )

        # 6. Trích xuất text — phân biệt "PDF không hợp lệ" và "PDF không có text"
        try:
            text = extract_text_from_pdf(temp_path)
        except ValueError as e:
            # pdf_processor: PDF hợp lệ nhưng không có text trích xuất được (cần OCR)
            raise HTTPException(status_code=422, detail=str(e)) from e
        except Exception as e:
            # pypdf không đọc được file (file hỏng, không phải PDF thật, ...)
            raise HTTPException(status_code=400, detail="File PDF không hợp lệ hoặc bị hỏng") from e

        chunks = chunk_text(text)
        if not chunks:
            raise HTTPException(status_code=422, detail="Không tìm thấy text nào để xử lý")

        document_id = str(uuid.uuid4())
        add_chunks_to_db(
            chunks,
            document_name=original_name,
            document_id=document_id,
        )

        return {
            "message": f"Đã xử lý {original_name}, tạo {len(chunks)} chunks",
            "document_name": original_name,  # tên file đã sanitize, dùng làm metadata
            "document_id": document_id,      # UUID4 dùng để retrieve chính xác document này
        }
    finally:
        # 7. Luôn đóng upload và xóa file tạm, kể cả khi xử lý thất bại
        await file.close()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/ask", response_model=AnswerResponse)
async def ask(request: QuestionRequest):
    result = answer_question(
        request.question,
        document_name=request.document_name,
        document_id=request.document_id,
    )
    return AnswerResponse(
        answer=result["answer"],
        model=result.get("model", ""),
        response_time_seconds=result.get("response_time_seconds", 0.0),
        usage=result.get("usage") or {},
    )

@app.post("/compare-models", response_model=CompareModelsResponse)
async def compare(request: QuestionRequest):
    """Compatibility endpoint; currently returns one configured free model."""
    
    results = compare_models(
        request.question,
        document_name=request.document_name,
        document_id=request.document_id,
    )
    
    return CompareModelsResponse(
        question=request.question,
        results=results
    )

@app.get("/documents", response_model=DocumentsResponse)
def get_documents():
    documents = list_documents()
    return DocumentsResponse(documents=documents, total=len(documents))

@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(STATIC_DIR / "index.html")
