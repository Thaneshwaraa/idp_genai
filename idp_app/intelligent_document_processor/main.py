import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from groq import APIError
from pydantic import BaseModel, Field

from .config import MAX_CHARS
from .extractor import extract_text
from .llm import answer_question, extract_info, summarize
from .preprocessing import clean_text, text_stats

app = FastAPI(title="Intelligent Document Processor")

MAX_FILE_MB = 15
DOCS: dict = {}  # doc_id -> {"filename", "method", "text", "stats"} (in-memory)


class QuestionIn(BaseModel):
    question: str = Field(min_length=2)


@app.exception_handler(APIError)
def llm_error(request, exc: APIError):
    """Show why the LLM call failed (bad key, rate limit, ...) instead of a bare 500."""
    return JSONResponse(status_code=502, content={"detail": f"LLM request failed: {exc.message}"})


def _get_doc(doc_id: str) -> dict:
    if doc_id not in DOCS:
        raise HTTPException(404, "Document not found. Upload it first.")
    return DOCS[doc_id]


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_FILE_MB} MB).")
    try:
        raw, method = extract_text(file.filename, data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:                    # damaged file, OCR failure, ...
        raise HTTPException(400, f"Could not read this file: {e}")

    text = clean_text(raw)
    if not text:
        raise HTTPException(422, "No text could be extracted from this file.")

    stats = text_stats(raw, text)
    doc_id = str(uuid.uuid4())
    DOCS[doc_id] = {"filename": file.filename, "method": method, "text": text, "stats": stats}
    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "extraction_method": method,          # docling_pdf / docling_docx / docling_png ...
        "stats": stats,
        "truncated_for_llm": len(text) > MAX_CHARS,
        "preview": text[:300],
    }


@app.get("/documents/{doc_id}/text")
def get_text(doc_id: str):
    doc = _get_doc(doc_id)
    return {"doc_id": doc_id, "text": doc["text"]}


@app.get("/documents/{doc_id}/summary")
def get_summary(doc_id: str):
    doc = _get_doc(doc_id)
    return {"doc_id": doc_id, "summary": summarize(doc["text"])}


@app.get("/documents/{doc_id}/extract")
def get_extract(doc_id: str):
    doc = _get_doc(doc_id)
    return {"doc_id": doc_id, "information": extract_info(doc["text"])}


@app.post("/documents/{doc_id}/ask")
def ask(doc_id: str, body: QuestionIn):
    doc = _get_doc(doc_id)
    return {"doc_id": doc_id, "question": body.question,
            "answer": answer_question(doc["text"], body.question)}


@app.post("/process")
async def process(file: UploadFile = File(...)):
    """One call: upload + summary + structured extraction."""
    result = await upload(file)
    text = DOCS[result["doc_id"]]["text"]
    result["summary"] = summarize(text)
    result["information"] = extract_info(text)
    return result
