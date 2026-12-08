"""Text extraction: turn any uploaded file (PDF / Word / image) into plain text."""
import io

import pypdfium2 as pdfium
import pytesseract
from docx import Document
from PIL import Image
from pypdf import PdfReader

from .preprocessing import preprocess_image

IMAGE_EXT = {"png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"}
MIN_TEXT_PER_PAGE = 20  # less than this -> page is probably scanned


def ocr_image(image: Image.Image) -> str:
    return pytesseract.image_to_string(preprocess_image(image))


def extract_image(data: bytes) -> tuple[str, str]:
    return ocr_image(Image.open(io.BytesIO(data))), "ocr"


def extract_pdf(data: bytes) -> tuple[str, str]:
    reader = PdfReader(io.BytesIO(data))
    pdf = None
    pages, used_ocr = [], False
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if len(text.strip()) < MIN_TEXT_PER_PAGE:            # scanned page
            pdf = pdf or pdfium.PdfDocument(data)
            image = pdf[i].render(scale=300 / 72).to_pil()   # 300 DPI
            text = ocr_image(image)
            used_ocr = True
        pages.append(text)
    return "\n\n".join(pages), ("pdf+ocr" if used_ocr else "pdf_text")


def extract_docx(data: bytes) -> tuple[str, str]:
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:                                  # tables are separate
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts), "docx"


def extract_text(filename: str, data: bytes) -> tuple[str, str]:
    """Returns (raw_text, method_used)."""
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return extract_pdf(data)
    if ext == "docx":
        return extract_docx(data)
    if ext in IMAGE_EXT:
        return extract_image(data)
    raise ValueError(f"Unsupported file type: .{ext} (use PDF, DOCX or an image)")
