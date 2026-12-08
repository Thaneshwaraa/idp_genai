
#Docling replaces the old pypdf + pypdfium2 + Tesseract code:
import io

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter

IMAGE_EXT = {"png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"}

# Building the converter loads models, so do it once and reuse it.
converter = DocumentConverter(
    allowed_formats=[InputFormat.PDF, InputFormat.DOCX, InputFormat.IMAGE]
)


def extract_text(filename: str, data: bytes) -> tuple[str, str]:
    """Returns (text_as_markdown, method_used)."""
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext not in {"pdf", "docx"} | IMAGE_EXT:
        raise ValueError(f"Unsupported file type: .{ext} (use PDF, DOCX or an image)")

    # Docling reads from a stream, so the upload never touches the disk.
    stream = DocumentStream(name=filename, stream=io.BytesIO(data))
    result = converter.convert(stream)
    text = result.document.export_to_markdown()
    return text, f"docling_{ext}"
