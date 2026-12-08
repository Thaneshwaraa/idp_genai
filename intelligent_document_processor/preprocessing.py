import re
import unicodedata

from PIL import Image, ImageFilter, ImageOps


#Image preprocessing (improves OCR accuracy) 
def preprocess_image(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)        # fix phone-photo rotation
    image = image.convert("L")                    # grayscale
    if image.width < 1500:                        # upscale small images
        scale = 1500 / image.width
        image = image.resize((int(image.width * scale), int(image.height * scale)))
    image = ImageOps.autocontrast(image)          # boost contrast
    image = image.filter(ImageFilter.MedianFilter(3))  # remove noise
    image = image.point(lambda p: 255 if p > 150 else 0)  # binarize (black/white)
    return image


#Text preprocessing (cleaner input for the LLM)
def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)               # unify odd unicode chars
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)     # control characters
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)             # join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)                      # collapse spaces/tabs
    text = re.sub(r" *\n *", "\n", text)                     # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)                   # max one blank line
    lines = [ln for ln in text.split("\n") if not re.fullmatch(r"[\W_]{3,}", ln)]  # drop "-----" lines
    return "\n".join(lines).strip()


def chunk_text(text: str, size: int = 8000, overlap: int = 300) -> list[str]:
    """Split long text into overlapping chunks (plain splitting, NOT RAG)."""
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        cut = text.rfind("\n", start, end)                   # prefer to cut at a line break
        if cut > start + size // 2:
            end = cut
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def text_stats(raw: str, cleaned: str) -> dict:
    return {
        "raw_characters": len(raw),
        "clean_characters": len(cleaned),
        "words": len(cleaned.split()),
        "chunks": len(chunk_text(cleaned)),
    }
