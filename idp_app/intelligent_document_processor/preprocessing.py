"""Text preprocessing: clean text before the LLM, and split long text.
(Image preprocessing is gone: Docling handles OCR itself.)"""
import re
import unicodedata


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)               # unify odd unicode chars
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)     # control characters
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)             # join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)                      # collapse spaces/tabs
    text = re.sub(r" *\n *", "\n", text)                     # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)                   # max one blank line
    # drop "-----" lines, but keep Markdown table separators like "|---|---|"
    lines = [ln for ln in text.split("\n")
             if not (re.fullmatch(r"[\W_]{3,}", ln) and "|" not in ln)]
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
