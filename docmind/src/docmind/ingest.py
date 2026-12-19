"""Turn uploaded files into plain text."""
import io
import re

MAX_BYTES = 10 * 1024 * 1024
ALLOWED = (".txt", ".md", ".markdown", ".pdf")


class IngestError(ValueError):
    pass


def slugify(name: str) -> str:
    stem = name.rsplit(".", 1)[0]
    return re.sub(r"[^\w\-]+", "-", stem.lower()).strip("-")[:64] or "doc"


def extract_text(filename: str, data: bytes) -> str:
    low = filename.lower()
    if len(data) > MAX_BYTES:
        raise IngestError("file larger than 10 MB")
    if not low.endswith(ALLOWED):
        raise IngestError("unsupported type (use .txt, .md or .pdf)")
    if low.endswith(".pdf"):
        from pypdf import PdfReader
        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception:
            raise IngestError("could not read this PDF")
    else:
        text = data.decode("utf-8", errors="replace")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) < 20:
        raise IngestError("no extractable text (scanned PDF?)")
    return text[:2_000_000]
