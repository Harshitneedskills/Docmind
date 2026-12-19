"""Load documents written as `# doc_id | Title` sections inside markdown files."""
import re
from pathlib import Path

from .chunking import Chunk, chunk_document

_HEADER = re.compile(r"^#\s*([\w\-]+)\s*\|\s*(.+)$", re.M)


def parse_markdown(text: str) -> list[tuple[str, str, str]]:
    heads = list(_HEADER.finditer(text))
    docs = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        docs.append((m.group(1), m.group(2).strip(), " ".join(text[m.end():end].split())))
    return docs


def load_chunks(path: str | Path) -> list[Chunk]:
    path = Path(path)
    files = sorted(path.glob("*.md")) if path.is_dir() else [path]
    chunks: list[Chunk] = []
    for f in files:
        for doc_id, title, body in parse_markdown(f.read_text(encoding="utf-8")):
            chunks.extend(chunk_document(doc_id, title, body))
    return chunks
