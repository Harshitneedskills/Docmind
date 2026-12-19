"""Sentence-window chunking with overlap so answers spanning a boundary survive."""
from dataclasses import dataclass

from .text import split_sentences


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str

    @property
    def index_text(self) -> str:
        # Title is prepended so topical queries match even if the body never repeats it.
        return f"{self.title}. {self.text}"


def chunk_document(doc_id: str, title: str, text: str, max_words: int = 55, overlap: int = 1) -> list[Chunk]:
    sentences = []
    for s in split_sentences(text):
        w = s.split()
        sentences += [" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words)] if len(w) > max_words else [s]
    chunks, buf, words = [], [], 0
    for sent in sentences:
        n = len(sent.split())
        if buf and words + n > max_words:
            chunks.append(buf)
            buf = buf[-overlap:] if overlap else []
            words = sum(len(s.split()) for s in buf)
        buf.append(sent)
        words += n
    if buf and (not chunks or buf != chunks[-1][-len(buf):]):
        chunks.append(buf)
    return [Chunk(f"{doc_id}#{i}", doc_id, title, " ".join(c)) for i, c in enumerate(chunks)]
