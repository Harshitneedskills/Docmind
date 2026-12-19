"""Grounded answer generation with citations and abstention.

Default generator is extractive (deterministic, zero hallucination, no API key).
Set ANTHROPIC_API_KEY to let an LLM write the answer from the same retrieved
context; any failure falls back to the extractive answer.
"""
import os

from . import llm
from .pipeline import Hit
from .text import split_sentences, tokenize

import math

CAL_CHUNKS = 41  # corpus size the lexical score was calibrated at
ABSTAIN_MIN = float(os.getenv("DOCMIND_ABSTAIN_BELOW", "0.12"))


def support_score(hits: list[Hit], n_chunks: int | None = None) -> float:
    """How well the corpus supports the question: best BM25 score normalised by ln(1+N) (idf grows with corpus
    size) minus the share of query words the corpus has never seen. Tuned on the 41-chunk sample notes
    (54 longer questions) and checked on 39 separate short questions: kept 19/19 answerable, refused 15/20
    off-topic. A heuristic: expect to adjust DOCMIND_ABSTAIN_BELOW for very different corpora."""
    if not hits:
        return -1.0
    return max(h.bm25 for h in hits) / math.log(1 + (n_chunks or CAL_CHUNKS)) - hits[0].oov


NO_ANSWER = "I couldn't find this in the knowledge base."


def _extractive(question: str, hits: list[Hit], n_sent: int = 2) -> tuple[str, list[int]]:
    q = set(tokenize(question))
    scored = []
    for ci, h in enumerate(hits[:3]):
        for si, s in enumerate(split_sentences(h.chunk.text)):
            overlap = len(q & set(tokenize(s)))
            scored.append((overlap, -ci, -si, ci, s))
    scored.sort(reverse=True)
    picked = sorted(scored[:n_sent], key=lambda x: (x[3], -x[2]))
    cites = sorted({p[3] for p in picked})
    return " ".join(f"{p[4]} [{p[3] + 1}]" for p in picked), cites


def _llm(question: str, hits: list[Hit]) -> str | None:
    ctx = "\n".join(f"[{i + 1}] {h.chunk.text}" for i, h in enumerate(hits[:4]))
    return llm.complete("Answer ONLY from the numbered context. Cite sources like [1]. "
                        "If the context is insufficient, say you don't know.",
                        f"Context:\n{ctx}\n\nQuestion: {question}", max_tokens=400)


def answer(question: str, hits: list[Hit], n_chunks: int | None = None) -> dict:
    support = support_score(hits, n_chunks)
    if support < ABSTAIN_MIN:
        return {"answer": NO_ANSWER, "abstained": True, "support": round(support, 2), "sources": []}
    text, cites = _extractive(question, hits)
    llm_text = _llm(question, hits)
    sources = [{"n": i + 1, "doc_id": hits[i].chunk.doc_id, "title": hits[i].chunk.title,
                "chunk_id": hits[i].chunk.id} for i in (cites if not llm_text else range(min(4, len(hits))))]
    return {"answer": llm_text or text, "abstained": False, "support": round(support, 2),
            "generator": "llm" if llm_text else "extractive", "sources": sources}
