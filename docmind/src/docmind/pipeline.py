"""Retrieval pipeline: BM25 + LSA -> Reciprocal Rank Fusion -> lexical reranker."""
import copy
from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .chunking import Chunk
from .dense import LSA
from .text import tokenize

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
DEFAULT_RERANK = (0.6, 0.2, 0.2)  # coverage, bigram, fused-score weights


@dataclass
class Hit:
    chunk: Chunk
    score: float
    coverage: float  # idf-weighted share of query terms present in the chunk (0-1)
    bm25: float = 0.0  # raw BM25 score; absolute scale is comparable across queries
    oov: float = 0.0  # share of query words the corpus has never seen (0-1)


def rrf(rankings: list[np.ndarray], weights: list[float], k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion over score arrays (higher = better)."""
    fused = np.zeros(len(rankings[0]))
    for scores, w in zip(rankings, weights):
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(len(order))
        ranks[order] = np.arange(1, len(order) + 1)
        fused += w / (k + ranks)
    return fused


class Index:
    def __init__(self, chunks: list[Chunk], dim: int = 48, k1: float = 1.5, b: float = 0.75,
                 w_sparse: float = 1.0, w_dense: float = 1.0, rerank: tuple = DEFAULT_RERANK):
        if not chunks:
            raise ValueError("cannot build an index from zero chunks")
        self.chunks = chunks
        self.tokens = [tokenize(c.index_text) for c in chunks]
        self.token_sets = [set(t) for t in self.tokens]
        self.bm25 = BM25(k1, b).fit(self.tokens)
        self.lsa = LSA(dim).fit([c.index_text for c in chunks])
        self.w_sparse, self.w_dense, self.rerank = w_sparse, w_dense, rerank

    def tuned(self, k1=None, b=None, w_sparse=None, w_dense=None, rerank=None) -> "Index":
        """Clone with different hyper-parameters, sharing the expensive structures."""
        c = copy.copy(self)
        c.bm25 = self.bm25.with_params(self.bm25.k1 if k1 is None else k1, self.bm25.b if b is None else b)
        if w_sparse is not None:
            c.w_sparse = w_sparse
        if w_dense is not None:
            c.w_dense = w_dense
        if rerank is not None:
            c.rerank = rerank
        return c

    def params(self) -> dict:
        return {"k1": self.bm25.k1, "b": self.bm25.b, "w_sparse": self.w_sparse,
                "w_dense": self.w_dense, "rerank": list(self.rerank)}

    def _coverage(self, q_terms: list[str], i: int) -> float:
        if not q_terms:
            return 0.0
        idf = self.bm25.idf
        total = sum(idf.get(t, 1.0) for t in q_terms)
        hit = sum(idf.get(t, 1.0) for t in q_terms if t in self.token_sets[i])
        return hit / total

    def _bigram_bonus(self, q_terms: list[str], i: int) -> float:
        qb = set(zip(q_terms, q_terms[1:]))
        if not qb:
            return 0.0
        cb = set(zip(self.tokens[i], self.tokens[i][1:]))
        return len(qb & cb) / len(qb)

    def _score(self, query: str, mode: str, pool: int = 20, dense=None, sparse=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        q_terms = tokenize(query)
        sparse = self.bm25.scores(q_terms) if sparse is None else sparse  # caller may pass cached scores
        dense = self.lsa.scores(query) if dense is None else dense
        if mode == "bm25":
            score = sparse
        elif mode == "dense":
            score = dense
        else:
            score = rrf([sparse, dense], [self.w_sparse, self.w_dense])
            if mode == "hybrid_rerank":
                cand = np.argsort(-score)[:pool]
                top = score[cand].max() or 1.0
                wc, wb, wf = self.rerank
                rer = np.full(len(score), -1.0)
                for i in cand:
                    rer[i] = wc * self._coverage(q_terms, i) + wb * self._bigram_bonus(q_terms, i) + wf * score[i] / top
                score = rer
        return score, sparse, q_terms

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank", pool: int = 20) -> list[Hit]:
        score, sparse, q_terms = self._score(query, mode, pool)
        order = np.argsort(-score, kind="stable")[:k]
        oov = 1 - sum(t in self.bm25.idf for t in q_terms) / len(q_terms) if q_terms else 1.0
        return [Hit(self.chunks[i], float(score[i]), self._coverage(q_terms, i), float(sparse[i]), oov) for i in order]

    def doc_ranking(self, query: str, mode: str, k: int = 10, dense=None, sparse=None) -> list[str]:
        """Unique doc ids in rank order (used by the evaluator)."""
        score, _, _ = self._score(query, mode, dense=dense, sparse=sparse)
        seen: list[str] = []
        for i in np.argsort(-score, kind="stable"):
            d = self.chunks[i].doc_id
            if d not in seen:
                seen.append(d)
            if len(seen) == k:
                break
        return seen
