"""From-scratch Okapi BM25 over an inverted index (vectorised with numpy)."""
import copy
import math
from collections import Counter

import numpy as np


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: list[list[str]]) -> "BM25":
        self.n = len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.dl.mean()) if self.n else 0.0
        post: dict[str, tuple[list[int], list[int]]] = {}
        for i, d in enumerate(docs):
            for t, f in Counter(d).items():
                ids, tfs = post.setdefault(t, ([], []))
                ids.append(i)
                tfs.append(f)
        self.post = {t: (np.array(i, dtype=np.int64), np.array(f, dtype=float)) for t, (i, f) in post.items()}
        self.idf = {t: math.log(1 + (self.n - len(i) + 0.5) / (len(i) + 0.5)) for t, (i, _) in self.post.items()}
        return self

    def with_params(self, k1: float, b: float) -> "BM25":
        """Cheap clone sharing the inverted index (used by the tuner)."""
        c = copy.copy(self)
        c.k1, c.b = k1, b
        return c

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(self.n)
        for t in set(query):
            entry = self.post.get(t)
            if entry is None:
                continue
            ids, tf = entry
            norm = self.k1 * (1 - self.b + self.b * self.dl[ids] / self.avgdl)
            out[ids] += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
        return out
