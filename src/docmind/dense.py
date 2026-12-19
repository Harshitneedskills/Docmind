"""Latent semantic retriever: TF-IDF (1-2 grams) -> truncated SVD -> cosine.

Captures synonymy/co-occurrence that BM25 misses, with zero model downloads.
The `scores` interface is identical to a neural encoder, so swapping in
sentence-transformers is a one-class change.
"""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .text import tokenize


class LSA:
    def __init__(self, dim: int = 48):
        self.dim = dim

    def fit(self, texts: list[str]) -> "LSA":
        self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                     ngram_range=(1, 2), sublinear_tf=True)
        X = self.tfidf.fit_transform(texts)
        self.n_docs = X.shape[0]
        n = min(self.dim, X.shape[0] - 1, X.shape[1] - 1)
        if n < 2:  # too small for latent semantics; BM25 carries retrieval
            self.svd = None
            return self
        self.svd = TruncatedSVD(n_components=n, random_state=0)
        self.Z = normalize(self.svd.fit_transform(X))
        return self

    def scores(self, query: str) -> np.ndarray:
        if self.svd is None:
            return np.zeros(self.n_docs)
        q = normalize(self.svd.transform(self.tfidf.transform([query])))
        return self.Z @ q[0]
