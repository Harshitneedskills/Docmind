"""RAG Lab: generate an evaluation set from your own corpus, auto-tune retrieval, explain failures."""
import itertools
import math
import random

import numpy as np

from . import llm
from .pipeline import MODES, DEFAULT_RERANK, Index
from .text import tokenize

GRID = {"k1": [0.9, 1.2, 1.5, 2.0], "b": [0.4, 0.75, 0.9], "w_dense": [0.5, 1.0, 2.0],
        "rerank": [DEFAULT_RERANK, (0.3, 0.2, 0.5), (0.8, 0.1, 0.1)]}


def make_eval_set(index: Index, n: int = 60, seed: int = 0) -> dict:
    """One query per sampled passage; gold = that passage's document.

    With an LLM key: natural paraphrased questions. Without: keyword queries built from mid-frequency
    terms of the passage (excluding title words) - a lexical proxy, so it understates semantic needs."""
    rnd = random.Random(seed)
    order = list(range(len(index.chunks)))
    rnd.shuffle(order)
    seen, picked = set(), []
    for i in order:  # spread over documents before reusing one
        if index.chunks[i].doc_id not in seen:
            seen.add(index.chunks[i].doc_id)
            picked.append(i)
    picked += [i for i in order if i not in set(picked)]
    picked = picked[:n]
    idf, use_llm, items = index.bm25.idf, llm.available(), []
    for i in picked:
        ch = index.chunks[i]
        q = None
        if use_llm and len(items) < 40:
            q = llm.complete("Write ONE natural question that is answerable only from the passage. Paraphrase; do not "
                             "copy phrases. Output only the question.", ch.text[:1200], max_tokens=60, temperature=0.7)
        if not q:
            title = set(tokenize(ch.title))
            terms = sorted({t for t in tokenize(ch.text) if t not in title and len(t) > 3}, key=lambda t: idf.get(t, 0))
            if len(terms) < 4:
                continue
            lo, hi = int(len(terms) * 0.3), max(int(len(terms) * 0.8), int(len(terms) * 0.3) + 4)
            band = terms[lo:hi]
            q = " ".join(rnd.sample(band, min(5, len(band))))
        items.append({"q": q.strip(), "gold": ch.doc_id, "chunk": ch.id})
    return {"items": items, "generator": "llm" if use_llm and any(len(x["q"]) > 40 for x in items) else "keywords"}


def _metrics(ranks: list[int | None]) -> dict:
    n = max(len(ranks), 1)
    return {"mrr": sum(1 / r for r in ranks if r) / n,
            "recall@1": sum(1 for r in ranks if r and r <= 1) / n,
            "recall@3": sum(1 for r in ranks if r and r <= 3) / n,
            "recall@5": sum(1 for r in ranks if r and r <= 5) / n}


class _Evaluator:
    """Caches per-query dense scores and per-(k1,b) sparse scores so a grid search stays fast."""

    def __init__(self, index: Index, items: list[dict]):
        self.index, self.items = index, items
        self.dense = {it["q"]: index.lsa.scores(it["q"]) for it in items}
        self._sparse: dict = {}

    def ranks(self, idx: Index, items: list[dict], mode: str = "hybrid_rerank") -> list[int | None]:
        out = []
        for it in items:
            key = (idx.bm25.k1, idx.bm25.b, it["q"])
            if key not in self._sparse:
                self._sparse[key] = idx.bm25.scores(tokenize(it["q"]))
            ranked = idx.doc_ranking(it["q"], mode, k=10, dense=self.dense[it["q"]], sparse=self._sparse[key])
            out.append(ranked.index(it["gold"]) + 1 if it["gold"] in ranked else None)
        return out


def diagnose(index: Index, item: dict, ranked: list[str]) -> str:
    gold_idx = next((i for i, c in enumerate(index.chunks) if c.id == item.get("chunk")), None)
    if gold_idx is None:
        return "unknown"
    q = set(tokenize(item["q"]))
    overlap = len(q & index.token_sets[gold_idx]) / max(len(q), 1)
    if overlap < 0.3:
        return "vocabulary mismatch: query shares few terms with the target passage"
    top = next((i for i, c in enumerate(index.chunks) if ranked and c.doc_id == ranked[0]), None)
    if top is not None and index.lsa.svd is not None and float(index.lsa.Z[gold_idx] @ index.lsa.Z[top]) > 0.8:
        return "near-duplicate content: a very similar passage ranked higher"
    return "ambiguous query: terms are generic and match several documents"


def tune(index: Index, items: list[dict], progress, seed: int = 0) -> dict:
    if len(items) < 12:
        raise ValueError("need at least 12 evaluation questions")
    rnd = random.Random(seed)
    items = items[:]
    rnd.shuffle(items)
    cut = max(8, int(len(items) * 0.7)) if len(items) >= 20 else len(items)
    train, val = items[:cut], (items[cut:] if len(items) >= 20 else items)
    ev = _Evaluator(index, items)

    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rows = []
    for j, cfg in enumerate(configs):
        progress(j / len(configs) * 0.85, f"config {j + 1}/{len(configs)}")
        idx = index.tuned(k1=cfg["k1"], b=cfg["b"], w_sparse=1.0, w_dense=cfg["w_dense"], rerank=cfg["rerank"])
        rows.append({**cfg, "rerank": list(cfg["rerank"]), "train": _metrics(ev.ranks(idx, train))})
    rows.sort(key=lambda r: -r["train"]["mrr"])
    for r in rows[:8]:
        idx = index.tuned(k1=r["k1"], b=r["b"], w_dense=r["w_dense"], rerank=tuple(r["rerank"]))
        r["val"] = _metrics(ev.ranks(idx, val))
    best = rows[0]

    progress(0.9, "baseline and ablation")
    base_idx = index.tuned(k1=1.5, b=0.75, w_sparse=1.0, w_dense=1.0, rerank=DEFAULT_RERANK)
    best_idx = index.tuned(k1=best["k1"], b=best["b"], w_dense=best["w_dense"], rerank=tuple(best["rerank"]))
    ablation = {m: _metrics(ev.ranks(base_idx, val, m)) for m in MODES}
    best_ranks = ev.ranks(best_idx, val)
    base_ranks = ev.ranks(base_idx, val)
    rr = lambda ranks: np.array([1 / r if r else 0.0 for r in ranks])
    diff = rr(best_ranks) - rr(base_ranks)  # paired per-question difference in reciprocal rank
    rs = np.random.RandomState(seed)
    boots = [diff[rs.randint(0, len(diff), len(diff))].mean() for _ in range(2000)]
    lo, hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    verdict = "better" if lo > 0 else "worse" if hi < 0 else "no_significant_difference"

    failures, tally = [], {}
    for it, r in zip(val, best_ranks):
        if r is None or r > 3:
            ranked = best_idx.doc_ranking(it["q"], "hybrid_rerank", k=3, dense=ev.dense[it["q"]])
            why = diagnose(index, it, ranked)
            tally[why] = tally.get(why, 0) + 1
            title = {c.doc_id: c.title for c in index.chunks}
            failures.append({"q": it["q"], "gold": title.get(it["gold"], it["gold"]), "rank": r, "why": why,
                             "got": [title.get(d, d) for d in ranked]})
    progress(1.0, "done")
    return {"n_train": len(train), "n_val": len(val), "configs_tried": len(configs),
            "held_out": len(items) >= 20, "baseline": {"params": base_idx.params(), "val": _metrics(base_ranks)},
            "delta_mrr": float(diff.mean()), "ci95": [lo, hi], "verdict": verdict,
            "weak_eval": _metrics(base_ranks)["recall@5"] < 0.3,
            "best": {"params": best_idx.params(), "val": _metrics(best_ranks), "train": best["train"]},
            "leaderboard": rows[:8], "ablation": ablation, "failures": failures[:15], "failure_tally": tally}
