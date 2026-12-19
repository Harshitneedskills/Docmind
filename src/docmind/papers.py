"""Paper Navigator: arXiv loader, hybrid search, topic map, trend detection, literature reviews."""
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import httpx
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from . import llm
from .chunking import Chunk
from .pipeline import Index
from .text import split_sentences, tokenize

NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
API = "http://export.arxiv.org/api/query"
CATEGORY_RE = re.compile(r"^[a-zA-Z\-]+(\.[A-Za-z\-]+)?$")


@dataclass
class Paper:
    id: str
    title: str
    abstract: str
    authors: list[str]
    published: str  # YYYY-MM-DD
    category: str


def _clean(s: str | None) -> str:
    return " ".join((s or "").split())


def parse_arxiv_atom(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", NS):
        raw_id = _clean(e.findtext("a:id", namespaces=NS))
        pid = re.sub(r"v\d+$", "", raw_id.rsplit("/abs/", 1)[-1])
        title, abstract = _clean(e.findtext("a:title", namespaces=NS)), _clean(e.findtext("a:summary", namespaces=NS))
        if not pid or not title or len(abstract) < 40:
            continue
        cat = e.find("x:primary_category", NS)
        out.append(Paper(pid, title, abstract,
                         [_clean(a.findtext("a:name", namespaces=NS)) for a in e.findall("a:author", NS)][:8],
                         _clean(e.findtext("a:published", namespaces=NS))[:10],
                         cat.get("term", "") if cat is not None else ""))
    return out


def _month_windows(months: int, today: date | None = None) -> list[tuple[str, str]]:
    today = today or date.today()
    y, m = today.year, today.month
    wins = []
    for _ in range(months):
        ny, nm = (y + (m == 12), 1 if m == 12 else m + 1)
        last = (date(ny, nm, 1) - date.resolution).day
        wins.append((f"{y}{m:02d}010000", f"{y}{m:02d}{last:02d}2359"))
        y, m = (y - (m == 1), 12 if m == 1 else m - 1)
    return wins[::-1]


def fetch_arxiv(category: str, months: int, per_month: int, progress, get=None, delay: float = 3.0) -> list[Paper]:
    """Sample `per_month` papers from each of the last `months` months (so trends are meaningful)."""
    if not CATEGORY_RE.match(category):
        raise ValueError("invalid category (example: cs.LG)")

    def default_get(params: dict) -> str:
        for attempt in range(3):
            r = httpx.get(API, params=params, timeout=40, follow_redirects=True)
            if r.status_code == 200:
                return r.text
            time.sleep(delay * (attempt + 2))
        raise RuntimeError(f"arXiv API returned HTTP {r.status_code}")

    get = get or default_get
    seen: dict[str, Paper] = {}
    wins = _month_windows(months)
    for i, (lo, hi) in enumerate(wins):
        progress(i / len(wins) * 0.8, f"fetching {lo[:4]}-{lo[4:6]} ({len(seen)} papers)")
        xml = get({"search_query": f"cat:{category} AND submittedDate:[{lo} TO {hi}]", "start": 0,
                   "max_results": min(per_month, 300), "sortBy": "submittedDate", "sortOrder": "descending"})
        for p in parse_arxiv_atom(xml):
            seen[p.id] = p
        if delay and i < len(wins) - 1:
            time.sleep(delay)  # arXiv asks clients for >= 3 s between requests
    return list(seen.values())


def save_papers(papers: list[Paper], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(asdict(p)) for p in papers), encoding="utf-8")
    tmp.replace(path)


def load_papers(path: Path) -> list[Paper]:
    if not path.exists():
        return []
    return [Paper(**json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ----------------------------------------------------------------------------- analysis

def _pick_k(X: np.ndarray, seed: int = 0) -> int:
    n = len(X)
    cands = [k for k in (6, 8, 10, 12, 14, 16) if k * 8 <= n] or [max(2, n // 8)]
    if len(cands) == 1:
        return cands[0]
    sample = X[np.random.RandomState(seed).choice(n, min(n, 1500), replace=False)]
    best, best_s = cands[0], -1.0
    for k in cands:
        labels = KMeans(k, n_init=3, random_state=seed).fit_predict(sample)
        s = silhouette_score(sample, labels)
        if s > best_s:
            best, best_s = k, s
    return best


def analyze(papers: list[Paper], k: int | None = None, seed: int = 0, progress=lambda f, m="": None) -> dict:
    """Cluster papers into topics, label them, project to 2-D, and compute monthly trends."""
    n = len(papers)
    if n < 30:
        raise ValueError("need at least 30 papers for topic analysis")
    progress(0.1, "vectorising")
    texts = [f"{p.title}. {p.abstract}" for p in papers]
    vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b", ngram_range=(1, 2),
                          min_df=3 if n >= 100 else 2, max_df=0.4, sublinear_tf=True, max_features=40000)
    T = vec.fit_transform(texts)
    comps = max(2, min(60, T.shape[0] - 1, T.shape[1] - 1))
    X = normalize(TruncatedSVD(comps, random_state=seed).fit_transform(T))
    progress(0.35, "clustering")
    k = k or _pick_k(X, seed)
    labels = KMeans(k, n_init=5, random_state=seed).fit_predict(X)

    terms = np.array(vec.get_feature_names_out())
    gmean = np.asarray(T.mean(axis=0)).ravel()
    clusters = []
    for c in range(k):
        idx = np.where(labels == c)[0]
        diff = np.asarray(T[idx].mean(axis=0)).ravel() - gmean
        top = [t for t in terms[np.argsort(-diff)[:10]]]
        picked: list[str] = []
        for t in top:  # skip terms already covered by a chosen phrase
            if not any(t in q or q in t for q in picked):
                picked.append(t)
            if len(picked) == 4:
                break
        clusters.append({"id": c, "size": int(len(idx)), "terms": picked, "label": " · ".join(picked[:3]),
                         "examples": [papers[i].title for i in idx[np.argsort(-(X[idx] @ X[idx].mean(0)))[:3]]]})

    progress(0.55, "projecting 2-D map")
    cap = min(n, 3500)
    sel = np.sort(np.random.RandomState(seed).choice(n, cap, replace=False)) if n > cap else np.arange(n)
    perplexity = float(min(30, max(5, len(sel) // 4)))
    try:
        ts = TSNE(2, perplexity=perplexity, init="pca", random_state=seed, metric="cosine", max_iter=500)
    except TypeError:  # older scikit-learn
        ts = TSNE(2, perplexity=perplexity, init="pca", random_state=seed, metric="cosine", n_iter=500)
    xy = ts.fit_transform(X[sel])
    xy = (xy - xy.min(0)) / (np.ptp(xy, axis=0) + 1e-9)
    points = [{"i": int(i), "x": round(float(x), 4), "y": round(float(y), 4), "c": int(labels[i]),
               "t": papers[i].title} for i, (x, y) in zip(sel, xy)]

    progress(0.9, "computing trends")
    months = sorted({p.published[:7] for p in papers if len(p.published) >= 7})
    mi = {m: j for j, m in enumerate(months)}
    counts = np.zeros((k, len(months)))
    for p, c in zip(papers, labels):
        if len(p.published) >= 7:
            counts[c, mi[p.published[:7]]] += 1
    share = counts / np.maximum(counts.sum(0, keepdims=True), 1)
    w = max(1, len(months) // 3)
    for c in range(k):
        early, late = share[c, :w].mean(), share[c, -w:].mean()
        clusters[c]["growth"] = round(float((late + 0.01) / (early + 0.01)), 2)  # smoothed share ratio
        clusters[c]["monthly"] = [int(v) for v in counts[c]]
        clusters[c]["share_early"], clusters[c]["share_late"] = round(float(early), 4), round(float(late), 4)
    progress(1.0, "done")
    return {"k": k, "n": n, "months": months, "clusters": clusters, "points": points,
            "labels": [int(l) for l in labels]}


# ----------------------------------------------------------------------------- search / review

def build_index(papers: list[Paper]) -> Index:
    chunks = [Chunk(f"{p.id}#0", p.id, p.title, p.abstract) for p in papers]
    return Index(chunks, dim=100 if len(chunks) > 500 else 48)


def best_sentences(question: str, text: str, n: int = 1) -> list[str]:
    q = set(tokenize(question))
    sents = split_sentences(text)
    ranked = sorted(range(len(sents)), key=lambda i: (-len(q & set(tokenize(sents[i]))), i))
    return [sents[i] for i in sorted(ranked[:n])]


def literature_review(question: str, hits: list[dict]) -> dict:
    """hits: [{'n', 'title', 'abstract', ...}] -> {'answer', 'generator'}"""
    ctx = "\n\n".join(f"[{h['n']}] {h['title']} ({h['published'][:4]})\n{h['abstract'][:900]}" for h in hits)
    text = llm.complete(
        "You are a research assistant writing a short literature-review style synthesis (150-250 words). "
        "Use ONLY the numbered abstracts. Cite every claim like [1] or [2][3]. Group related work, point out "
        "disagreements or open gaps, and never invent results. If the abstracts do not address the question, say so.",
        f"Question: {question}\n\nAbstracts:\n{ctx}", max_tokens=600)
    if text:
        return {"answer": text, "generator": "llm"}
    lines = [f"- {best_sentences(question, h['abstract'])[0]} [{h['n']}]" for h in hits[:6]]
    return {"answer": "Most relevant findings (extractive; set ANTHROPIC_API_KEY for a written synthesis):\n" + "\n".join(lines),
            "generator": "extractive"}
