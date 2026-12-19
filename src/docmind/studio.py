"""API routes for the Studio modules: papers, RAG lab, data chat, AutoML."""
import json
import re
import threading
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import analyst, automl, jobs, lab, llm
from . import papers as P

router = APIRouter()
ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data" / "samples"


def store_dir() -> Path:
    from . import api  # late import so tests can monkeypatch api.STORE
    return api.STORE.parent


# ------------------------------------------------------------------ shared status

@router.get("/status")
def status():
    return {"llm": llm.available(), "model": __import__("os").getenv("DOCMIND_LLM_MODEL", "claude-sonnet-5-5")}


@router.get("/jobs/{jid}")
def job(jid: str):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "unknown job")
    return j


# ------------------------------------------------------------------ papers

class PaperState:
    papers: list[P.Paper] = []
    by_id: dict[str, P.Paper] = {}
    index = None
    analysis: dict | None = None
    cluster_of: dict[str, int] = {}
    lock = threading.RLock()
    job: str | None = None


def _papers_path() -> Path:
    return store_dir() / "papers.jsonl"


def set_papers(papers: list[P.Paper], progress=lambda f, m="": None) -> None:
    index = P.build_index(papers)
    analysis = P.analyze(papers, progress=lambda f, m="": progress(0.8 + 0.2 * f, m)) if len(papers) >= 30 else None
    with PaperState.lock:
        PaperState.papers, PaperState.by_id, PaperState.index = papers, {p.id: p for p in papers}, index
        PaperState.analysis = analysis
        PaperState.cluster_of = {p.id: c for p, c in zip(papers, analysis["labels"])} if analysis else {}


def load_saved_papers() -> None:
    saved = P.load_papers(_papers_path())
    if saved:
        threading.Thread(target=set_papers, args=(saved,), daemon=True).start()


class LoadIn(BaseModel):
    category: str = Field("cs.LG", max_length=20)
    months: int = Field(12, ge=2, le=36)
    per_month: int = Field(100, ge=20, le=300)


@router.post("/papers/load")
def papers_load(body: LoadIn):
    def work(progress, category, months, per_month):
        papers = P.fetch_arxiv(category, months, per_month, progress)
        if len(papers) < 30:
            raise RuntimeError(f"only {len(papers)} papers came back; check the category name or your network")
        P.save_papers(papers, _papers_path())
        set_papers(papers, progress)
        return {"papers": len(papers)}
    PaperState.job = jobs.start("papers", work, **body.model_dump())
    return {"job": PaperState.job}


@router.post("/papers/upload")
async def papers_upload(file: UploadFile = File(...)):
    """Bring your own: a .jsonl/.csv with title+abstract (+ optional id, date, authors)."""
    raw = await file.read()
    try:
        if file.filename.lower().endswith(".csv"):
            df = pd.read_csv(pd.io.common.BytesIO(raw))
        else:
            df = pd.DataFrame([json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()])
        df.columns = [c.lower() for c in df.columns]
        ab = "abstract" if "abstract" in df else "summary"
        papers = [P.Paper(str(r.get("id") or f"doc{i}"), str(r["title"]), str(r[ab]), [], str(r.get("published") or r.get("date") or "")[:10], "")
                  for i, r in enumerate(df.to_dict("records")) if str(r.get("title")) and len(str(r.get(ab, ""))) > 40]
    except Exception:
        raise HTTPException(422, "expected CSV or JSONL with 'title' and 'abstract' columns")
    if len(papers) < 30:
        raise HTTPException(422, "need at least 30 rows with a title and an abstract (40+ characters)")
    P.save_papers(papers, _papers_path())
    PaperState.job = jobs.start("papers", lambda progress: (set_papers(papers, progress), {"papers": len(papers)})[1])
    return {"job": PaperState.job, "papers": len(papers)}


@router.delete("/papers")
def papers_clear():
    _papers_path().unlink(missing_ok=True)
    with PaperState.lock:
        PaperState.papers, PaperState.by_id, PaperState.index, PaperState.analysis, PaperState.cluster_of = [], {}, None, None, {}
    return {"ok": True}


@router.get("/papers/state")
def papers_state():
    j = jobs.get(PaperState.job) if PaperState.job else None
    return {"count": len(PaperState.papers), "ready": PaperState.analysis is not None, "job": j,
            "span": [min((p.published for p in PaperState.papers if p.published), default=None),
                     max((p.published for p in PaperState.papers if p.published), default=None)]}


def _paper_dict(p: P.Paper, n: int | None = None, score: float | None = None) -> dict:
    c = PaperState.cluster_of.get(p.id)
    label = PaperState.analysis["clusters"][c]["label"] if PaperState.analysis and c is not None else None
    return {"n": n, "id": p.id, "title": p.title, "abstract": p.abstract, "authors": p.authors, "published": p.published,
            "category": p.category, "cluster": c, "topic": label, "score": score,
            "url": f"https://arxiv.org/abs/{p.id}" if re.match(r"^[\w.\-/]+$", p.id) and "." in p.id else None}


@router.get("/papers/topics")
def papers_topics():
    if not PaperState.analysis:
        raise HTTPException(409, "no analysis yet")
    a = PaperState.analysis
    return {"k": a["k"], "n": a["n"], "months": a["months"], "clusters": a["clusters"]}


@router.get("/papers/map")
def papers_map():
    if not PaperState.analysis:
        raise HTTPException(409, "no analysis yet")
    return {"points": PaperState.analysis["points"]}


@router.get("/papers/search")
def papers_search(q: str, k: int = 10, cluster: int | None = None, year: int | None = None):
    if not PaperState.index:
        raise HTTPException(409, "no papers loaded")
    hits = PaperState.index.search(q, k=min(len(PaperState.papers), 200), mode="hybrid_rerank")
    out = []
    for h in hits:
        p = PaperState.by_id[h.chunk.doc_id]
        if cluster is not None and PaperState.cluster_of.get(p.id) != cluster:
            continue
        if year is not None and not p.published.startswith(str(year)):
            continue
        out.append(_paper_dict(p, len(out) + 1, round(h.score, 4)))
        if len(out) == max(1, min(k, 50)):
            break
    return {"results": out}


@router.get("/papers/similar/{pid}")
def papers_similar(pid: str, k: int = 6):
    idx = PaperState.index
    if not idx or pid not in PaperState.by_id:
        raise HTTPException(404, "unknown paper")
    if idx.lsa.svd is None:
        return {"results": []}
    i = next(j for j, c in enumerate(idx.chunks) if c.doc_id == pid)
    sims = idx.lsa.Z @ idx.lsa.Z[i]
    order = [j for j in sims.argsort()[::-1] if j != i][:k]
    return {"results": [_paper_dict(PaperState.by_id[idx.chunks[j].doc_id], None, round(float(sims[j]), 3)) for j in order]}


class ReviewIn(BaseModel):
    question: str = Field(min_length=5, max_length=400)
    k: int = Field(8, ge=3, le=12)


@router.post("/papers/review")
def papers_review(body: ReviewIn):
    if not PaperState.index:
        raise HTTPException(409, "no papers loaded")
    hits = PaperState.index.search(body.question, k=body.k, mode="hybrid_rerank")
    papers = [_paper_dict(PaperState.by_id[h.chunk.doc_id], i + 1, round(h.score, 4)) for i, h in enumerate(hits)]
    return {**P.literature_review(body.question, papers), "papers": papers}


# ------------------------------------------------------------------ RAG lab

class LabIn(BaseModel):
    target: str = "documents"   # or "papers"
    n_questions: int = Field(60, ge=20, le=150)


def _lab_index(target: str):
    if target == "papers":
        if not PaperState.index:
            raise HTTPException(409, "load papers first")
        return PaperState.index
    from . import api
    if api.State.index is None:
        raise HTTPException(409, "no documents indexed")
    return api.State.index


@router.post("/lab/run")
def lab_run(body: LabIn):
    index = _lab_index(body.target)

    def work(progress, n):
        progress(0.02, "generating evaluation questions")
        es = lab.make_eval_set(index, n)
        res = lab.tune(index, es["items"], lambda f, m="": progress(0.05 + 0.95 * f, m))
        res["generator"], res["examples"] = es["generator"], es["items"][:5]
        res["target"], res["n_chunks"] = body.target, len(index.chunks)
        return res
    return {"job": jobs.start("lab", work, n=body.n_questions)}


# ------------------------------------------------------------------ datasets (chat + automl)

class Datasets:
    frames: dict[str, pd.DataFrame] = {}
    profiles: dict[str, dict] = {}
    names: dict[str, str] = {}


def _register(name: str, df: pd.DataFrame) -> dict:
    did = re.sub(r"[^a-z0-9]+", "-", name.lower().rsplit(".", 1)[0]).strip("-")[:30] + "-" + uuid.uuid4().hex[:4]
    Datasets.frames[did], Datasets.names[did] = df, name
    Datasets.profiles[did] = analyst.profile(df)
    return {"id": did, "name": name, **Datasets.profiles[did]}


@router.get("/data/samples")
def data_samples():
    return [{"name": f.stem, "kb": f.stat().st_size // 1024} for f in sorted(SAMPLES.glob("*.csv"))]


@router.post("/data/sample/{name}")
def data_sample(name: str):
    f = SAMPLES / f"{re.sub(r'[^a-z0-9_]', '', name)}.csv"
    if not f.exists():
        raise HTTPException(404, "unknown sample")
    return _register(f.name, analyst.load_csv(f.read_bytes()))


@router.post("/data/upload")
async def data_upload(file: UploadFile = File(...)):
    try:
        df = analyst.load_csv(await file.read())
    except analyst.DataError as e:
        raise HTTPException(422, str(e))
    return _register(file.filename or "data.csv", df)


def _df(did: str) -> pd.DataFrame:
    if did not in Datasets.frames:
        raise HTTPException(404, "dataset not found (it is kept in memory; upload it again after a restart)")
    return Datasets.frames[did]


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=400)


@router.post("/data/{did}/ask")
def data_ask(did: str, body: AskIn):
    return analyst.ask(_df(did), body.question)


class AutoMLIn(BaseModel):
    target: str


@router.post("/automl/{did}/run")
def automl_run(did: str, body: AutoMLIn):
    df = _df(did)
    if body.target not in df.columns:
        raise HTTPException(422, "unknown target column")
    run_id = "m" + uuid.uuid4().hex[:8]
    return {"job": jobs.start("automl", lambda progress: automl.run(df, body.target, progress, store_dir() / "models", run_id)),
            "run_id": run_id}


@router.post("/automl/{run_id}/predict")
def automl_predict(run_id: str, row: dict):
    if not re.match(r"^m[0-9a-f]{8}$", run_id):
        raise HTTPException(404, "unknown model")
    try:
        return automl.predict(store_dir() / "models", run_id, row)
    except automl.AutoMLError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(422, f"could not score this row: {type(e).__name__}")
