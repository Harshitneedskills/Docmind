"""FastAPI service.  uvicorn docmind.api:app --reload"""
import json
import os
import statistics
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chunking import Chunk, chunk_document
from .corpus import load_chunks
from .evaluate import run as run_eval
from .generate import answer
from .ingest import IngestError, extract_text, slugify
from .pipeline import MODES, Index
from . import product, studio

ROOT = Path(__file__).resolve().parents[2]
CORPUS = Path(os.getenv("DOCMIND_CORPUS", ROOT / "data" / "corpus"))
STORE = Path(os.getenv("DOCMIND_STORE", ROOT / "data" / "store" / "docs.json"))
STATIC = Path(__file__).parent / "static"


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(5, ge=1, le=20)
    mode: str = "hybrid_rerank"


class DocIn(BaseModel):
    doc_id: str = Field(pattern=r"^[\w\-]+$", max_length=64)
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=20, max_length=2_000_000)


class State:
    sample: list[Chunk] = []
    user: dict[str, dict] = {}      # doc_id -> {"title", "text"}; persisted
    hidden: set[str] = set()        # sample doc ids the user removed; persisted
    chunks: list[Chunk] = []
    index: Index | None = None
    latencies: list[float] = []
    lock = threading.RLock()


def _load_store() -> None:
    State.user, State.hidden = {}, set()
    if STORE.exists():
        try:
            data = json.loads(STORE.read_text(encoding="utf-8"))
            State.user, State.hidden = data.get("docs", {}), set(data.get("hidden", []))
        except (OSError, ValueError):
            pass  # corrupt store: start clean rather than crash


def _save_store() -> None:
    STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"docs": State.user, "hidden": sorted(State.hidden)}), encoding="utf-8")
    tmp.replace(STORE)


def _rebuild() -> None:
    chunks = [c for c in State.sample if c.doc_id not in State.hidden and c.doc_id not in State.user]
    for doc_id, d in State.user.items():
        chunks += chunk_document(doc_id, d["title"], d["text"])
    State.chunks = chunks
    State.index = Index(chunks) if chunks else None


def _add_doc(doc_id: str, title: str, text: str) -> int:
    with State.lock:
        if not State.user:  # first document of your own: stop mixing in the sample notes
            State.hidden |= {c.doc_id for c in State.sample}
        State.user[doc_id] = {"title": title, "text": text}
        State.hidden.discard(doc_id)
        _save_store()
        _rebuild()
        return sum(1 for c in State.chunks if c.doc_id == doc_id)


@asynccontextmanager
async def lifespan(_: FastAPI):
    State.sample = load_chunks(CORPUS)
    State.latencies = []
    _load_store()
    _rebuild()
    studio.load_saved_papers()
    product.load()
    yield


app = FastAPI(title="DocMind Studio", version="2.0.0", lifespan=lifespan)
app.include_router(studio.router)
app.include_router(product.router)
_eval_cache: dict = {}
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/eval")
def evaluation():
    """Benchmark on the bundled sample corpus (computed once, then cached)."""
    if not _eval_cache:
        _eval_cache.update(run_eval())
    return _eval_cache


@app.get("/docs-list")
def docs_list():
    out: dict[str, dict] = {}
    for c in State.chunks:
        d = out.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "chunks": 0, "words": 0,
                                      "origin": "yours" if c.doc_id in State.user else "sample"})
        d["chunks"] += 1
        d["words"] += len(c.text.split())
    return list(out.values())


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(State.chunks), "docs": len({c.doc_id for c in State.chunks})}


@app.post("/query")
def query(body: QueryIn, request: Request):
    key_id = product.authorize(request)
    if body.mode not in MODES:
        raise HTTPException(422, f"mode must be one of {MODES}")
    index = State.index
    if index is None:
        raise HTTPException(409, "No documents indexed yet. Add some in the Documents tab.")
    t0 = time.perf_counter()
    hits = index.search(body.question, k=body.k, mode=body.mode)
    result = answer(body.question, hits, len(index.chunks))
    ms = (time.perf_counter() - t0) * 1000
    State.latencies.append(ms)
    result["latency_ms"] = round(ms, 2)
    result["retrieved"] = [{"chunk_id": h.chunk.id, "doc_id": h.chunk.doc_id, "title": h.chunk.title,
                            "score": round(h.score, 4), "text": h.chunk.text} for h in hits]
    result["query_id"] = product.log_query(body.question, result, body.mode, key_id)
    return result


@app.post("/ingest", status_code=201)
def ingest(doc: DocIn):
    n = _add_doc(doc.doc_id, doc.title, doc.text)
    return {"doc_id": doc.doc_id, "chunks_added": n, "total_chunks": len(State.chunks)}


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    results = []
    for f in files:
        name = f.filename or "upload"
        try:
            text = extract_text(name, await f.read())
            doc_id = slugify(name)
            n = _add_doc(doc_id, name.rsplit(".", 1)[0], text)
            results.append({"file": name, "ok": True, "doc_id": doc_id, "chunks": n})
        except IngestError as e:
            results.append({"file": name, "ok": False, "error": str(e)})
    return {"results": results, "total_chunks": len(State.chunks)}


@app.delete("/docs/{doc_id}")
def delete_doc(doc_id: str):
    with State.lock:
        if doc_id in State.user:
            del State.user[doc_id]
        elif any(c.doc_id == doc_id for c in State.sample):
            State.hidden.add(doc_id)
        else:
            raise HTTPException(404, "unknown document")
        _save_store()
        _rebuild()
    return {"deleted": doc_id, "total_chunks": len(State.chunks)}


@app.post("/reset")
def reset(mode: str = "samples"):
    """mode=samples: bring the sample docs back (yours are kept). mode=empty: remove everything."""
    if mode not in ("samples", "empty"):
        raise HTTPException(422, "mode must be 'samples' or 'empty'")
    with State.lock:
        if mode == "empty":
            State.user, State.hidden = {}, {c.doc_id for c in State.sample}
        else:
            State.hidden = set()
        _save_store()
        _rebuild()
    return {"total_chunks": len(State.chunks)}


@app.get("/metrics")
def metrics():
    lat = sorted(State.latencies)
    if not lat:
        return {"requests": 0}
    return {"requests": len(lat), "p50_ms": round(statistics.median(lat), 2),
            "p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2)}
