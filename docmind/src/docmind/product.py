"""Product layer: API keys + rate limits, query log, answer feedback, analytics (knowledge gaps)."""
import csv
import hashlib
import io
import json
import os
import re
import secrets
import statistics
import threading
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

router = APIRouter()
LOCK = threading.RLock()
_ROOT = Path(__file__).resolve().parents[2]


def _path(env: str, name: str) -> Path:
    return Path(os.getenv(env, _ROOT / "data" / "store" / name))


class S:  # in-memory state, rebuilt from jsonl event logs on startup
    queries: dict[str, dict] = {}
    keys: dict[str, dict] = {}
    windows: dict[str, deque] = defaultdict(deque)


def _append(path: Path, ev: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ev) + "\n")


def _events(path: Path):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                yield json.loads(line)
            except ValueError:
                continue


def load() -> None:
    S.queries, S.keys, S.windows = {}, {}, defaultdict(deque)
    for e in _events(_path("DOCMIND_LOG", "queries.jsonl")):
        if e.get("t") == "q":
            S.queries[e["id"]] = e
        elif e.get("t") == "f" and e.get("id") in S.queries:
            S.queries[e["id"]]["vote"], S.queries[e["id"]]["comment"] = e["vote"], e.get("comment", "")
    for e in _events(_path("DOCMIND_KEYS", "keys.jsonl")):
        if e["t"] == "new":
            S.keys[e["id"]] = {**e, "revoked": False}
        elif e["t"] == "revoke" and e["id"] in S.keys:
            S.keys[e["id"]]["revoked"] = True


def _hash(k: str) -> str:
    return hashlib.sha256(k.encode()).hexdigest()


def _admin(token: str | None) -> None:
    want = os.getenv("DOCMIND_ADMIN_TOKEN")
    if want and not secrets.compare_digest(token or "", want):
        raise HTTPException(401, "admin token required (x-admin-token header)")


def authorize(request: Request) -> str | None:
    """Returns key id (or None for anonymous). Enforces keys only if DOCMIND_REQUIRE_KEY=1."""
    h = request.headers.get("authorization", "")
    raw = h[7:].strip() if h.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
    required = os.getenv("DOCMIND_REQUIRE_KEY") == "1"
    if not raw:
        if required:
            raise HTTPException(401, "API key required (Authorization: Bearer dm_...)")
        return None
    with LOCK:
        key = next((k for k in S.keys.values() if secrets.compare_digest(k["hash"], _hash(raw))), None)
        if not key or key["revoked"]:
            raise HTTPException(401, "invalid or revoked API key")
        limit, now = int(os.getenv("DOCMIND_RATE_LIMIT", "60")), time.time()
        w = S.windows[key["id"]]
        while w and now - w[0] > 60:
            w.popleft()
        if len(w) >= limit:
            raise HTTPException(429, f"rate limit: {limit} requests/minute", headers={"Retry-After": "60"})
        w.append(now)
        return key["id"]


def log_query(question: str, result: dict, mode: str, key_id: str | None) -> str:
    qid = secrets.token_hex(6)
    ev = {"t": "q", "id": qid, "ts": time.time(), "q": question[:500], "abstained": bool(result["abstained"]),
          "support": result["support"], "ms": result["latency_ms"], "mode": mode, "key": key_id,
          "docs": sorted({s["title"] for s in result.get("sources", [])})}
    with LOCK:
        S.queries[qid] = ev
        _append(_path("DOCMIND_LOG", "queries.jsonl"), ev)
    return qid


class FeedbackIn(BaseModel):
    query_id: str
    vote: str = Field(pattern="^(up|down)$")
    comment: str = Field("", max_length=500)


@router.post("/feedback")
def feedback(body: FeedbackIn):
    with LOCK:
        if body.query_id not in S.queries:
            raise HTTPException(404, "unknown query_id")
        S.queries[body.query_id].update(vote=body.vote, comment=body.comment)
        _append(_path("DOCMIND_LOG", "queries.jsonl"),
                {"t": "f", "id": body.query_id, "vote": body.vote, "comment": body.comment})
    return {"ok": True}


def _norm(q: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", q.lower()))


def _pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 1) if xs else None


@router.get("/analytics")
def analytics(days: int = 14):
    days = max(1, min(days, 90))
    cut = time.time() - days * 86400
    with LOCK:
        qs = [q for q in S.queries.values() if q["ts"] >= cut]
    n = len(qs)
    ans = [q for q in qs if not q["abstained"]]
    votes = [q for q in qs if q.get("vote")]
    up = sum(q["vote"] == "up" for q in votes)
    per_day = Counter(datetime.fromtimestamp(q["ts"], timezone.utc).strftime("%m-%d") for q in qs)
    labels = [datetime.fromtimestamp(time.time() - i * 86400, timezone.utc).strftime("%m-%d") for i in range(days - 1, -1, -1)]
    gaps: dict[str, dict] = {}
    for q in qs:
        if q["abstained"]:
            g = gaps.setdefault(_norm(q["q"]), {"question": q["q"], "count": 0, "last": q["ts"]})
            g["count"] += 1
            g["last"] = max(g["last"], q["ts"])
    docs = Counter(d for q in ans for d in q.get("docs", []))
    bad = [{"question": q["q"], "comment": q.get("comment", "")} for q in sorted(votes, key=lambda x: -x["ts"]) if q["vote"] == "down"][:8]
    return {
        "days": days, "queries": n, "answered": len(ans), "answer_rate": round(len(ans) / n, 3) if n else None,
        "p50_ms": _pct([q["ms"] for q in qs], .5), "p95_ms": _pct([q["ms"] for q in qs], .95),
        "feedback_votes": len(votes), "satisfaction": round(up / len(votes), 3) if votes else None,
        "daily": {"labels": labels, "values": [per_day.get(d, 0) for d in labels]},
        "knowledge_gaps": sorted(gaps.values(), key=lambda g: (-g["count"], -g["last"]))[:10],
        "top_questions": [{"question": k, "count": v} for k, v in Counter(_norm(q["q"]) for q in qs).most_common(8)],
        "top_sources": [{"doc": k, "count": v} for k, v in docs.most_common(8)],
        "downvoted": bad,
        "by_key": [{"key": k, "count": v} for k, v in Counter(q["key"] or "anonymous" for q in qs).most_common(8)],
    }


@router.get("/analytics/export.csv")
def export(x_admin_token: str | None = Header(None)):
    _admin(x_admin_token)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["time_utc", "question", "answered", "support", "latency_ms", "mode", "key", "vote", "comment"])
    for q in sorted(S.queries.values(), key=lambda x: x["ts"]):
        w.writerow([datetime.fromtimestamp(q["ts"], timezone.utc).isoformat(timespec="seconds"), q["q"],
                    "no" if q["abstained"] else "yes", q["support"], q["ms"], q["mode"], q["key"] or "",
                    q.get("vote", ""), q.get("comment", "")])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=docmind_queries.csv"})


class KeyIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)


@router.post("/keys", status_code=201)
def create_key(body: KeyIn, x_admin_token: str | None = Header(None)):
    _admin(x_admin_token)
    raw = "dm_" + secrets.token_urlsafe(24)
    kid = secrets.token_hex(4)
    ev = {"t": "new", "id": kid, "name": body.name, "hash": _hash(raw), "prefix": raw[:8], "created": time.time()}
    with LOCK:
        S.keys[kid] = {**ev, "revoked": False}
        _append(_path("DOCMIND_KEYS", "keys.jsonl"), ev)
    return {"id": kid, "name": body.name, "key": raw, "note": "Shown once. Store it now."}


@router.get("/keys")
def list_keys(x_admin_token: str | None = Header(None)):
    _admin(x_admin_token)
    use = Counter(q["key"] for q in S.queries.values() if q["key"])
    return [{"id": k["id"], "name": k["name"], "prefix": k["prefix"] + "…", "created": k["created"],
             "revoked": k["revoked"], "requests": use.get(k["id"], 0)} for k in S.keys.values()]


@router.delete("/keys/{kid}")
def revoke_key(kid: str, x_admin_token: str | None = Header(None)):
    _admin(x_admin_token)
    with LOCK:
        if kid not in S.keys:
            raise HTTPException(404, "unknown key")
        S.keys[kid]["revoked"] = True
        _append(_path("DOCMIND_KEYS", "keys.jsonl"), {"t": "revoke", "id": kid})
    return {"revoked": kid}


@router.get("/api-info")
def api_info():
    return {"require_key": os.getenv("DOCMIND_REQUIRE_KEY") == "1",
            "admin_protected": bool(os.getenv("DOCMIND_ADMIN_TOKEN")),
            "rate_limit_per_min": int(os.getenv("DOCMIND_RATE_LIMIT", "60"))}
