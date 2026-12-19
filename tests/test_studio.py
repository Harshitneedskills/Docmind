import json
import time
from collections import Counter

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from docmind import analyst, api as api_mod, automl, lab, llm
from docmind import papers as P
from docmind.api import app
from docmind.pipeline import Index
from docmind.corpus import load_chunks
from docmind.evaluate import ROOT

from .fixtures import make_papers, to_atom

SAMPLES = ROOT / "data" / "samples"


@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCMIND_LOG", str(tmp_path / "q.jsonl"))
    monkeypatch.setenv("DOCMIND_KEYS", str(tmp_path / "k.jsonl"))
    monkeypatch.setattr(api_mod, "STORE", tmp_path / "docs.json")


@pytest.fixture
def mock_llm(monkeypatch):
    """Route llm.complete through a scripted MockTransport (no network)."""
    calls = {"replies": [], "seen": []}

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        calls["seen"].append(body)
        text = calls["replies"].pop(0) if calls["replies"] else "ok"
        return httpx.Response(200, json={"content": [{"type": "text", "text": text}]})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(llm, "_transport", httpx.MockTransport(handler))
    return calls


def tips():
    return analyst.load_csv((SAMPLES / "tips.csv").read_bytes())


# ------------------------------------------------------------------ papers
def test_arxiv_parser_and_month_fetch_dedupes():
    rows = make_papers(n=60, months=3)
    ps = P.parse_arxiv_atom(to_atom(rows))
    assert len(ps) == 60 and ps[0].category == "cs.LG" and "v1" not in ps[0].id
    got = P.fetch_arxiv("cs.LG", 3, 100, lambda f, m="": None, get=lambda params: to_atom(rows), delay=0)
    assert len(got) == 60  # same feed returned for each month window -> deduplicated by id
    with pytest.raises(ValueError):
        P.fetch_arxiv("cs.LG; drop", 2, 20, lambda f, m="": None, get=None)


def test_topic_discovery_recovers_planted_topics_and_trend():
    rows = make_papers(n=360, months=12)
    ps = P.parse_arxiv_atom(to_atom(rows))
    res = P.analyze(ps)
    truth = [r[0] for r in rows]
    purity = sum(Counter(t for t, l in zip(truth, res["labels"]) if l == c).most_common(1)[0][1]
                 for c in set(res["labels"])) / len(truth)
    assert purity >= 0.9
    rising = max(res["clusters"], key=lambda c: c["growth"])
    assert any(w in rising["terms"] for w in ("reinforcement", "policy", "robot", "action", "control", "reward", "agent"))
    assert len(res["points"]) == 360 and all(0 <= p["x"] <= 1 for p in res["points"])


def test_literature_review_extractive_and_llm(mock_llm, monkeypatch):
    hits = [{"n": 1, "title": "A", "published": "2024-01-01", "abstract": "Dropout prevents co-adaptation of units. Other text."}]
    mock_llm["replies"].append("Dropout helps [1].")
    assert P.literature_review("how does dropout work", hits) == {"answer": "Dropout helps [1].", "generator": "llm"}
    assert "Abstracts:" in mock_llm["seen"][0]["messages"][0]["content"]
    monkeypatch.setattr(llm, "_transport", httpx.MockTransport(lambda r: httpx.Response(500)))  # failure -> fallback
    r = P.literature_review("how does dropout work", hits)
    assert r["generator"] == "extractive" and "[1]" in r["answer"]


# ------------------------------------------------------------------ lab
def test_lab_tune_is_deterministic_and_heldout():
    idx = Index(load_chunks(ROOT / "data" / "corpus"))
    es = lab.make_eval_set(idx, 40)
    assert es["generator"] == "keywords" and len(es["items"]) >= 30
    a = lab.tune(idx, es["items"], lambda f, m="": None)
    b = lab.tune(idx, es["items"], lambda f, m="": None)
    assert a["best"] == b["best"] and a["held_out"] and a["n_val"] < a["n_train"]
    assert a["verdict"] in ("better", "worse", "no_significant_difference") and a["ci95"][0] <= a["delta_mrr"] <= a["ci95"][1]
    assert set(a["ablation"]) == {"bm25", "dense", "hybrid", "hybrid_rerank"} and a["configs_tried"] == 108
    with pytest.raises(ValueError):
        lab.tune(idx, es["items"][:5], lambda f, m="": None)


# ------------------------------------------------------------------ analyst
@pytest.mark.parametrize("code", ["import os", "result = open('x')", "result = df.__class__", "result = df.query('a>1')",
                                  "result = eval('1')", "result = df.to_csv('x')", "def f(): pass", "result = getattr(df,'a')"])
def test_validator_blocks_dangerous_code(code):
    with pytest.raises(analyst.DataError):
        analyst.validate_code(code)


def test_executor_timeout():
    with pytest.raises(analyst.DataError, match="timed out"):
        analyst.execute(tips(), "while True:\n    pass", timeout=2)


def test_rule_based_answers_match_pandas():
    df = tips()
    r = analyst.ask(df, "average tip by day")
    got = {row[0]: row[1] for row in r["result"]["rows"]}
    exp = df.groupby("day")["tip"].mean()
    assert r["ok"] and r["chart"]["type"] == "bar" and all(abs(got[d] - exp[d]) < 1e-9 for d in exp.index)
    r = analyst.ask(df, "correlation between total_bill and tip")
    assert abs(r["result"]["value"] - df["total_bill"].corr(df["tip"])) < 1e-9
    assert analyst.ask(df, "how many rows")["result"]["value"] == len(df)
    assert analyst.ask(df, "purple elephants dance")["ok"] is False


def test_llm_code_path_and_repair(mock_llm):
    df = tips()
    mock_llm["replies"] += ['{"code": "result = df[\\"nope\\"].mean()", "explanation": "bad"}',
                            '{"code": "result = df[\\"tip\\"].max()", "explanation": "fixed"}']
    r = analyst.ask(df, "what is the biggest tip?")
    assert r["ok"] and r["generator"] == "llm" and r["result"]["value"] == df["tip"].max()
    assert "failed with" in mock_llm["seen"][1]["messages"][0]["content"]  # error fed back for repair


def test_profile_flags():
    df = pd.DataFrame({"a": range(100), "b": [1] * 100, "c": ["x", "y"] * 50, "d": [None] * 60 + [1.0] * 40})
    prof = analyst.profile(df)
    msgs = " ".join(f["msg"] for f in prof["flags"])
    assert "constant" in msgs and "60.0% missing" in msgs and prof["rows"] == 100


# ------------------------------------------------------------------ automl
def test_automl_detects_leakage_and_beats_baseline(tmp_path):
    df = analyst.load_csv((SAMPLES / "titanic.csv").read_bytes())
    r = automl.run(df, "survived", lambda f, m="": None, tmp_path, "mtest0001")
    assert r["task"] == "classification" and "alive" not in r["features"]
    assert any(d["column"] == "alive" and "leakage" in d["reason"] for d in r["dropped"])
    assert r["test"]["accuracy"] > r["test"]["baseline_accuracy"] + 0.12 and r["test"]["roc_auc"] > 0.8
    assert r["importance"] and len(r["examples"]) == 6
    out = automl.predict(tmp_path, "mtest0001", r["examples"][0])
    assert out["prediction"] in ("0", "1") and abs(sum(p["p"] for p in out["probabilities"]) - 1) < 1e-3


def test_automl_regression(tmp_path):
    r = automl.run(tips(), "tip", lambda f, m="": None, tmp_path, "mtest0002")
    assert r["task"] == "regression" and r["test"]["rmse"] < r["test"]["baseline_rmse"] and r["test"]["r2"] > 0.3
    with pytest.raises(automl.AutoMLError):
        automl.run(tips(), "nope", lambda f, m="": None, tmp_path, "x")


# ------------------------------------------------------------------ API flows
def _poll(c, jid, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        j = c.get(f"/jobs/{jid}").json()
        if j["status"] != "running":
            return j
        time.sleep(0.2)
    raise TimeoutError


def test_api_data_chat_and_automl():
    with TestClient(app) as c:
        d = c.post("/data/sample/tips").json()
        assert d["rows"] == 244 and d["suggestions"]
        r = c.post(f"/data/{d['id']}/ask", json={"question": "average tip by day"}).json()
        assert r["ok"] and r["code"].startswith("result =")
        job = c.post(f"/automl/{d['id']}/run", json={"target": "tip"}).json()
        res = _poll(c, job["job"])
        assert res["status"] == "done" and res["result"]["task"] == "regression"
        p = c.post(f"/automl/{job['run_id']}/predict", json=res["result"]["examples"][0]).json()
        assert isinstance(p["prediction"], float)
        assert c.post("/automl/mdeadbeef0/predict", json={}).status_code == 404
        assert c.post("/data/upload", files={"file": ("x.csv", b"a\n1\n", "text/csv")}).status_code == 422


def test_api_papers_and_lab():
    rows = make_papers(n=240, months=8)
    jsonl = "\n".join(json.dumps({"id": r[1], "title": r[2], "abstract": r[3], "published": r[4]}) for r in rows)
    with TestClient(app) as c:
        assert c.get("/papers/state").json()["count"] == 0
        up = c.post("/papers/upload", files={"file": ("p.jsonl", jsonl.encode(), "application/json")}).json()
        assert _poll(c, up["job"])["status"] == "done"
        assert c.get("/papers/state").json()["ready"]
        topics = c.get("/papers/topics").json()
        assert topics["k"] >= 4 and len(c.get("/papers/map").json()["points"]) == 240
        hit = c.get("/papers/search", params={"q": "reinforcement policy reward agent"}).json()["results"][0]
        assert hit["topic"] and c.get(f"/papers/similar/{hit['id']}").json()["results"]
        rv = c.post("/papers/review", json={"question": "how do agents learn policies from reward?"}).json()
        assert rv["generator"] == "extractive" and rv["papers"]
        lab_job = c.post("/lab/run", json={"target": "papers", "n_questions": 30}).json()
        res = _poll(c, lab_job["job"])
        assert res["status"] == "done", res.get("error")
        assert c.post("/papers/upload", files={"file": ("p.csv", b"title,abstract\nA,b\n", "text/csv")}).status_code == 422
        c.delete("/papers")
        assert c.get("/papers/state").json()["count"] == 0
