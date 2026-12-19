import pytest
from fastapi.testclient import TestClient

from docmind.api import app
from docmind.bm25 import BM25
from docmind.chunking import chunk_document
from docmind.corpus import load_chunks, parse_markdown
from docmind.evaluate import ROOT, run
from docmind.generate import answer
from docmind.pipeline import Index, rrf
from docmind.text import stem, tokenize

import numpy as np

from docmind import api as api_mod


@pytest.fixture(autouse=True)
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCMIND_LOG", str(tmp_path / "q.jsonl"))
    monkeypatch.setenv("DOCMIND_KEYS", str(tmp_path / "k.jsonl"))
    monkeypatch.setattr(api_mod, "STORE", tmp_path / "docs.json")  # never touch real user data


@pytest.fixture(scope="module")
def index():
    return Index(load_chunks(ROOT / "data" / "corpus"))


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("The models are regularized") == ["model", "regulariz"]
    assert stem("studies") == "study"


def test_chunking_overlap_and_ids():
    text = " ".join(f"Sentence number {i} has some filler words here." for i in range(12))
    chunks = chunk_document("d", "T", text, max_words=20, overlap=1)
    assert len(chunks) > 1 and chunks[0].id == "d#0"
    assert chunks[1].text.split(". ")[0] in chunks[0].text  # overlap carried over


def test_parse_markdown():
    docs = parse_markdown("# a | Title A\nBody one.\n\n# b | Title B\nBody two.")
    assert [d[0] for d in docs] == ["a", "b"] and docs[1][2] == "Body two."


def test_bm25_prefers_matching_doc():
    docs = [["cat", "sat"], ["dog", "barked", "loud"], ["cat", "cat", "purr"]]
    s = BM25().fit(docs).scores(["cat"])
    assert s[2] > s[0] > s[1] == 0


def test_rrf_rewards_agreement():
    a = np.array([0.9, 0.5, 0.1])  # item 0 ranked 1st by both retrievers
    b = np.array([0.8, 0.1, 0.5])
    fused = rrf([a, b], [1, 1])
    assert int(np.argmax(fused)) == 0 and fused[0] > fused[1]


@pytest.mark.parametrize("q,gold", [
    ("Which penalty zeroes out coefficients and selects features?", "regularization"),
    ("How do queries, keys and values produce attention weights?", "transformers_attention"),
    ("Randomly switching off neurons while fitting", "dropout_nn"),
])
def test_retrieval_finds_gold_doc(index, q, gold):
    assert gold in index.doc_ranking(q, "hybrid_rerank", k=3)


def test_regression_gate_recall_at_5():
    res = run()
    for mode, m in res["retrieval"].items():
        assert m["recall@5"] >= 0.95, mode
    assert res["abstention"]["answerable_kept"] >= 0.95


def test_answer_cites_and_abstains(index):
    good = answer("What is the p-value?", index.search("What is the p-value?"))
    assert not good["abstained"] and good["sources"] and "[" in good["answer"]
    bad = answer("How tall is Mount Everest?", index.search("How tall is Mount Everest?"))
    assert bad["abstained"] and bad["sources"] == []


def test_api_flow():
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/query", json={"question": "What does dropout do during training?"})
        assert r.status_code == 200 and r.json()["retrieved"]
        assert c.post("/query", json={"question": "hello there", "mode": "nope"}).status_code == 422
        assert c.post("/query", json={"question": "x"}).status_code == 422  # too short
        new = c.post("/ingest", json={"doc_id": "svm", "title": "Support Vector Machines",
                                      "text": "A support vector machine finds the maximum-margin hyperplane "
                                              "separating classes. Kernels allow nonlinear boundaries."})
        assert new.status_code == 201
        r = c.post("/query", json={"question": "What is the maximum-margin hyperplane?"}).json()
        assert r["retrieved"][0]["doc_id"] == "svm"
        assert c.get("/metrics").json()["requests"] >= 2


def test_ui_and_eval_endpoints():
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 200 and "DocMind" in r.text
        assert "hybrid_rerank" in c.get("/eval").json()["retrieval"]
        assert len(c.get("/docs-list").json()) >= 18


NOTES = ("Dijkstra's algorithm finds shortest paths from a source node in a weighted graph with non-negative edges. "
         "It repeatedly settles the closest unsettled node using a priority queue. "
         "Bellman-Ford handles negative edge weights but runs slower.")


def test_upload_query_delete_and_persistence():
    files = [("files", ("graphs.txt", NOTES.encode(), "text/plain")),
             ("files", ("bad.exe", b"MZ", "application/octet-stream")),
             ("files", ("tiny.txt", b"hi", "text/plain"))]
    with TestClient(app) as c:
        r = c.post("/upload", files=files).json()["results"]
        assert [x["ok"] for x in r] == [True, False, False]
        q = c.post("/query", json={"question": "Which algorithm handles negative edge weights?"}).json()
        assert q["retrieved"][0]["doc_id"] == "graphs" and not q["abstained"]
        assert {d["origin"] for d in c.get("/docs-list").json()} == {"yours"}  # samples auto-hidden
    with TestClient(app) as c:  # restart: user doc survives
        assert any(d["doc_id"] == "graphs" for d in c.get("/docs-list").json())
        assert c.delete("/docs/graphs").status_code == 200
        assert c.delete("/docs/nope").status_code == 404
        assert not any(d["doc_id"] == "graphs" for d in c.get("/docs-list").json())


def test_empty_index_and_reset():
    with TestClient(app) as c:
        c.post("/reset?mode=empty")
        assert c.get("/health").json()["docs"] == 0
        assert c.post("/query", json={"question": "anything at all"}).status_code == 409
        c.post("/ingest", json={"doc_id": "one", "title": "One", "text": NOTES})  # single-doc corpus works
        assert c.post("/query", json={"question": "What does Dijkstra use?"}).json()["retrieved"]
        c.post("/reset?mode=samples")
        assert c.get("/health").json()["docs"] == 19  # 18 samples + the doc just added


def test_short_questions_answered_and_off_topic_refused(index):
    n = len(index.chunks)
    for q in ["What does dropout do?", "what is PCA", "what is SMOTE", "how does Adam work", "what is overfitting"]:
        assert not answer(q, index.search(q), n)["abstained"], q
    for q in ["capital of France", "chocolate cake recipe", "who wrote Hamlet", "How tall is Mount Everest?"]:
        assert answer(q, index.search(q), n)["abstained"], q
