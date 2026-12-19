import pytest
from fastapi.testclient import TestClient

import docmind.api as api_mod
from docmind.api import app


@pytest.fixture(autouse=True)
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCMIND_LOG", str(tmp_path / "q.jsonl"))
    monkeypatch.setenv("DOCMIND_KEYS", str(tmp_path / "k.jsonl"))
    monkeypatch.setattr(api_mod, "STORE", tmp_path / "docs.json")
    for v in ("DOCMIND_REQUIRE_KEY", "DOCMIND_ADMIN_TOKEN", "DOCMIND_RATE_LIMIT"):
        monkeypatch.delenv(v, raising=False)


def test_feedback_analytics_and_gaps_persist():
    with TestClient(app) as c:
        a = c.post("/query", json={"question": "How does dropout prevent overfitting?"}).json()
        b = c.post("/query", json={"question": "chocolate cake recipe"}).json()
        c.post("/query", json={"question": "Chocolate cake recipe?"})
        assert a["query_id"] and not a["abstained"] and b["abstained"]
        assert c.post("/feedback", json={"query_id": a["query_id"], "vote": "down", "comment": "too short"}).status_code == 200
        assert c.post("/feedback", json={"query_id": "nope", "vote": "up"}).status_code == 404
        r = c.get("/analytics").json()
        assert r["queries"] == 3 and r["answered"] == 1 and r["satisfaction"] == 0.0
        assert r["knowledge_gaps"][0]["count"] == 2 and "chocolate" in r["knowledge_gaps"][0]["question"].lower()
        assert r["downvoted"][0]["comment"] == "too short" and sum(r["daily"]["values"]) == 3
        assert "chocolate" in c.get("/analytics/export.csv").text
    with TestClient(app) as c:  # restart: log + feedback survive
        r = c.get("/analytics").json()
        assert r["queries"] == 3 and r["feedback_votes"] == 1


def test_api_keys_enforcement_revoke_and_rate_limit(monkeypatch):
    monkeypatch.setenv("DOCMIND_REQUIRE_KEY", "1")
    monkeypatch.setenv("DOCMIND_ADMIN_TOKEN", "adm")
    monkeypatch.setenv("DOCMIND_RATE_LIMIT", "2")
    q = {"question": "What does dropout do?"}
    with TestClient(app) as c:
        assert c.post("/query", json=q).status_code == 401
        assert c.post("/keys", json={"name": "x"}).status_code == 401  # admin token missing
        k = c.post("/keys", json={"name": "acme"}, headers={"x-admin-token": "adm"}).json()
        H = {"Authorization": "Bearer " + k["key"]}
        assert c.post("/query", json=q, headers={"Authorization": "Bearer dm_bad"}).status_code == 401
        assert c.post("/query", json=q, headers=H).status_code == 200
        assert c.post("/query", json=q, headers={"x-api-key": k["key"]}).status_code == 200
        assert c.post("/query", json=q, headers=H).status_code == 429
        lst = c.get("/keys", headers={"x-admin-token": "adm"}).json()
        assert lst[0]["requests"] == 2 and "key" not in lst[0] and lst[0]["prefix"].startswith("dm_")
        c.delete("/keys/" + k["id"], headers={"x-admin-token": "adm"})
        assert c.post("/query", json=q, headers=H).status_code == 401
