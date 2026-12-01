import json

import pytest
from fastapi.testclient import TestClient

from app import main
from app.api import extras
from app.config import settings
from app.generation.llm import FakeLLM
from app.generation.rag import RAG, RAGConfig
from app.retrieval.base import ScoredChunk

CHUNK = {
    "chunk_id": "c1",
    "doc_id": "d",
    "title": "PIT",
    "circular_no": "X",
    "date": "2026-01-01",
    "department": "CFD",
    "section": "2. Disclosure",
    "pages": [1],
    "source_url": "https://www.sebi.gov.in/x.html",
    "text": "Disclose within two days.",
}


class R:
    def retrieve(self, q, k, filters=None):
        return [ScoredChunk(CHUNK, 1.0)]


@pytest.fixture
def client(monkeypatch):
    llm = FakeLLM("Disclose within two trading days [1].")
    rag = RAG(llm, lambda m: R(), None, RAGConfig(k=1))
    settings.warmup = False
    main.app.dependency_overrides[main.get_rag] = lambda: rag
    monkeypatch.setattr(main, "limiter", main.DailyLimiter(3))
    monkeypatch.setattr(main, "answers", main.LRUCache(8))
    with TestClient(main.app) as c:
        c.llm = llm
        yield c
    main.app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_structured_answer_and_caches(client):
    body = {"question": "What is the disclosure timeline?", "mode": "bm25", "rerank": False}
    r = client.post("/ask", json=body)
    assert r.status_code == 200
    d = r.json()
    assert d["found"] and d["citations"][0]["url"] == CHUNK["source_url"]
    assert d["retrieval_mode"] == "bm25" and "total" in d["latency_ms"]
    client.post("/ask", json={**body, "question": "  what is the DISCLOSURE timeline? "})
    assert client.llm.calls == 1  # normalised repeat served from cache


def test_validation(client):
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422
    assert client.post("/ask", json={"question": "ok?", "mode": "magic"}).status_code == 422
    bad = {"question": "ok?", "filters": {"date_from": "2026/01/01"}}
    assert client.post("/ask", json=bad).status_code == 422


def test_rate_limit_per_ip(client):
    for i in range(3):
        h = {"x-forwarded-for": "1.2.3.4"}
        assert client.post("/ask", json={"question": f"q number {i}"}, headers=h).status_code == 200
    assert client.post("/ask", json={"question": "q4?"}, headers=h).status_code == 429
    other = {"x-forwarded-for": "5.6.7.8"}
    assert client.post("/ask", json={"question": "q4?"}, headers=other).status_code == 200


def test_stream_sse(client):
    with client.stream("POST", "/ask/stream", json={"question": "timeline?"}) as r:
        text = "".join(r.iter_text())
    events = [blk for blk in text.strip().split("\n\n")]
    assert events[0].startswith("event: token")
    last = events[-1].split("\n")
    assert last[0] == "event: done"
    done = json.loads(last[1].removeprefix("data: "))
    assert done["citations"][0]["chunk_id"] == "c1"


def test_llm_failure_is_503(client):
    class Boom(FakeLLM):
        def generate(self, system, prompt):
            e = RuntimeError("quota")
            e.code = 429
            raise e

    main.app.dependency_overrides[main.get_rag] = lambda: RAG(
        Boom(), lambda m: R(), None, RAGConfig(k=1)
    )
    r = client.post("/ask", json={"question": "anything?"})
    assert r.status_code == 503 and "quota" in r.json()["detail"]


def test_ask_corpus_is_validated_and_keys_the_cache(client):
    r = client.post("/ask", json={"question": "who is eligible?", "corpus": "crypto"})
    assert r.status_code == 422
    for corpus in ("sebi", "schemes"):
        assert (
            client.post("/ask", json={"question": "who is eligible?", "corpus": corpus}).status_code
            == 200
        )
    assert client.llm.calls == 2  # same question, different corpus: not a cache hit


def test_feedback_rate_limit_per_ip(client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(extras, "feedback_limiter", main.DailyLimiter(2))
    body = {"question": "q?", "answer": "a", "corpus": "schemes", "vote": "up"}
    h = {"x-forwarded-for": "1.2.3.4"}
    for _ in range(2):
        assert client.post("/feedback", json=body, headers=h).status_code == 200
    assert client.post("/feedback", json=body, headers=h).status_code == 429
    other = {"x-forwarded-for": "5.6.7.8"}
    assert client.post("/feedback", json=body, headers=other).status_code == 200


def test_feedback_roundtrip_and_doc_ids_are_validated(client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(extras, "feedback_limiter", main.DailyLimiter(10))
    body = {"question": "q?", "answer": "a [1]", "corpus": "schemes", "vote": "down"}
    assert client.post("/feedback", json=body).status_code == 200
    assert client.post("/feedback", json={**body, "vote": "meh"}).status_code == 422
    s = client.get("/feedback/summary").json()
    assert s["total"] == 1 and s["down"] == 1 and s["recent"][0]["question"] == "q?"
    assert client.get("/docs/schemes/..%2Fsecret.pdf").status_code == 404
    assert client.get("/docs/schemes/nope.pdf").status_code == 404
    assert client.get("/docs/crypto/x.pdf").status_code == 422
