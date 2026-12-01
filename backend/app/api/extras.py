"""Endpoints behind the UI extras: source PDFs, answer feedback, and the retrieval explainer."""

from __future__ import annotations

import json
import re
import time
from functools import cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.api.limits import DailyLimiter, client_ip
from app.config import settings

router = APIRouter()
Corpus = Literal["sebi", "schemes"]
DOC_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
FEEDBACK_MAX_BYTES = 5_000_000  # stop appending past this; it is a local JSONL, not a database
explain_limiter = DailyLimiter(200)  # CPU-only, but it runs the cross-encoder on 30 passages
feedback_limiter = DailyLimiter(settings.feedback_limit_per_day)


# ---------- source PDFs (inline viewer) ----------


@cache
def _pdf_paths(corpus: str) -> dict[str, Path]:
    root = settings.corpus_dir(corpus)
    meta = root / "metadata.jsonl"
    if not meta.exists():
        return {}
    raw = (root / "raw").resolve()
    out = {}
    for line in meta.open(encoding="utf-8"):
        if line.strip():
            m = json.loads(line)
            p = Path(m["pdf_path"]).resolve()
            if p.is_relative_to(raw) and p.exists():  # never serve outside the corpus folder
                out[m["doc_id"]] = p
    return out


@router.get("/docs/{corpus}/{doc_id}.pdf")
def source_pdf(corpus: Corpus, doc_id: str) -> FileResponse:
    if not DOC_ID.match(doc_id) or doc_id not in _pdf_paths(corpus):
        raise HTTPException(404, "No such document.")
    return FileResponse(
        _pdf_paths(corpus)[doc_id],
        media_type="application/pdf",
        headers={"Content-Disposition": "inline", "Cache-Control": "public, max-age=86400"},
    )


# ---------- feedback ----------


class FeedbackIn(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(max_length=6000)
    corpus: Corpus
    vote: Literal["up", "down"]
    chunk_ids: list[str] = Field(default_factory=list, max_length=10)
    comment: str = Field("", max_length=500)


def _feedback_path() -> Path:
    return settings.data_dir / "feedback.jsonl"


def _feedback_limited(request: Request) -> None:
    ok, _ = feedback_limiter.hit(client_ip(request))
    if not ok:
        raise HTTPException(429, "Daily feedback limit reached. Try tomorrow.")


@router.post("/feedback")
def feedback(fb: FeedbackIn, _: None = Depends(_feedback_limited)) -> dict:
    p = _feedback_path()
    if p.exists() and p.stat().st_size > FEEDBACK_MAX_BYTES:
        raise HTTPException(507, "Feedback store is full.")
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **fb.model_dump()}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True}


@router.get("/feedback/summary")
def feedback_summary(limit: int = 30) -> dict:
    p = _feedback_path()
    rows = [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()] if p.exists() else []
    recent = [
        {k: r[k] for k in ("ts", "question", "vote", "corpus", "comment")}
        for r in rows[::-1][:limit]
    ]
    return {
        "total": len(rows),
        "up": sum(r["vote"] == "up" for r in rows),
        "down": sum(r["vote"] == "down" for r in rows),
        "recent": recent,
    }


# ---------- retrieval explainer ----------


class ExplainIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    corpus: Corpus = "schemes"


def _explain_limited(request: Request) -> None:
    ok, _ = explain_limiter.hit(client_ip(request))
    if not ok:
        raise HTTPException(429, "Daily limit for the retrieval explainer reached.")


@router.post("/explain")
def explain(req: ExplainIn, _: None = Depends(_explain_limited)) -> dict:
    """Every stage's view of the same question: BM25 and dense ranks, the RRF fusion, and the
    cross-encoder's final top 10. Lets you see why a passage won."""
    from app.retrieval import pipeline
    from app.retrieval.fusion import rrf
    from app.retrieval.reranker import RerankingRetriever

    n = settings.fusion_candidates
    t = time.perf_counter()
    dense = pipeline.dense("structure", req.corpus).retrieve(req.question, n)
    sparse = pipeline.bm25("structure", req.corpus).retrieve(req.question, n)
    fused = rrf([dense, sparse], settings.rrf_k)
    pool = fused[: max(settings.rerank_candidates, 10)]
    reranked = RerankingRetriever(None, pipeline.cross_encoder()).rerank(  # type: ignore[arg-type]
        req.question, pool, 10
    )
    ms = round((time.perf_counter() - t) * 1000)

    def ranks(hits):
        return {h.chunk_id: (i + 1, round(h.score, 4)) for i, h in enumerate(hits)}

    d, s, f = ranks(dense), ranks(sparse), ranks(fused)
    rows = []
    for i, h in enumerate(reranked, 1):
        c = h.chunk
        rows.append(
            {
                "rank": i,
                "chunk_id": c["chunk_id"],
                "title": c["title"],
                "scheme": c.get("department", ""),
                "snippet": c["text"][:220],
                "rerank": round(h.score, 4),
                "rrf_rank": f.get(h.chunk_id, (None, None))[0],
                "rrf": f.get(h.chunk_id, (None, None))[1],
                "dense_rank": d.get(h.chunk_id, (None, None))[0],
                "dense": d.get(h.chunk_id, (None, None))[1],
                "bm25_rank": s.get(h.chunk_id, (None, None))[0],
                "bm25": s.get(h.chunk_id, (None, None))[1],
            }
        )
    return {
        "question": req.question,
        "corpus": req.corpus,
        "candidates": {
            "dense": len(dense),
            "bm25": len(sparse),
            "fused": len(fused),
            "reranked": len(pool),
        },
        "threshold": settings.relevance_threshold,
        "ms": ms,
        "rows": rows,
    }
