# SchemeSathi

**A retrieval-augmented question-answering system over official Indian government documents.** It answers questions about central welfare schemes (and SEBI securities circulars) using only text retrieved from the source PDFs, cites every claim back to the exact passage and page, and says "not found" instead of guessing when the documents don't cover a question.

The retrieval, fusion, reranking, citation checking and evaluation are written from scratch: no LangChain or LlamaIndex in the pipeline.

| Corpus | Source | Indexed |
|---|---|---|
| `schemes` | Guidelines, FAQs and factsheets for 15 central schemes (PM-KISAN, PM-KMY, PM-JAY, PMAY, PMAY-U, PM Ujjwala, APY, PMJJBY, PMSBY, Sukanya Samriddhi, PM Vishwakarma, PM SVANidhi, NSAP, Stand-Up India, MGNREGA), downloaded from `.gov.in` / `.nic.in` | 20 PDFs → 543 chunks |
| `sebi` | SEBI circulars scraped from sebi.gov.in | 299 circulars → 2,151 chunks |

## How it works

```mermaid
flowchart LR
    subgraph Ingestion [offline]
      A[Official PDFs] --> B[PyMuPDF parse<br/>+ clean]
      B --> C[Structure-aware<br/>chunker]
      C --> D[(Qdrant<br/>bge-small vectors)]
      C --> E[(BM25 index)]
    end
    subgraph Query [per question]
      Q[Question + corpus] --> D & E
      D -->|top 50| F[RRF fusion]
      E -->|top 50| F
      F -->|top 10| G[Cross-encoder<br/>rerank]
      G -->|top 5| H{Relevance<br/>gate}
      H -->|below threshold| N[Not found<br/>no LLM call]
      H -->|pass| L[LLM answers from<br/>numbered excerpts]
      L --> V[Citation check]
      V --> R[Answer + citations<br/>+ per-stage latency]
    end
```

### 1. Ingestion

- **Collection.** `ingest_schemes.py` downloads a fixed list of official scheme documents (TLS verified with the OS trust store via `truststore`, PDF magic bytes checked, content-hashed IDs). `ingest.py` scrapes SEBI circulars with a robots.txt check and 1–2 s delays. Each document gets a metadata record: title, circular number, date, scheme/department, source URL, local path.
- **Parsing.** PyMuPDF extracts text line by line with page numbers. Cleaning removes page numbers, running headers/footers (lines repeated on ≥60% of pages) and signature blocks. Scanned PDFs with no text layer are skipped.
- **Chunking.** Government documents are numbered (`3.`, `3.2.`, `5.2.3.`, `(a)`). The structure-aware chunker splits at those markers, keeps each provision whole with its section heading, packs paragraphs of the same section up to ~400 tokens, merges fragments under 200 tokens with neighbours, and falls back to sentence/word splitting with 15% overlap for oversized blocks. Every chunk carries its document ID, title, section path and page list, which is what later becomes a citation. A fixed-window naive chunker is kept for comparison.

### 2. Indexing

Each corpus gets its own index directory (`data/` for SEBI, `data/schemes/`):

- **Dense:** `BAAI/bge-small-en-v1.5` embeddings of `title + section + text`, stored in Qdrant (embedded on-disk locally, Qdrant Cloud in deployment).
- **Sparse:** BM25 via `bm25s`, saved to disk.

### 3. Retrieval

1. **Hybrid search.** BM25 and dense search each return 50 candidates. BM25 catches exact scheme names and regulatory tokens (`PMJJBY`, `Regulation 19F(1)`) that embeddings blur; dense search catches paraphrases ("time limit" ↔ "within 30 days").
2. **Reciprocal Rank Fusion** (k = 60) merges the two lists by rank only, so the unbounded BM25 scale and cosine scale never need normalising.
3. **Cross-encoder rerank.** `BAAI/bge-reranker-base` reads the question and each of the top 10 fused passages together and outputs a 0–1 relevance score. The top 5 go forward.
4. **Relevance gate.** If the best rerank score is below the threshold (chosen by a threshold sweep on the eval set), the system returns "not found" without calling the LLM. This removes the most common route to hallucination: an LLM handed weak context.

### 4. Grounded generation and citations

- The top 5 passages are sent as numbered excerpts (`[1] title | circular | date | section` + text) with a system prompt that allows only facts from the excerpts, requires a `[n]` citation on every factual sentence, and requires an exact "not found" string when the excerpts don't answer the question. Scheme answers are organised under *what it is / who is eligible / benefits / how to apply* when the excerpts support those headings.
- **Citation check** after generation: grouped citations (`[1, 2]`) and model-specific forms (`【1】`, `【5†…】`) are normalised to `[1][5]`; numbers that don't map to a retrieved passage are stripped and counted. Each surviving citation is returned with its document ID, title, section, pages, source URL and a snippet, so every claim can be traced to the page it came from.
- **LLM chain.** Groq (`openai/gpt-oss-120b`, ~1 s) → Gemini (`gemini-3.5-flash-lite`) → Gemma (`gemma-4-26b-a4b-it`, same Google key, separate free quota) → OpenRouter model list. Each step fails over immediately on quota or outage errors, and empty model output counts as a failure. Evaluations always pin a single model so reported numbers never mix models.

### 5. Retrieval explainer

`POST /explain` runs every stage for a question and returns, for each of the final top 10 passages, its BM25 rank and score, dense rank and cosine score, RRF rank and rerank score. This shows exactly why a passage was chosen, and how often hybrid search rescues a passage one retriever missed.

## Evaluation

Only the SEBI corpus has been evaluated. The schemes corpus uses the same pipeline but has no eval set yet, so no numbers are claimed for it.

- **Eval set:** 137 questions (114 answerable, 23 unanswerable), drafted by an LLM from sampled chunks and reviewed by an LLM (not a human). Rejections are logged in `backend/eval/rejected_ids.txt`.
- **Relevance rule:** a retrieved chunk counts as a hit if it is from the gold document and contains ≥30% of the gold passage's word 5-grams, which lets different chunkers be scored on the same questions.

**Retrieval** (`backend/eval/results/2026-11-24T01-42-00.json`)

| Config | Chunking | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| dense (bge-small) | structure | 0.746 | 0.838 | 0.670 |
| BM25 | structure | **0.939** | 0.961 | 0.818 |
| hybrid (RRF) | structure | 0.833 | 0.921 | 0.725 |
| hybrid + rerank | structure | 0.882 | 0.921 | 0.832 |
| BM25 | naive | **0.939** | **0.974** | **0.845** |

**Generation** (BM25 over structure chunks, `gemini-3.5-flash-lite`)

| Metric | Value |
|---|---|
| Refusal accuracy (unanswerable) | 0.957 (22/23) |
| False refusal rate (answerable) | 0.018 |
| Answers with invalid citations | 0.000 |

**RAGAS** (earlier run on the 140-question unreviewed draft set, judged by `gemini-3.1-flash-lite` on 33 sampled answers): faithfulness 0.940, answer relevancy 0.894, context precision 0.748.

**Latency** (laptop CPU, schemes corpus, Groq): ~3–4 s end to end, of which reranking 10 candidates is ~2.5 s and generation ~1 s.

### Findings

- **BM25 beat dense and hybrid on recall.** The questions were LLM-drafted *from* specific chunks and reuse their wording, which favours keyword matching. Real users paraphrase; that is where dense retrieval and the reranker earn their place. The reranker already gives hybrid the best MRR among structure configs.
- **Hybrid scored below BM25 alone.** Equal-weight RRF lets the weaker dense list push good BM25 hits down. Weighted fusion is the next experiment.
- **Structure-aware chunking tied naive windows on recall** (0.939 Recall@5 each). Its value here is citation quality: whole provisions with section headings and page numbers.
- **Reranking is the CPU cost.** Scoring 10 instead of 30 candidates cut it from ~9.3 s to ~3.6 s for the same top 5; truncating passages to 256 tokens was faster but changed the ranking, so it was not used.

## Project structure

```
backend/
  app/
    ingestion/    scraper, local folder ingest, PDF parser, chunkers
    retrieval/    dense (Qdrant), sparse (BM25), RRF fusion, reranker, pipeline wiring
    generation/   LLM clients + fallback chain, prompts, citation check, RAG orchestration
    api/          request schemas, rate limiting, PDF / feedback / explain endpoints
    main.py       FastAPI app: /ask, /ask/stream (SSE), /health, /stats
  scripts/        ingest, ingest_schemes, chunk, build_index, search, eval drafting/review/run
  tests/          pytest: scraper, chunker, retrieval, generation, API
frontend/         Next.js client
data/             corpora, indexes, caches (gitignored)
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /ask` | `{question, corpus: schemes\|sebi, mode: dense\|bm25\|hybrid, rerank, filters}` → answer, citations, per-stage latency, tokens, top score |
| `POST /ask/stream` | Same, as Server-Sent Events: `token` events, then one `done` event with the full response |
| `POST /explain` | Per-passage BM25 / dense / RRF / rerank ranks and scores for a question |
| `GET /docs/{corpus}/{doc_id}.pdf` | The ingested source PDF a citation points to (IDs validated, paths confined to the corpus folder) |
| `POST /feedback`, `GET /feedback/summary` | Helpful / not-helpful ratings on answers |
| `GET /health`, `GET /stats?corpus=` | Liveness; document and chunk counts, index version |

Questions are limited to 500 characters and a per-IP daily quota (`RATE_LIMIT_PER_DAY`); identical questions are served from an in-memory cache.

## Run locally

```bash
python -m venv .venv && .venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
cp .env.example .env                                   # set GROQ_API_KEY and/or GEMINI_API_KEY

# schemes corpus
python backend/scripts/ingest_schemes.py
python backend/scripts/chunk.py --corpus schemes
python backend/scripts/build_index.py --corpus schemes
# SEBI corpus (optional)
python backend/scripts/ingest.py --limit 300 && python backend/scripts/chunk.py && python backend/scripts/build_index.py

uvicorn app.main:app --app-dir backend --port 8000
cd frontend && npm install && npm run dev               # http://localhost:3000
```

| Script | Purpose |
|---|---|
| `search.py "query" --mode hybrid --rerank` | Inspect retrieval with scores |
| `make_eval_draft.py --corpus schemes --model …` | LLM-drafted eval questions from sampled chunks |
| `review_eval.py` | Accept / edit / reject drafts → `eval/questions.jsonl` |
| `run_eval.py [--corpus schemes]` | Retrieval, refusal, citation and RAGAS metrics → `eval/results/` |

Tests and lint: `pytest -q && ruff check . && ruff format --check .`

## Configuration

All settings come from environment variables or `.env` (see `.env.example`); no keys are hardcoded.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY`, `GROQ_MODEL` | – , `openai/gpt-oss-120b` | First answer model |
| `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL` | – , `gemini-3.5-flash-lite`, `gemma-4-26b-a4b-it` | Second and third |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | – | Last fallback (comma-separated model list) |
| `RERANK_CANDIDATES` | 10 | Passages the cross-encoder scores |
| `RELEVANCE_THRESHOLD` | 0.1 | Minimum rerank score before the LLM is called |
| `QDRANT_URL`, `QDRANT_API_KEY` | embedded | Remote vector store for deployment |
| `RATE_LIMIT_PER_DAY` | 20 | Questions per IP per day |
| `FEEDBACK_LIMIT_PER_DAY` | 30 | Feedback votes per IP per day |

## Deployment

The backend image (`backend/Dockerfile`) bakes in both models and the BM25 indexes so cold starts never download anything; it runs on 2 GiB CPU (peak ~1.2 GiB). `docker-compose.yml` runs Qdrant, the API and the frontend together. `.github/workflows/ci.yml` runs lint and tests on every push, with an optional Cloud Run deploy job.

## Limitations

- The schemes corpus is not yet evaluated; the eval sets are LLM-drafted and LLM-reviewed, not human-reviewed.
- Some scheme documents are factsheets rather than full guidelines, so detailed eligibility questions for those schemes correctly return "not found".
- Document versions are as downloaded; rules that changed later are not reflected until re-ingestion.

---
Not legal or financial advice. Source documents belong to the issuing government bodies and SEBI; this project links to them and serves the ingested copies for citation only.
