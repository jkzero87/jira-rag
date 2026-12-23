# jira-rag

[![ci](https://github.com/jkzero87/jira-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/jkzero87/jira-rag/actions/workflows/ci.yml)

A retrieval-augmented generation system over the Apache Spark JIRA: 61,909 issues
ingested from the public Jira REST API into local PostgreSQL + pgvector, queried
end-to-end by a local 27B model on a single 16 GB GPU. Everything runs offline;
no external API is called at query time.

This is a portfolio project: the goal is a working, measured, well-documented
RAG. It also runs as an HTTP API in Docker (section 9). Scope and limitations
are documented in [NEXT.md](NEXT.md).

**Chapter 1: issue router.** The idea comes from real L2 support work: deciding which L3 team should get each ticket. A router trained on ~60,000 public Apache Spark issues predicts which component (team) owns a new issue. Measured on 2024-2026 issues that were never used to build or tune it:

- **When it is confident, it routes on its own:** 28.2% of issues, with 92.6% of them correct.
- **Overall it picks the right component 74.6% of the time.** With a looser threshold it auto-routes 72.3% of issues at 81.5% precision.
- **A local 27B LLM as tie-breaker did not beat it.** On the doubtful issues it was level with the router at best and would cost ~21 GPU hours on the test set, so the simple model stays and doubtful issues go to a person.

Every experiment, including the negative ones, is in the [research journal](docs/router_journal.md).

---

## 1. Dataset and infrastructure

All components run locally:

| Component | Choice | Notes |
|---|---|---|
| Database | PostgreSQL 16.15 + pgvector | schema `jira`, see [sql/](sql/) |
| Corpus | 61,909 Apache Spark JIRA issues | `jira.issues`, ingested from the public Jira REST API |
| Embedder | Qwen3-Embedding-4B, 1024-dim, bf16 (retrieval falls back to fp32 if bf16 fails to load) | runs on CUDA during retrieval |
| Reranker | BAAI/bge-reranker-v2-m3, fp32, `max_length=512` | runs on CUDA during retrieval |
| Parser / generator | Qwen3.8-27B (GGUF: `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`) via llama.cpp `llama-server` on port 8092 | runs alone, in its own phase |
| GPU | 1× NVIDIA RTX 5060 Ti, 16 GB | the 27B + embedder + reranker need ~25 GB together, so they never run simultaneously |

Database layout ([sql/001_schema.sql](sql/001_schema.sql)):

- `jira.issues` — one row per issue: `issue_key`, `project`, `summary`,
  `description`, `issue_type`, `priority`, `status`, `resolution`, `created`,
  `updated`, `resolutiondate`, `raw` (full API JSON), `ingested_at`,
  `date_suspect`.
- `jira.issue_chunks` — chunked text with embeddings: `chunk_id`,
  `issue_key`, `strategy`, `chunk_index`, `content`, `token_count`,
  `embedding vector(1024)`, `embedded_at`; unique on
  `(issue_key, strategy, chunk_index)`; FK to `jira.issues` with
  `ON DELETE CASCADE`.

Supporting SQL:

- [sql/002_fts.sql](sql/002_fts.sql) — generated `fts tsvector` column
  (`summary=A || description=B`) plus a GIN index, for keyword ranking via
  `ts_rank_cd`.
- [sql/003_lexeme_df.sql](sql/003_lexeme_df.sql) — per-lexeme document
  frequencies from `ts_stat`; the hybrid search keeps only rare question
  lexemes (`ndoc < 2%` of issues) in the keyword query so common words don't
  dilute the fusion.

Python dependencies: see [requirements.txt](requirements.txt).

License: the [MIT LICENSE](LICENSE) covers the code in this repository, not
the Apache JIRA data ingested from the public Jira REST API.

## 2. Architecture

<!-- source: NEXT.md ("Scope", "Rule: retrieval experiments on GPU, 27B stopped"), src/jira_rag/ module layout -->

The system runs in three phases; the phase separation is a deliberate design
constraint, not an accident:

```
            +------------------------------------------+
            |   Phase 1: parse (27B llama-server)      |
            |   question -> structured filter form    |
            +-------------------+----------------------+
                                |  form (JSON)
            +-------------------v----------------------+
            |   Phase 2: retrieval (embedder +         |
            |   reranker on GPU, 27B STOPPED)          |
            |   form -> SQL WHERE -> vector top-20     |
            |   -> bge-reranker-v2-m3 -> RRF blend     |
            +-------------------+----------------------+
                                |  top-10 issue keys
            +-------------------v----------------------+
            |   Phase 3: generation (27B llama-server) |
            |   fetches descriptions from Postgres,   |
            |   top-10 + question -> answer w/        |
            |   [SPARK-xxxxx] citations               |
            +------------------------------------------+
```

1. **Parse** (`src/jira_rag/query_parse.py`): the 27B extracts a structured
   filter form from the question using JSON-schema mode
   (`priority`, `issue_type`, `open`, `resolution`, `created_from`,
   `created_to`, `text_terms`).
2. **Retrieval** (`src/jira_rag/retrieve.py`): the form becomes a SQL `WHERE`
   clause; vector search (Qwen3-Embedding-4B) takes the top-20 candidates;
   the bge-reranker-v2-m3 reranks them; final ranking is an RRF fusion
   (k=60) of vector rank and rerank rank. The reranker is used **only when
   the parser produced no `WHERE` clause** — filtered questions return the
   vector order unchanged.
3. **Generation** (phase-3 eval scripts in [eval/](eval/)): the 27B answers
   from the top-10 issues with inline `[SPARK-xxxxx]` citations.

Because the 27B, embedder and reranker cannot co-fit in 16 GB, the phases run
in turns: retrieval experiments always run with the 27B server stopped, and
parse runs require it up. Reruns that only need search/rerank use a parse
cache keyed by a parser fingerprint (see Limitations).

Code modules in [src/jira_rag/](src/jira_rag/): `ingest.py`, `embed.py`,
`query_parse.py`, `retrieve.py`, `metrics.py`.

## 3. Retrieval results

<!-- source: eval/results/2026-09-28_e4f9511_baseline.json (CPU), eval/results/2026-09-28_788dc8b_baseline.json (GPU) -->

Evaluation: 40 gold questions from [eval/gold.jsonl](eval/gold.jsonl)
(15 lookup, 15 topic, 10 filtered), each with one or more expected issues
(104 gold keys total). `k=10` candidates, embedder dim 1024.
The retrieval numbers in this section (recall@5, recall@10, MRR) were measured on the 59,227-issue snapshot and have not been re-run on the 61,909-issue corpus.

Strategy progression (recall@10 and MRR, overall and by type):

| Strategy (cumulative) | Scope | n | recall@5 | recall@10 | MRR |
|---|---|---:|---:|---:|---:|
| `summary_only` — vector on summary text | overall | 40 | 0.3854 | 0.5037 | 0.4709 |
| `summary_desc` — vector on summary + description | overall | 40 | 0.4571 | 0.5535 | 0.5147 |
| `summary_desc_filtered` — + parser-driven SQL `WHERE` | overall | 40 | 0.6519 | 0.7390 | 0.7202 |
| `summary_desc_rerank` — + bge-reranker-v2-m3 (routed) | overall | 40 | 0.7115 | 0.7790 | 0.7567 |

Note: G07 was a few-shot example in the parser prompt, so its score was not
valid; it has been replaced in the prompt. The numbers below were measured
with the old prompt and have not been re-run with the new one; they are
recomputed without G07 by
[eval/recall_without_g07.py](eval/recall_without_g07.py).

Overall, without G07:

| Strategy (cumulative) | Scope | n | recall@5 | recall@10 | MRR |
|---|---|---:|---:|---:|---:|
| `summary_only` — vector on summary text | overall | 39 | 0.3825 | 0.4910 | 0.4573 |
| `summary_desc` — vector on summary + description | overall | 39 | 0.4560 | 0.5421 | 0.5193 |
| `summary_desc_filtered` — + parser-driven SQL `WHERE` | overall | 39 | 0.6429 | 0.7323 | 0.7131 |
| `summary_desc_rerank` — + bge-reranker-v2-m3 (routed) | overall | 39 | 0.7041 | 0.7733 | 0.7505 |

By type, `summary_desc_rerank` (chosen configuration):

| Type | n | recall@5 | recall@10 | MRR |
|---|---:|---:|---:|---:|
| lookup | 15 | 0.9333 | 0.9333 | 0.7522 |
| topic | 15 | 0.3667 | 0.5300 | 0.5990 |
| filtered | 10 | 0.8958 | 0.9208 | 1.0000 |

<!-- source: eval/results/2026-09-28_788dc8b_baseline.json, summary_desc_rerank (overall + by_type) -->

Key observations:

Note: an earlier offline replay that reused cached candidate lists scored MRR 0.7701; the numbers above are the live run.

- The parser-driven `WHERE` clause is the biggest single gain: recall@10
  0.5535 → 0.7390, MRR 0.5147 → 0.7202.
- The reranker adds recall@10 0.7390 → 0.7790 and MRR 0.7202 → 0.7567
  (+0.0400 / +0.0365). It is routed: only applied when there is no `WHERE`
  clause, which is why filtered-type MRR stays perfect (1.0000) — the routed
  path returns the vector order unchanged.
- Rerank vs. filtered (per question, same run): 5 worse, 9 better, 26 equal by MRR.
- Topic questions remain the weak spot (recall@10 0.5300): they have no
  structured filters, so they rely entirely on dense retrieval + rerank.

Chosen configuration (`summary_desc_rerank`): m3 fp32, 6 threads,
N=20 candidates, RRF k=60 blend of vector rank and rerank rank (1-based),
`RERANK_DESC_CHARS=500`, `max_length=512`
([src/jira_rag/retrieve.py](src/jira_rag/retrieve.py) L188–L190).

### CPU vs GPU

<!-- source: NEXT.md ("GPU results"), eval/results/2026-09-28_e4f9511_baseline.json, eval/results/2026-09-28_788dc8b_baseline.json -->

Same settings on CPU vs CUDA (`summary_desc_rerank`, 40 questions, fp32 m3,
N=20, RRF k=60):

| Metric | CPU (e4f9511) | GPU (788dc8b) |
|---|---:|---:|
| rerank recall@10 | 0.7790 | 0.7790 |
| rerank MRR | 0.7576 | 0.7567 |
| eval wall time | 1253 s | 55 s |

Quality is identical (MRR delta 0.0009, within run-to-run noise); the win is
~23× wall time. GPU per-question averages: vector 0.1483 s, rerank 0.2781 s.

## 4. Generation results

<!-- source: eval/results/answers_3d5a427.json (commit 3d5a427), eval/results/grade_3d5a427.json (graded at df5a31e) -->

Generation settings: temperature 0.0, `max_tokens` 1024, thinking off,
`desc_chars` 1500. Each of the 40 questions received its top-10 issues with
summaries plus descriptions cut to 1500 chars (avg 6,212 chars of context per
question).

Overall:

| Metric | Value |
|---|---:|
| n | 40 |
| hit (answer cites a gold issue) | 39 / 40 (0.975) |
| gold-in-context ceiling | 39 / 40 (only G19 missed retrieval) |
| hit on ceiling | 39 / 39 (1.000) |
| invented citations (keys not in context) | 0 |
| `from_text` citations (key absent from context keys, found inside a context's issue text) | 1 |
| answers with no citation | 0 |
| avg citation ratio (cited / context keys) | 0.503 |
| questions citing every context | 6 / 40 |
| avg seconds / question | 7.48 |
| avg completion tokens | 199.6 |
| total generation time | 299.1 s (~5.0 min) |
| total prompt tokens | 106,165 |
| total completion tokens | 7,983 |

G07 is among the 40 questions and is affected by the same parser-prompt leak
(see section 3), so its score is also not valid.

By type:

| Type | n | hit | cite ratio | cited all | avg s | avg completion tokens |
|---|---:|---:|---:|---:|---:|---:|
| filtered | 10 | 10/10 | 0.740 | 6/10 | 4.12 | 96.9 |
| lookup | 15 | 14/15 | 0.300 | 0/15 | 7.02 | 154.9 |
| topic | 15 | 15/15 | 0.547 | 0/15 | 10.17 | 312.7 |

Interpretation:

- **Zero invented citations.** The model never cites an issue key that was
  not among the provided contexts; the single exception is a `from_text`
  citation (see below).
- **The only failure is a retrieval miss, not a generation failure.** G19
  (missing R package for SparkR CRAN checks) is the only question whose gold
  `SPARK-17191` never reached the contexts, so it was unreachable — the model
  honestly said so and cited 5 legitimate in-context issues instead. On the
  39 questions where the gold was in context, every one hit.
- **Citation density tracks question type.** Filtered (list) questions cite
  nearly all contexts (avg 0.74) and are the fastest (4.12 s) and shortest
  (96.9 completion tokens). Lookups cite ~30% of contexts — a single key is
  usually enough (e.g. G09 answers "3.9.6 [SPARK-59652]" from one context out
  of ten). Topic answers are the longest (312.7 tokens) and the slowest
  (10.17 s) because they synthesize several causes.
- The one `from_text` citation: G36 cited `SPARK-31475`, which was not one of
  the context issue keys but appears inside the description of context issue
  `SPARK-33933` ("introduced in SPARK-31475"). That is why the citation
  grader counts `from_text` separately: the key is grounded in the provided
  text, not invented.

## 5. Examples

Four real cases, reproduced verbatim (questions and model answers unedited),
with the retrieved issue lists and grading verdicts — see
[examples.md](examples.md):

| Case | Type | Question (short) | Outcome |
|---|---|---|---|
| [G01](examples.md) | topic | OOM during shuffle — known causes? | hit; 7 causes, cites 8/10 contexts; one hedged sentence goes beyond the source (see Limitations) |
| [G09](examples.md) | lookup | Newest ZooKeeper version Spark is moving to? | hit; answer is one sentence citing one context (cite ratio 0.1) |
| [G23](examples.md) | filtered | Blocker bugs filed since June 2026, still open? | hit; lists exactly the 2 matching issues, cites 2/2 |
| [G19](examples.md) | lookup | SparkR CRAN checks fail: missing R package? | miss in retrieval (gold never in context); model honestly says the provided issues don't identify it |

## 6. Decisions and rejected options

<!-- source: NEXT.md ("Chosen configuration", "Rejected configurations", "Rule: retrieval experiments on GPU, 27B stopped") -->

### Chosen

| Decision | Rationale |
|---|---|
| Rerank only when there is no `WHERE` clause (routed) | Filtered questions already have a strong deterministic filter; reranking them gains nothing and filtered MRR stays 1.0000 |
| RRF blend of vector rank + rerank rank (k=60) | Pure rerank over-weights short summaries and loses on topic questions |
| bge-reranker-v2-m3, fp32, max_length=512 | Best tested quality; N=20 candidates |
| Run 27B / embedder / reranker in turns | They need ~25 GB together; 16 GB is fixed |
| Parse cache keyed by parser fingerprint | The 27B is not deterministic across server sessions; see Limitations |

### Rejected (tested)

| Option | Result |
|---|---|
| Keyword hybrid (`summary_desc_hybrid`, RRF of vector + FTS `websearch_to_tsquery`) | Overall MRR 0.6475–0.6496, worse than the filtered baseline 0.7202; the keyword list adds noise on topic questions |
| Tail rescue (`summary_desc_rescue`, m=1): fill top-10 tail with keyword hits | Matches baseline exactly (0 worse, 0 better); no gain |
| Pure rerank (no RRF blend) | Worse than blended RRF on topic questions |
| bge-reranker-base (smaller model) | Lower quality than m3 (d500 scores diverge by ~0.05 on average, flipping several top-10 slots) |
| int8 torch quantization of m3 | Scores diverge from fp32 by ~0.01–0.03, flipping 2–3 top-10 slots per question; not worth the accuracy loss |
| ONNX runtime for the reranker | Scores match fp32 torch to ~1e-4, but no throughput gain at batch 20 on CPU (torch 6 threads ≈ ONNX 6 threads) |

Other parked retrieval ideas (larger candidate pool N=40/80, cross-encoder
distillation, held-out question set) are listed under "Parked" in
[NEXT.md](NEXT.md).

## 7. Limitations

<!-- source: NEXT.md, eval/gold.jsonl, eval/results/grade_3d5a427.json, examples.md (G01) -->

- **Small gold set, and it was used during tuning.** All 40 questions in
  [eval/gold.jsonl](eval/gold.jsonl) were also the set used to pick
  strategies and configurations; the reported numbers are in-sample and
  overfitting risk is real. There is no held-out set yet. G07 is worse still:
  it was a few-shot example in the parser prompt, so its score was not valid
  (section 3).
- **`hit` measures citation, not fidelity.** The grader checks whether the
  answer cites a gold issue key and whether all cited keys are in context. It
  does not check that the prose is true to the source: in G01 one sentence
  ("potentially due to inefficient execution plans..." on SPARK-22438) is the
  model's own hedged speculation, and the citation check does not catch it.
  (The `from_text` citation in G36 *is* grounded — the key appears in a
  context issue's description — which is why it is counted separately from
  invented citations.)
- **The parser is not deterministic across llama-server sessions.** With
  identical requests, a different server process produced different filter
  forms for G22, and one session gave `text_terms: ["S3", "S3A"]` while the other gave `["S3"]` for G35. Within one
  server session the parser is stable (10/10 identical for both). That is why
  the parse cache is keyed by a fingerprint
  (`sha256(query_parse.py source + "|" + server model name)`) instead of the
  git commit, and a stale cache is refused rather than silently scored.
  Suspect causes (KV cache reuse / MTP) are documented but not pursued.
- **The API runs retrieval on CPU.** The 27B keeps the GPU, so `/search` takes
  ~16–23 s and `/ask` ~40 s per question on this machine (section 9); with the
  27B stopped, retrieval on CUDA is ~23× faster. See
  [docs/decisions/0001](docs/decisions/0001-retrieval-on-cpu.md).
- **16 GB VRAM forces phased execution** — the 27B, embedder and reranker
  never run at the same time; retrieval experiments must stop the 27B server.

## 8. How to reproduce

<!-- source: requirements.txt, sql/, NEXT.md ("Rule: retrieval experiments on GPU, 27B stopped") -->

1. **Prerequisites:** PostgreSQL with pgvector; NVIDIA GPU with CUDA (tested:
   RTX 5060 Ti, 16 GB, `torch==2.14.0+cu130`); llama.cpp `llama-server`
   serving `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` on `127.0.0.1:8092`;
   Qwen3-Embedding-4B and bge-reranker-v2-m3 (Hugging Face).
2. **Dependencies:** `pip install -r requirements.txt` (includes the CUDA
   torch wheel).
3. **Database:** create the schema from [sql/001_schema.sql](sql/001_schema.sql),
   then apply [sql/002_fts.sql](sql/002_fts.sql) (FTS column + GIN index) and
   [sql/003_lexeme_df.sql](sql/003_lexeme_df.sql) (lexeme document
   frequencies). The corpus is 61,909 Apache Spark JIRA issues, ingested via
   [src/jira_rag/ingest.py](src/jira_rag/ingest.py).
4. **Embeddings:** chunk and embed with [src/jira_rag/embed.py](src/jira_rag/embed.py)
   (Qwen3-Embedding-4B, 1024-dim).
5. **Retrieval eval:** `eval/run_eval.py` — parses all 40 questions with the
   27B (or reuses a fingerprint-matching parse cache), then runs each
   retrieval strategy on GPU **with the 27B server stopped** so the embedder
   and reranker get the VRAM. Results land in [eval/results/](eval/results/).
   The CPU vs GPU comparison in Section 3 used this exact split.
6. **Generation eval:** build contexts with `eval/build_contexts.py`
   (top-10 per question, descriptions cut to 1500 chars), then
   `eval/generate_answers.py` (27B, temperature 0.0, `max_tokens` 1024) and
   `eval/grade_answers.py` (hit, invented citations, `from_text`, no
   citation, seconds/tokens — overall and by type) against
   [eval/gold.jsonl](eval/gold.jsonl).
7. **Medallion layers (no GPU):** apply [sql/020_bronze.sql](sql/020_bronze.sql),
   run a full ingest once with
   `PYTHONPATH=src .venv/bin/python -m jira_rag.ingest_bronze` (all fields and
   changelog, ~45 min, resumable), then refresh bronze, silver and gold with
   `.venv/bin/python scripts/refresh.py`. The refresh fetches only issues
   updated since the last finished run (seconds), rebuilds
   [sql/030_silver.sql](sql/030_silver.sql) and
   [sql/040_gold.sql](sql/040_gold.sql), and regenerates
   [docs/metrics.md](docs/metrics.md). `--full` refetches every issue;
   `--profile` also regenerates [docs/data_profile.md](docs/data_profile.md).
   Neither mode removes issues deleted or moved out of SPARK. These layers do
   not touch `jira.issues`, which the RAG still reads.

Results referenced in this README:

| Artifact | File |
|---|---|
| Retrieval metrics (CPU / GPU) | [eval/results/2026-09-28_e4f9511_baseline.json](eval/results/2026-09-28_e4f9511_baseline.json), [eval/results/2026-09-28_788dc8b_baseline.json](eval/results/2026-09-28_788dc8b_baseline.json) |
| Generated answers (commit `3d5a427`) | [eval/results/answers_3d5a427.json](eval/results/answers_3d5a427.json) |
| Graded generation results | [eval/results/grade_3d5a427.json](eval/results/grade_3d5a427.json) |
| Real cases | [examples.md](examples.md) |
| Gold set (40 questions) | [eval/gold.jsonl](eval/gold.jsonl) |
| Open next steps | [NEXT.md](NEXT.md) |

## 9. Run it as an API (Docker)

<!-- source: docker-compose.yml, Dockerfile, src/jira_rag/api.py, runs of 2026-11-18 -->

One container: `api` (FastAPI + uvicorn). It joins the external Docker
network of `de_postgres` (PostgreSQL 16 + pgvector, the single source of
truth — its compose lives in `~/de-postgres`) and reaches the database by
container name (`PGHOST=de_postgres`, port 5432). The 27B stays on the host
GPU as `llama-server` and is reached as `host.docker.internal:8092`,
protected by an API key. Design choices and the alternatives that were
rejected are in [docs/decisions/](docs/decisions/).

### Quickstart

~~~
cp .env.example .env          # fill the PG* values and LLAMA_API_KEY
docker compose up -d --build
curl -s localhost:8000/health   # {"status":"ok"}
~~~

Interactive API docs: http://localhost:8000/docs

| Endpoint | What it does |
|---|---|
| `GET /health` | liveness check (used by the Docker healthcheck) |
| `POST /search` | question → parsed filters → vector search → routed rerank → top-k issue keys with scores |
| `POST /ask` | `/search` + answer from the 27B with `[SPARK-xxxxx]` citations, split into `citations` and `invented_citations` |

Both POST endpoints return `parse_error: true` when the 27B parser failed and no
filters were applied, and `seconds` per stage. `/ask` returns 503 when the
answer model is unreachable.

### Real example (gold question G06; answer shortened)

~~~
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Which ZooKeeper bumps in Spark were done to fix known security holes?"}'
~~~

~~~json
{
  "answer": "... Upgrade to 3.4.14: To fix vulnerabilities referenced in CVE-2019-0201 [SPARK-29252]. ... Note: [SPARK-34110] (upgrade to 3.6.2) was to fix a JDK 14 compatibility issue, not a security hole. ...",
  "citations": ["SPARK-29252", "SPARK-35305", "SPARK-40758", "SPARK-57343", "SPARK-34110", "SPARK-35954", "SPARK-49844", "SPARK-54715"],
  "invented_citations": [],
  "parse_error": false,
  "seconds": {"parse": 8.675, "vector": 7.987, "rerank": 15.597, "generate": 10.261}
}
~~~

Same 8 citations as the September phase-3 eval for G06, and none invented.

### Measured latency (single runs, retrieval on CPU — see [0001](docs/decisions/0001-retrieval-on-cpu.md))

| Call | Where | parse | vector | rerank | generate | total |
|---|---|---:|---:|---:|---:|---:|
| `/search` G06, warm | host venv | 3.1 s | 3.7 s | 11.5 s | — | 18.3 s |
| `/search` G06, warm | container | 3.7 s | 3.3 s | 8.8 s | — | 15.9 s |
| `/ask` G06, first call (models loading) | container | 8.7 s | 8.0 s | 15.6 s | 10.3 s | 42.5 s |

### Data and model weights

- **The database is the shared `de_postgres` database** (single source of
  truth; its compose lives in `~/de-postgres`). This compose does not create
  it. Load data by running `src/jira_rag/ingest.py` (public Apache Jira REST
  API, no auth) and `src/jira_rag/embed.py` (needs CUDA) against it — from
  the host, `PGHOST=127.0.0.1 PGPORT=5432`; from the API container, the host
  is `de_postgres`.
- **Model weights are mounted from `./.hf`**, not baked into the image, and the
  container runs offline (`HF_HUB_OFFLINE=1`). Download them once on the host:
  `HF_HOME=.hf hf download Qwen/Qwen3-Embedding-4B` and
  `HF_HOME=.hf hf download BAAI/bge-reranker-v2-m3`.

### Run with Docker

The API image is also published to GitHub Container Registry on every push to
`main` (the `publish` job in [ci.yml](.github/workflows/ci.yml)). Pull and run
it directly, instead of building it with `docker compose`:

```bash
docker pull ghcr.io/jkzero87/jira-rag-api:latest

docker run -d --name jira-rag \
  -p 8000:8000 \
  -e JIRA_RAG_API_KEY="<your-api-key>" \
  -e PGHOST="<host>" \
  -e PGPORT="<port>" \
  -e PGDATABASE="<database>" \
  -e PGUSER="<user>" \
  -e PGPASSWORD="<password>" \
  -v ~/.cache/huggingface:/models \
  ghcr.io/jkzero87/jira-rag-api:latest
```

The placeholders above match the names in [.env.example](.env.example); fill in
your real values. The model weights are not baked into the image because of
their size: the image sets `HF_HOME=/models` and `HF_HUB_OFFLINE=1`, so mount
your host Hugging Face cache at `/models`. The container runs as uid 1000, so
the host directory must be readable by that uid (download the models there
first, e.g. `hf download Qwen/Qwen3-Embedding-4B` and
`hf download BAAI/bge-reranker-v2-m3` into `~/.cache/huggingface`).

`docker compose pull && docker compose up -d` uses the published image from
the registry; `docker compose up -d --build` builds locally for development.
The compose file uses `pull_policy: always` so the local `latest` tag is never
stale; to test a local build, use a different tag (for example
`jira-rag-api:dev`), never the GHCR one.
`bash scripts/smoke.sh` verifies the full stack (health, auth, search and ask).

### Tests

`python -m pytest -q` runs 18 tests in under a second with no GPU, database or
model ([0004](docs/decisions/0004-testing-strategy.md)). CI runs them on every
push, builds the image from scratch and validates the compose file.

## Documentation

Research journal for the issue router (experiments, negative results, decisions): [docs/router_journal.md](docs/router_journal.md)

Confidence analysis for the issue router (auto-route only when confident; thresholds chosen on the 2023 validation slice): [docs/router_confidence.md](docs/router_confidence.md)

Reassignment (tossing) graph for the issue router (people's Component reassignments vs the router's errors): [docs/router_tossing.md](docs/router_tossing.md)

Label hygiene for the issue router (component renames from pre-2023 evidence, multi-component issues, rare-class balancing, SQL errors; all selection on the 2023 validation slice): [docs/router_label_hygiene.md](docs/router_label_hygiene.md)

Aging and recency for the issue router (static vs monthly retraining, recency-weighted sampling, rolling evaluation; all selection on the 2023 validation slice): [docs/router_recency.md](docs/router_recency.md)

Novelty detection for the issue router (issues whose final components are all outside the rolling model's class set: first appearances, harm at the 90% threshold, nn_sim gate; all selection on the 2023 validation slice): [docs/router_novelty.md](docs/router_novelty.md)

Hippocampus (embedding memory) for the issue router (kNN and per-component prototypes over summary_desc embeddings, blended with the rolling model; all selection on the 2023 validation slice): [docs/router_hippocampus.md](docs/router_hippocampus.md)

27B tie-breaker pilot for the issue router (the local 27B choosing among the router's top-5 on low-confidence issues; two validation samples of 200; negative result): [docs/router_tiebreak.md](docs/router_tiebreak.md)
Data dictionary: docs/data_dictionary.md
