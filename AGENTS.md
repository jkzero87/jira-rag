# AGENTS.md — jira-rag

RAG over 61,909 Apache Spark JIRA issues: local PostgreSQL + pgvector, a local 27B model and retrievers on a single RTX 5060 Ti (16 GB). Facts about this repo plus the shared task protocol.

## Environment
- Venv: `.venv` (Python 3.12.13) — use `.venv/bin/python` and `.venv/bin/python -m pytest`. Requirements: `requirements.txt` (API + GPU), `requirements-api.txt` (API/tests, no torch), `requirements-gpu.txt`, `requirements-dev.txt`.
- Tests: `.venv/bin/python -m pytest -q -m "not local"` — 26 passed, 0 failed, 1 deselected, in 1.85 s (27 tests collected; measured 2026-12-02). `local`-marked tests need Postgres/GPU/27B/Docker; CI runs the same command (pytest.ini: `local` marker = Postgres/GPU/27B/Docker).
- Needs Postgres/pgvector (schema `jira`, see `sql/`) for ingest/embed/retrieval; not needed for the pytest suite.
- Needs GPU (CUDA, torch 2.14.0+cu130) for embedder Qwen3-Embedding-4B + reranker bge-reranker-v2-m3; needs the 27B llama-server (127.0.0.1:8092) for parse/generation. The 27B and the retrieval models never run at once (16 GB VRAM).
- `src/jira_rag/` — Python package: ingest, embed, query_parse, retrieve, api, generate, metrics
- `tests/` — CI tests (+ `local`-marked); `eval/` — retrieval/generation eval + results; `scripts/` — refresh + issue-router experiments
- `sql/` — schema, FTS, medallion (bronze/silver/gold); `docs/` — journal, decisions, metrics
- `data/`, `research/`, `notes/`, `logs/`, `scratch/` — artifacts and scratch work

## How a task is done here
1. Before each step of a numbered task, print `STEP k/N`.
2. Change only the files the task names. Never move, rename or delete files, not even temporarily.
   If something blocks you, stop and report what blocked you.
3. Commit with `git add <exact paths>` (never `-a`); never push.
4. If a test from the task fails, fix the code, never the test, unless the task says the test is yours to write.
5. End with a VERIFY block: the verification commands you ran and their real output.
