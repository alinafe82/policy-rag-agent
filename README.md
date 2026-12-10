# Policy RAG Agent

A FastAPI service that answers policy questions against a small local document store **and refuses to answer when it cannot cite the source**. The refusal path is the actual engineering point of this repo; the answer path is the easy part.

> **Access control is not implemented.** The local document store has no tenant isolation, no per-document ACL, no row-level filtering. Anyone who can reach the API can see every document. Treat this repo as a guardrail demo, not a multi-tenant policy platform. Any production use needs source-level authorization wired in before retrieval.

## Why the refusal path matters more than the answer path

A RAG system that answers confidently without citing a source is a liability dressed up as a productivity tool. People will quote its output to make decisions; if there is no traceable source, the quoted thing is now part of the institutional record with no provenance.

So this repo's guardrail does three things, and any one of them sends the request down the refusal path:

1. Confirm the model's response cites at least one document the retriever actually returned (`src.guard.GuardRules.validate_citations`).
2. Confirm the response confidence clears the threshold (`calculate_confidence`).
3. Confirm the response does not match unsafe-answer patterns (long uncited paragraphs, "i think", "in my opinion", etc.).

Citation validation fails closed when a response includes a document-shaped ID that was not returned by retrieval (for example `[DOC-999]`). Ordinary Markdown link labels are not treated as document citations.

Refusal returns a structured response that says *what* failed, not just "I don't know". That is the part a reviewer can audit.

## Quickstart

```bash
uv venv && source .venv/bin/activate
uv pip install -e .[dev]
uv run uvicorn src.app:app --reload
```

Run tests and linting:

```bash
uv run --extra dev pytest
uv run --extra dev ruff check .
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'content-type: application/json' \
  -d '{"query":"What are the MFA requirements?"}'
```

## Service layout

- `src.app` — FastAPI endpoints, request validation, error envelope.
- `src.store` — in-memory document store and lookup (this is the part that would be replaced by a real retriever).
- `src.llm` — provider boundary; mock backend is default so the repo runs without keys.
- `src.guard` — the refusal logic: citation validation, confidence threshold, unsafe-pattern check.
- `src.cache` — repeat-question cache for local runs.

Design notes: [docs/architecture.md](docs/architecture.md).

## What the tests prove

`tests/test_guard.py` covers the refusal contract:

- responses without citations are refused.
- responses citing documents the retriever did not return are refused.
- responses below the confidence threshold are refused.
- empty responses are refused.
- responses matching hallucination patterns are refused.
- approved responses carry decision metadata explaining why they were approved.

`tests/test_app.py` covers the API envelope and `tests/test_cache.py` covers cache behaviour.

## Adapter work left before this would serve real policies

- Replace the in-memory `src.store` with a real retriever (Elasticsearch, pgvector, etc.).
- Add source-level authorization before retrieval. The current code retrieves first and answers second, which is the wrong order if some users should not see some documents.
- Make the current `PREFIX-123` citation grammar configurable when a production retriever defines a different document-ID format.
- Add a real LLM provider, not the mock backend. Token, timeout, and cost limits go in `src.llm`.
- Add a refusal-reason metric so a dashboard can show the rate of each refusal cause over time.

## Operational notes

- [docs/architecture.md](docs/architecture.md) — design notes.
- [docs/interview-notes.md](docs/interview-notes.md) — portfolio context.
- [docs/adr/](docs/adr/) — design records.

## Generated OpenAPI contract tests

Schemathesis 4.35.3 runs in the existing pytest suite against the application in process. It generates positive and negative requests, validates response schemas and status codes, and uses deterministic generation with up to 20 fuzz examples per operation; explicit schema examples and boundary coverage add further cases. Existing business-rule tests remain in CI.

Scope: the application OpenAPI operations. State is reset per case; optional model providers use the existing local/mock implementation. Generated cases do not contact paid providers or production services.

Schemathesis requires Python 3.11+. Only this generated module is skipped on Python 3.10; existing compatibility tests still run.

Run `uv run --extra dev pytest tests/test_openapi_contract.py`.
