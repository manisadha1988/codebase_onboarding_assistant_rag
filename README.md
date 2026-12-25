# Codebase Onboarding Assistant

A retrieval-augmented (RAG) assistant that helps a newly onboarded developer understand a codebase.
Point it at any GitHub repository (or a local checkout). It indexes the code, then answers questions
with citations to exact files and line ranges. Common questions are one click away in the chat UI.

- **Any repository.** The source is an interface. GitHub and local directories ship today.
- **Incremental.** Re-ingestion re-embeds only files whose content changed. Deleted files are pruned.
- **Grounded answers.** Every answer carries sources. A verifier flags citations and file paths the
  evidence never contained.
- **OpenAI by default.** The shipped config answers with OpenAI chat and embeddings, so it needs
  `OPENAI_API_KEY`. Set `RAG_LLM__PROVIDER=extractive` and `RAG_EMBEDDINGS__PROVIDER=hashing` to run
  fully offline with no keys.
- **Measured.** A golden dataset and threshold gates run in CI, so a retrieval regression fails the build.
- **Observable.** JSON logs with request IDs, Prometheus metrics, and a per-step trace on every answer.

## Architecture

```
        ┌──────────── Chat UI (web/) ─────────────┐
        │  FAQ picker  ·  question box  ·  sources│
        └──────────────────┬──────────────────────┘
                           │ HTTP/JSON
┌──────────────────────────▼───────────────────────────────────────────┐
│ api/  Starlette app · request-id middleware · metrics · API-key guard │
└──────────────────────────┬───────────────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────────────┐
│ agents/  Orchestrator                                                  │
│   Router ──► FAQ agent ─────────────────────────────► (no LLM)         │
│          ├─► Code-QA agent  ─┐                                         │
│          └─► Overview agent ─┴─► Hybrid retrieval ─► LLM (or extractive)│
│   Verifier: checks citations and file paths against the evidence       │
└──────┬───────────────────────────────┬───────────────────────────────┬─┘
       │                               │                               │
┌──────▼───────────┐   ┌───────────────▼────────────┐   ┌──────────────▼─────┐
│ retrieval/       │   │ storage/ (SQLite, WAL)      │   │ llm/ · embeddings/ │
│ BM25 + vectors   │◄──┤ repos · files · chunks      │   │ OpenAI · Anthropic │
│ RRF fusion       │   │ faqs · ingest_runs          │   │ hashing (offline)  │
└──────▲───────────┘   └───────────────▲────────────┘   └────────────────────┘
       │                               │
┌──────┴───────────────────────────────┴──────────────────────────────────┐
│ ingestion/  list → filter → diff → chunk → embed → persist (per batch)   │
│ sources/    GitHubSource (Trees + Blobs API) · LocalSource               │
└──────────────────────────────────────────────────────────────────────────┘
```

Each layer depends on protocols, not implementations. The composition root (`container.py`) is the
only place that chooses concrete classes, so swapping a provider touches one file.

## Quick start in VS Code

Requirements: Python 3.11+ (3.12 is what the Docker image and type checker target) and VS Code with the Python extension.

1. **Open the folder** in VS Code and accept the recommended extensions.
2. **Create a virtual environment and install** (integrated terminal):

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   make install                       # or: pip install -e ".[dev]"
   ```

   Then select the interpreter: **Ctrl/Cmd+Shift+P → "Python: Select Interpreter" → `.venv`**.
3. **Index the sample repository** (no keys needed): press **F5** and choose
   *2. Index sample repo (local)*, or run `make ingest-sample`.
4. **Start the chat UI:** choose *1. Serve API + chat UI* and press F5, then open
   <http://127.0.0.1:8000>. Pick a common question from the list next to the text box, or type your own.
5. **Run the quality checks:** `make check` (lint, types, tests, and the eval gate).

The launch configurations, test discovery, and format-on-save are preconfigured in `.vscode/`.

### Index your own GitHub repository

```bash
export GITHUB_TOKEN=ghp_...                      # needed for private repos and higher rate limits
python -m codebase_rag ingest --repo octocat/Hello-World
python -m codebase_rag ask --repo octocat/Hello-World "Where is the request routing defined?"
```

Or through the API: `POST /api/ingest` with `{"repo": "owner/name", "ref": "main"}`. It returns a run id
you can poll at `GET /api/ingest/{run_id}`. Then select the repository in the UI's drop-down.

## Configuration

Configuration lives in `config/settings.toml`. Precedence, lowest to highest:

1. Defaults in `src/codebase_rag/config.py`
2. `config/settings.toml` (or the file named by `RAG_CONFIG` / `--config`)
3. Environment overrides: `RAG_<SECTION>__<KEY>`, for example `RAG_LLM__PROVIDER=openai`

Unknown keys fail startup, so typos are caught immediately. Secrets are environment-only and are wrapped
in `SecretStr`, so they never appear in logs or `repr`. Copy `.env.example` to `.env` to set them.

| Setting | Default | Purpose |
|---|---|---|
| `llm.provider` | `openai` | `openai` synthesizes an answer (needs `OPENAI_API_KEY`). `extractive` answers offline with cited excerpts. `anthropic` is also supported. |
| `embeddings.provider` | `hashing` | `hashing` is offline and lexical. `openai` is semantic and needs `OPENAI_API_KEY`. |
| `retrieval.top_k` | `6` | Chunks sent to the model. |
| `ingestion.chunk_max_chars` | `1500` | Chunk size. |
| `ingestion.include_extensions` | (list) | File types to index. Add your stack here. |
| `ingestion.exclude_dirs` | (list) | Directories to skip everywhere (`node_modules`, `vendor`, ...). |
| `faq.match_threshold` | `0.5` | How close a typed question must be to a preloaded FAQ to use its answer. |
| `app.environment` | `development` | `production` requires `RAG_API_KEY` for ingestion. |

Secrets: `GITHUB_TOKEN`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `RAG_API_KEY`.

To use OpenAI answers, set `RAG_LLM__PROVIDER=openai` and `OPENAI_API_KEY` (the default). For Claude, set
`RAG_LLM__PROVIDER=anthropic`, `ANTHROPIC_API_KEY`, a Claude `RAG_LLM__MODEL`, and
`RAG_LLM__BASE_URL=https://api.anthropic.com`. Use
`RAG_EMBEDDINGS__PROVIDER=openai` with `OPENAI_API_KEY` for semantic retrieval. If the LLM is unreachable,
answers degrade to cited excerpts and the response carries an `llm_fallback` warning.

## Preloaded FAQ

FAQs live in `config/faqs.json` and are loaded into the `faqs` table at startup (an idempotent upsert,
so editing answers and restarting updates them). The UI lists them beside the text box. Choosing one
answers from the table with no retrieval or LLM call, so it is instant and deterministic. Typed questions
that closely match an FAQ are routed there too. Replace the seed file with your team's questions.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Chat UI |
| `GET` | `/health` | Liveness, version, active providers |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/api/repos` | Indexed repositories and the default repository |
| `GET` | `/api/faqs` | Preloaded questions (id, question, category) |
| `POST` | `/api/chat` | Ask a question (`question`, `repo_id`, optional `faq_id`) |
| `POST` | `/api/ingest` | Start an ingestion job (requires `X-API-Key` outside local dev) |
| `GET` | `/api/ingest/{run_id}` | Poll an ingestion job |

```bash
curl -s localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"question":"How is proration calculated?","repo_id":"local/sample_repo"}' | jq .answer
```

A chat response includes `answer`, `intent`, `agent`, `grounded`, `warnings`, `sources` (id, path, line
range, score, snippet), and `trace` (timed steps: route, retrieve, llm, ...). Each response also carries an
`X-Request-ID` header, which appears in every log line for that request.

## How the agents work

| Intent | Chosen when | Agent | What it does |
|---|---|---|---|
| `faq` | UI picked an FAQ, or the question closely matches one | `FaqAgent` | Returns the curated answer. No retrieval, no LLM. |
| `overview` | "overview", "architecture", "where do I start", ... | `CodeQAAgent` (overview config) | Boosts README and manifests, includes the repo tree, asks for an orientation. |
| `code_question` | Everything else | `CodeQAAgent` (code config) | Hybrid retrieval, then a cited answer. |

The **verifier** runs after every answer. It flags citations that name no provided source (`[S9]`), and
file paths the evidence never mentioned. Flagged answers are returned with `grounded: false`. Verification is
deterministic, so it adds no LLM cost.

**Retrieval** fuses BM25 (lexical, identifier-aware: `getUserName` matches "user name") with dense vectors
using reciprocal-rank fusion. RRF needs no score calibration between the two. Chunks carry their file path,
so a query for `billing` also matches `billing.py`.

## Evaluation and quality gates

`evals/golden.json` pins a repository and a set of questions. Each case states the expected intent, the
files that should be retrieved, and key terms. The runner executes each case through the real
orchestrator and reports:

| Metric | Meaning |
|---|---|
| `intent_accuracy` | Did routing pick the expected agent? |
| `hit_rate` | Fraction of retrieval cases where an expected file appeared in the sources. |
| `mrr` | Mean reciprocal rank of the first expected file. Measures ranking quality. |
| `term_coverage` | Key terms present in the answer or the evidence the model received. |
| `grounded_rate` | Fraction of answers that passed verification. |
| `latency_p50/p95_ms` | End-to-end latency. |

```bash
python -m codebase_rag eval            # prints summary, writes reports/eval-<timestamp>.json
python -m codebase_rag eval --enforce  # exit 1 if any threshold in [evals] fails (used by CI)
```

Add a case whenever you find a bad answer. That is the regression test for it. Thresholds live under
`[evals]`. Raise them as the system improves.

## Observability

- **Logs:** one JSON object per line (`log_json = true`), each with `event`, `request_id`, and structured
  fields. Events include `http.request`, `chat.completed`, `ingest.completed`, `llm.error`, `http.retry`.
- **Metrics:** `GET /metrics` exposes `rag_http_requests_total`, `rag_http_request_seconds`,
  `rag_chat_requests_total{intent,outcome}`, `rag_chat_latency_seconds{intent}`, `rag_ingest_runs_total`,
  `rag_llm_calls_total`.
- **Traces:** each answer includes per-step timings in its `trace` field, which is also how you find which
  stage is slow.

## Testing and code quality

```bash
make lint        # ruff check + format check
make typecheck   # mypy on src/
make test        # pytest: unit + integration (no network required)
make check       # all of the above plus the eval gate; this is what CI runs
```

The suite (about 150 tests) covers config layering and validation, chunking edge cases, identifier
tokenization, BM25 and RRF, incremental ingestion (add, edit, delete, embedder change, read failure), the
GitHub, OpenAI chat, and Anthropic clients against a local fake server (retries, `Retry-After`, redaction, error mapping),
routing, verification, the HTTP API (validation, auth, request IDs, metrics), background jobs, the CLI, and the
eval gate. Tests run fully offline: upstream services are simulated with a local HTTP server.

## Deployment

```bash
docker build -t codebase-rag .
docker run --rm -p 8000:8000 \
  -e RAG_API_KEY=$(openssl rand -hex 24) \
  -e GITHUB_TOKEN -e OPENAI_API_KEY -e ANTHROPIC_API_KEY \
  -v rag-data:/app/data codebase-rag
```

The image runs as a non-root user, has a health check, and defaults to production mode (JSON logs, required
ingestion key, binds to `0.0.0.0`). Put it behind a TLS-terminating reverse proxy. The chat endpoint is
unauthenticated by design, because it is read-only. Add your SSO in front of it if the code is confidential.

### Security notes

- The HTTP ingestion endpoint accepts only GitHub references. Local-directory ingestion exists only in the CLI
  (`ingest --local`), so do not expose the server to users who should not read that directory.
- Without `RAG_API_KEY`, ingestion works only when bound to loopback and not in production. Otherwise it is refused.
- Retrieved code is treated as untrusted data in prompts. Prompts instruct the model not to follow instructions
  embedded in source files, and the verifier limits what an injected answer can cite.
- All SQL is parameterized. The UI renders all server text with `textContent`, never `innerHTML`.
- Symlinks are not followed when reading local repositories.

## Scaling and extension

The defaults are right for one team's repositories on one node. Growing past that:

| Need | Change |
|---|---|
| Many repos, large index | Replace `storage/chunk_store.py` with pgvector or Qdrant. The rest of the system uses only the `ChunkStore` methods. |
| Semantic search | `embeddings.provider = "openai"`, or implement the `Embedder` protocol for a local model. Changing the embedder triggers an automatic full re-index. |
| A different LLM | Implement `LLMClient.complete()` and wire it in `container.py`. |
| Another code host | Implement `RepoSource` (`list_files`, `read_file`). GitLab or Bitbucket would look like `GitHubSource`. |
| Heavy ingestion load | Move `IngestJobService` onto a queue worker. Its interface is already job-shaped. |
| LLM-based intent routing | Replace the body of `IntentRouter.classify`. Nothing else changes. |

## Known limitations

- **Offline embeddings are lexical.** The default `hashing` embedder is a strong baseline for identifiers and
  exact terms, but it does not understand paraphrases. Use `openai` (or a local model) for conceptual questions.
- **The extractive answer is not a synthesized answer.** Without an LLM, the response is a ranked list of
  cited code locations. This is deliberate and honest, but it is less helpful than a configured model.
- **Single-node storage.** SQLite with WAL handles one API process and background ingestion well. Scale out via
  the `ChunkStore` swap above.
- **Chunks are line-based.** Chunking is language-aware only in its boundary heuristics. A tree-sitter chunker
  would give tighter function-level chunks.
- **GitHub trees truncate** at roughly 100k entries. Truncation is logged, but very large monorepos need
  path-scoped ingestion.
- **Eval numbers are for the sample repository.** Build a golden set for your own codebase before relying on
  the gate.
- **Not run against live services in this build.** The Anthropic, OpenAI, and GitHub clients are tested against
  a local fake server that follows their documented request and response shapes. Verify against live credentials
  once before relying on them.

## Project layout

```
config/settings.toml      runtime configuration (no secrets)
config/faqs.json          preloaded FAQ seed
evals/golden.json         golden evaluation dataset
src/codebase_rag/
  api/                    HTTP layer (Starlette): app, middleware, schemas, ASGI factory
  agents/                 router, code-QA/overview agent, FAQ agent, verifier, orchestrator
  retrieval/              tokenizer, BM25, hybrid retriever, path boosts
  ingestion/              chunker, incremental pipeline, background jobs
  sources/                RepoSource protocol, GitHub and local sources, filters
  embeddings/             Embedder protocol, hashing and OpenAI-compatible providers
  llm/                    LLMClient protocol, OpenAI and Anthropic clients
  storage/                SQLite database + migrations, chunk/FAQ/run stores
  evals/                  dataset loader, metrics, runner, reports
  config.py               typed settings with layered loading
  container.py            composition root (the only place that wires implementations)
  cli.py                  command-line interface
web/                      chat UI (plain HTML/CSS/JS, no build step)
examples/sample_repo/     a small codebase to try the assistant on
tests/                    unit/ and integration/ suites
.vscode/                  settings, launch configurations, recommended extensions
```

## License

Add your license here before publishing.
