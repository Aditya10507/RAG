# Personal RAG Portfolio Assistant

A grounded Retrieval-Augmented Generation (RAG) chatbot that answers recruiter questions about **Aditya Singh** — his background, education, skills, and latest GitHub work — in the first person, using only retrieved evidence.

> **▶ Live demo:** The RAG bot is **already integrated into the portfolio website**. To test the project, please visit the portfolio and click the chat button in the bottom-right corner:
>
> **[https://portfolio-frontend-orpin-one.vercel.app](https://portfolio-frontend-orpin-one.vercel.app)**
>
> Try asking: *"What is Aditya's CGPA?"*, *"Tell me about your projects"*, or *"What is his most recent commit?"*

The backend API powering the live widget is deployed at `https://rag-assistant-x462.onrender.com`.

---

## Table of Contents

- [What This Project Is](#what-this-project-is)
- [Features](#features)
- [Architecture](#architecture)
- [Request Flow](#request-flow)
- [Tech Stack](#tech-stack)
- [Repository Structure](#repository-structure)
- [API Reference](#api-reference)
- [How the RAG Pipeline Works](#how-the-rag-pipeline-works)
- [Agent Tools](#agent-tools)
- [Privacy & Grounding Rules](#privacy--grounding-rules)
- [Frontend Chat Widget](#frontend-chat-widget)
- [Local Setup](#local-setup)
- [Ingesting Your Own Documents](#ingesting-your-own-documents)
- [Environment Variables](#environment-variables)
- [Deployment](#deployment)
- [Testing the Pipeline Directly](#testing-the-pipeline-directly)
- [Limitations](#limitations)

---

## What This Project Is

Recruiters usually have to read a resume, dig through GitHub, and still guess about the person's story. This project turns that into a conversation.

A static resume PDF and education document are ingested into a vector database. When a question arrives, the system retrieves the most relevant passages, reranks them for accuracy, and — when the question is about code or recent work — fetches **live** data from GitHub instead of trusting stale documents. A Groq-hosted LLM with native tool calling decides which of those actions it needs, then writes the answer from the tool output only.

The result is a small, readable, dependency-light system (no LangChain, no framework magic) that can be dropped onto any personal site as a floating chat widget.

## Features

### Retrieval & Ranking
- **PDF ingestion pipeline** — reads resume and education PDFs page by page with `pypdf`, cleans the text, and splits it into overlapping character chunks (`CHUNK_SIZE` / `CHUNK_OVERLAP`, configurable).
- **Rich chunk metadata** — every vector carries `source_file`, `source_path`, `category` (`resume` / `education` / `personal_document`), page number, in-page chunk index, global chunk index, `data_source`, and an ingestion timestamp.
- **Jina embeddings** — `jina-embeddings-v3` produces 1024-dimensional vectors.
- **Qdrant vector search** — cosine-similarity search for the 10 nearest chunks.
- **Jina cross-encoder reranking** — `jina-reranker-v2-base-multilingual` re-scores those candidates and keeps the best 3, so the LLM sees quality context instead of just "close enough" vectors.
- **Idempotent upserts** — point IDs are derived from `uuid5` of the chunk text, so re-running ingestion updates instead of duplicating.
- **Batched ingestion** — chunks are embedded in small batches with a short delay to stay within free-tier limits.
- **`--reset` flag** — deletes and recreates the Qdrant collection before re-ingesting.

### Agentic Answering
- **Native tool calling** with Groq's OpenAI-compatible API (no agent framework).
- **Three tools**: resume search (RAG), live GitHub snapshot, and deep single-repo details.
- **Model fallback chain** — tries `GROQ_MODEL` from `.env`, then `openai/gpt-oss-120b`, then `openai/gpt-oss-20b`, and only gives up after all fail.
- **Bounded tool loop** — up to 3 tool rounds, then a forced final answer without tools so the bot never spins forever.
- **Context size guard** — tool results are truncated at 6,000 characters before being sent back to the model.
- **Honest source reporting** — the API returns which sources were *actually* used, derived from real tool executions rather than guessed.
- **Graceful degradation** — failed reranking falls back to raw vector results; failed GitHub calls return a well-formed empty bundle; auth errors return a clear message instead of a stack trace.

### GitHub Live Data
- Profile README, 5 most recently pushed non-fork repositories (name, description, language, last push date, URL).
- Latest commit date and message from the most recently pushed repo.
- Per-repo deep lookup: description, primary language, language breakdown, and README excerpt.
- Optional `GITHUB_TOKEN` support for higher rate limits.

### Privacy & Behaviour Guardrails
- System prompt enforces grounding: **answer only from tool results, never invent facts.**
- Blocks private data — parents' names, date of birth, physical marks, home address.
- Explicitly allows public academic data (CGPA, percentages, school names) while stripping identifiers like roll numbers.
- Admits it is an automated assistant when asked.
- Concise, confident, no-fluff tone.

### Frontend Widget
- **Self-contained** — two files (`chat-widget.js` + `chat-widget.css`), no build step, no framework, no npm install.
- **Auto-mounted** — appends itself to `<body>`; no placeholder markup required.
- **Namespace-safe CSS** — every class is prefixed `ragw-`, so it cannot collide with an existing portfolio's styles.
- **Themeable** — all colors live in CSS custom properties under `:root`.
- **Local chat history** — messages persist across page reloads in IndexedDB.
- **Typewriter rendering** — HTML-aware character reveal that bolds `**text**` and preserves line breaks.
- **Source badges** — pills showing "resume & education" and a distinct "live GitHub" tag on answers that used live data.
- **Typing indicator** with animated dots while the backend works.
- **Accessibility** — ARIA labels, `aria-live` message region, visible keyboard focus rings, Enter-to-send / Shift+Enter for newline.
- **Mobile responsive** — the panel becomes a full-screen sheet under 480px.
- **Offline-safe error state** — a friendly message with a pointer to the contact links if the backend is unreachable.
- **CORS locked down** — the API accepts requests only from the live portfolio domain.

## Architecture

```
┌──────────────────────────────┐
│  Portfolio site (Vercel)     │
│  ┌────────────────────────┐  │
│  │ chat-widget.js/css     │  │
│  │  + IndexedDB history   │  │
│  └───────────┬────────────┘  │
└──────────────┼───────────────┘
               │ POST /chat {question}
               ▼
┌──────────────────────────────────────────────┐
│  FastAPI backend (Render)                    │
│                                              │
│  main.py   → /chat, /health                  │
│  rag.py    → tool schemas + agent loop       │
│  llm.py    → Groq tool calling, retry chain  │
│  prompts.py→ system rules                    │
│                                              │
│  tools:                                      │
│   ├─ search_resume ─► embeddings.py (Jina)   │
│   │                   vector_store.py (Qdrant)
│   │                   reranker.py (Jina)     │
│   ├─ get_github_info ─► github_tool.py       │
│   └─ get_repo_details ► github_tool.py       │
└──────────────────────────────────────────────┘

Offline path:  Data/*.pdf → ingest.py → embeddings → Qdrant
```

## Request Flow

1. The widget sends `POST /chat` with `{"question": "..."}`.
2. `rag.py` builds a system + user message pair and calls `chat_with_tools`.
3. Groq decides whether to answer directly or call a tool.
4. Tool calls execute in-process:
   - `search_resume` → embed the query → Qdrant top-10 → Jina rerank to top-3 → return labelled context.
   - `get_github_info` → live GitHub API snapshot.
   - `get_repo_details` → live single-repo details.
5. Tool results are truncated, returned to the model, and the loop repeats (max 3 rounds).
6. The final answer plus the list of sources actually touched is returned to the widget.
7. The widget renders the answer with a typewriter effect, attaches source pills, and saves the exchange to IndexedDB.

## Tech Stack

| Layer | Technology |
|---|---|
| API server | FastAPI + Uvicorn |
| LLM | Groq API (`openai/gpt-oss-120b`, `gpt-oss-20b` fallbacks), OpenAI-compatible tool calling |
| Embeddings | Jina AI `jina-embeddings-v3` (1024-d) |
| Reranking | Jina AI `jina-reranker-v2-base-multilingual` |
| Vector database | Qdrant (local Docker or Qdrant Cloud) |
| Document parsing | `pypdf` |
| Live data | GitHub REST API v3 |
| Frontend | Vanilla JavaScript + CSS, IndexedDB |
| Config | `python-dotenv` |

Python dependencies are deliberately small (`Backend/requirements.txt`):

```
fastapi
uvicorn
python-dotenv
requests
pypdf
qdrant-client
```

## Repository Structure

```
.
├── Backend/
│   ├── __init__.py
│   ├── main.py           # FastAPI app: /chat, /health, CORS
│   ├── config.py         # central .env loader and settings
│   ├── ingest.py         # PDF → chunks → embeddings → Qdrant
│   ├── embeddings.py     # Jina embeddings client
│   ├── reranker.py       # Jina reranker client
│   ├── vector_store.py   # Qdrant collection, upsert, version-safe search
│   ├── github_tool.py    # live GitHub profile/repo fetchers
│   ├── rag.py            # tool schemas, executors, main pipeline
│   ├── llm.py            # Groq tool-calling loop with model fallback
│   ├── prompts.py        # system prompt / guardrails
│   └── requirements.txt
├── Frontend/
│   ├── chat-widget.js    # widget logic, IndexedDB, typewriter
│   ├── chat-widget.css   # scoped, themeable styles
│   └── index.html        # local test harness page
├── Data/
│   ├── resume/           # resume PDFs go here
│   └── education/        # education PDFs go here
├── .env.example
├── .gitignore
└── README.md
```

## API Reference

Base URL (live): `https://rag-assistant-x462.onrender.com`

### `GET /health`

Liveness check.

```json
{ "status": "ok", "service": "personal-rag-assistant" }
```

### `POST /chat`

Request:

```json
{ "question": "What is Aditya's CGPA?" }
```

Response:

```json
{
  "answer": "My CGPA is ...",
  "sources": ["resume & education"],
  "used_github": false
}
```

| Field | Type | Meaning |
|---|---|---|
| `answer` | string | Final grounded answer, written in the first person. |
| `sources` | array | Which data paths were actually used: `"resume & education"` and/or `"GitHub (live fetch)"`. |
| `used_github` | boolean | `true` when a live GitHub tool ran during the request. |

Interactive Swagger docs are available at `/docs` on any running instance.

## How the RAG Pipeline Works

**Ingestion (`ingest.py`)**

1. Scans `Data/resume/`, `Data/education/`, and `Data/` for PDFs (deduplicated, stably ordered).
2. Extracts selectable text page by page, normalizes whitespace, and warns about image-only pages.
3. Splits each page into chunks of `CHUNK_SIZE` characters with `CHUNK_OVERLAP` characters of overlap.
4. Embeds chunks in batches of 8 via Jina, pausing 0.25s between batches.
5. Upserts vectors + metadata into Qdrant with deterministic IDs.

**Retrieval (`rag.py`)**

1. The question is embedded with the same model used at ingestion (critical for vector compatibility).
2. Qdrant returns the 10 nearest chunks by cosine similarity.
3. Jina's reranker scores each chunk against the question and keeps the best 3.
4. Each chunk is labelled with its category before being handed to the LLM.

**Answering (`llm.py`)**

The model runs a bounded tool loop: request tools → execute → feed results back → repeat. If it exhausts three rounds without answering, a final tool-free request forces it to answer from what it already has.

## Agent Tools

| Tool | Purpose | Data source |
|---|---|---|
| `search_resume` | Background, skills, education, CGPA, experience | Qdrant + Jina |
| `get_github_info` | Recent repos, profile README, latest commit | GitHub API (live) |
| `get_repo_details` | README, languages, and metadata for one named repo | GitHub API (live) |

GitHub data is intentionally **not** ingested into the vector store. It is fetched fresh on every relevant request, so answers about recent work stay current without re-running ingestion.

## Privacy & Grounding Rules

Enforced in `Backend/prompts.py`:

- **Grounding** — answer only from tool results; never invent facts.
- **Private** — never reveal parents' names, date of birth, physical marks, or home address.
- **Public academic data** — CGPA, percentages, and school names *are* shared; stray identifiers such as roll numbers are omitted.
- **Honesty** — the assistant identifies itself as automated when asked.
- **Tone** — professional, concise, confident.

These rules are backed by the UI: every answer displays its source pills, and the footer states that the assistant is automated.

## Frontend Chat Widget

Add it to any page with two tags:

```html
<link rel="stylesheet" href="chat-widget.css" />
<script src="chat-widget.js"></script>
```

Optional per-page override:

```html
<script>
  window.RAG_CHAT_CONFIG = {
    API_BASE: "https://rag-assistant-x462.onrender.com",
    CANDIDATE: "Aditya Singh",
    WELCOME: "Hi! Ask me anything about Aditya."
  };
</script>
```

Colors are controlled entirely by the custom properties at the top of `chat-widget.css`. All CSS classes are prefixed `ragw-` to avoid clashing with host-site styles.

`Frontend/index.html` is a standalone test harness that mounts the widget against a local backend (`http://127.0.0.1:8000`) so it can be exercised outside the portfolio.

## Local Setup

**Prerequisites:** Python 3.9+, a Qdrant instance (Docker or Cloud), and API keys for Jina AI and Groq.

**1. Clone and install**

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv venv
source venv/bin/activate      # Windows: venv/Scripts/activate
pip install -r Backend/requirements.txt
```

**2. Configure environment**

```bash
cp .env.example .env
# then fill in JINA_API_KEY, GROQ_API_KEY, GROQ_MODEL, QDRANT_URL, GITHUB_USERNAME
```

**3. Start Qdrant locally**

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Or set `QDRANT_URL` + `QDRANT_API_KEY` to a Qdrant Cloud cluster instead.

**4. Add documents and ingest**

Put your resume PDF in `Data/resume/` and education PDF in `Data/education/`, then:

```bash
python Backend/ingest.py
```

Use `python Backend/ingest.py --reset` to wipe the collection first.

**5. Run the API**

```bash
python Backend/main.py
# or: uvicorn Backend.main:app --reload
```

- API: `http://127.0.0.1:8000`
- Swagger: `http://127.0.0.1:8000/docs`

**6. Run the widget**

Open `Frontend/index.html` in a browser (its config already points at `http://127.0.0.1:8000`).

> **Note:** `Backend/main.py` restricts CORS to the deployed portfolio origin. For local testing against `Frontend/index.html` opened from disk, add your local origin (or use a browser profile with CORS checks relaxed) — otherwise the browser will block the request.

## Ingesting Your Own Documents

1. Drop selectable-text PDFs into `Data/resume/` or `Data/education/`. Files placed directly in `Data/` are categorized as `personal_document`.
2. Run `python Backend/ingest.py`.
3. Watch the `Total chunks saved` line. Zero chunks almost always means the PDF is a scan without OCR, the Jina key is invalid, or `EMBED_DIM` does not match the model.
4. Verify with `python Backend/vector_store.py`, which prints the point count and runs a search smoke test.

Scanned PDFs are not OCR'd — this project extracts selectable text only.

## Environment Variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `JINA_API_KEY` | Yes | — | Embeddings + reranker auth |
| `JINA_EMBED_MODEL` | No | `jina-embeddings-v3` | Embedding model |
| `JINA_RERANK_MODEL` | No | `jina-reranker-v2-base-multilingual` | Reranker model |
| `EMBED_DIM` | No | `1024` | Vector size; must match the embedding model |
| `QDRANT_URL` | No | `http://localhost:6333` | Qdrant endpoint |
| `QDRANT_API_KEY` | No | empty | Qdrant Cloud key (unused for local Docker) |
| `COLLECTION_NAME` | No | `personal_rag_data` | Qdrant collection name |
| `GROQ_API_KEY` | Yes | — | LLM auth |
| `GROQ_MODEL` | No | — | Preferred Groq model; fallbacks are built in |
| `GITHUB_USERNAME` | Yes | `your-username-here` | Account whose repos are fetched |
| `GITHUB_TOKEN` | No | empty | Raises GitHub rate limits |
| `CHUNK_SIZE` | No | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | No | `200` | Overlap between chunks |

`.env` is git-ignored; `.env.example` is the committed template.

## Deployment

The reference deployment splits frontend and backend:

- **Backend → Render** at `https://rag-assistant-x462.onrender.com`. Set the same environment variables there, and point `QDRANT_URL` at a hosted cluster (Qdrant Cloud) since a containerized local Qdrant will not persist.
- **Frontend → Vercel**, alongside the portfolio. The widget is served by the portfolio itself and calls the Render API.
- **CORS** in `Backend/main.py` is pinned to `https://portfolio-frontend-orpin-one.vercel.app`. Update that list if the portfolio domain changes, or requests will be rejected by the browser.

Free-tier hosts sleep when idle, so the first question after a quiet period can take several seconds while the API cold-starts. The widget shows its typing indicator during that wait.

## Testing the Pipeline Directly

Each module has a `__main__` block for smoke testing without the UI:

```bash
python Backend/embeddings.py    # verifies Jina returns vectors of EMBED_DIM
python Backend/reranker.py      # verifies reranking scores documents
python Backend/vector_store.py  # verifies Qdrant connectivity + point count + search
python Backend/llm.py           # verifies Groq tool calling with a dummy tool
python Backend/rag.py           # end-to-end questions through the full pipeline
```

All backend logging is ASCII-only by design, because Uvicorn on Windows uses the `cp1252` code page and emoji in log output can raise `UnicodeEncodeError`.

## Limitations

- Resume knowledge is limited to the PDFs you ingest; anything not in them and not on GitHub is out of scope by design.
- Scanned/image-only PDFs require external OCR before ingestion.
- The bot has no conversation memory — the widget keeps display history in the browser, but each request is answered independently.
- Live GitHub data is subject to API rate limits (mitigated by `GITHUB_TOKEN`).
- Free-tier hosting introduces cold-start latency.

---

**Project by Aditya Singh** — try it live on the [portfolio](https://portfolio-frontend-orpin-one.vercel.app).
