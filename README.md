# NovaCell — RAG Telecom Customer-Care Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers Tier-1 telecom
support questions (connectivity, data, billing, SIM/eSIM, roaming, voice,
device, account) grounded **only** in NovaCell's own knowledge — never inventing
prices, policies, or facts. When it can't answer confidently, it says so and
points the user to **611** or the **MyTelecom app**.

This codebase implements [`PRD.md`](PRD.md).

## Architecture

```
User question
     │
     ▼
Merged Retriever  (parallel)
  ├── ChromaDB · faq        top-3 FAQ entries
  ├── ChromaDB · tickets    top-3 resolved ticket resolutions
  └── ChromaDB · guides     top-3 PDF guide chunks
     │  (9 source-labelled context documents)
     ▼
ChatPromptTemplate  (grounding system prompt + question)
     │
     ▼
Qwen3-32B on Groq  (temperature=0, reasoning_format=parsed)
     │
     ▼
StrOutputParser → streamed answer (Streamlit UI / CLI)
```

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` — runs locally, no embedding API cost (FR-09, NFR-02)
- **Vector store:** ChromaDB, persisted to `chroma_store/` (NFR-05)
- **LLM:** `qwen/qwen3-32b` via Groq, `temperature=0` (FR-12, FR-13)
- **Framework:** LangChain (LCEL) · **UI:** Streamlit

## Project layout

| File | Purpose |
|---|---|
| `config.py` | Central constants (paths, models, chunking, top-k) |
| `embedder.py` | Local HuggingFace embedding model factory |
| `vectorstore.py` | ChromaDB open / reset helpers |
| `ingest_faq.py` | Load `data/faq.csv` → `faq` collection (FR-14) |
| `ingest_tickets.py` | Load `data/tickets.db` → `tickets` collection (FR-15) |
| `ingest_guides.py` | Chunk `data/telecom_guide.pdf` → `guides` collection (FR-16) |
| `ingest_all.py` | Build sources + ingest all three collections |
| `retriever.py` | Parallel top-3 retrieval, source-labelled context (FR-06–08) |
| `rag_chain.py` | LCEL chain + grounding system prompt (FR-10–13) |
| `app.py` | Streamlit chat UI (FR-01–05) |
| `main.py` | CLI REPL (FR-18, FR-19) |
| `data/seed_tickets.py` | Build `data/tickets.db` |
| `data/build_guide_pdf.py` | Build `data/telecom_guide.pdf` |

## Setup

Requires **Python 3.11+** and a free Groq API key (https://console.groq.com).

```bash
# 1. Install (uv recommended)
uv sync
# or:  pip install -e .

# 2. Configure your API key
cp .env.example .env
# edit .env and set GROQ_API_KEY

# 3. Build knowledge sources and ingest into the vector store
#    (also auto-builds data/tickets.db and data/telecom_guide.pdf)
python ingest_all.py
```

The first run downloads the embedding model (~90 MB) and persists the vector
store to `chroma_store/`. Subsequent runs reuse it — no re-ingestion needed (NFR-05).

## Run

**Web UI (Streamlit):**
```bash
streamlit run app.py
```
Free-text Q&A, clickable sample questions, in-session history, a clear button,
and token-by-token streaming.

**CLI:**
```bash
python main.py
```
Interactive REPL; type `quit` to exit.

## Updating the knowledge base (support ops)

No engineering release needed (US-06, US-07):

```bash
# After editing data/faq.csv:
python ingest_faq.py

# After adding rows to data/tickets.db (e.g. re-run the seeder or insert directly):
python ingest_tickets.py

# After replacing data/telecom_guide.pdf:
python ingest_guides.py
```

## Adding a new knowledge source (NFR-06)

1. Write a new `ingest_<source>.py` that loads documents and writes to a new collection.
2. Register the collection name in `config.py` and add it to `COLLECTIONS` in `retriever.py`.

## Notes & boundaries

- **Grounded answers only:** the system prompt forbids outside knowledge (FR-10).
- **No personal account data in v1:** the bot has no live CRM/billing access and
  redirects personalised "my balance" questions to 611 / the app (PRD §4, FR-11).
- **No secrets in code:** keys load from `.env`; `.env.example` ships without secrets (NFR-03).
- `chroma_store/`, `data/tickets.db`, and `data/telecom_guide.pdf` are generated
  artifacts and are git-ignored.
