"""Central configuration for the NovaCell RAG chatbot.

All tunable constants live here so ingestion, retrieval, and generation stay in
sync. Values map directly to the PRD (FR-07/09/12/13/16, NFR-02/03).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR.parent / "Data"
CHROMA_DIR = ROOT_DIR / "chroma_store"  # NFR-05: persisted vector store

FAQ_CSV = DATA_DIR / "faq.csv"          # FR-14
TICKETS_DB = DATA_DIR / "tickets.db"    # FR-15
GUIDE_PDF = DATA_DIR / "telecom_guide.pdf"  # FR-16

# --- Collections -----------------------------------------------------------
# FR-06: three parallel knowledge collections. To add a new source, append a
# collection name here and register it in retriever.py.
COLLECTION_FAQ = "faq"
COLLECTION_TICKETS = "tickets"
COLLECTION_GUIDES = "guides"

# Human-readable source labels injected into the prompt context (FR-08).
SOURCE_LABELS = {
    COLLECTION_FAQ: "FAQ",
    COLLECTION_TICKETS: "TICKETS",
    COLLECTION_GUIDES: "GUIDES",
}

# --- Embeddings ------------------------------------------------------------
# FR-09 / NFR-02: local sentence-transformers model, no external embedding API.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Retrieval -------------------------------------------------------------
TOP_K = 3  # FR-07: top-3 per collection (9 documents total across 3 sources)

# --- Chunking (guides) -----------------------------------------------------
CHUNK_SIZE = 600     # FR-16
CHUNK_OVERLAP = 100  # FR-16

# --- LLM -------------------------------------------------------------------
LLM_MODEL = "qwen/qwen3-32b"  # FR-13
LLM_TEMPERATURE = 0           # FR-12: deterministic, factual output
# qwen3 emits reasoning tokens; "parsed" keeps them out of the final answer.
LLM_REASONING_FORMAT = "parsed"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # NFR-03: loaded from .env


def require_groq_key() -> str:
    """Return the Groq API key or raise a clear, actionable error."""
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
            "(free tier: https://console.groq.com)."
        )
    return GROQ_API_KEY
