"""ChromaDB helpers shared by ingestion and retrieval.

Centralises how collections are opened so every script points at the same
persisted store (NFR-05) with the same embedding function (FR-09).
"""

from __future__ import annotations

from langchain_chroma import Chroma

from config import CHROMA_DIR
from embedder import get_embeddings


def get_vectorstore(collection_name: str) -> Chroma:
    """Open (or create) a persisted Chroma collection by name."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def reset_collection(collection_name: str) -> Chroma:
    """Drop and recreate a collection so re-ingestion is idempotent (FR-17).

    Without this, re-running an ingest script would append duplicate documents.
    """
    store = get_vectorstore(collection_name)
    try:
        store.delete_collection()
    except Exception:
        # Collection may not exist yet on first run; that's fine.
        pass
    return get_vectorstore(collection_name)
