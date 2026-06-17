"""Local embedding model factory (FR-09, NFR-02).

The `all-MiniLM-L6-v2` model runs entirely on-device via sentence-transformers,
so no text ever leaves the machine for embedding. The model (~90 MB) is
auto-downloaded and cached by HuggingFace on first use.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a process-wide singleton embedding model.

    Cached so ingestion and retrieval share one loaded model instead of paying
    the load cost repeatedly.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
