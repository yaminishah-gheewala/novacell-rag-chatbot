"""Config / retriever-registration tests that lock the PRD's fixed constants."""

from __future__ import annotations

import config
import retriever


def test_prd_constants():
    assert config.TOP_K == 3  # FR-07
    assert config.CHUNK_SIZE == 600  # FR-16
    assert config.CHUNK_OVERLAP == 100  # FR-16
    assert config.LLM_MODEL == "qwen/qwen3-32b"  # FR-13
    assert config.LLM_TEMPERATURE == 0  # FR-12
    assert config.EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2"  # FR-09


def test_all_collections_are_registered_for_retrieval():
    # Every configured collection must be wired into the merged retriever (FR-06).
    # Derived from config so adding a COLLECTION_* constant doesn't silently skip this check.
    # Only the string collection-name constants count (skip maps like COLLECTION_TOP_K).
    configured = {
        v for k, v in vars(config).items() if k.startswith("COLLECTION_") and isinstance(v, str)
    }
    assert configured == set(retriever.COLLECTIONS)
    # And every collection has a human-readable source label for the prompt (FR-08).
    for name in retriever.COLLECTIONS:
        assert name in config.SOURCE_LABELS
