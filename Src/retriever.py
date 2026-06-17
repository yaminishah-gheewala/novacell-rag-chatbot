"""Merged retriever across the knowledge collections (FR-06, FR-07, FR-08).

Fetches documents from each collection in parallel and merges them into one
source-labelled context block. Each collection retrieves `TOP_K` documents by
default, with per-collection overrides in `config.COLLECTION_TOP_K` (e.g. the
plans catalog is returned in full so pricing comparisons see every plan).

To register a new knowledge source: add its collection name to
`COLLECTIONS` below (after writing an `ingest_*.py` for it) — NFR-06.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.runnables import RunnableParallel

from config import (
    COLLECTION_FAQ,
    COLLECTION_GUIDES,
    COLLECTION_PLANS,
    COLLECTION_TICKETS,
    COLLECTION_TOP_K,
    SOURCE_LABELS,
    TOP_K,
)
from vectorstore import get_vectorstore

# Order here is the order sources appear in the prompt context.
COLLECTIONS = [COLLECTION_FAQ, COLLECTION_TICKETS, COLLECTION_GUIDES, COLLECTION_PLANS]


@lru_cache(maxsize=1)
def _get_parallel() -> RunnableParallel:
    """Build (once) one retriever per collection, invoked concurrently.

    Lazy + cached: importing this module must NOT load the embedding model or
    touch the vector store — that only happens on the first actual query.
    """
    retrievers = {
        name: get_vectorstore(name).as_retriever(
            search_kwargs={"k": COLLECTION_TOP_K.get(name, TOP_K)}
        )
        for name in COLLECTIONS
    }
    return RunnableParallel(retrievers)


def retrieve(question: str) -> dict[str, list[Document]]:
    """Return {collection_name: [docs]} for the question."""
    return _get_parallel().invoke(question)


def format_context(question: str) -> str:
    """Retrieve and render documents as a single source-labelled context block.

    Each document is tagged with its source (FAQ / TICKETS / GUIDES) so the LLM
    can attribute and trust the grounding material (FR-08).
    """
    results = retrieve(question)
    blocks: list[str] = []
    for collection in COLLECTIONS:
        label = SOURCE_LABELS[collection]
        for doc in results.get(collection, []):
            blocks.append(f"[{label}]\n{doc.page_content}")
    if not blocks:
        return "(no relevant documents were retrieved)"
    return "\n\n---\n\n".join(blocks)


# LCEL-friendly callable: takes the question string, returns the context string.
def context_runnable(inputs: dict) -> str:
    return format_context(inputs["question"])
