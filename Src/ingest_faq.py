"""Ingest FAQ entries into the `faq` collection (FR-06, FR-14).

One CSV row (question, answer) becomes exactly one vector document. Re-runs are
idempotent: the collection is reset before loading (FR-17).
"""

from __future__ import annotations

import csv

from langchain_core.documents import Document

from config import COLLECTION_FAQ, FAQ_CSV
from vectorstore import reset_collection


def load_faq_documents() -> list[Document]:
    if not FAQ_CSV.exists():
        raise FileNotFoundError(
            f"{FAQ_CSV} not found. The repo ships this CSV; check your data/ directory."
        )

    documents: list[Document] = []
    with FAQ_CSV.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            question = (row.get("question") or "").strip()
            answer = (row.get("answer") or "").strip()
            if not question or not answer:
                continue
            # Embed question + answer together so retrieval matches on either.
            content = f"Q: {question}\nA: {answer}"
            documents.append(
                Document(
                    page_content=content,
                    metadata={"source": COLLECTION_FAQ, "row": i, "question": question},
                )
            )
    return documents


def main() -> None:
    documents = load_faq_documents()
    store = reset_collection(COLLECTION_FAQ)
    store.add_documents(documents)
    print(f"[faq] ingested {len(documents)} FAQ entries into '{COLLECTION_FAQ}'.")


if __name__ == "__main__":
    main()
