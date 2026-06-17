"""Ingest resolved support tickets into the `tickets` collection (FR-06, FR-15).

One resolved ticket row becomes one vector document. tickets.db must exist in
the Data/ directory before running this.
"""

from __future__ import annotations

import sqlite3

from langchain_core.documents import Document

from config import COLLECTION_TICKETS, TICKETS_DB
from vectorstore import reset_collection


def load_ticket_documents() -> list[Document]:
    if not TICKETS_DB.exists():
        raise FileNotFoundError(
            f"{TICKETS_DB} not found. Add tickets.db to the Data/ directory."
        )

    conn = sqlite3.connect(TICKETS_DB)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT ticket_id, category, issue_type, description, resolution "
            "FROM tickets WHERE resolution IS NOT NULL AND resolution != ''"
        ).fetchall()
    finally:
        conn.close()

    documents: list[Document] = []
    for row in rows:
        content = (
            f"Category: {row['category']}\n"
            f"Issue Type: {row['issue_type']}\n"
            f"Description: {row['description']}\n"
            f"Resolution: {row['resolution']}"
        )
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": COLLECTION_TICKETS,
                    "ticket_id": row["ticket_id"],
                    "category": row["category"],
                },
            )
        )
    return documents


def main() -> None:
    documents = load_ticket_documents()
    store = reset_collection(COLLECTION_TICKETS)
    store.add_documents(documents)
    print(f"[tickets] ingested {len(documents)} resolved tickets into '{COLLECTION_TICKETS}'.")


if __name__ == "__main__":
    main()
