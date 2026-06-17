"""Run every ingestion step in order (FR-17).

Ensures the source artifacts (tickets.db, telecom_guide.pdf) exist first by
invoking the data builders, then ingests all three collections. Idempotent:
safe to re-run any time the knowledge sources change (US-06, US-07).
"""

from __future__ import annotations

import ingest_faq
import ingest_guides
import ingest_tickets
from config import GUIDE_PDF, TICKETS_DB


def _ensure_sources() -> None:
    if not TICKETS_DB.exists():
        raise FileNotFoundError(
            f"{TICKETS_DB} not found. Add tickets.db to the Data/ directory."
        )
    if not GUIDE_PDF.exists():
        raise FileNotFoundError(
            f"{GUIDE_PDF} not found. Add telecom_guide.pdf to the Data/ directory."
        )


def main() -> None:
    _ensure_sources()
    print("=== Ingesting knowledge sources ===")
    ingest_faq.main()
    ingest_tickets.main()
    ingest_guides.main()
    print("=== Done. Vector store ready in chroma_store/ ===")


if __name__ == "__main__":
    main()
