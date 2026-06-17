"""Data-integrity tests for the knowledge sources (stdlib only — fast, no model load).

These verify the seed data matches the PRD before anything is embedded.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Categories the bot must cover (PRD §8).
EXPECTED_CATEGORIES = {
    "connectivity",
    "data",
    "roaming",
    "sim",
    "billing",
    "voice",
    "device",
    "account",
}


def test_faq_csv_has_question_answer_rows():
    faq_path = ROOT / "Data" / "faq.csv"
    with faq_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 10
    for row in rows:
        assert row["question"].strip()
        assert row["answer"].strip()


def test_tickets_db_covers_all_categories():
    """Verify the pre-built tickets.db satisfies PRD category and quality rules (FR-15)."""
    db_path = ROOT / "Data" / "tickets.db"
    assert db_path.exists(), f"tickets.db not found at {db_path}"

    conn = sqlite3.connect(db_path)
    try:
        categories = {r[0] for r in conn.execute("SELECT DISTINCT category FROM tickets")}
        total = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        unresolved = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE resolution IS NULL OR resolution = ''"
        ).fetchone()[0]
    finally:
        conn.close()

    assert EXPECTED_CATEGORIES <= categories
    assert total >= len(EXPECTED_CATEGORIES)
    assert unresolved == 0  # every ticket must be resolved (FR-15)
