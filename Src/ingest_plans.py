"""Ingest plans.json into the `plans` collection.

Each plan/add-on becomes one document whose page_content is a human-readable
summary so the retriever can match natural-language pricing questions.
"""

from __future__ import annotations

import json

from langchain_core.documents import Document

from config import COLLECTION_PLANS, PLANS_JSON
from vectorstore import reset_collection


def _plan_to_text(plan: dict) -> str:
    """Render one plan entry as a readable text block for embedding."""
    lines = [f"Plan: {plan['name']} (ID: {plan['id']})"]

    price = plan.get("monthly_price") or plan.get("price")
    price_unit = plan.get("price_unit", "per month")
    if price is not None:
        lines.append(f"Price: ${price} {price_unit}")

    if plan.get("lines_included"):
        lines.append(f"Lines included: {plan['lines_included']}")
    if plan.get("price_per_line"):
        lines.append(f"Price per line: ${plan['price_per_line']}/month")

    if plan.get("data_unlimited"):
        lines.append("Data: Unlimited")
    elif plan.get("data_gb") is not None:
        lines.append(f"Data: {plan['data_gb']} GB")

    if plan.get("hotspot_gb"):
        lines.append(f"Hotspot: {plan['hotspot_gb']} GB")
    if plan.get("network"):
        lines.append(f"Network: {plan['network']}")
    if plan.get("contract"):
        lines.append(f"Contract: {plan['contract']}")
    if plan.get("coverage"):
        lines.append(f"Coverage: {plan['coverage']}")
    if plan.get("eligibility"):
        lines.append(f"Eligibility: {plan['eligibility']}")
    if plan.get("intro_offer"):
        lines.append(f"Intro offer: {plan['intro_offer']}")

    features = plan.get("features", [])
    if features:
        lines.append("Features: " + "; ".join(features))

    if plan.get("best_for"):
        lines.append(f"Best for: {plan['best_for']}")

    return "\n".join(lines)


def load_plan_documents() -> list[Document]:
    if not PLANS_JSON.exists():
        raise FileNotFoundError(f"{PLANS_JSON} not found.")

    with PLANS_JSON.open() as f:
        data = json.load(f)

    docs = []
    for plan in data["plans"]:
        text = _plan_to_text(plan)
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": COLLECTION_PLANS,
                    "plan_id": plan["id"],
                    "category": plan.get("category", ""),
                },
            )
        )
    return docs


def main() -> None:
    documents = load_plan_documents()
    store = reset_collection(COLLECTION_PLANS)
    store.add_documents(documents)
    print(f"[plans] ingested {len(documents)} plans into '{COLLECTION_PLANS}'.")


if __name__ == "__main__":
    main()
