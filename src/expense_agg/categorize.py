"""Deterministic categorization: the user's memory first, then keyword rules.

The LLM is only asked when both of these fail (see the graph's
``categorize`` node). Each step returns a :class:`Guess` with a confidence,
and the graph decides whether a human should look at it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import merchant_key


@dataclass
class Guess:
    category: str
    confidence: float
    source: str  # memory | rule | llm | default
    reason: str


def allowed_categories(categories: list[dict], direction: str) -> list[dict]:
    kinds = ("expense", "transfer") if direction == "debit" else ("income", "transfer")
    return [c for c in categories if c["kind"] in kinds]


def from_memory(txn: dict, recall) -> Guess | None:
    """`recall` is Store.recall - a function merchant_key -> memory row."""
    key = merchant_key(txn.get("merchant"), txn.get("mode"))
    row = recall(key)
    if not row:
        return None
    confidence = min(0.99, 0.85 + 0.05 * row["times_confirmed"])
    return Guess(row["category"], confidence, "memory", f"you filed '{key}' as {row['category']} before")


def from_rules(txn: dict, categories: list[dict]) -> Guess | None:
    """Whole-word keyword match. The merchant/description (WHAT the money was for)
    is searched first; the mode (HOW it moved, e.g. "Funds Transfer") only if
    that finds nothing - so a salary paid by transfer is still "Salary".
    Within one text, the longest keyword wins."""
    allowed = allowed_categories(categories, txn["direction"])
    texts = [
        " ".join(str(txn.get(k) or "") for k in ("merchant", "description")).lower(),
        str(txn.get("mode") or "").lower(),
    ]
    for haystack in texts:
        best: tuple[int, str, str] | None = None
        for cat in allowed:
            for kw in cat["keywords"]:
                if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", haystack):
                    if best is None or len(kw) > best[0]:
                        best = (len(kw), cat["name"], kw)
        if best:
            return Guess(best[1], 0.9, "rule", f"keyword '{best[2]}'")
    return None


def fallback(txn: dict, categories: list[dict]) -> Guess:
    names = [c["name"] for c in allowed_categories(categories, txn["direction"])]
    default = "Other Income" if txn["direction"] == "credit" and "Other Income" in names else "Other"
    return Guess(default, 0.0, "default", "no rule, memory or model answer")
