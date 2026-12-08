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


def _words(text: str | None) -> str:
    """'M.ALI PK00XXXX' -> ' M ALI PK00XXXX ' (for whole-word matching)."""
    return " " + " ".join(re.sub(r"[^A-Z0-9]+", " ", str(text or "").upper()).split()) + " "


def own_account_match(txn: dict, own_accounts: list[str]) -> str | None:
    """The entry of `own_accounts` that names this transaction's other party, if any.
    Only the merchant (who was paid / who paid) is searched, never the
    description, which may contain the account holder's own name."""
    who = _words(txn.get("merchant"))
    for name in own_accounts:
        n = _words(name)
        if n.strip() and n in who:
            return name.strip()
    return None


def transfer_category(categories: list[dict]) -> str | None:
    names = [c["name"] for c in categories if c["kind"] == "transfer"]
    return "Transfers" if "Transfers" in names else (names[0] if names else None)


def from_own_accounts(txn: dict, categories: list[dict], own_accounts: list[str]) -> Guess | None:
    """Money moved to or from one of the user's own accounts is a transfer."""
    name = own_account_match(txn, own_accounts)
    target = transfer_category(categories)
    if not name or not target:
        return None
    way = "to" if txn["direction"] == "debit" else "from"
    return Guess(target, 0.95, "rule", f"{way} your own account '{name}'")


def from_rules(txn: dict, categories: list[dict], transfers: bool = True) -> Guess | None:
    """Whole-word keyword match. The merchant/description (WHAT the money was for)
    is searched first; the mode (HOW it moved, e.g. "Funds Transfer") only if
    that finds nothing - so a salary paid by transfer is still "Salary".
    Within one text, the longest keyword wins.

    With ``transfers=False`` the transfer categories are not matched: used once
    the user has listed their own accounts, because then only money moved
    between those accounts is a transfer, not every IBFT/RAAST payment."""
    allowed = allowed_categories(categories, txn["direction"])
    if not transfers:
        allowed = [c for c in allowed if c["kind"] != "transfer"]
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


def llm_choices(categories: list[dict], direction: str) -> list[dict]:
    """Categories the LLM may pick from. Never a transfer: the model cannot know
    whose account the money went to, and it tended to file card purchases and
    bank fees as "Transfers", hiding them from the spending totals. Transfers
    come only from your own accounts list, keyword rules, memory or you."""
    return [c for c in allowed_categories(categories, direction) if c["kind"] != "transfer"]


def categorize_without_llm(txn: dict, categories: list[dict], own_accounts: list[str], recall) -> Guess | None:
    """Memory, then your own accounts, then keyword rules."""
    return (from_memory(txn, recall)
            or from_own_accounts(txn, categories, own_accounts)
            or from_rules(txn, categories, transfers=not own_accounts))


def fallback(txn: dict, categories: list[dict]) -> Guess:
    names = [c["name"] for c in allowed_categories(categories, txn["direction"])]
    default = "Other Income" if txn["direction"] == "credit" and "Other Income" in names else "Other"
    return Guess(default, 0.0, "default", "no rule, memory or model answer")


def recheck_transfers(store, own_accounts: list[str], apply: bool = False) -> list[dict]:
    """Re-file stored transactions after the own-accounts list (or this rule) changed.

    * Money to/from one of your own accounts becomes a transfer.
    * A transfer that is not to/from your own accounts (with the list set), or
      one the LLM chose, is filed again by keyword rules, else "Other" /
      "Other Income", so it counts as spending or income.

    Only automatic choices (rule, llm, default) are touched; anything you
    filed yourself or that came from your memory is left alone. Returns the
    changes; they are written only with ``apply=True``.
    """
    categories = store.list_categories()
    kinds = {c["name"]: c["kind"] for c in categories}
    target = transfer_category(categories)
    df = store.transactions_df()
    changes: list[dict] = []
    if df.empty:
        return changes
    for row in df.to_dict("records"):
        if row.get("category_source") not in ("rule", "llm", "default"):
            continue
        txn = {k: row.get(k) for k in ("merchant", "mode", "description", "direction")}
        current = row.get("category")
        guess = None
        if own_account_match(txn, own_accounts):
            if kinds.get(current) != "transfer":
                guess = from_own_accounts(txn, categories, own_accounts)
        elif kinds.get(current) == "transfer":
            if own_accounts or row.get("category_source") == "llm":
                guess = from_rules(txn, categories, transfers=not own_accounts) or fallback(txn, categories)
                if guess.source == "default":
                    guess.reason = "not to/from your own accounts" if own_accounts else "the LLM may not pick Transfers"
        if guess is None or guess.category == current:
            continue
        changes.append({"id": row["id"], "date": row["txn_date"], "direction": row["direction"],
                        "amount": row["amount"], "merchant": row.get("merchant"), "mode": row.get("mode"),
                        "from": current, "to": guess.category, "why": guess.reason})
        if apply:
            store.update_transaction(row["id"], category=guess.category, category_source=guess.source,
                                     category_confidence=round(guess.confidence, 2), category_reason=guess.reason)
    return changes
