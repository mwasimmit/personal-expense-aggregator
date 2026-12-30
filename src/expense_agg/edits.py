"""Saving the edits made in the dashboard's Transactions table.

Kept apart from the Streamlit page so it can be tested: `plan_edits` works out what the
edited table asks for, `apply_edits` writes it to the store.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from expense_agg.categorize import allowed_categories, fallback, rule_matches
from expense_agg.models import merchant_key


@dataclass
class EditPlan:
    deletes: list[dict[str, Any]] = field(default_factory=list)  # rows ticked for deletion
    updates: dict[str, dict[str, Any]] = field(default_factory=dict)  # id -> changed fields
    recategorized: list[str] = field(default_factory=list)  # ids whose category changed
    type_defaults: list[str] = field(default_factory=list)  # ids given "Other" because their type changed

    def __bool__(self) -> bool:
        return bool(self.deletes or self.updates)


def _blank(value: Any) -> Any:
    return None if value is None or (isinstance(value, float) and pd.isna(value)) or value == "" else value


NO_ACCOUNT = "(none)"


def month_choices(dates: pd.Series, moved: pd.Series, today: date | None = None, ahead: int = 3) -> list[str]:
    """Months (YYYY-MM, newest first) a transaction can be counted in: from the month before
    the first transaction to `ahead` months after today or the last one."""
    last = max(pd.Timestamp(today or date.today()), dates.max()).to_period("M") + ahead
    months = pd.period_range(dates.min().to_period("M") - 1, last, freq="M").strftime("%Y-%m")
    return sorted({*months, *moved.dropna()}, reverse=True)


def plan_edits(before: pd.DataFrame, edited: pd.DataFrame, account_ids: dict[str, int] | None = None) -> EditPlan:
    """Compare the table as shown (`before`) with the edited one. Both have an "id" column.
    `account_ids` maps account names to ids when the table has an "account_name" column."""
    plan = EditPlan()
    old_rows = before.set_index("id")
    for _, row in edited.iterrows():
        old = old_rows.loc[row["id"]]
        if bool(row.get("delete")):
            plan.deletes.append({k: row.get(k) for k in ("id", "txn_date", "amount", "merchant", "category", "origin")})
            continue
        updates: dict[str, Any] = {}
        if row["category"] != old["category"]:
            updates.update(category=row["category"], category_source="user", category_confidence=1.0,
                           category_reason="changed by you")
            plan.recategorized.append(row["id"])
        if "direction" in row and row["direction"] != old["direction"]:
            updates["direction"] = row["direction"]
        if _blank(row.get("merchant")) != _blank(old.get("merchant")):
            updates["merchant"] = row["merchant"]
        if _blank(row.get("notes")) != _blank(old.get("notes")):
            updates["notes"] = _blank(row["notes"])
        if "report_month" in row and _blank(row["report_month"]) != _blank(old["report_month"]):
            chosen = _blank(row["report_month"])
            own = pd.Timestamp(row["txn_date"]).strftime("%Y-%m")
            updates["report_month"] = None if chosen == own else chosen
        if account_ids is not None and "account_name" in row and \
                (_blank(row["account_name"]) or NO_ACCOUNT) != (_blank(old.get("account_name")) or NO_ACCOUNT):
            updates.update(account_id=account_ids.get(row["account_name"]), account_source="user")
        if updates:
            plan.updates[row["id"]] = updates
    return plan


def apply_edits(store, plan: EditPlan, rows: pd.DataFrame | None = None) -> dict[str, int]:
    """Write the plan to the store. Returns counts: deleted, changed, recategorized."""
    rules = store.list_rules()
    by_id = rows.set_index("id") if rows is not None else None
    for d in plan.deletes:
        store.delete_transaction(d["id"])
    categories = store.list_categories()
    for txn_id, updates in plan.updates.items():
        if new := updates.get("direction"):
            stored = store.get_transaction(txn_id) or {}
            if new == "debit" and stored.get("mode") == "Account Credit":
                updates["mode"] = None
            # "Other Income" can't stay on a payment (nor "Groceries" on money received).
            if "category" not in updates and \
                    stored.get("category") not in {c["name"] for c in allowed_categories(categories, new)}:
                updates.update(category=fallback({"direction": new}, categories).category,
                               category_source="default", category_confidence=0.0,
                               category_reason="you changed the type; pick a category")
                plan.type_defaults.append(txn_id)
        if updates.get("category_source") == "user":
            # Remember the merchant for next time - unless one of your rules covers this row:
            # then the rule decides, and e.g. one school-fee 1BILL payment must not teach the
            # app that every 1BILL payment is Education.
            stored = store.get_transaction(txn_id) or {}
            if not any(rule_matches(r, stored) for r in rules):
                merchant = updates.get("merchant", stored.get("merchant"))
                mode = by_id.loc[txn_id, "mode"] if by_id is not None and "mode" in by_id else stored.get("mode")
                store.remember(merchant_key(merchant, mode), updates["category"])
        store.update_transaction(txn_id, **updates)
    counts = {"deleted": len(plan.deletes), "changed": len(plan.updates), "recategorized": len(plan.recategorized)}
    return {**counts, "type_defaults": len(plan.type_defaults)} if plan.type_defaults else counts


def describe_saved(counts: dict[str, int]) -> str:
    parts = []
    if counts.get("changed"):
        parts.append(f"{counts['changed']} transaction(s) changed")
    if counts.get("deleted"):
        parts.append(f"{counts['deleted']} deleted")
    if not parts:
        return "Nothing to save: no changes in the table."
    text = "Saved: " + ", ".join(parts) + "."
    if counts.get("recategorized"):
        text += " Category changes are remembered for next time."
    if counts.get("type_defaults"):
        text += (f" {counts['type_defaults']} moved to Other / Other Income because the old category doesn't fit "
                 "the new type: pick a category for them.")
    return text
