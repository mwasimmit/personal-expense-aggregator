"""Saving the Transactions table: a category change never deletes, deletes are listed."""

import pandas as pd

from expense_agg.db import Store
from expense_agg.edits import apply_edits, describe_saved, plan_edits
from expense_agg.models import Transaction


def _table(store):
    rows = []
    for i, (merchant, amount) in enumerate([("SHOP A", 100), ("1BILL INVOICES", 26325), ("SHOP C", 300)]):
        t = Transaction.model_validate({"txn_date": "2026-12-01", "amount": amount, "direction": "debit",
                                        "merchant": merchant, "mode": "Bill Payment", "origin": "sms",
                                        "source_id": f"s{i}"})
        txn_id = store.insert_transaction(t)
        store.update_transaction(txn_id, category="Bills & Utilities")
        rows.append({"id": txn_id, "txn_date": pd.Timestamp("2026-12-01"), "amount": amount,
                     "category": "Bills & Utilities", "merchant": merchant, "mode": "Bill Payment",
                     "origin": "sms", "notes": ""})
    table = pd.DataFrame(rows)
    table.insert(0, "delete", False)
    return table


def test_category_change_only_updates():
    store = Store()
    table = _table(store)
    edited = table.copy()
    edited.loc[1, "category"] = "Education"
    plan = plan_edits(table, edited)
    assert plan.deletes == [] and list(plan.updates) == [table.loc[1, "id"]]
    counts = apply_edits(store, plan, edited)
    assert counts == {"deleted": 0, "changed": 1, "recategorized": 1}
    assert len(store.conn.execute("SELECT id FROM transactions").fetchall()) == 3
    assert store.get_transaction(table.loc[1, "id"])["category"] == "Education"
    assert store.recall("1bill invoices") is not None


def test_ticked_delete_is_listed_and_counted():
    store = Store()
    table = _table(store)
    edited = table.copy()
    edited.loc[1, "category"] = "Education"
    edited.loc[2, "delete"] = True
    plan = plan_edits(table, edited)
    assert [(d["merchant"], d["amount"]) for d in plan.deletes] == [("SHOP C", 300)]
    counts = apply_edits(store, plan, edited)
    assert describe_saved(counts).startswith("Saved: 1 transaction(s) changed, 1 deleted.")
    assert store.get_transaction(table.loc[2, "id"]) is None
    assert store.get_transaction(table.loc[1, "id"]) is not None


def test_no_changes_says_so():
    store = Store()
    table = _table(store)
    plan = plan_edits(table, table.copy())
    assert not plan
    assert describe_saved(apply_edits(store, plan, table)) == "Nothing to save: no changes in the table."
