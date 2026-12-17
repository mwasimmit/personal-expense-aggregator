"""Your accounts and wallets: linking transactions to them."""

from __future__ import annotations

import pandas as pd

from expense_agg.accounts import (Account, apply_links, check_account, delete_account, known_sources, link_counts,
                                  list_accounts, match_account, plan_links, save_account, set_account)
from expense_agg.db import Store
from expense_agg.edits import NO_ACCOUNT, apply_edits, plan_edits
from expense_agg.models import Transaction


def txn(day: int, amount: float, bank: str | None, account: str | None = None, **kw) -> Transaction:
    return Transaction(txn_date=f"2026-12-{day:02d}", amount=amount, bank=bank, account=account,
                       merchant=f"SHOP {day}", origin="email", **kw)


def test_matching_by_bank_name_and_last_digits():
    meezan = Account(id=1, name="Meezan", sources=["Meezan Bank"])
    savings = Account(id=2, name="Meezan savings", sources=["Meezan Bank"], digits="5678")
    jazz = Account(id=3, name="JazzCash", kind="wallet", sources=["JazzCash", "JazzCash SMS"])
    accounts = [meezan, savings, jazz]
    assert match_account(accounts, "Meezan Bank", "xxx1234") == 1      # no digits match -> the plain one
    assert match_account(accounts, "meezan bank", "xxx5678") == 2      # digits win
    assert match_account(accounts, "JazzCash SMS", None) == 3
    assert match_account(accounts, "HBL", "xxx1234") is None
    assert match_account(accounts, None, None) is None
    twins = [meezan, Account(id=4, name="Meezan 2", sources=["Meezan Bank"])]
    assert match_account(twins, "Meezan Bank", "xxx1") is None        # can't tell: you choose


def test_account_checks():
    have = [Account(id=1, name="JazzCash", sources=["JazzCash"])]
    assert check_account(Account(name=" "), have) == "Give the account a name."
    assert "already" in check_account(Account(name="jazzcash", sources=["X"]), have)
    assert check_account(Account(id=1, name="JazzCash", sources=["JazzCash"]), have) is None  # editing itself
    assert "numbers" in check_account(Account(name="A", sources=["X"], digits="abc"), have)
    assert "come from" in check_account(Account(name="A"), have)


def test_existing_transactions_are_linked_after_preview_and_new_ones_on_save():
    store = Store(":memory:")
    for t in [txn(1, 100, "Meezan Bank", "xxx1234"), txn(2, 200, "Meezan Bank", "xxx1234"),
              txn(3, 300, "JazzCash"), txn(4, 50, None)]:
        store.insert_transaction(t)
    assert known_sources(store) == {"Meezan Bank": 2, "JazzCash": 1}

    meezan = save_account(store, Account(name="Meezan", sources=["Meezan Bank"], opening_balance=5000,
                                         opening_date="2026-12-01"))
    assert list_accounts(store)[0].opening_balance == 5000
    changes = plan_links(store)
    assert [(c["amount"], c["will_be"]) for c in changes] == [(200, "Meezan"), (100, "Meezan")]
    assert apply_links(store, changes) == 2
    assert plan_links(store) == []

    jazz = save_account(store, Account(name="JazzCash", kind="wallet", sources=["JazzCash"]))
    apply_links(store, plan_links(store))
    store.insert_transaction(txn(5, 75, "JazzCash"))                    # new: linked when stored
    rows = {r["amount"]: (r["account_id"], r["account_source"])
            for r in store.conn.execute("SELECT amount, account_id, account_source FROM transactions")}
    assert rows == {100: (meezan, "rule"), 200: (meezan, "rule"), 300: (jazz, "rule"), 50: (None, None),
                    75: (jazz, "rule")}
    assert {r["account"]: r["transactions"] for r in link_counts(store)} == {
        "JazzCash": 2, "Meezan": 2, "(not linked)": 1}

    # Your own choice is kept: the rules no longer touch it.
    cash_id = store.conn.execute("SELECT id FROM transactions WHERE amount=50").fetchone()[0]
    set_account(store, [cash_id], jazz)
    assert plan_links(store) == []

    # Removing an account unlinks its transactions; they stay.
    assert delete_account(store, jazz) == 3
    assert store.conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 5


def test_manual_choice_is_stored_as_yours():
    store = Store(":memory:")
    acc = save_account(store, Account(name="Easypaisa", kind="wallet", sources=["Easypaisa"]))
    store.insert_transaction(Transaction(txn_date="2026-12-05", amount=40, origin="manual", account_id=acc,
                                         source_id="manual:1"))
    row = store.conn.execute("SELECT account_id, account_source FROM transactions").fetchone()
    assert (row["account_id"], row["account_source"]) == (acc, "user")


def test_changing_the_account_on_the_transactions_page():
    store = Store(":memory:")
    a = save_account(store, Account(name="Meezan", sources=["Meezan Bank"]))
    b = save_account(store, Account(name="JazzCash", kind="wallet", sources=["JazzCash"]))
    tid = store.insert_transaction(txn(1, 100, "Meezan Bank"))
    before = pd.DataFrame([{"id": tid, "category": "Other", "merchant": "SHOP 1", "notes": "",
                            "account_name": "Meezan", "delete": False}])
    edited = before.copy()
    edited.loc[0, "account_name"] = "JazzCash"
    plan = plan_edits(before, edited, {"Meezan": a, "JazzCash": b})
    assert plan.updates == {tid: {"account_id": b, "account_source": "user"}}
    apply_edits(store, plan, edited)
    assert store.get_transaction(tid)["account_id"] == b
    edited.loc[0, "account_name"] = NO_ACCOUNT
    plan = plan_edits(before, edited, {"Meezan": a, "JazzCash": b})
    assert plan.updates[tid]["account_id"] is None
    assert plan_edits(before, before.copy(), {"Meezan": a}).updates == {}


def test_add_form_account_reaches_the_store(make_pipeline):
    p = make_pipeline()
    acc = save_account(p.store, Account(name="JazzCash", kind="wallet", sources=["JazzCash"]))
    result = p.add_manual({"txn_date": "2026-12-05", "amount": 300, "direction": "debit", "merchant": "CORNER",
                           "mode": "Cash", "category": "Other", "account_id": acc})
    row = p.store.get_transaction(result["txn_id"])
    assert (row["account_id"], row["account_source"]) == (acc, "user")
