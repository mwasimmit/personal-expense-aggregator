"""Your own bank accounts and wallets (Meezan, JazzCash, Easypaisa...).

Each transaction can be linked to one account. Linking is by rule: the bank or
wallet name a parser stores with the transaction (``transactions.bank``), and,
when you have two accounts with the same bank, the last digits of the account
or phone number in the alert. A link you choose yourself is never changed by
the rules.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime

KINDS = ("bank", "wallet")


@dataclass
class Account:
    name: str
    kind: str = "bank"
    sources: list[str] = field(default_factory=list)  # bank / wallet names as stored with transactions
    digits: str | None = None                          # last digits, to tell two accounts at one bank apart
    opening_balance: float = 0.0
    opening_date: str | None = None                    # ISO date the opening balance is for
    id: int | None = None


def _digits(text: str | None) -> str:
    return re.sub(r"\D", "", text or "")


def check_account(acc: Account, others: list[Account]) -> str | None:
    """What is wrong with this account before saving, or None."""
    if not acc.name.strip():
        return "Give the account a name."
    if any(o.name.strip().lower() == acc.name.strip().lower() and o.id != acc.id for o in others):
        return f"You already have an account called {acc.name.strip()}."
    if acc.kind not in KINDS:
        return "Choose bank or wallet."
    if acc.digits and not _digits(acc.digits):
        return "Last digits must be numbers, e.g. 1234."
    if not acc.sources:
        return "Choose where its transactions come from, so they can be linked."
    return None


# ------------------------------------------------------------------ storage
def _row(r) -> Account:
    return Account(id=r["id"], name=r["name"], kind=r["kind"], sources=json.loads(r["sources"] or "[]"),
                   digits=r["digits"], opening_balance=r["opening_balance"] or 0.0, opening_date=r["opening_date"])


def list_accounts(store) -> list[Account]:
    return [_row(r) for r in store.conn.execute("SELECT * FROM accounts ORDER BY name").fetchall()]


def save_account(store, acc: Account) -> int:
    """Insert or update. Returns the account id."""
    values = (acc.name.strip(), acc.kind, json.dumps(acc.sources), _digits(acc.digits) or None,
              float(acc.opening_balance or 0), acc.opening_date)
    if acc.id:
        store.conn.execute("UPDATE accounts SET name=?, kind=?, sources=?, digits=?, opening_balance=?, "
                           "opening_date=? WHERE id=?", (*values, acc.id))
        acc_id = acc.id
    else:
        cur = store.conn.execute("INSERT INTO accounts (name, kind, sources, digits, opening_balance, opening_date, "
                                 "created_at) VALUES (?,?,?,?,?,?,?)", (*values, datetime.now().isoformat()))
        acc_id = cur.lastrowid
    store.conn.commit()
    return acc_id


def delete_account(store, acc_id: int) -> int:
    """Remove the account; its transactions stay, unlinked. Returns how many were unlinked."""
    n = store.conn.execute("UPDATE transactions SET account_id=NULL, account_source=NULL WHERE account_id=?",
                           (acc_id,)).rowcount
    store.conn.execute("DELETE FROM accounts WHERE id=?", (acc_id,))
    store.conn.commit()
    return n


def set_account(store, txn_ids: list[str], acc_id: int | None) -> None:
    """Your own choice for these transactions; rules leave it alone afterwards."""
    store.conn.executemany("UPDATE transactions SET account_id=?, account_source=? WHERE id=?",
                           [(acc_id, "user", t) for t in txn_ids])
    store.conn.commit()


def known_sources(store) -> dict[str, int]:
    """Bank / wallet names stored with your transactions, with how many each."""
    rows = store.conn.execute("SELECT bank, COUNT(*) n FROM transactions WHERE bank IS NOT NULL AND bank != '' "
                              "GROUP BY bank ORDER BY n DESC").fetchall()
    return {r["bank"]: r["n"] for r in rows}


# ----------------------------------------------------------------- linking
def match_account(accounts: list[Account], bank: str | None, account_no: str | None) -> int | None:
    """The account a transaction belongs to, by its bank name and account number.

    An account with last digits only takes transactions whose number ends with them.
    When several accounts fit equally well, none is chosen: link those yourself."""
    if not bank:
        return None
    bank_l, number = bank.strip().lower(), _digits(account_no)
    fits = [a for a in accounts if bank_l in (s.strip().lower() for s in a.sources)]
    with_digits = [a for a in fits if a.digits and number.endswith(a.digits)]
    without = [a for a in fits if not a.digits]
    for group in (with_digits, without):
        if len(group) == 1:
            return group[0].id
        if group:
            return None
    return None


def plan_links(store) -> list[dict]:
    """Transactions whose rule-based link would change. Links you set yourself are skipped."""
    accounts = list_accounts(store)
    names = {a.id: a.name for a in accounts}
    rows = store.conn.execute(
        "SELECT id, txn_date, amount, direction, merchant, bank, account, account_id FROM transactions "
        "WHERE account_source IS NULL OR account_source != 'user' ORDER BY txn_date DESC").fetchall()
    out = []
    for r in rows:
        new = match_account(accounts, r["bank"], r["account"])
        if new != r["account_id"]:
            out.append({"id": r["id"], "date": r["txn_date"], "amount": r["amount"], "direction": r["direction"],
                        "merchant": r["merchant"], "from": r["bank"], "now": names.get(r["account_id"]),
                        "will_be": names.get(new), "new_id": new})
    return out


def apply_links(store, changes: list[dict]) -> int:
    store.conn.executemany(
        "UPDATE transactions SET account_id=?, account_source=? WHERE id=?",
        [(c["new_id"], "rule" if c["new_id"] else None, c["id"]) for c in changes])
    store.conn.commit()
    return len(changes)


def link_counts(store) -> list[dict]:
    """Per account: how many transactions are linked, plus a row for unlinked ones."""
    rows = store.conn.execute(
        "SELECT a.name AS account, COUNT(t.id) AS n FROM accounts a LEFT JOIN transactions t "
        "ON t.account_id = a.id GROUP BY a.id ORDER BY a.name").fetchall()
    out = [{"account": r["account"], "transactions": r["n"]} for r in rows]
    free = store.conn.execute("SELECT COUNT(*) FROM transactions WHERE account_id IS NULL").fetchone()[0]
    out.append({"account": "(not linked)", "transactions": free})
    return out
