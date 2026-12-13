"""Cash as a pocket wallet.

Two ways to count cash (Settings -> Data -> Cash):

* simple (default): an ATM withdrawal is spending the day you withdraw it.
* wallet: from a start date on, a withdrawal only moves money from the bank to your
  pocket. Spending happens when you record a purchase "Paid with: Cash". The cash in
  your pocket is

      opening amount + withdrawals + cash received - cash purchases

  and "Count my cash" records the difference to what you really have, so purchases you
  never typed in still end up in your spending.

Months before the start date are not touched.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date

import pandas as pd

from . import analytics as an
from .db import Store
from .models import Transaction

WITHDRAWAL = "Cash Withdrawal"          # the category ATM alerts are filed under
NOT_RECORDED = "Cash not recorded"      # what "Count my cash" books missing purchases as
CASH_MODE = "Cash"                      # "Paid with" value of cash purchases


@dataclass
class CashSettings:
    mode: str = "simple"                # "simple" | "wallet"
    since: date | None = None           # first day counted as a wallet
    opening: float = 0.0                # cash in your pocket on that day

    @property
    def wallet(self) -> bool:
        return self.mode == "wallet" and self.since is not None


def get_settings(store: Store) -> CashSettings:
    since = store.get_setting("cash_since")
    return CashSettings(mode=store.get_setting("cash_mode", "simple") or "simple",
                        since=date.fromisoformat(since) if since else None,
                        opening=float(store.get_setting("cash_opening", "0") or 0))


def save_settings(store: Store, s: CashSettings) -> None:
    store.set_setting("cash_mode", s.mode)
    store.set_setting("cash_since", s.since.isoformat() if s.since else "")
    store.set_setting("cash_opening", str(float(s.opening or 0)))
    if s.wallet:
        ensure_category(store)


def ensure_category(store: Store) -> None:
    if NOT_RECORDED not in store.category_names():
        store.upsert_category(NOT_RECORDED, "expense",
                              "Cash spent on things you did not record (found by counting your cash)")


def wallet_rows(df: pd.DataFrame, since: date) -> pd.Series:
    """Withdrawals that only fill the pocket (on or after `since`)."""
    if df.empty:
        return pd.Series(dtype=bool)
    return ((df["category"] == WITHDRAWAL) & (df["direction"] == "debit")
            & (df["txn_date"].dt.date >= since))


def pocket(df: pd.DataFrame, s: CashSettings) -> dict[str, float]:
    """Cash in your pocket now, and how it got there."""
    out = {"opening": s.opening, "withdrawn": 0.0, "received": 0.0, "spent": 0.0, "balance": s.opening}
    if not s.wallet or df.empty:
        return out
    d = df[df["txn_date"].dt.date >= s.since]
    is_cash = d["mode"].fillna("") == CASH_MODE
    withdrawal = (d["category"] == WITHDRAWAL) & (d["direction"] == "debit")
    out["withdrawn"] = float(d.loc[withdrawal, "amount"].sum())
    out["received"] = float(d.loc[is_cash & (d["direction"] == "credit"), "amount"].sum())
    out["spent"] = float(d.loc[is_cash & ~withdrawal & (d["direction"] == "debit"), "amount"].sum())
    out["balance"] = s.opening + out["withdrawn"] + out["received"] - out["spent"]
    return out


def preview(store: Store, s: CashSettings) -> pd.DataFrame:
    """Spending per month now vs with settings `s`, for the months that change."""
    now = an.load_frame(store)
    after = an.load_frame(store, cash=s)
    a = an.spending(now).groupby("month")["amount"].sum().rename("now")
    b = an.spending(after).groupby("month")["amount"].sum().rename("after")
    out = pd.concat([a, b], axis=1).fillna(0.0)
    out["difference"] = out["after"] - out["now"]
    out = out[out["difference"].abs() > 0.005].sort_index()
    return out.reset_index().rename(columns={"index": "month"})


def count_cash(store: Store, actual: float, when: date | None = None) -> dict | None:
    """Record the gap between what the app expects in your pocket and `actual`.

    More expected than you have -> a "Cash not recorded" purchase (counts as spending).
    Less expected than you have -> cash received from an unrecorded source, booked as a
    transfer so it does not count as income. Returns the stored row, or None if no gap.
    """
    s = get_settings(store)
    if not s.wallet:
        raise ValueError("Cash is not counted as a pocket wallet (Settings -> Data -> Cash).")
    expected = pocket(an.load_frame(store), s)["balance"]
    gap = round(expected - float(actual), 2)
    if abs(gap) < 0.01:
        return None
    ensure_category(store)
    when = when or date.today()
    debit = gap > 0
    txn = Transaction.model_validate({
        "txn_date": when.isoformat(), "amount": abs(gap), "direction": "debit" if debit else "credit",
        "merchant": NOT_RECORDED if debit else "Cash found when counting", "mode": CASH_MODE,
        "origin": "manual", "source_id": f"cashcount:{uuid.uuid4().hex[:12]}",
        "notes": f"Counted {actual:,.2f} in pocket; the app expected {expected:,.2f}.",
    })
    txn_id = store.insert_transaction(txn)
    store.update_transaction(txn_id, category=NOT_RECORDED if debit else "Transfers", category_source="user",
                             category_confidence=1.0, category_reason="cash count")
    return store.get_transaction(txn_id)
