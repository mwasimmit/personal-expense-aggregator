"""Cash as a pocket wallet: withdrawals fill the pocket, cash purchases are the spending."""

from datetime import date

import pytest

from expense_agg import analytics as an
from expense_agg import cash
from expense_agg.db import Store
from expense_agg.models import Transaction


def _add(store, day, amount, category, mode, direction="debit", merchant="X"):
    t = Transaction.model_validate({"txn_date": day, "amount": amount, "direction": direction, "merchant": merchant,
                                    "mode": mode, "origin": "manual", "source_id": f"{day}-{amount}-{merchant}"})
    txn_id = store.insert_transaction(t)
    store.update_transaction(txn_id, category=category)
    return txn_id


@pytest.fixture
def store():
    s = Store()
    _add(s, "2026-11-10", 5000, "Cash Withdrawal", "ATM Withdrawal", merchant="ATM NOV")    # before the start
    _add(s, "2026-12-02", 10000, "Cash Withdrawal", "ATM Withdrawal", merchant="ATM DEC")
    _add(s, "2026-12-03", 3000, "Groceries", "Cash", merchant="CORNER SHOP")              # cash purchase
    _add(s, "2026-12-04", 1200, "Food & Dining", "Card Purchase", merchant="CAFE")        # card: not pocket
    return s


def spent(store, month):
    return an.kpis(an.load_frame(store), month)["spend"]


def test_simple_mode_counts_withdrawal_and_purchase(store):
    assert spent(store, "2026-12") == 10000 + 3000 + 1200      # today's behaviour: cash counted twice


def test_wallet_mode_counts_cash_once_from_start_date(store):
    cash.save_settings(store, cash.CashSettings("wallet", date(2026, 12, 1), opening=500))
    assert spent(store, "2026-12") == 3000 + 1200
    assert spent(store, "2026-11") == 5000                     # months before the start keep their totals
    p = cash.pocket(an.load_frame(store), cash.get_settings(store))
    assert (p["withdrawn"], p["spent"], p["balance"]) == (10000, 3000, 500 + 10000 - 3000)


def test_preview_lists_only_changed_months(store):
    rows = cash.preview(store, cash.CashSettings("wallet", date(2026, 12, 1)))
    assert rows["month"].tolist() == ["2026-12"] and rows["difference"].tolist() == [-10000]
    assert spent(store, "2026-12") == 14200                    # preview saves nothing


def test_count_my_cash_books_the_gap(store):
    cash.save_settings(store, cash.CashSettings("wallet", date(2026, 12, 1)))
    row = cash.count_cash(store, 4000, when=date(2026, 12, 10))  # expected 7000, have 4000
    assert (row["category"], row["direction"], row["amount"], row["mode"]) == ("Cash not recorded", "debit", 3000, "Cash")
    assert spent(store, "2026-12") == 3000 + 1200 + 3000
    assert cash.pocket(an.load_frame(store), cash.get_settings(store))["balance"] == 4000
    assert cash.count_cash(store, 4000) is None                   # no gap, nothing stored
    found = cash.count_cash(store, 4500, when=date(2026, 12, 11))  # more than expected
    assert (found["direction"], found["category"]) == ("credit", "Transfers")
    assert an.kpis(an.load_frame(store), "2026-12")["income"] == 0  # not counted as income


def test_count_needs_wallet_mode(store):
    with pytest.raises(ValueError):
        cash.count_cash(store, 100)
