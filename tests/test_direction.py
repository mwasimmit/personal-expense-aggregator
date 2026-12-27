"""Money in or out: read from the wording, asked when the text doesn't say, correctable in the table."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from expense_agg.dates import check_date
from expense_agg.edits import apply_edits, describe_saved, plan_edits
from expense_agg.models import Transaction
from expense_agg.profiles import direction_from_words

from .conftest import FakeLLM, extraction

BUNDLE = ("Thank you for using JazzCash. Your transaction of PKR 1700.00 with SOME TELECOM LIMITED SM was "
          "successful.\nTID: 123456789012\nDate/Time: 12/03/26 12:05:33 PM")
UNCLEAR = "Dear Customer, your Debit / Credit Card transaction of PKR 600.00 has been processed successfully."


@pytest.mark.parametrize("text, expected", [
    (BUNDLE, "debit"),
    ("Your payment against M-Tag ID: 1 of amount Rs 495.00 is successful. Fee: Rs.20.", "debit"),
    ("PKR 580,000.00 INWARD CLEARING VIA CHEQUE NO: 1 against A/C xxx1234 on 31-Aug-2021", "debit"),
    ("Card 4321 used: Rs. 999.00 at KFC on 28/11/2026", "debit"),
    ("JazzCash has added Rs 50.00 in your Mobile Account. Balance: Rs 65.50.", "credit"),
    ("TRANSACTION CREDIT of PKR 10,000.00 on your A/C xxx1234", "credit"),
    ("Your transaction of PKR 1700.00 with SHOP was reversed.", "credit"),       # plain words still win
    (UNCLEAR, None),
    ("Your balance is Rs 9,000", None),
])
def test_wordings(text, expected):
    assert direction_from_words(text) == expected


def test_payment_the_model_called_income_is_stored_as_a_payment(make_pipeline):
    wrong = extraction(amount=1700.0, currency="PKR", direction="credit", date="2026-12-03", time="12:05",
                       merchant="SOME TELECOM LIMITED SM", mode="Account Credit")
    p = make_pipeline(FakeLLM(wrong, category="Mobile & Internet", confidence=0.95))
    result = p.process_text(BUNDLE, sender="sms:8558", source_id="sms:1", origin="sms",
                            received_at="2026-12-03T12:05")
    row = p.store.get_transaction(result["txn_id"])
    assert (row["direction"], row["category"], row["mode"]) == ("debit", "Mobile & Internet", None)
    assert row["txn_date"] == "2026-12-03"


def test_unclear_direction_waits_for_you_and_you_can_correct_it(make_pipeline):
    guess = extraction(amount=600.0, currency="PKR", direction="credit", mode="Account Credit")
    p = make_pipeline(FakeLLM(guess, category="Other Income", confidence=0.99))
    result = p.process_text(UNCLEAR, sender="sms:8558", source_id="sms:2", origin="sms",
                            received_at="2026-12-03T12:05")
    assert result["status"] == "pending_review"
    [item] = p.pending_reviews()
    assert item["direction_unsure"]
    assert p.store.llm_samples("sms:8558") == []                  # a guess must not teach a parser
    done = p.resolve_review(item["thread_id"], category="Shopping", direction="debit")
    row = p.store.get_transaction(done["txn_id"])
    assert (row["direction"], row["category"], row["mode"]) == ("debit", "Shopping", None)


def _row(store, **fields):
    txn_id = store.insert_transaction(Transaction(
        txn_date="2026-12-03", amount=1700, direction="credit", merchant="SOME TELECOM", mode="Account Credit",
        category="Other Income", category_source="llm", origin="sms", source_id="sms:3", **fields))
    cols = ["id", "direction", "txn_date", "amount", "category", "merchant", "mode", "origin", "notes"]
    return txn_id, pd.DataFrame([store.get_transaction(txn_id)])[cols]


def test_type_and_category_can_be_corrected_in_the_table(make_pipeline):
    store = make_pipeline().store
    txn_id, before = _row(store)
    edited = before.assign(direction="debit", category="Mobile & Internet")
    apply_edits(store, plan_edits(before, edited), edited)
    row = store.get_transaction(txn_id)
    assert (row["direction"], row["category"], row["mode"], row["category_source"]) == (
        "debit", "Mobile & Internet", None, "user")


def test_changing_only_the_type_does_not_keep_an_income_category(make_pipeline):
    store = make_pipeline().store
    txn_id, before = _row(store)
    edited = before.assign(direction="debit")
    counts = apply_edits(store, plan_edits(before, edited), edited)
    assert store.get_transaction(txn_id)["category"] == "Other"
    assert "pick a category" in describe_saved(counts)
    assert store.recall("some telecom") is None                   # nothing learned from a default


def test_month_first_date_read_the_wrong_way_round():
    assert check_date("2026-03-12", BUNDLE, "2026-12-03T12:05")[0] == date(2026, 12, 3)
    assert check_date("2026-12-03", BUNDLE, "2026-12-03T12:05") == (date(2026, 12, 3), None)
    assert check_date("2026-03-12", BUNDLE, "2026-06-20T12:05") == (date(2026, 3, 12), None)  # arrival is no help
