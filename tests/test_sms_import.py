"""Importing an SMS export (DateTime, Contact, Content): each message goes through the agent."""

from __future__ import annotations

import re

import pandas as pd

from expense_agg.importers import detect_message_columns, import_messages, message_senders

from .conftest import FakeLLM, extraction, fixture_text


def read_sms(text: str):
    """A correct 'LLM' for the test SMS: amount and merchant, but no date in the text."""
    if "OTP" in text or "Rs" not in text:
        return extraction(is_transaction=False)
    amt = float(re.search(r"Rs\.?\s?([\d,.]+\d)", text).group(1).replace(",", ""))
    merchant = re.search(r" at (.+?)\.", text).group(1)
    return extraction(amount=amt, currency="PKR", direction="debit", merchant=merchant, mode="Card Purchase")


SMS = pd.DataFrame([
    {"DateTime": "2026-11-26 17:15:00", "Contact": "8079", "Content": "Rs.1,650.00 paid at LEOPARDS ABPARA. Bal Rs.10,000"},
    {"DateTime": "2026-11-27 09:30:00", "Contact": "8079", "Content": "Rs.700.00 paid at CORNER CAFE. Bal Rs.9,300"},
    {"DateTime": "2026-11-27 09:31:00", "Contact": "8079", "Content": "Your OTP is 123456. Do not share it."},
    {"DateTime": "2026-11-27 10:00:00", "Contact": "+92 300 1234567", "Content": "Can you send Rs 500 for lunch?"},
    {"DateTime": "2026-11-27 11:00:00", "Contact": "+92 300 1234567", "Content": "See you at 5"},
])


def test_detects_an_sms_export_and_suggests_bank_senders():
    cols = detect_message_columns(list(SMS.columns))
    assert cols == {"text": "Content", "sender": "Contact", "datetime": "DateTime"}
    assert detect_message_columns(["date", "amount", "merchant"]) is None
    senders = message_senders(SMS, cols).set_index("contact")
    assert bool(senders.loc["8079", "suggested"])
    assert not bool(senders.loc["+92 300 1234567", "suggested"])   # a person, not a bank


def test_sms_are_read_dated_by_arrival_and_never_imported_twice(make_pipeline):
    llm = FakeLLM(read_sms, category="Food & Dining", confidence=0.95)
    p = make_pipeline(llm)
    cols = detect_message_columns(list(SMS.columns))
    counts = import_messages(p, SMS, cols, contacts={"8079"})
    assert counts == {"stored": 2, "skipped_no_amount": 1}     # the OTP never reaches the LLM
    df = p.store.transactions_df().sort_values("txn_date")
    assert list(df["txn_date"].astype(str)) == ["2026-11-26", "2026-11-27"]   # from DateTime
    assert df.iloc[0]["txn_time"][:5] == "17:15"
    assert set(df["origin"]) == {"sms"}
    assert import_messages(p, SMS, cols, contacts={"8079"}) == {"already_processed": 2, "skipped_no_amount": 1}


def test_same_transaction_by_email_and_sms_is_stored_once(make_pipeline):
    p = make_pipeline(FakeLLM(read_sms, category="Shopping", confidence=0.95))
    assert p.process_text(fixture_text("meezan_debit_card.txt"))["status"] == "stored"   # PKR 1,650 at 17:15
    sms = SMS.iloc[[0]]
    counts = import_messages(p, sms, detect_message_columns(list(sms.columns)))
    assert counts == {"duplicate": 1}
    assert len(p.store.transactions_df()) == 1


def test_guessed_date_and_null_strings_from_the_llm_are_dropped(make_pipeline):
    """A small model given an undated SMS often answers date=today and time="null"."""
    sloppy = extraction(amount=1650.0, currency="PKR", direction="debit", merchant="LEOPARDS ABPARA",
                        date="2030-01-01", time="null", reference="null")
    p = make_pipeline(FakeLLM(sloppy, category="Shopping", confidence=0.95))
    r = p.process_text("Rs.1,650.00 paid at LEOPARDS ABPARA. Bal Rs.10,000", sender="sms:8079",
                       origin="sms", received_at="2026-11-26T17:15", source_id="sms:t1")
    assert r["status"] == "stored"
    assert r["transaction"]["txn_date"] == "2026-11-26"
    assert r["transaction"]["txn_time"].startswith("17:15")
    assert r["transaction"]["reference"] is None
