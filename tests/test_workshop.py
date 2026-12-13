"""Parser workshop: balance after a transaction, readable patterns, tests on real messages."""

from __future__ import annotations

import pandas as pd
import yaml

from expense_agg.importers import count_reader, sender_messages
from expense_agg.models import Transaction
from expense_agg.profile_builder import (BALANCE_REGEX, add_balance, load_profile_yaml, pattern_rows,
                                         preview_profile, profile_to_yaml, try_on_messages)
from expense_agg.profiles import BankProfile

WALLET = BankProfile(
    id="wallet_sms", name="Test Wallet", currency="PKR",
    match={"senders": ["sms:wallet"], "body_regex": ["(?i)test wallet"]},
    ignore_regex=[r"(?i)\bOTP\b"],
    amount_regex=r"(?i)(?P<currency>Rs\.?)\s*(?P<amount>[\d,]+(?:\.\d{1,2})?)",
    direction_words={"debit": ["sent", "paid"], "credit": ["received"]},
    date_regex=r"\d{2}-\d{2}-\d{4}", date_formats=["%d-%m-%Y"],
    merchant_regex=r"(?i)\b(?:to|from)\s+(?P<merchant>[A-Z][A-Za-z ]{2,30}?)(?=\s+on\b)",
)
SENT = "Test Wallet: Rs.1,500.00 sent to ALI STORE on 05-12-2026. Avl Bal: Rs. 8,250.50"
RECEIVED = "Test Wallet: Rs.2,000 received from BANK on 06-12-2026. New balance is Rs 10,250.50"
OTP = "Test Wallet OTP 1234 for Rs.10 payment. Do not share."
NO_DATE = "Test Wallet: Rs.300 paid to SHOP X today"


def test_balance_is_read_by_pattern_or_label_and_stored():
    wallet = add_balance(WALLET, [SENT])
    assert wallet.balance_regex == BALANCE_REGEX
    assert wallet.parse(SENT)["balance_after"] == 8250.50
    assert wallet.parse(RECEIVED)["balance_after"] == 10250.50
    assert "balance_after" not in WALLET.parse(SENT)            # no balance rule: nothing read
    assert add_balance(WALLET, [NO_DATE]).balance_regex is None  # samples without a balance

    labelled = WALLET.model_copy(update={"fields": {"date": ["Date"], "balance": ["Available Balance"]}})
    text = "Test Wallet\nRs.500 sent to X\nDate : 07-12-2026\nAvailable Balance : Rs. 1,234.00"
    assert labelled.parse(text)["balance_after"] == 1234.0

    txn = Transaction(txn_date="2026-12-05", amount=1500, balance_after="8,250.50")
    assert txn.balance_after == 8250.5


def test_balance_is_saved_with_the_transaction(make_pipeline):
    p = make_pipeline()
    p.profiles.append(add_balance(WALLET, [SENT]))
    p.reload_profiles = lambda: None
    from expense_agg.graph import build_graph
    p.graph = build_graph(p.cfg, p.store, p.llm, p.profiles, p.checkpointer)
    result = p.process_text(SENT, sender="sms:wallet", origin="sms")
    assert result["parse_method"] == "regex"
    row = p.store.conn.execute("SELECT balance_after FROM transactions").fetchone()
    assert row["balance_after"] == 8250.5


def test_yaml_edits_are_checked_before_use():
    text = profile_to_yaml(WALLET)
    assert load_profile_yaml(text)[0].id == "wallet_sms"
    assert "can't be read" in load_profile_yaml("id: [unclosed")[1]
    assert "incomplete" in load_profile_yaml("id: x\nname: y")[1]
    bad = yaml.safe_load(text)
    bad["merchant_regex"] = "(?P<merchant>unclosed"
    assert "merchant" in load_profile_yaml(yaml.safe_dump(bad))[1]


def test_pattern_rows_say_how_each_field_is_found():
    rows = {r["field"]: r for r in pattern_rows(add_balance(WALLET, [SENT]))}
    assert "sms:wallet" in rows["Recognised by"]["how"]
    assert rows["Amount"]["pattern"] == WALLET.amount_regex
    assert "sent" in rows["Money out / in"]["how"] and "received" in rows["Money out / in"]["how"]
    assert "%d-%m-%Y" in rows["Date"]["how"]
    assert rows["Balance after"]["pattern"] == BALANCE_REGEX
    assert rows["Reference"]["how"] == "not read"


def test_real_messages_are_sorted_into_read_failed_skipped_and_not_recognised():
    wallet = add_balance(WALLET, [SENT])
    other = ("sms:8079", "Meezan: PKR 100 debited")
    result = try_on_messages(wallet, [("sms:wallet", SENT), ("sms:wallet", RECEIVED), ("sms:wallet", OTP),
                                       ("sms:wallet", NO_DATE), other])
    assert result["counts"] == {"read": 2, "failed": 1, "skipped": 1, "not recognised": 1}
    read = [r for r in result["rows"] if r["result"] == "read"]
    assert [(r["amount"], r["direction"], r["merchant"], r["balance"]) for r in read] == [
        (1500.0, "debit", "ALI STORE", 8250.5), (2000.0, "credit", "BANK", 10250.5)]
    failed = next(r for r in result["rows"] if r["result"] == "failed")
    assert "date" in failed["why"]
    assert result["ms_per_message"] >= 0
    assert preview_profile(wallet, [SENT])[0]["balance"] == 8250.5


def test_sender_messages_pick_one_sender_like_an_import():
    df = pd.DataFrame({"DateTime": ["2026-12-05 10:00"] * 4, "Contact": ["Wallet", "WALLET", "8079", "Wallet"],
                       "Content": [SENT, RECEIVED, "PKR 5 debited", "Your OTP is 4455"]})
    cols = {"text": "Content", "sender": "Contact", "datetime": "DateTime"}
    messages, skipped = sender_messages(df, cols, "wallet")
    assert messages == [("sms:wallet", SENT), ("sms:wallet", RECEIVED)]
    assert sum(skipped.values()) == 1


def test_imports_count_who_read_each_message():
    counts: dict[str, int] = {}
    for result in [{"parse_method": "regex"}, {"parse_method": "regex"}, {"parse_method": "llm"},
                   {"status": "already_processed"}]:
        count_reader(counts, result)
    assert counts == {"read_by_parser": 2, "read_by_model": 1}
