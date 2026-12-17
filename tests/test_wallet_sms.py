"""Wallet SMS (JazzCash-like): named by sender, and parsers without dates or a shared phrase."""

from __future__ import annotations

import pandas as pd

from expense_agg.importers import detect_message_columns, import_messages, message_senders
from expense_agg.profile_builder import (ProfileDraft, draft_to_profile, infer_draft, profile_verdict,
                                         starter_profile)
from expense_agg.profiles import ParseError

from .conftest import FakeLLM, extraction

# Made-up wallet messages in several layouts; most carry no date.
LOAD = "You have purchased Mobile Load of Rs 65.00 for Prepaid mobile number: 03001234567. Balance: Rs 0.50."
ADDED = "Wallet has added Rs 50.00 in your Mobile Account. Balance: Rs 65.50. TID: 1234567890."
SENT = "Rs 1,000.00 sent to ALI STORE from your Mobile Account on 05-12-2026. Balance: Rs 500.00"
PAID = "Rs 250.00 paid via Wallet to BOOK SHOP. Balance: Rs 250.00"
EXPORT = pd.DataFrame({
    "DateTime": ["2026-12-01 10:00", "2026-12-02 11:00", "2026-12-05 12:00", "2026-12-06 09:00"],
    "Contact": ["8558"] * 4, "Name": ["JazzCash"] * 4, "Content": [LOAD, ADDED, SENT, PAID]})
FIELDS = {LOAD: dict(amount=65.0, direction="debit", mode="Mobile Top-up"),
          ADDED: dict(amount=50.0, direction="credit"),
          SENT: dict(amount=1000.0, direction="debit", date="2026-12-05", merchant="ALI STORE"),
          PAID: dict(amount=250.0, direction="debit", merchant="BOOK SHOP")}


def read_wallet(text):
    return extraction(currency="PKR", **FIELDS[text])


def test_the_export_name_column_names_each_sender():
    cols = detect_message_columns(list(EXPORT.columns))
    assert cols == {"text": "Content", "sender": "Contact", "datetime": "DateTime", "name": "Name"}
    senders = message_senders(EXPORT, cols).set_index("contact")
    assert senders.loc["8558", "name"] == "JazzCash"


def test_model_read_messages_get_the_sender_name_and_old_rows_are_named_on_reimport(make_pipeline):
    cols = detect_message_columns(list(EXPORT.columns))
    p = make_pipeline(FakeLLM(read_wallet, category="Other", confidence=0.95))
    first = import_messages(p, EXPORT.iloc[:2], cols)                       # imported without a name
    assert first["stored"] == 2
    assert {r["bank"] for r in p.store.conn.execute("SELECT bank FROM transactions")} == {None}

    again = import_messages(p, EXPORT, cols, names={"8558": "JazzCash"})
    assert again["named"] == 2 and again["already_processed"] == 2 and again["stored"] == 2
    banks = [r["bank"] for r in p.store.conn.execute("SELECT bank FROM transactions")]
    assert banks == ["JazzCash"] * 4
    assert p.store.get_setting("source_name:sms:8558") == "JazzCash"


def test_sms_parser_reads_without_a_date_or_shared_phrase():
    samples = [LOAD, ADDED, SENT, PAID]
    expected = [{**FIELDS[t], "txn_date": FIELDS[t].get("date"), "currency": "PKR"} for t in samples]
    draft = infer_draft(samples, expected, sender="sms:8558")
    assert draft is not None and draft.date_format == "%d-%m-%Y"
    profile = draft_to_profile(draft, "sms:8558")
    assert profile.date_from_arrival and profile.matches("sms:8558", LOAD)
    assert "txn_date" not in profile.parse(LOAD)                            # validate uses arrival time
    assert profile.parse(SENT)["txn_date"] == "2026-12-05"
    passed, problems = profile_verdict(profile, samples, expected, "sms:8558")
    assert passed, problems


def test_a_parser_that_reads_anything_wrong_is_not_suggested():
    samples = [LOAD, ADDED]
    wrong = [{"amount": 65.0, "direction": "credit"}, {"amount": 50.0, "direction": "credit"}]
    profile = starter_profile("JazzCash", "sms:8558")
    passed, problems = profile_verdict(profile, samples, wrong, "sms:8558")
    assert not passed and any("direction" in p for p in problems)


def test_email_parsers_still_need_a_date():
    draft = ProfileDraft(bank_name="Bank", currency="PKR", currency_tokens=["Rs"], debit_words=["paid"],
                         credit_words=["received"], signature_phrase="paid via Wallet")
    profile = draft_to_profile(draft, "bank.com")
    assert not profile.date_from_arrival
    try:
        profile.parse(PAID)
        raise AssertionError("expected a ParseError")
    except ParseError as exc:
        assert "date" in str(exc)


def test_starter_parser_and_learned_name(make_pipeline):
    starter = starter_profile("JazzCash", "sms:8558")
    got = starter.parse(ADDED)
    assert (got["amount"], got["direction"], got["balance_after"]) == (50.0, "credit", 65.5)

    p = make_pipeline(FakeLLM(read_wallet, category="Other", confidence=0.95))
    cols = detect_message_columns(list(EXPORT.columns))
    import_messages(p, EXPORT, cols, names={"8558": "JazzCash"})
    p.llm.model = None  # learned from the model's earlier reads alone: no model call needed
    made = p.suggest_profiles(progress=lambda *_: None)
    assert made == [{"sender_key": "sms:8558", "status": "pending"}]
    import yaml
    suggestion = yaml.safe_load(p.store.list_suggestions("pending")[0]["profile_yaml"])
    assert (suggestion["id"], suggestion["name"]) == ("jazzcash_sms", "JazzCash")


def test_accepting_uses_the_name_given_after_drafting(make_pipeline):
    p = make_pipeline(FakeLLM(read_wallet, category="Other", confidence=0.95))
    cols = detect_message_columns(list(EXPORT.columns))
    import_messages(p, EXPORT, cols)                       # no name yet
    p.llm.model = None
    assert p.suggest_profiles(progress=lambda *_: None)[0]["status"] == "pending"
    import_messages(p, EXPORT, cols, names={"8558": "JazzCash"})
    path = p.accept_suggestion("sms:8558")
    assert path.endswith("jazzcash_sms.yaml")
    assert any(pr.name == "JazzCash" for pr in p.profiles)


def test_amounts_without_decimals_count_as_found():
    text = "An amount of Rs. 260 has been successfully sent to A SHOP via RAAST."
    profile = starter_profile("JazzCash", "sms:8558")
    passed, problems = profile_verdict(profile, [text], [{"amount": 260.0, "direction": "debit"}], "sms:8558")
    assert passed, problems
