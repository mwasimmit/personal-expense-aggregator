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
    assert cols == {"text": "Content", "sender": "Contact", "datetime": "DateTime", "name": None}
    assert detect_message_columns(["date", "amount", "merchant"]) is None
    senders = message_senders(SMS, cols).set_index("contact")
    assert bool(senders.loc["8079", "suggested"])
    assert not bool(senders.loc["+92 300 1234567", "suggested"])   # a person, not a bank


def test_sms_are_read_dated_by_arrival_and_never_imported_twice(make_pipeline):
    llm = FakeLLM(read_sms, category="Food & Dining", confidence=0.95)
    p = make_pipeline(llm)
    cols = detect_message_columns(list(SMS.columns))
    counts = import_messages(p, SMS, cols, contacts={"8079"})
    assert counts == {"stored": 2, "skipped_no_amount": 1, "read_by_model": 2}     # the OTP never reaches the LLM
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
    assert counts == {"duplicate": 1, "read_by_model": 1}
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


def test_wording_overrides_a_wrong_llm_direction(make_pipeline):
    """The real model read 'sent from your A/C ... to H.OWNER' as income."""
    from expense_agg.profiles import direction_from_words
    assert direction_from_words("PKR 202,000.00 sent from your A/C xxx1234 to H.OWNER on 30-Aug-2026 12:13") == "debit"
    assert direction_from_words("PKR 5,000.00 has been received in your account xxx1234") == "credit"
    assert direction_from_words("Rs.850 paid at CORNER CAFE. If you have received this in error call us") == "debit"
    assert direction_from_words("Your balance is Rs 9,000") is None

    wrong = extraction(amount=202000.0, currency="PKR", direction="credit", merchant="H.OWNER",
                       mode="Account Credit", date="2026-08-30", time="12:13")
    p = make_pipeline(FakeLLM(wrong, category="Transfers", confidence=0.95))
    r = p.process_text("PKR 202,000.00 sent from your A/C xxx1234 to H.OWNER on 30-Aug-2026 12:13",
                       sender="sms:8079", origin="sms", source_id="sms:k1")
    assert r["transaction"]["direction"] == "debit"
    assert r["transaction"]["mode"] != "Account Credit"


def test_same_minute_from_the_other_channel_is_a_duplicate_even_if_misread(make_pipeline):
    p = make_pipeline()
    email = {"txn_date": "2026-08-30", "txn_time": "12:13:00", "amount": 202000.0, "direction": "debit",
             "origin": "email"}
    from expense_agg.models import Transaction
    p.store.insert_transaction(Transaction.model_validate({**email, "merchant": "H.OWNER"}))
    sms_misread = {**email, "direction": "credit", "origin": "sms"}
    assert p.store.similar_exists(sms_misread)
    assert not p.store.similar_exists({**sms_misread, "txn_time": "12:14:00"})         # another minute
    assert p.store.similar_exists({**email, "origin": "sms", "txn_time": None})        # no time: same direction
    assert not p.store.similar_exists({**sms_misread, "txn_time": None})               # no time, other direction


def test_background_job_keeps_running_and_reports_progress():
    import time
    from expense_agg.jobs import JobManager

    manager = JobManager()

    def work(job):
        for i in range(1, 4):
            job.progress(i, 3, "stored")
            time.sleep(0.01)
        return {"stored": 3}

    job = manager.start("sms_import", "test", work)
    for _ in range(200):
        if not job.running:
            break
        time.sleep(0.01)
    assert job.state == "done" and job.counts == {"stored": 3} and job.done == 3


# Masked examples of what a bank sends besides transactions.
NOISE = {
    "otp": "Your OTP for online purchase of PKR 5,000.00 at DARAZ is 482913. Do not share it.",
    "failed": "Your transaction of PKR 2,000.00 at FOODPANDA has been declined due to insufficient funds.",
    "promo": "Get 20% off up to Rs.1,500 on dining with your Meezan card. T&Cs apply.",
    "reminder": "Your credit card bill of PKR 12,300 is due on 05-Dec-2026.",
    "not_transaction": "Your daily ATM limit is now PKR 100,000.",
    "no_amount": "Your new card has been dispatched.",
}
REAL = [
    "PKR 1,650.00 debited from A/C xx1234 at LEOPARDS ABPARA on 26-Nov-2026 17:15.",
    "PKR 10,560.00 sent from your account xx1234 to Z.KHAN on 29-Nov-2026 23:04.",
    "PKR 85,000.00 received in your account xx1234 from ACME PVT LTD.",
    "Rs.5,000 withdrawn from ATM BLUE AREA. Never share your PIN or OTP with anyone.",
    "PKR 50.00 cashback credited to your account xx1234.",
    "Txn of PKR 2,000 reversed to your account xx1234.",
    "PKR 25,000.00 INWARD CLEARING VIA CHEQUE NO: 10000001 at G11 MARKAZ BR against A/C xxxxxx1234.",
]


def test_noise_is_skipped_before_the_agent_and_real_transactions_are_kept():
    from expense_agg.importers import skip_reason
    for reason, text in NOISE.items():
        assert skip_reason(text) == reason, text
    for text in REAL:
        assert skip_reason(text) is None, text
    for name in ["meezan_credit_salary.txt", "meezan_debit_atm.txt", "meezan_debit_card.txt",
                 "meezan_debit_sent_from.txt", "meezan_debit_sent_to.txt", "meezan_debit_topup.txt"]:
        assert skip_reason(fixture_text(name)) is None, name


def test_import_counts_each_skip_reason_and_never_calls_the_llm_for_noise(make_pipeline):
    from expense_agg.importers import skip_summary
    df = pd.DataFrame([{"DateTime": "2026-11-27 09:00", "Contact": "MEEZAN", "Content": t} for t in NOISE.values()]
                      + [{"DateTime": "2026-11-26 17:15", "Contact": "MEEZAN", "Content": SMS.iloc[0]["Content"]}])
    cols = detect_message_columns(list(df.columns))
    assert skip_summary(df, cols, {"MEEZAN"}) == {"to_read": 1, **{k: 1 for k in NOISE}}
    senders = message_senders(df, cols).set_index("contact")
    assert senders.loc["MEEZAN", "to_read"] == 1 and senders.loc["MEEZAN", "with_amount"] == 6
    llm = FakeLLM(read_sms, category="Shopping", confidence=0.95)
    counts = import_messages(make_pipeline(llm), df, cols, {"MEEZAN"})
    assert counts == {"stored": 1, "read_by_model": 1, **{f"skipped_{k}": 1 for k in NOISE}}


def test_old_sms_copies_of_email_transactions_are_found_and_removed(make_pipeline):
    """Rows stored before the duplicate check knew about misread directions."""
    from expense_agg.models import Transaction
    p = make_pipeline(FakeLLM(read_sms))
    base = {"txn_date": "2026-08-30", "txn_time": "12:13:00", "amount": 202000.0, "currency": "PKR",
            "direction": "debit", "mode": "Funds Transfer", "origin": "email", "merchant": "H.OWNER"}
    rows = [
        base,
        {**base, "origin": "sms", "direction": "credit", "merchant": "H.OWNER PK00TEST"},   # misread copy
        {**base, "origin": "sms", "txn_time": "18:00:00", "merchant": "OTHER"},            # another payment
        {**base, "txn_date": "2026-08-18", "txn_time": None, "amount": 50000.0},           # email, no time
        {**base, "txn_date": "2026-08-18", "txn_time": "09:22:00", "amount": 50000.0, "origin": "sms"},
    ]
    for r in rows:
        p.store.insert_transaction(Transaction.model_validate(r))
    dups = p.store.cross_channel_duplicates()
    assert [(d["txn_date"], d["direction"], d["email_direction"]) for d in dups] == [
        ("2026-08-18", "debit", "debit"), ("2026-08-30", "credit", "debit")]
    assert p.store.delete_transactions([d["id"] for d in dups]) == 2
    df = p.store.transactions_df()
    assert sorted(df["origin"]) == ["email", "email", "sms"] and p.store.cross_channel_duplicates() == []


def test_a_learned_profile_falls_back_to_common_wording_for_direction():
    from expense_agg.profiles import BankProfile
    prof = BankProfile.model_validate({
        "id": "sms_test", "name": "Test SMS",
        "amount_regex": r"PKR\s?(?P<amount>[\d,]+\.\d{2})", "date_regex": r"\d{2}-[A-Z][a-z]{2}-\d{4}",
        "direction_words": {"debit": ["debited"], "credit": ["credited"]}})
    sms = ("PKR 202,000.00 sent to H.OWNER PK00TEST0000 as RAAST payment from your AC# xxx1234 "
           "on 30-Aug-2026 at 12:13 TID:688861.")
    assert prof.parse(sms)["direction"] == "debit"
