import pytest

from expense_agg.profiles import ParseError, find_profile, load_profiles

from .conftest import fixture_text


@pytest.fixture(scope="module")
def meezan():
    return next(p for p in load_profiles() if p.id == "meezan")


def test_credit_salary(meezan):
    f = meezan.parse(fixture_text("meezan_credit_salary.txt"))
    assert f["amount"] == 135496.00
    assert f["direction"] == "credit"
    assert f["currency"] == "PKR"
    assert f["account"] == "xxx1234"
    assert f["txn_date"] == "2026-11-26"
    assert f["txn_time"] == "10:55"
    assert f["reference"] == "TID:000001"
    assert "description" not in f  # "Narration : ." is treated as empty


def test_atm_withdrawal(meezan):
    f = meezan.parse(fixture_text("meezan_debit_atm.txt"))
    assert (f["amount"], f["direction"], f["mode"]) == (20000.0, "debit", "ATM Withdrawal")
    assert f["merchant"] == "AABPARA BR ISD"  # Terminal Name


def test_card_purchase(meezan):
    f = meezan.parse(fixture_text("meezan_debit_card.txt"))
    assert (f["amount"], f["mode"], f["merchant"]) == (1650.0, "Card Purchase", "LEOPARDS ABPARA")


def test_mobile_topup_hides_phone_number(meezan):
    f = meezan.parse(fixture_text("meezan_debit_topup.txt"))
    assert f["mode"] == "Mobile Top-up"
    assert f["merchant"] == "JAZZ PREPAID"  # phone number removed


def test_profile_matching_by_sender_and_body():
    profiles = load_profiles()
    otp = fixture_text("meezan_otp.txt")
    assert find_profile(profiles, None, fixture_text("meezan_debit_card.txt")).id == "meezan"
    assert find_profile(profiles, "alerts@meezanbank.com", otp).id == "meezan"
    assert find_profile(profiles, "someone@example.com", otp) is None


def test_otp_is_ignored(meezan):
    assert meezan.should_ignore(fixture_text("meezan_otp.txt"))


def test_missing_date_raises(meezan):
    with pytest.raises(ParseError):
        meezan.parse("PKR 500.00 is Debited from your account xxx1234 with the following details:\nMode : X")


def test_known_bank_email_without_amount_is_skipped_without_llm(make_pipeline):
    from tests.conftest import FakeLLM
    llm = FakeLLM()
    p = make_pipeline(llm)
    text = ("Dear Customer, You have successfully logged on to Meezan bank Internet Banking at: 01-Oct-2026.\n"
            "Regards, Meezan Digital Banking Team")
    assert p.process_text(text, sender="no-reply@meezanbank.com")["status"] == "not_transaction"
    assert "extract" not in llm.calls


def test_sent_transfers_are_debits_despite_footer():
    """The disclaimer says 'received this message': it must not turn a payment into income."""
    profiles = load_profiles()
    for name, merchant in [("meezan_debit_sent_from.txt", "Z.KHAN"), ("meezan_debit_sent_to.txt", "HUSNAIN SUPER STORE")]:
        text = fixture_text(name)
        out = find_profile(profiles, None, text).parse(text)
        assert out["direction"] == "debit", name
        assert out["merchant"] == merchant
        assert out["mode"] == "Funds Transfer"


# ------------------------------------------------ add a bank or wallet
WALLET = [
    "Rs 1,500.00 sent to A.KHAN 0300xxxx123 from your JazzCash account on 01-Dec-2026 at 14:20. TID 1234567.",
    "Rs 2,000.00 received from M.ALI in your JazzCash account on 03-Dec-2026 at 09:05. TID 7654321.",
    "Rs 750.00 paid to K-ELECTRIC from your JazzCash account on 05-Dec-2026 at 18:45. TID 1112223.",
]
WALLET_FACTS = [(1500, "debit", "2026-12-01", "A.KHAN"), (2000, "credit", "2026-12-03", "M.ALI"),
                (750, "debit", "2026-12-05", "K-ELECTRIC")]


def wallet_llm():
    from .conftest import FakeLLM, extraction

    def read(text):
        a, d, dt, m = WALLET_FACTS[WALLET.index(text)] if text in WALLET else (900, "debit", "2026-12-07", None)
        return extraction(amount=a, currency="PKR", direction=d, date=dt, merchant=m)
    return FakeLLM(read)


def test_split_samples():
    from expense_agg.profile_builder import split_samples
    assert split_samples("one\n---\ntwo\n  -----  \nthree\n---\n") == ["one", "two", "three"]
    assert split_samples("") == []


def test_wallet_profile_is_drafted_from_pasted_samples_and_used(make_pipeline):
    p = make_pipeline(wallet_llm())
    draft = p.draft_profile("JazzCash", "sms", "8558", WALLET)
    assert draft["passed"], draft["problems"]
    assert draft["id"] == "jazzcash_sms" and draft["sender_key"] == "sms:8558"
    assert [(r["amount"], r["direction"], r["date"], r["merchant"]) for r in draft["preview"]] == \
        [(float(a), d, dt, m) for a, d, dt, m in WALLET_FACTS]

    p.save_profile(draft["profile_yaml"], "sms", "8558")
    assert "jazzcash_sms" in [x.id for x in p.profiles]
    p.llm.calls.clear()
    r = p.process_text("Rs 900.00 sent to Z.KHAN from your JazzCash account on 07-Dec-2026 at 10:00. TID 999.",
                       sender="sms:8558", origin="sms", source_id="sms:w1")
    assert "extract" not in p.llm.calls          # read by the new profile, not the LLM
    assert r["transaction"]["bank"] == "JazzCash" and r["transaction"]["merchant"] == "Z.KHAN"

    assert p.delete_profile("jazzcash_sms")
    assert "jazzcash_sms" not in [x.id for x in p.profiles]


def test_saving_an_email_profile_adds_its_sender():
    from expense_agg.config import load_config
    from expense_agg.pipeline import Pipeline
    p = Pipeline(llm=wallet_llm())
    try:
        draft = p.draft_profile("JazzCash", "email", "alerts@wallet.example", WALLET)
        assert draft["sender_key"] == "wallet.example"
        p.save_profile(draft["profile_yaml"], "email", "alerts@wallet.example")
        assert "alerts@wallet.example" in load_config().email.senders
        p.save_profile(draft["profile_yaml"], "email", "Alerts@Wallet.example")   # no duplicate
        assert load_config().email.senders.count("alerts@wallet.example") == 1
    finally:
        p.close()
