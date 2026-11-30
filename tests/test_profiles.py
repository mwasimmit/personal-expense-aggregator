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
    for name, merchant in [("meezan_debit_sent_from.txt", "Z.ZAID"), ("meezan_debit_sent_to.txt", "HUSNAIN SUPER STORE")]:
        text = fixture_text(name)
        out = find_profile(profiles, None, text).parse(text)
        assert out["direction"] == "debit", name
        assert out["merchant"] == merchant
        assert out["mode"] == "Funds Transfer"
