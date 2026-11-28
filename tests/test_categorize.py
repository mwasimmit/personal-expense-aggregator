from expense_agg import categorize as cat
from expense_agg.db import Store
from expense_agg.models import merchant_key


def txn(merchant=None, mode=None, direction="debit"):
    return {"merchant": merchant, "mode": mode, "direction": direction, "description": None}


def test_rules_use_whole_words():
    cats = Store().list_categories()
    assert cat.from_rules(txn("LEOPARDS ABPARA", "Card Purchase"), cats).category == "Services & Courier"
    assert cat.from_rules(txn("AABPARA BR ISD", "ATM Withdrawal"), cats).category == "Cash Withdrawal"
    # "atm" must not match inside "treatment"
    assert cat.from_rules(txn("DENTAL TREATMENT CENTRE"), cats) is None


def test_rules_respect_direction():
    cats = Store().list_categories()
    # Salary keywords only apply to money coming in
    assert cat.from_rules(txn("AGPRPKKA AC# XXX", direction="credit"), cats).category == "Salary & Income"
    assert cat.from_rules(txn("AGPRPKKA AC# XXX", direction="debit"), cats) is None


def test_merchant_keywords_beat_mode_keywords():
    cats = Store().list_categories()
    salary_by_transfer = txn("AGPRPKKA AC# XXX", "Funds Transfer", direction="credit")
    assert cat.from_rules(salary_by_transfer, cats).category == "Salary & Income"
    # With an unknown merchant, the mode still decides
    assert cat.from_rules(txn("ALI KHAN", "Funds Transfer", direction="credit"), cats).category == "Transfers"


def test_memory_beats_rules_and_grows_confidence():
    store = Store()
    t = txn("LEOPARDS ABPARA", "Card Purchase")
    assert cat.from_memory(t, store.recall) is None
    store.remember(merchant_key(t["merchant"]), "Shopping")
    first = cat.from_memory(t, store.recall)
    store.remember(merchant_key(t["merchant"]), "Shopping")
    second = cat.from_memory(t, store.recall)
    assert first.category == "Shopping" and second.confidence > first.confidence


def test_merchant_key_normalizes_numbers():
    assert merchant_key("JAZZ PREPAID 03001234567") == merchant_key("Jazz Prepaid 03339876543") == "jazz prepaid"
