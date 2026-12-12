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


# ------------------------------------------------------------ own accounts
OWN = ["M.ALI", "M.ALEE", "ALI", "ALEE"]


def test_own_account_names_match_however_the_bank_writes_them():
    assert cat.own_account_match(txn("M.ALI"), OWN) == "M.ALI"
    assert cat.own_account_match(txn("M ALI JAZZ-xxxCASH"), OWN) == "M.ALI"
    assert cat.own_account_match(txn("Muhammad Alee"), OWN) == "ALEE"
    # whole words only, and only the merchant (the other party) is searched
    assert cat.own_account_match(txn("ALIYA STORE"), OWN) is None
    assert cat.own_account_match({**txn("R.KHAN"), "description": "Dear M.ALI"}, OWN) is None
    assert cat.own_account_match(txn("M.ALI"), []) is None


def test_with_own_accounts_only_they_are_transfers():
    cats = Store().list_categories()
    recall = Store().recall
    mine = cat.categorize_without_llm(txn("M.ALI", "Funds Transfer"), cats, OWN, recall)
    assert mine.category == "Transfers" and "own account" in mine.reason
    back = cat.categorize_without_llm(txn("M ALI", "Funds Transfer", direction="credit"), cats, OWN, recall)
    assert back.category == "Transfers"
    # a RAAST payment to someone else is no longer a transfer: the LLM decides (None here)
    assert cat.categorize_without_llm(txn("R.KHAN", "Funds Transfer"), cats, OWN, recall) is None
    # without a list, the old keyword behaviour stays
    assert cat.categorize_without_llm(txn("R.KHAN", "Funds Transfer"), cats, [], recall).category == "Transfers"


def test_llm_is_never_offered_transfers():
    cats = Store().list_categories()
    for direction in ("debit", "credit"):
        assert "Transfers" not in [c["name"] for c in cat.llm_choices(cats, direction)]


def test_card_purchase_is_not_filed_as_transfer_by_the_llm(make_pipeline):
    from .conftest import FakeLLM
    p = make_pipeline(FakeLLM(category="Transfers", confidence=0.95))
    r = p.add_manual({"txn_date": "2026-11-14", "amount": 2478, "merchant": "CORNER SHOP 42",
                      "direction": "debit", "mode": "Card Purchase"})
    assert r["transaction"]["category"] != "Transfers"


def test_pipeline_uses_own_accounts():
    from expense_agg.config import AppConfig
    from expense_agg.pipeline import Pipeline
    from .conftest import FakeLLM
    p = Pipeline(cfg=AppConfig(own_accounts=OWN), llm=FakeLLM(category="Other", confidence=0.9))
    try:
        mine = p.add_manual({"txn_date": "2026-11-22", "amount": 9000, "merchant": "M.ALI",
                             "direction": "debit", "mode": "Funds Transfer"})
        other = p.add_manual({"txn_date": "2026-11-16", "amount": 10000, "merchant": "R.KHAN",
                              "direction": "debit", "mode": "Funds Transfer"})
        assert mine["transaction"]["category"] == "Transfers"
        assert other["transaction"]["category"] == "Other"
    finally:
        p.close()


def test_recheck_transfers_refiles_only_automatic_choices():
    from expense_agg.models import Transaction
    store = Store()
    rows = {
        "own_as_other": ("M.ALI", "Funds Transfer", "Other", "llm"),
        "person_as_transfer": ("R.KHAN", "Funds Transfer", "Transfers", "rule"),
        "card_as_transfer": ("CORNER SHOP 42", "Card Purchase", "Transfers", "llm"),
        "own_ok": ("M ALI JAZZ-xxxCASH", "Funds Transfer", "Transfers", "rule"),
        "user_choice": ("S.AHMED", "Funds Transfer", "Transfers", "user"),
        "remembered": ("T.NAZ", "Funds Transfer", "Transfers", "memory"),
    }
    ids = {}
    for i, (key, (merchant, mode, category, source)) in enumerate(rows.items()):
        t = Transaction.model_validate({"txn_date": "2026-11-10", "amount": 100 + i, "direction": "debit",
                                        "merchant": merchant, "mode": mode, "origin": "sms",
                                        "source_id": key})
        ids[key] = store.insert_transaction(t)
        store.update_transaction(ids[key], category=category, category_source=source)

    # no list yet: only the LLM's transfer choice is undone
    assert [c["merchant"] for c in cat.recheck_transfers(store, [])] == ["CORNER SHOP 42"]

    preview = cat.recheck_transfers(store, OWN)
    assert {c["merchant"]: c["to"] for c in preview} == {
        "M.ALI": "Transfers", "R.KHAN": "Other", "CORNER SHOP 42": "Other"}
    assert store.get_transaction(ids["person_as_transfer"])["category"] == "Transfers"  # preview writes nothing

    cat.recheck_transfers(store, OWN, apply=True)
    got = {k: store.get_transaction(v)["category"] for k, v in ids.items()}
    assert got == {"own_as_other": "Transfers", "person_as_transfer": "Other", "card_as_transfer": "Other",
                   "own_ok": "Transfers", "user_choice": "Transfers", "remembered": "Transfers"}
    assert cat.recheck_transfers(store, OWN) == []


# ------------------------------------------------------------ your rules
SCHOOL = "PKR 18,500.00 is Debited from your account xxx1234\nMode : 1BILL INVOICES 1004500123456\nTransaction Date : 05-Nov-2026"
POWER = "PKR 6,200.00 is Debited from your account xxx1234\nMode : 1BILL INVOICES 2207700987654\nTransaction Date : 07-Nov-2026"


def bill(**kw):
    return {"merchant": "1BILL INVOICES", "mode": "Bill Payment", "direction": "debit", "description": None, **kw}


def test_rule_matching_words_regex_and_direction():
    assert cat.check_rule("", False) and cat.check_rule("(", True) and cat.check_rule(" , ", False)
    assert cat.check_rule("1BILL, 10045", False) is None
    words = {"contains": "1bill, 10045", "is_regex": False, "direction": None, "category": "Education"}
    assert cat.rule_matches(words, bill(), SCHOOL)
    assert not cat.rule_matches(words, bill(), POWER)
    assert not cat.rule_matches({**words, "direction": "credit"}, bill(), SCHOOL)
    regex = {**words, "contains": r"1BILL INVOICES 10045\d+", "is_regex": True}
    assert cat.rule_matches(regex, bill(), SCHOOL) and not cat.rule_matches(regex, bill(), POWER)
    assert "contains '1bill' + '10045'" in cat.describe_rule(words)


def test_rules_beat_memory_only_where_they_match():
    store = Store()
    cats = store.list_categories()
    store.remember("1bill invoices", "Bills & Utilities")
    rules = [{"contains": "1BILL, 10045", "is_regex": False, "direction": None, "category": "Education"}]
    school = cat.categorize_without_llm(bill(), cats, [], store.recall, rules=rules, text=SCHOOL)
    power = cat.categorize_without_llm(bill(), cats, [], store.recall, rules=rules, text=POWER)
    assert (school.category, school.source, school.confidence) == ("Education", "rule", 1.0)
    assert power.category == "Bills & Utilities" and power.source == "memory"


def test_pipeline_keeps_alert_text_and_applies_rules(make_pipeline):
    p = make_pipeline()
    p.store.remember("1bill invoices", "Bills & Utilities")
    p.store.add_rule("1BILL, 10045", "Education")
    school = p.process_text(SCHOOL, sender="alerts@meezanbank.com", source_id="m1")
    power = p.process_text(POWER, sender="alerts@meezanbank.com", source_id="m2")
    assert school["transaction"]["category"] == "Education"
    assert power["transaction"]["category"] == "Bills & Utilities"
    assert "1004500123456" in p.store.get_transaction(school["txn_id"])["source_text"]


def test_apply_rules_to_old_transactions():
    from expense_agg.models import Transaction
    store = Store()
    ids = {}
    for key, text, cat_now, src in [("school", SCHOOL, "Bills & Utilities", "memory"),
                                    ("power", POWER, "Bills & Utilities", "memory"),
                                    ("old", None, "Bills & Utilities", "memory")]:
        t = Transaction.model_validate({"txn_date": "2026-11-05", "amount": len(ids) + 1, "direction": "debit",
                                        "merchant": "1BILL INVOICES", "mode": "Bill Payment", "origin": "email",
                                        "source_id": key, "source_text": text})
        ids[key] = store.insert_transaction(t)
        store.update_transaction(ids[key], category=cat_now, category_source=src)
    assert cat.apply_user_rules(store) == []                     # no rules yet
    store.add_rule("1BILL, 10045", "Education")
    preview = cat.apply_user_rules(store)
    assert [c["id"] for c in preview] == [ids["school"]]       # the old row has no alert text to match
    assert store.get_transaction(ids["school"])["category"] == "Bills & Utilities"   # preview only
    cat.apply_user_rules(store, apply_ids=[ids["school"]])
    got = store.get_transaction(ids["school"])
    assert (got["category"], got["category_source"]) == ("Education", "rule")
    assert store.get_transaction(ids["power"])["category"] == "Bills & Utilities"
    assert cat.apply_user_rules(store) == []
    # re-filing transfers leaves rule-filed rows alone
    assert cat.recheck_transfers(store, ["M.ALI"]) == []
