"""End-to-end tests of the LangGraph pipeline (fake LLM, real SQLite + checkpointer)."""

from .conftest import FakeLLM, extraction, fixture_text

HBL_SMS = "Your HBL card was used for Rs. 3,450.50 at CHASE UP F-10 on 27/11/2026"


def test_known_bank_never_calls_llm(make_pipeline):
    llm = FakeLLM()
    p = make_pipeline(llm)
    for name in ["meezan_credit_salary.txt", "meezan_debit_atm.txt", "meezan_debit_card.txt", "meezan_debit_topup.txt"]:
        assert p.process_text(fixture_text(name))["status"] == "stored"
    assert llm.calls == []
    assert len(p.store.transactions_df()) == 4


def test_same_email_twice_is_skipped(make_pipeline):
    p = make_pipeline()
    text = fixture_text("meezan_debit_card.txt")
    assert p.process_text(text, source_id="<a@bank>")["status"] == "stored"
    assert p.process_text(text, source_id="<a@bank>")["status"] == "already_processed"
    # Same transaction arriving in a different email (e.g. forwarded) is a duplicate
    assert p.process_text(text, source_id="<b@bank>")["status"] == "duplicate"


def test_unknown_bank_uses_llm_extraction(make_pipeline):
    llm = FakeLLM(extraction(
        amount=3450.5, currency="INR", direction="debit", date="2026-11-27",
        time="14:22", merchant="CHASE UP F-10", mode="Card Purchase"))
    p = make_pipeline(llm)
    result = p.process_text(HBL_SMS)
    assert result["status"] == "stored"
    assert result["parse_method"] == "llm"
    assert result["transaction"]["category"] == "Groceries"  # keyword "chase up", no LLM needed
    # Grounding: "INR" is not in the text, so the configured currency is used
    assert result["transaction"]["currency"] == "PKR"
    assert llm.calls == ["extract"]


def test_hallucinated_amount_forces_review(make_pipeline):
    llm = FakeLLM(extraction(amount=9999.0, direction="debit", date="2026-11-27", merchant="CHASE UP F-10"))
    p = make_pipeline(llm)
    result = p.process_text(HBL_SMS)
    assert result["status"] == "pending_review"
    assert "not found in text" in " ".join(result["trace"])


def test_not_a_transaction(make_pipeline):
    p = make_pipeline(FakeLLM())
    assert p.process_text("Your OTP is 123456")["status"] == "not_transaction"
    # With the bank's sender the profile's ignore rule skips it without any LLM call
    llm = FakeLLM()
    p2 = make_pipeline(llm)
    assert p2.process_text(fixture_text("meezan_otp.txt"), sender="alerts@meezanbank.com")["status"] == "not_transaction"
    assert llm.calls == []


def test_low_confidence_pauses_then_learns(make_pipeline):
    llm = FakeLLM(category="Shopping", confidence=0.4)
    p = make_pipeline(llm)
    text = fixture_text("meezan_debit_card.txt").replace("LEOPARDS ABPARA", "XYZ TRADERS")
    result = p.process_text(text)
    assert result["status"] == "pending_review"
    assert len(p.store.transactions_df()) == 0  # not saved until a human answers

    [item] = p.pending_reviews()
    assert item["suggested_category"] == "Shopping"
    final = p.resolve_review(item["thread_id"], category="Groceries")
    assert final["status"] == "stored"
    assert p.pending_reviews() == []
    assert p.store.transactions_df().iloc[0]["category"] == "Groceries"

    # Next time the same merchant is categorized from memory - no LLM call.
    llm.calls.clear()
    nxt = p.process_text(text.replace("17:15", "18:40"))
    assert nxt["transaction"]["category"] == "Groceries"
    assert nxt["transaction"]["category_source"] == "memory"
    assert "categorize" not in llm.calls


def test_review_can_discard(make_pipeline):
    p = make_pipeline(FakeLLM(confidence=0.1))
    p.process_text(fixture_text("meezan_debit_card.txt").replace("LEOPARDS ABPARA", "MYSTERY"))
    [item] = p.pending_reviews()
    assert p.resolve_review(item["thread_id"], discard=True)["status"] == "discarded"
    assert len(p.store.transactions_df()) == 0


def test_manual_entry_with_and_without_category(make_pipeline):
    p = make_pipeline()
    r1 = p.add_manual({"txn_date": "2026-11-27", "amount": 850, "merchant": "Corner Cafe",
                       "direction": "debit", "category": "Food & Dining", "mode": "Cash"})
    assert r1["status"] == "stored" and r1["transaction"]["category_source"] == "user"
    r2 = p.add_manual({"txn_date": "2026-11-27", "amount": 1200, "merchant": "Shell petrol pump", "mode": "Cash"})
    assert r2["transaction"]["category"] == "Transport & Fuel"
    # Two identical manual entries are both kept (two coffees on one day)
    r3 = p.add_manual({"txn_date": "2026-11-27", "amount": 850, "merchant": "Corner Cafe",
                       "direction": "debit", "category": "Food & Dining", "mode": "Cash"})
    assert r3["status"] == "stored"


def test_invalid_manual_entry(make_pipeline):
    p = make_pipeline()
    r = p.add_manual({"txn_date": "not a date", "amount": -5})
    assert r["status"] == "invalid" and r["errors"]
