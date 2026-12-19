"""The model's date must be written in the alert; stored rows with a guessed date can be fixed."""

from __future__ import annotations

from datetime import date

import pandas as pd

from expense_agg.dates import check_date, dates_in_text, fix_dates, wrong_dates
from expense_agg.importers import detect_message_columns, import_messages

from .conftest import FakeLLM, extraction

QR = "Rs 1,480.00 paid to CAFE Q, Till ID: 1234567 on 12/09/2026 at 19:58:35. Fee 0.00 via QR Code."


def test_dates_in_text_reads_both_ways_and_named_months():
    assert dates_in_text(QR) == [date(2026, 9, 12), date(2026, 12, 9)]
    assert dates_in_text("sent on 2026-12-09 at 17:25") == [date(2026, 12, 9)]
    assert dates_in_text("debited on 26-Nov-2026") == [date(2026, 11, 26)]
    assert dates_in_text("paid on 30-11-2026") == [date(2026, 11, 30)]          # 30 can only be a day
    assert dates_in_text("Rs 50 added. Balance Rs 65.") == []


def test_a_guessed_date_is_replaced_by_the_one_in_the_text():
    # The model said "today" (the import day): the text says 12/09, the SMS arrived 12 Sep.
    assert check_date("2026-12-17", QR, "2026-09-12T19:58")[0] == date(2026, 9, 12)
    # Arrival unknown: day-first, as banks in Pakistan write dates.
    assert check_date("2026-12-17", QR)[0] == date(2026, 9, 12)
    # A date really in the text is kept, either reading.
    assert check_date("2026-12-09", QR) == (date(2026, 12, 9), None)
    # No date in the text: the arrival time is used (None here).
    assert check_date("2026-12-17", "Rs 50 added in your account.", "2026-12-01T10:00")[0] is None


def test_model_read_sms_gets_the_date_from_its_text(make_pipeline):
    guess = extraction(amount=1480.0, currency="PKR", direction="debit", date="2026-12-17", time="19:58",
                       merchant="CAFE Q")
    p = make_pipeline(FakeLLM(guess, category="Other", confidence=0.95))
    df = pd.DataFrame({"DateTime": ["12/09/2026 19:58"], "Contact": ["8558"], "Content": [QR]})
    import_messages(p, df, detect_message_columns(list(df.columns)))
    assert p.store.conn.execute("SELECT txn_date FROM transactions").fetchone()[0] == "2026-09-12"


def test_stored_rows_with_a_date_not_in_their_message_are_listed_and_fixed(make_pipeline):
    from expense_agg.models import Transaction
    p = make_pipeline()
    bad = p.store.insert_transaction(Transaction(txn_date="2026-12-17", amount=1480, merchant="CAFE Q",
                                                 origin="sms", source_text=QR, source_id="sms:1"))
    p.store.insert_transaction(Transaction(txn_date="2026-11-26", amount=1650, merchant="SHOP", origin="email",
                                           source_text="PKR 1,650 debited on 26-Nov-2026", source_id="e:1"))
    p.store.insert_transaction(Transaction(txn_date="2026-12-01", amount=50, origin="sms", source_id="sms:2",
                                           source_text="Rs 50 added in your account."))
    rows = wrong_dates(p.store)
    assert [(r["id"], r["stored"], r["fix"], r["other"]) for r in rows] == [
        (bad, date(2026, 12, 17), date(2026, 9, 12), "2026-12-09")]
    assert fix_dates(p.store, {bad: date(2026, 9, 12)}) == 1
    assert p.store.get_transaction(bad)["txn_date"] == "2026-09-12"
    assert wrong_dates(p.store) == []
