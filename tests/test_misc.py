"""HTML email conversion, imports, analytics, export and the profile builder's pure parts."""

import io

import pandas as pd

from expense_agg import analytics as an
from expense_agg.email_client import html_to_text
from expense_agg.export import export_excel
from expense_agg.importers import guess_mapping, import_frame
from expense_agg.profile_builder import ProfileDraft, draft_to_profile, format_to_regex, check_profile
from expense_agg.profiles import load_profiles

from .conftest import fixture_text


def test_html_table_rows_stay_on_one_line():
    html = """<html><head><style>td{color:red}</style></head><body>
      <p>PKR 1,650.00 is Debited from your account xxx1234 with the following details:</p>
      <table><tr><td>Mode</td><td>:</td><td>for card used</td></tr>
             <tr><td>Merchant Name</td><td>:</td><td>LEOPARDS&nbsp;ABPARA</td></tr>
             <tr><td>Transaction Date</td><td>:</td><td>26-Nov-2026</td></tr></table></body></html>"""
    text = html_to_text(html)
    assert "Merchant Name : LEOPARDS ABPARA" in text
    meezan = next(p for p in load_profiles() if p.id == "meezan")
    assert meezan.parse(text)["merchant"] == "LEOPARDS ABPARA"


def test_import_statement_with_debit_credit_columns(make_pipeline):
    p = make_pipeline()
    df = pd.DataFrame({
        "Value Date": ["01/11/2026", "02/11/2026", "03/11/2026"],
        "Narration": ["KFC F-7", "SALARY NOV", "IMTIAZ SUPER MARKET"],
        "Debit": [1500, None, 8200],
        "Credit": [None, 150000, None],
    })
    mapping = guess_mapping(list(df.columns))
    assert mapping["txn_date"] == "Value Date" and mapping["debit_amount"] == "Debit"
    counts = import_frame(p, df, mapping)
    assert counts == {"stored": 3}
    stored = p.store.transactions_df().set_index("description")
    assert stored.loc["SALARY NOV", "direction"] == "credit"
    assert stored.loc["SALARY NOV", "category"] == "Salary & Income"
    assert stored.loc["KFC F-7", "category"] == "Food & Dining"
    # Importing the same file again adds nothing
    assert import_frame(p, df, mapping) == {"duplicate": 3}


def test_analytics_and_excel_export(make_pipeline):
    p = make_pipeline()
    for name in ["meezan_credit_salary.txt", "meezan_debit_atm.txt", "meezan_debit_card.txt", "meezan_debit_topup.txt"]:
        p.process_text(fixture_text(name))
    df = an.load_frame(p.store)
    k = an.kpis(df, "2026-11")
    assert k["spend"] == 20000 + 1650 + 1000
    assert k["income"] == 135496
    assert k["top_category"] == "Cash Withdrawal"
    buf = io.BytesIO()
    export_excel(p.store, buf, month="2026-11")
    sheets = pd.read_excel(io.BytesIO(buf.getvalue()), sheet_name=None)
    assert len(sheets["Transactions"]) == 4 and "Monthly Summary" in sheets


def test_format_to_regex():
    assert format_to_regex("%d-%b-%Y") == r"\d{1,2}\-[A-Za-z]{3}\-\d{4}"


def test_drafted_profile_parses_sms_style_alert():
    samples = [
        "Dear Client, your HBL Debit Card ending 4321 was used for Rs. 3,450.50 at CHASE UP F-10 on 27/11/2026 14:22.",
        "Dear Client, your HBL Debit Card ending 4321 was used for Rs. 999.00 at KFC BLUE AREA on 28/11/2026 20:05.",
    ]
    draft = ProfileDraft(bank_name="HBL", currency="PKR", currency_tokens=["Rs."], debit_words=["used"],
                         credit_words=["credited"], signature_phrase="your HBL Debit Card ending",
                         date_example="27/11/2026", date_format="%d/%m/%Y", merchant_after_word="at")
    profile = draft_to_profile(draft)
    assert check_profile(profile, samples) == []
    fields = profile.parse(samples[0])
    assert fields["merchant"] == "CHASE UP F-10"
    assert fields["account"] == "4321"
    assert (fields["txn_date"], fields["txn_time"], fields["amount"]) == ("2026-11-27", "14:22", 3450.5)
