"""Counting a transaction in another month: totals follow the month you chose, the date stays."""

from __future__ import annotations

import io
import json
from datetime import date

import pandas as pd
import pytest

from expense_agg import analytics as an
from expense_agg import assistant
from expense_agg.db import Store
from expense_agg.edits import apply_edits, month_choices, plan_edits
from expense_agg.export import export_excel
from expense_agg.models import Transaction
from expense_agg.periods import resolve_period

TODAY = date(2027, 1, 5)


@pytest.fixture
def store():
    s = Store()
    rows = [("2026-12-30", 90000, "credit", "EMPLOYER", "Salary"), ("2026-12-10", 500, "debit", "SHOP", "Groceries"),
            ("2027-01-02", 700, "debit", "SHOP", "Groceries")]
    for i, (d, amount, direction, merchant, category) in enumerate(rows):
        s.insert_transaction(Transaction(txn_date=d, amount=amount, direction=direction, merchant=merchant,
                                         category=category, origin="sms", source_id=f"s{i}"))
    return s


def table(store):
    df = store.transactions_df()
    return df[["id", "txn_date", "direction", "amount", "category", "merchant", "mode", "report_month", "origin",
               "notes"]].reset_index(drop=True)


def move(store, merchant, month):
    before = table(store)
    edited = before.copy()
    edited["report_month"] = edited["report_month"].astype(object)
    edited.loc[edited["merchant"] == merchant, "report_month"] = month
    return apply_edits(store, plan_edits(before, edited), edited)


def received(store, month):
    return an.kpis(an.load_frame(store), month)["income"]


def test_moved_salary_counts_in_the_chosen_month_and_keeps_its_date(store):
    assert (received(store, "2026-12"), received(store, "2027-01")) == (90000, 0)
    assert move(store, "EMPLOYER", "2027-01")["changed"] == 1
    assert (received(store, "2026-12"), received(store, "2027-01")) == (0, 90000)
    row = store.conn.execute("SELECT txn_date FROM transactions WHERE merchant='EMPLOYER'").fetchone()
    assert row[0] == "2026-12-30"
    move(store, "EMPLOYER", None)                                  # cleared: back to its own month
    assert (received(store, "2026-12"), received(store, "2027-01")) == (90000, 0)


def test_choosing_its_own_month_stores_nothing(store):
    move(store, "EMPLOYER", "2026-12")
    assert store.transactions_df()["report_month"].isna().all()


def test_unchanged_table_plans_nothing_when_a_row_was_moved(store):
    move(store, "EMPLOYER", "2027-01")
    assert not plan_edits(table(store), table(store))


@pytest.mark.parametrize("period, income", [
    ("this_month", 90000), ("last_month", 0), ("2027-01", 90000), ("2026", 0), ("this_year", 90000),
    ("last_2_months", 90000), ("all_time", 90000), ("2026-12-01..2026-12-31", 0),
    ("last_7_days", 90000), ("2026-12-30", 90000),                 # days use the real date
])
def test_ask_periods_follow_the_chosen_month(store, period, income):
    move(store, "EMPLOYER", "2027-01")
    df = an.in_period(an.load_frame(store), resolve_period(period, TODAY))
    assert an.income(df)["amount"].sum() == income


def test_a_row_moved_back_leaves_its_own_month(store):
    store.update_transaction(store.transactions_df().set_index("txn_date").loc["2027-01-02", "id"],
                             report_month="2026-12")
    df = an.load_frame(store)
    this, last = (an.spending(an.in_period(df, resolve_period(p, TODAY)))["amount"].sum()
                  for p in ("this_month", "last_month"))
    assert (this, last) == (0, 1200)


def test_ask_says_which_month_a_moved_row_counts_in(store):
    move(store, "EMPLOYER", "2027-01")
    tools = {t.name: t for t in assistant.make_tools(store, TODAY)}
    out = json.loads(tools["largest_transactions"].invoke({"period": "this_month", "direction": "credit"}))
    assert [(r["txn_date"], r["counted_in_month"]) for r in out["transactions"]] == [("2026-12-30", "2027-01")]


def test_excel_report_uses_the_chosen_month(store):
    move(store, "EMPLOYER", "2027-01")
    buf = io.BytesIO()
    export_excel(store, buf, month="2027-01")
    monthly = pd.read_excel(buf, sheet_name="Monthly Summary").set_index("month")
    assert monthly.loc["2027-01", "income"] == 90000 and monthly.loc["2026-12", "income"] == 0


def test_month_choices_reach_past_the_last_transaction(store):
    df = store.transactions_df()
    months = month_choices(df["txn_date"], df["report_month"], today=date(2026, 12, 30))
    assert months[0] == "2027-04" and months[-1] == "2026-11"
