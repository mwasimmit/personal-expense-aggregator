"""The Ask agent: periods, tools, the tool-calling loop and the evaluation runner."""

import json
from datetime import date

import pytest
from langchain_core.messages import AIMessage

from expense_agg import assistant
from expense_agg.config import AppConfig
from expense_agg.db import Store
from expense_agg.models import Transaction
from expense_agg.periods import resolve_period

TODAY = date(2026, 12, 13)


@pytest.mark.parametrize("word,start,end", [
    ("this_year", "2026-01-01", "2026-12-13"),
    ("current year", "2026-01-01", "2026-12-13"),
    ("2026", "2026-01-01", "2026-12-13"),
    ("last_year", "2025-01-01", "2025-12-31"),
    ("this_month", "2026-12-01", "2026-12-13"),
    ("last_month", "2026-11-01", "2026-11-30"),
    ("november", "2026-11-01", "2026-11-30"),
    ("Feb 2025", "2025-02-01", "2025-02-28"),
    ("2026-11", "2026-11-01", "2026-11-30"),
    ("2026-Q1", "2026-01-01", "2026-03-31"),
    ("last_3_months", "2026-10-01", "2026-12-13"),
    ("last_30_days", "2026-11-14", "2026-12-13"),
    ("2026-03-31..2026-01-01", "2026-01-01", "2026-03-31"),
])
def test_periods(word, start, end):
    p = resolve_period(word, TODAY)
    assert (p.start.isoformat(), p.end.isoformat()) == (start, end)


def test_all_time_and_unknown_period():
    assert resolve_period(None, TODAY).start is None
    with pytest.raises(ValueError, match="this_year"):
        resolve_period("someday", TODAY)


def _store():
    s = Store()
    rows = [("2025-12-20", 9000, "IMTIAZ MART", "Groceries"),     # last year: not in this_year
            ("2026-02-01", 4000, "IMTIAZ MART", "Groceries"),
            ("2026-11-03", 2500, "Imtiaz Mart 0300", "Groceries"),  # same shop, other spelling
            ("2026-12-02", 6000, "1BILL INVOICES", "Education"),
            ("2026-12-05", 1500, "KFC", "Food & Dining")]
    for i, (d, a, m, c) in enumerate(rows):
        t = Transaction.model_validate({"txn_date": d, "amount": a, "direction": "debit", "merchant": m,
                                        "mode": "Card Purchase", "origin": "manual", "source_id": f"q{i}"})
        s.update_transaction(s.insert_transaction(t), category=c)
    return s


def _tools(store):
    return {t.name: t for t in assistant.make_tools(store, TODAY)}


def test_top_merchants_this_year_groups_spellings_and_skips_last_year():
    out = json.loads(_tools(_store())["top_merchants"].invoke({"period": "this_year"}))
    assert out["period"]["start"] == "2026-01-01" and out["total_spent"] == 14000
    top, second = out["merchants"][:2]
    assert (top["merchant"], top["total"], top["visits"], top["share_pct"]) == ("IMTIAZ MART", 6500, 2, 46.4)
    assert (second["merchant"], second["total"]) == ("1BILL INVOICES", 6000)


def test_bad_period_comes_back_as_error_for_the_model():
    out = json.loads(_tools(_store())["spending_summary"].invoke({"period": "someday"}))
    assert "Unknown period" in out["error"]


def test_compare_and_merchant_history():
    t = _tools(_store())
    cmp = json.loads(t["compare_periods"].invoke({"period_a": "this_month", "period_b": "last_month"}))
    assert (cmp["spent_a"], cmp["spent_b"], cmp["difference"]) == (7500, 2500, 5000)
    hist = json.loads(t["merchant_history"].invoke({"merchant": "imtiaz mart", "period": "all_time"}))
    assert hist["total"] == 15500 and [m["month"] for m in hist["months"]] == ["2025-12", "2026-02", "2026-11"]


class ScriptedModel:
    """A chat model that makes one tool call, then answers."""

    def __init__(self, tool, args):
        self.tool, self.args, self.turn = tool, args, 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.turn += 1
        if self.turn == 1:
            return AIMessage("", tool_calls=[{"name": self.tool, "args": self.args, "id": "c1"}])
        return AIMessage("Your top merchant this year is IMTIAZ MART.")


def test_ask_returns_answer_steps_and_clean_history():
    store = _store()
    answer, history, steps = assistant.ask(AppConfig(), store, "Which merchants cost me the most this year?",
                                           model=ScriptedModel("top_merchants", {"period": "this_year"}),
                                           today=TODAY)
    assert answer.startswith("Your top merchant")
    assert steps[0]["tool"] == "top_merchants" and steps[0]["result"]["total_spent"] == 14000
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]  # no tool messages kept
    # a follow-up reuses the short history without errors
    _, history2, _ = assistant.ask(AppConfig(), store, "And last month?", history,
                                   model=ScriptedModel("spending_summary", {"period": "last_month"}), today=TODAY)
    assert len(history2) == 4


def test_eval_compares_periods_by_dates():
    store = _store()
    case = {"question": "Top merchants this year?", "tool": "top_merchants", "args": {"period": "this_year"}}
    good = assistant.run_eval(AppConfig(), store, [case], model=ScriptedModel("top_merchants", {"period": "2026"}),
                              today=TODAY)
    bad = assistant.run_eval(AppConfig(), store, [case],
                             model=ScriptedModel("top_merchants", {"period": "all_time"}), today=TODAY)
    assert good[0]["ok"] and not bad[0]["ok"]
    assert len(assistant.load_eval_cases()) >= 10
