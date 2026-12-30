""""Ask your money" - a small tool-calling agent built with LangGraph.

The model never writes SQL, never does arithmetic and never works out dates. It picks one
of a few read-only tools and a period word ("this_year", "last_month", "2026-11"...);
Python resolves the dates and returns exact figures from :mod:`expense_agg.analytics`,
including totals and shares, so the model only has to explain them.

    START -> agent --(tool calls?)--> tools --> agent ... --> END
"""

from __future__ import annotations

import json
from datetime import date
from typing import Annotated, TypedDict

import pandas as pd
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from . import analytics as an
from .config import AppConfig
from .db import Store
from .llm import get_chat_model
from .models import merchant_key
from .periods import PERIOD_HELP, Period, resolve_period

MAX_ROWS = 25


def _rows(df: pd.DataFrame | None, limit: int = MAX_ROWS) -> list[dict]:
    if df is None or df.empty:
        return []
    out = df.head(limit).copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(2)
    return json.loads(out.to_json(orient="records", force_ascii=False))


def _with_moved(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """These columns, plus the month a row counts in when the user moved any to another month."""
    if df["report_month"].notna().any():
        return df[[*cols, "report_month"]].rename(columns={"report_month": "counted_in_month"})
    return df[cols]


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def make_tools(store: Store, today: date | None = None):
    """Tools close over the store so the LLM never sees connection details."""

    def window(period: str | None) -> tuple[Period, pd.DataFrame]:
        p = resolve_period(period, today)
        return p, an.in_period(an.load_frame(store), p)

    def safe(fn):
        """A wrong period or argument goes back to the model as an error it can fix."""
        def run(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except ValueError as exc:
                return _json({"error": str(exc)})
        run.__name__, run.__doc__ = fn.__name__, fn.__doc__
        run.__annotations__ = fn.__annotations__
        run.__wrapped__ = fn
        return run

    @tool
    @safe
    def spending_summary(period: str = "this_month") -> str:
        """Total spent, received and net for a period, with the top 5 categories.
        Use for "how much did I spend ...". period: this_month, last_month, this_year, 2026-11 ..."""
        p, df = window(period)
        spend, inc = an.spending(df), an.income(df)
        days = ((p.end or (today or date.today())) - (p.start or (df["txn_date"].min().date()
                                                                   if not df.empty else date.today()))).days + 1
        cats = an.by_category(df)
        return _json({"period": p.as_dict(), "spent": round(float(spend["amount"].sum()), 2),
                      "received": round(float(inc["amount"].sum()), 2),
                      "net": round(float(inc["amount"].sum() - spend["amount"].sum()), 2),
                      "spending_transactions": int(len(spend)),
                      "daily_average_spent": round(float(spend["amount"].sum()) / max(days, 1), 2),
                      "top_categories": _rows(cats, 5)})

    @tool
    @safe
    def spending_by_category(period: str = "this_month") -> str:
        """Spending per category for a period, with each category's share in percent."""
        p, df = window(period)
        cats = an.by_category(df)
        return _json({"period": p.as_dict(), "total_spent": round(float(cats["total"].sum()), 2),
                      "categories": _rows(cats)})

    @tool
    @safe
    def top_merchants(period: str = "this_year", n: int = 10, category: str = "") -> str:
        """Merchants where the most money was spent in a period: total, visits, average, share
        in percent and main category. Optional category filters to one category."""
        p, df = window(period)
        if category:
            df = df[df["category"].str.lower() == category.lower()]
        spend = an.spending(df)
        return _json({"period": p.as_dict(), "category": category or "all",
                      "total_spent": round(float(spend["amount"].sum()), 2),
                      "merchants": _rows(an.top_merchants(df, None, max(1, min(int(n), 50))))})

    @tool
    @safe
    def monthly_summary(period: str = "last_6_months") -> str:
        """Spending, income and net (income minus spending) for each month in a period."""
        p, df = window(period)
        months = an.monthly_totals(df, 1000)
        return _json({"period": p.as_dict(), "months": _rows(months, 60)})

    @tool
    @safe
    def compare_periods(period_a: str, period_b: str) -> str:
        """Compare spending of two periods, in total and per category (e.g. this_month vs
        last_month, 2026 vs 2025). difference = a - b."""
        pa, da = window(period_a)
        pb, db = window(period_b)
        a = an.by_category(da).set_index("category")["total"].rename("a")
        b = an.by_category(db).set_index("category")["total"].rename("b")
        both = pd.concat([a, b], axis=1).fillna(0.0)
        both["difference"] = both["a"] - both["b"]
        both["change_pct"] = [round((x - y) / y * 100, 1) if y else None for x, y in zip(both["a"], both["b"])]
        both = both.reindex(both["difference"].abs().sort_values(ascending=False).index)
        ta, tb = float(a.sum()), float(b.sum())
        return _json({"a": pa.as_dict(), "b": pb.as_dict(), "spent_a": round(ta, 2), "spent_b": round(tb, 2),
                      "difference": round(ta - tb, 2),
                      "change_pct": round((ta - tb) / tb * 100, 1) if tb else None,
                      "by_category": _rows(both.reset_index().rename(columns={"index": "category"}))})

    @tool
    @safe
    def merchant_history(merchant: str, period: str = "last_12_months") -> str:
        """Money spent at one merchant (name or part of it) per month in a period."""
        p, df = window(period)
        spend = an.spending(df)
        key = merchant_key(merchant) or merchant.lower()
        hit = spend[[key in (merchant_key(m) or "") for m in spend["merchant"]]]
        months = hit.groupby("month")["amount"].agg(total="sum", visits="count").reset_index()
        return _json({"period": p.as_dict(), "merchant": merchant,
                      "names_matched": sorted(hit["merchant"].unique().tolist())[:10],
                      "total": round(float(hit["amount"].sum()), 2), "visits": int(len(hit)),
                      "months": _rows(months, 60)})

    @tool
    @safe
    def largest_transactions(period: str = "this_month", n: int = 10, category: str = "",
                             direction: str = "debit") -> str:
        """The biggest single transactions in a period. direction: debit (spent) or credit (received)."""
        p, df = window(period)
        rows = an.income(df) if direction.lower().startswith("c") else an.spending(df)
        if category:
            rows = rows[rows["category"].str.lower() == category.lower()]
        rows = rows.sort_values("amount", ascending=False)
        cols = ["txn_date", "amount", "merchant", "category", "mode"]
        return _json({"period": p.as_dict(), "transactions": _rows(_with_moved(rows, cols), max(1, min(int(n), MAX_ROWS)))})

    @tool
    @safe
    def find_transactions(text: str = "", category: str = "", period: str = "all_time") -> str:
        """Search transactions by merchant/description text and/or category in a period.
        Returns the count, totals spent and received, and up to 25 rows (newest first)."""
        p, df = window(period)
        if text:
            hay = df["merchant"].fillna("") + " " + df["description"].fillna("") + " " + df["mode"].fillna("")
            df = df[hay.str.contains(text, case=False, regex=False)]
        if category:
            df = df[df["category"].str.lower() == category.lower()]
        cols = ["txn_date", "direction", "amount", "merchant", "category", "mode"]
        return _json({"period": p.as_dict(), "count": int(len(df)),
                      "total_spent": round(float(an.spending(df)["amount"].sum()), 2),
                      "total_received": round(float(an.income(df)["amount"].sum()), 2),
                      "rows": _rows(_with_moved(df.sort_values("txn_date", ascending=False), cols))})

    @tool
    @safe
    def budget_status(month: str = "this_month") -> str:
        """Budget vs actual spending per category for one month (this_month, last_month, 2026-11)."""
        p = resolve_period(month, today)
        m = (p.start or (today or date.today())).strftime("%Y-%m")
        rows = an.budget_status(an.load_frame(store), store.list_categories(), m)
        return _json({"month": m, "budgets": _rows(rows) or "No budgets set (Settings -> Categories)."})

    @tool
    def cash_in_pocket() -> str:
        """Cash the user should have in their pocket (only when cash is counted as a pocket wallet)."""
        from . import cash
        s = cash.get_settings(store)
        if not s.wallet:
            return _json({"note": "Cash withdrawals count as spending when withdrawn; no pocket balance is kept."})
        return _json({"since": s.since.isoformat(), **cash.pocket(an.load_frame(store), s)})

    @tool
    def list_categories() -> str:
        """The user's category names and what they mean."""
        return _json([{k: c[k] for k in ("name", "kind", "description")} for c in store.list_categories()])

    return [spending_summary, spending_by_category, top_merchants, monthly_summary, compare_periods,
            merchant_history, largest_transactions, find_transactions, budget_status, cash_in_pocket,
            list_categories]


SYSTEM = """You are a careful personal finance assistant. Today is {today}. Amounts are in {currency}.

Rules:
- Always get numbers from a tool. Never guess, add up or calculate figures yourself: the tools
  already return totals, differences and percentages.
- Pass time as a period word, never work out dates yourself. Periods: {periods}.
- Use the "label" of the period a tool returns when you say which dates you mean.
- If a tool returns an error, fix the arguments and call it again.
- Answer briefly: the key figures first (a short list is fine), then one useful observation.

Examples of the right tool call:
- "Which merchants cost me the most this year?" -> top_merchants(period="this_year")
- "How much did I spend last month?" -> spending_summary(period="last_month")
- "Where did my money go in November?" -> spending_by_category(period="november")
- "Did I spend more this month than last month?" -> compare_periods(period_a="this_month", period_b="last_month")
- "How much do I pay KFC each month?" -> merchant_history(merchant="KFC")
- "Biggest purchases in the last 3 months?" -> largest_transactions(period="last_3_months")
- "Top grocery shops this year?" -> top_merchants(period="this_year", category="Groceries")
- "Show my 1BILL payments in 2026" -> find_transactions(text="1BILL", period="2026")
"""


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_assistant(cfg: AppConfig, store: Store, model=None, today: date | None = None):
    today = today or date.today()
    tools = make_tools(store, today)
    llm = (model or get_chat_model(cfg.llm)).bind_tools(tools)
    system = SystemMessage(SYSTEM.format(today=f"{today:%A %d %B %Y} ({today.isoformat()})",
                                         currency=cfg.currency, periods=PERIOD_HELP))

    def agent(state: ChatState) -> dict:
        return {"messages": [llm.invoke([system, *state["messages"]])]}

    g = StateGraph(ChatState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, ["tools", END])
    g.add_edge("tools", "agent")
    return g.compile()


def conversation(messages: list) -> list:
    """Only your questions and the final answers: a follow-up question needs no old tool output,
    and cutting history in the middle of a tool call would break the next request."""
    return [m for m in messages if isinstance(m, HumanMessage)
            or (isinstance(m, AIMessage) and m.content and not m.tool_calls)]


def tool_steps(messages: list) -> list[dict]:
    """The tool calls made, with their arguments and results, in order."""
    results = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
    steps = []
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls or []:
                raw = results.get(call["id"], "")
                try:
                    result = json.loads(raw)
                except (TypeError, ValueError):
                    result = raw
                steps.append({"tool": call["name"], "args": call.get("args", {}), "result": result})
    return steps


def ask(cfg: AppConfig, store: Store, question: str, history: list | None = None,
        model=None, today: date | None = None) -> tuple[str, list, list[dict]]:
    """Answer one question. Returns (answer, conversation for follow-ups, tool steps of this answer)."""
    graph = build_assistant(cfg, store, model=model, today=today)
    prior = conversation(history or [])[-10:]
    result = graph.invoke({"messages": [*prior, HumanMessage(question)]}, {"recursion_limit": 12})
    new = result["messages"][len(prior) + 1:]
    return result["messages"][-1].content, conversation(result["messages"]), tool_steps(new)


# ------------------------------------------------------------------ evaluation
def load_eval_cases() -> list[dict]:
    import yaml
    from importlib import resources
    return yaml.safe_load(resources.files("expense_agg").joinpath("ask_eval.yaml").read_text(encoding="utf-8"))


def _same_arg(name: str, expected, got, today: date) -> bool:
    if got is None:
        return False
    if name in ("period", "period_a", "period_b", "month"):
        try:
            a, b = resolve_period(str(expected), today), resolve_period(str(got), today)
        except ValueError:
            return False
        return (a.start, a.end) == (b.start, b.end)
    if isinstance(expected, str):
        return expected.strip().lower() == str(got).strip().lower()
    return expected == got


def check_call(case: dict, call: dict | None, today: date) -> bool:
    """Is the model's first tool call the expected tool with the expected arguments?"""
    if not call or call["tool"] != case["tool"]:
        return False
    return all(_same_arg(k, v, call["args"].get(k), today) for k, v in (case.get("args") or {}).items())


def run_eval(cfg: AppConfig, store: Store, cases: list[dict] | None = None, model=None,
             today: date | None = None, on_case=None) -> list[dict]:
    """Ask each question; record the first tool call and whether it was the right one."""
    today = today or date.today()
    out = []
    for case in cases or load_eval_cases():
        try:
            answer, _, steps = ask(cfg, store, case["question"], model=model, today=today)
            first = steps[0] if steps else None
            row = {**case, "got": first and {"tool": first["tool"], "args": first["args"]},
                   "ok": check_call(case, first, today), "answer": answer}
        except Exception as exc:  # the model is down, or produced broken tool calls
            row = {**case, "got": None, "ok": False, "answer": f"error: {exc}"}
        out.append(row)
        if on_case:
            on_case(row)
    return out
