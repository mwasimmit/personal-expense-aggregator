""""Ask your money" - a small tool-calling agent built with LangGraph.

The model never writes SQL and never does arithmetic itself. It can only call
a few safe, read-only tools that return exact numbers from
:mod:`expense_agg.analytics`, then explain them in words.

    START -> agent --(tool calls?)--> tools --> agent ... --> END
"""

from __future__ import annotations

import json
from datetime import date
from typing import Annotated, TypedDict

import pandas as pd
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from . import analytics as an
from .config import AppConfig
from .db import Store
from .llm import get_chat_model


def _records(df: pd.DataFrame, limit: int = 20) -> str:
    if df is None or df.empty:
        return "No matching transactions."
    out = df.head(limit).copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(2)
    return json.dumps(out.to_dict(orient="records"), ensure_ascii=False, default=str)


def make_tools(store: Store):
    """Tools close over the store so the LLM never sees connection details."""

    def frame(start: str | None = None, end: str | None = None) -> pd.DataFrame:
        return an.load_frame(store, start, end)

    @tool
    def spending_by_category(month: str) -> str:
        """Total spending per category for one month. month format: YYYY-MM."""
        return _records(an.by_category(frame(), month))

    @tool
    def monthly_summary(months: int = 6) -> str:
        """Spending, income and net (income minus spending) for each of the last N months."""
        return _records(an.monthly_totals(frame(), months))

    @tool
    def top_merchants(month: str | None = None, n: int = 10) -> str:
        """Merchants where the most money was spent. month is YYYY-MM, or omit it for all time."""
        return _records(an.top_merchants(frame(), month, n))

    @tool
    def find_transactions(text: str = "", category: str = "", start_date: str = "", end_date: str = "") -> str:
        """Search transactions by merchant/description text and/or category, optionally between
        start_date and end_date (YYYY-MM-DD). Returns up to 20 rows plus the total amount."""
        df = frame(start_date or None, end_date or None)
        if text:
            hay = (df["merchant"].fillna("") + " " + df["description"].fillna("") + " " + df["mode"].fillna(""))
            df = df[hay.str.contains(text, case=False, regex=False)]
        if category:
            df = df[df["category"].str.lower() == category.lower()]
        cols = ["txn_date", "direction", "amount", "currency", "merchant", "category", "mode"]
        total = float(df["amount"].sum()) if not df.empty else 0.0
        return json.dumps({"count": int(len(df)), "total_amount": round(total, 2), "rows": json.loads(_records(df[cols]) if not df.empty else "[]")})

    @tool
    def budget_status(month: str) -> str:
        """Budget vs actual spending per category for a month (YYYY-MM). Only categories with a budget."""
        return _records(an.budget_status(frame(), store.list_categories(), month))

    @tool
    def list_categories() -> str:
        """The user's category names and what they mean."""
        return json.dumps([{k: c[k] for k in ("name", "kind", "description")} for c in store.list_categories()])

    return [spending_by_category, monthly_summary, top_merchants, find_transactions, budget_status, list_categories]


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_assistant(cfg: AppConfig, store: Store, model=None):
    tools = make_tools(store)
    llm = (model or get_chat_model(cfg.llm)).bind_tools(tools)
    system = SystemMessage(
        f"You are a careful personal finance assistant. Today is {date.today().isoformat()}; "
        f"the current month is {date.today().strftime('%Y-%m')}. Amounts are in {cfg.currency}. "
        "Always call a tool to get numbers - never guess or calculate totals yourself. "
        "Answer briefly with the key figures, then one practical observation if useful."
    )

    def agent(state: ChatState) -> dict:
        return {"messages": [llm.invoke([system, *state["messages"]])]}

    g = StateGraph(ChatState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, ["tools", END])
    g.add_edge("tools", "agent")
    return g.compile()


def ask(cfg: AppConfig, store: Store, question: str, history: list | None = None) -> tuple[str, list]:
    """Answer one question. Returns (answer, full message list for follow-ups)."""
    graph = build_assistant(cfg, store)
    messages = [*(history or []), HumanMessage(question)]
    result = graph.invoke({"messages": messages}, {"recursion_limit": 12})
    return result["messages"][-1].content, result["messages"]
