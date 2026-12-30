"""Reporting functions shared by the dashboard, the Excel export and the
Q&A agent's tools. Plain pandas, no LLM: numbers must be exact.

Conventions
* Spending = debits whose category kind is not "transfer".
* Income   = credits whose category kind is not "transfer".
* Month    = the month of its date, unless you chose another one ("Count in month"). The date
  itself never changes: day and week periods, accounts and duplicate checks use the real one.
* Cash as a pocket wallet (see cash.py): withdrawals from its start date count as transfers.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from .db import Store


def load_frame(store: Store, start: str | None = None, end: str | None = None, cash=None) -> pd.DataFrame:
    """All transactions with month and category kind. `cash` (CashSettings) overrides the
    saved cash setting, e.g. to preview a change."""
    from . import cash as cash_mod

    df = store.transactions_df(start, end)
    kinds = {c["name"]: c["kind"] for c in store.list_categories()}
    if df.empty:
        df["month"] = pd.Series(dtype=str)
        df["kind"] = pd.Series(dtype=str)
        return df
    df["month"] = df["report_month"].fillna(df["txn_date"].dt.strftime("%Y-%m"))
    df["kind"] = df["category"].map(kinds).fillna("expense")
    cash = cash or cash_mod.get_settings(store)
    if cash.wallet:  # withdrawals only fill your pocket; the cash purchases are the spending
        df.loc[cash_mod.wallet_rows(df, cash.since), "kind"] = "transfer"
    df["category"] = df["category"].fillna("Uncategorized")
    df["merchant"] = df["merchant"].fillna(df["mode"]).fillna("(unknown)")
    return df


def spending(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["direction"] == "debit") & (df["kind"] != "transfer")]


def income(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["direction"] == "credit") & (df["kind"] != "transfer")]


def month_of(d: date) -> str:
    return d.strftime("%Y-%m")


def previous_month(month: str) -> str:
    return (pd.Period(month, "M") - 1).strftime("%Y-%m")


def kpis(df: pd.DataFrame, month: str) -> dict:
    spend = spending(df)
    inc = income(df)
    this_spend = spend.loc[spend["month"] == month, "amount"].sum()
    prev_spend = spend.loc[spend["month"] == previous_month(month), "amount"].sum()
    this_income = inc.loc[inc["month"] == month, "amount"].sum()
    by_cat = spend[spend["month"] == month].groupby("category")["amount"].sum().sort_values(ascending=False)
    days = pd.Period(month, "M").days_in_month
    if month == date.today().strftime("%Y-%m"):
        days = date.today().day
    return {
        "spend": float(this_spend),
        "prev_spend": float(prev_spend),
        "change_pct": float((this_spend - prev_spend) / prev_spend * 100) if prev_spend else None,
        "income": float(this_income),
        "net": float(this_income - this_spend),
        "top_category": by_cat.index[0] if len(by_cat) else None,
        "top_category_amount": float(by_cat.iloc[0]) if len(by_cat) else 0.0,
        "daily_average": float(this_spend / max(days, 1)),
        "count": int((df["month"] == month).sum()),
    }


def monthly_totals(df: pd.DataFrame, months: int = 12) -> pd.DataFrame:
    s = spending(df).groupby("month")["amount"].sum().rename("spending")
    i = income(df).groupby("month")["amount"].sum().rename("income")
    out = pd.concat([s, i], axis=1).fillna(0.0).sort_index().tail(months)
    out["net"] = out["income"] - out["spending"]
    return out.reset_index().rename(columns={"index": "month"})


def by_category(df: pd.DataFrame, month: str | None = None) -> pd.DataFrame:
    spend = spending(df)
    if month:
        spend = spend[spend["month"] == month]
    out = spend.groupby("category")["amount"].agg(total="sum", count="count").sort_values("total", ascending=False)
    total = out["total"].sum()
    out["share_pct"] = (out["total"] / total * 100).round(1) if total else 0.0
    return out.reset_index()


def category_by_month(df: pd.DataFrame, months: int = 6) -> pd.DataFrame:
    spend = spending(df)
    keep = sorted(spend["month"].unique())[-months:]
    return spend[spend["month"].isin(keep)].groupby(["month", "category"])["amount"].sum().reset_index()


def top_merchants(df: pd.DataFrame, month: str | None = None, n: int = 10) -> pd.DataFrame:
    """Merchants by money spent. Name variants ("1BILL INVOICES" / "1Bill Invoices 0300...")
    are added together under the most used spelling."""
    from .models import merchant_key

    spend = spending(df)
    if month:
        spend = spend[spend["month"] == month]
    cols = ["merchant", "total", "visits", "average", "share_pct", "category"]
    if spend.empty:
        return pd.DataFrame(columns=cols)
    spend = spend.assign(_key=[merchant_key(m) or m for m in spend["merchant"]])
    out = spend.groupby("_key").agg(
        merchant=("merchant", _usual_name),
        total=("amount", "sum"), visits=("amount", "count"),
        category=("category", lambda s: s.value_counts().index[0]))
    out["average"] = (out["total"] / out["visits"]).round(2)
    grand = spend["amount"].sum()
    out["share_pct"] = (out["total"] / grand * 100).round(1) if grand else 0.0
    return out.sort_values("total", ascending=False).head(n).reset_index(drop=True)[cols]


def _usual_name(names: pd.Series) -> str:
    """The most used spelling; on a tie the shortest (usually without phone or card digits)."""
    counts = names.value_counts()
    return min(counts.index, key=lambda n: (-counts[n], len(str(n))))


def in_period(df: pd.DataFrame, period) -> pd.DataFrame:
    """Rows within a periods.Period. A row you moved to another month follows that month
    in periods made of months ("last_month", "2026"), and its date in the others."""
    if df.empty:
        return df
    keep = pd.Series(True, index=df.index)
    if period.start:
        keep &= df["txn_date"].dt.date >= period.start
    if period.end:
        keep &= df["txn_date"].dt.date <= period.end
    if period.by_month and (moved := df["report_month"].notna()).any():
        inside = pd.Series(True, index=df.index)
        if period.start:
            inside &= df["month"] >= month_of(period.start)
        if period.end:
            inside &= df["month"] <= month_of(period.end)
        keep = keep.where(~moved, inside)
    return df[keep]


def by_source(df: pd.DataFrame, month: str | None = None) -> pd.DataFrame:
    """Spending by payment method/'deduction source' (mode) and account."""
    spend = spending(df)
    if month:
        spend = spend[spend["month"] == month]
    spend = spend.assign(mode=spend["mode"].fillna("Other"), account=spend["account"].fillna("-"))
    return spend.groupby(["mode", "account"])["amount"].sum().reset_index().sort_values("amount", ascending=False)


def weekday_pattern(df: pd.DataFrame) -> pd.DataFrame:
    spend = spending(df)
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    out = spend.assign(weekday=spend["txn_date"].dt.day_name()).groupby("weekday")["amount"].sum()
    return out.reindex(order, fill_value=0.0).reset_index()


def budget_status(df: pd.DataFrame, categories: list[dict], month: str) -> pd.DataFrame:
    spent = spending(df)
    spent = spent[spent["month"] == month].groupby("category")["amount"].sum()
    rows = []
    for c in categories:
        if c.get("monthly_budget"):
            used = float(spent.get(c["name"], 0.0))
            rows.append({"category": c["name"], "budget": c["monthly_budget"], "spent": used,
                         "remaining": c["monthly_budget"] - used,
                         "used_pct": round(used / c["monthly_budget"] * 100, 1)})
    return pd.DataFrame(rows, columns=["category", "budget", "spent", "remaining", "used_pct"])


def unusual_transactions(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Debits far above what is normal for their category (mean + 2 standard deviations)."""
    spend = spending(df)
    if spend.empty:
        return spend
    stats = spend.groupby("category")["amount"].agg(["mean", "std"]).fillna(0.0)
    joined = spend.join(stats, on="category")
    flagged = joined[(joined["amount"] > joined["mean"] + 2 * joined["std"]) & (joined["std"] > 0)]
    return flagged.sort_values("amount", ascending=False).head(n)
