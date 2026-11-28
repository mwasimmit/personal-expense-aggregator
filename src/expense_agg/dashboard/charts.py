"""Plotly chart builders for the dashboard.

Color rules (see docs/architecture.md, "Dashboard"):
* Categorical hues are assigned in a FIXED order, never cycled. At most 7
  categories get their own hue; the rest fold into "Other" (gray).
* A category keeps its color when filters change (color follows the entity).
* Spending vs income is always the same pair of hues.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
OTHER = "#898781"
INCOME, SPENDING = SERIES[0], SERIES[1]
MAX_HUES = len(SERIES)


def category_colors(ranked_categories: list[str]) -> dict[str, str]:
    """Stable color per category: the top 7 by all-time spending get hues, the rest are 'Other'."""
    colors = {name: SERIES[i] for i, name in enumerate(ranked_categories[:MAX_HUES])}
    colors["Other"] = OTHER
    return colors


def fold_other(df: pd.DataFrame, colors: dict[str, str], column: str = "category") -> pd.DataFrame:
    df = df.copy()
    df[column] = df[column].where(df[column].isin([c for c in colors if c != "Other"]), "Other")
    return df


def _style(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), bargap=0.35, showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        hoverlabel=dict(font_size=13), font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif"),
    )
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(title=None, gridwidth=1, zeroline=False)
    fig.update_traces(marker_line_width=0)
    return fig


def income_vs_spending(monthly: pd.DataFrame, currency: str) -> go.Figure:
    fig = go.Figure()
    for name, col, color in (("Income", "income", INCOME), ("Spending", "spending", SPENDING)):
        fig.add_bar(x=monthly["month"], y=monthly[col], name=name, marker_color=color,
                    hovertemplate=f"%{{x}}<br>{name}: {currency} %{{y:,.0f}}<extra></extra>")
    fig.update_layout(barmode="group", bargroupgap=0.08)
    fig.update_xaxes(type="category")  # "2026-11" is a label, not a date
    return _style(fig)


def category_bars(by_cat: pd.DataFrame, colors: dict[str, str], currency: str) -> go.Figure:
    data = by_cat.sort_values("total")
    bar_colors = [colors.get(c, OTHER) for c in data["category"]]
    fig = go.Figure(go.Bar(
        x=data["total"], y=data["category"], orientation="h", marker_color=bar_colors,
        text=[f"{p:.0f}%" for p in data["share_pct"]], textposition="outside", cliponaxis=False,
        customdata=data[["count", "share_pct"]],
        hovertemplate=f"%{{y}}<br>{currency} %{{x:,.0f}} - %{{customdata[1]}}% of spending<br>%{{customdata[0]}} transactions<extra></extra>",
    ))
    fig = _style(fig, height=max(240, 34 * len(data) + 40), legend=False)
    fig.update_layout(margin=dict(r=48))  # room for the % labels
    return fig


def category_trend(cat_month: pd.DataFrame, colors: dict[str, str], currency: str) -> go.Figure:
    data = fold_other(cat_month, colors).groupby(["month", "category"])["amount"].sum().reset_index()
    order = [c for c in colors if c in set(data["category"])]
    fig = px.bar(data, x="month", y="amount", color="category", color_discrete_map=colors,
                 category_orders={"category": order})
    fig.update_traces(hovertemplate=f"%{{x}}<br>%{{fullData.name}}: {currency} %{{y:,.0f}}<extra></extra>")
    fig.update_xaxes(type="category")
    return _style(fig, height=360)


def single_series_bars(df: pd.DataFrame, x: str, y: str, currency: str, horizontal: bool = False,
                       color: str = SERIES[0], height: int = 300) -> go.Figure:
    if horizontal:
        data = df.sort_values(y)
        fig = go.Figure(go.Bar(x=data[y], y=data[x], orientation="h", marker_color=color,
                               hovertemplate=f"%{{y}}<br>{currency} %{{x:,.0f}}<extra></extra>"))
    else:
        fig = go.Figure(go.Bar(x=df[x], y=df[y], marker_color=color,
                               hovertemplate=f"%{{x}}<br>{currency} %{{y:,.0f}}<extra></extra>"))
    return _style(fig, height=height, legend=False)
