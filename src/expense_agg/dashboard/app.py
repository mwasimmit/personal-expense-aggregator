"""Streamlit dashboard. Start with:  expense-agg dashboard

Pages: Overview, Transactions, Review, Add, Import, Ask, Settings.
All numbers come from expense_agg.analytics; all writes go through the
LangGraph pipeline or the Store, never raw SQL here.
"""

from __future__ import annotations

import io
from datetime import date, datetime

import pandas as pd
import streamlit as st

from expense_agg import analytics as an
from expense_agg.config import EMAIL_PRESETS, MAX_LOOKBACK_DAYS, app_home, load_config, save_config
from expense_agg.dashboard import charts
from expense_agg.export import clean_transactions, export_excel
from expense_agg.graph import summarize_result
from expense_agg.models import MODES
from expense_agg.pipeline import Pipeline

st.set_page_config(page_title="Expense Aggregator", page_icon=":material/account_balance_wallet:", layout="wide")


@st.cache_resource
def get_pipeline() -> Pipeline:
    return Pipeline()


def reset_pipeline() -> None:
    get_pipeline.clear()


@st.cache_resource
def job_manager():
    """Background jobs (SMS import, email fetch): shared by every page and session."""
    from expense_agg.jobs import JobManager
    return JobManager()


P = get_pipeline()
CFG = P.cfg
CUR = CFG.currency
JOBS = job_manager()


def start_job(kind: str, title: str, work) -> None:
    """Start `work(job, pipeline)` in the background with its own Pipeline (own DB connections)."""
    def run(job):
        pipeline = Pipeline()
        try:
            return work(job, pipeline)
        finally:
            pipeline.close()
    try:
        JOBS.start(kind, title, run)
    except RuntimeError as exc:
        st.warning(str(exc))
        return
    st.rerun()


NO_SOURCE = "(not named)"


def describe_counts(counts: dict[str, int]) -> str:
    """{'stored': 5, 'skipped_otp': 1} -> '5 stored, 1 skipped (OTP/PIN codes)'."""
    from expense_agg.importers import SKIP_LABELS

    names = {"stored": "stored", "pending_review": "sent to Review", "duplicate": "duplicates (already stored)",
             "already_processed": "already imported", "not_transaction": "not transactions",
             "named": "imported earlier and now given their bank / wallet name",
             "stopped_for_profile": "left for after you approve the profile",
             "llm_error": "failed (LLM not reachable)", "invalid": "unreadable", "discarded": "discarded",
             "still_in_review": "still in Review (the LLM was not sure)"}
    counts = dict(counts)
    readers = [f"{n} by {who}" for who, n in [("a parser", counts.pop("read_by_parser", 0)),
                                             ("the local model", counts.pop("read_by_model", 0))] if n]
    parts = []
    for key, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if key.startswith("skipped_"):
            parts.append(f"{n} skipped ({SKIP_LABELS.get(key[8:], key[8:])})")
        else:
            parts.append(f"{n} {names.get(key, key.replace('_', ' '))}")
    text = ", ".join(parts) or "nothing new"
    return text + (f" (read {' and '.join(readers)})" if readers else "")


@st.fragment(run_every=2)
def job_panel(kinds: tuple[str, ...]) -> None:
    """Live progress of the current background job (refreshes itself every 2 s)."""
    job = JOBS.job
    if not job or job.kind not in kinds or (job.seen and not job.running):
        return
    with st.container(border=True):
        if job.running:
            st.markdown(f"**{job.title}** is running in the background. You can open other pages; "
                        "come back here to see the progress.")
            took = int((datetime.now() - job.started_at).total_seconds())
            if job.total:
                text = f"{job.done} of {job.total} done - {took // 60} min {took % 60} s so far"
                if job.done:
                    left = int(took / job.done * (job.total - job.done))
                    text += f", about {left // 60} min left"
                st.progress(job.done / job.total, text=f"{text} ({job.last_status})")
                if not job.done:
                    st.caption("The first message can take a minute while the local model loads.")
            else:
                st.progress(0.0, text=f"Starting... ({took} s)")
        elif job.state == "failed":
            st.error(f"**{job.title}** stopped: {job.error}. Everything read before the error is saved; "
                     "run it again to continue.")
        else:
            took = int((job.finished_at - job.started_at).total_seconds()) if job.finished_at else 0
            st.success(f"**{job.title}** finished in {took // 60} min {took % 60} s: {describe_counts(job.counts)}")
            if job.learned:
                st.warning(f"The agent learned how to read messages from **{', '.join(job.learned)}**. Approve it "
                           "in Settings -> Bank profiles, then run the import again: the remaining "
                           f"{job.counts.get('stopped_for_profile', 0)} messages are then read instantly.")
            if pending := len(P.pending_reviews()):
                st.info(f"{pending} transaction(s) wait for your review on the Review page.")
        if job.log:
            with st.expander("Details"):
                st.code("\n".join(job.log[-40:]), language=None)
        if not job.running and st.button("Dismiss", key=f"dismiss_{job.kind}"):
            job.seen = True
            st.rerun()


def money(x: float) -> str:
    return f"{CUR} {x:,.0f}"


def compact(x: float) -> str:
    """190450 -> '190.5k' so KPI tiles never truncate."""
    sign, x = ("-" if x < 0 else ""), abs(x)
    if x >= 1_000_000:
        return f"{sign}{x / 1_000_000:.2f}M"
    if x >= 10_000:
        return f"{sign}{x / 1_000:.1f}k"
    return f"{sign}{x:,.0f}"


def frame() -> pd.DataFrame:
    return an.load_frame(P.store)


def ranked_category_colors(df: pd.DataFrame) -> dict[str, str]:
    ranked = an.by_category(df)["category"].tolist() if not df.empty else []
    return charts.category_colors(ranked)


# ================================================================ Overview
def overview():
    df = frame()
    pending = len(P.pending_reviews())
    st.title("Overview")
    if pending:
        st.warning(f"{pending} transaction(s) are waiting for you to confirm a category.", icon=":material/rule:")
        st.page_link(PAGES["review"], label="Open review queue", icon=":material/arrow_forward:")
    if n_sugg := len(P.store.list_suggestions("pending")):
        st.info(f"{n_sugg} new bank profile(s) drafted by the agent are waiting for approval.",
                icon=":material/auto_fix_high:")
        st.page_link(PAGES["settings"], label="Review in Settings -> Bank profiles", icon=":material/arrow_forward:")
    if df.empty:
        st.info("No transactions yet. Fetch your emails (Settings -> Email), add one by hand, or import a file.")
        return

    this_month = date.today().strftime("%Y-%m")
    months = sorted(set(df["month"]) | {this_month}, reverse=True)
    # Not simply the newest: you may have moved a transaction to next month.
    month = st.selectbox("Month", months, index=months.index(this_month), label_visibility="collapsed")
    k = an.kpis(df, month)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Spent ({CUR})", compact(k["spend"]),
              delta=f"{k['change_pct']:+.0f}% vs last month" if k["change_pct"] is not None else None,
              delta_color="inverse", border=True, help=money(k["spend"]))
    c2.metric(f"Received ({CUR})", compact(k["income"]), border=True, help=money(k["income"]))
    c3.metric(f"Net ({CUR})", compact(k["net"]), border=True, help="Received minus spent: " + money(k["net"]))
    c4.metric(f"Per day ({CUR})", compact(k["daily_average"]), border=True, help="Average spending per day")
    cash_pocket(df)

    colors = ranked_category_colors(df)
    left, right = st.columns(2)
    with left:
        st.subheader("Where the money went")
        by_cat = an.by_category(df, month)
        if by_cat.empty:
            st.caption("No spending this month.")
        else:
            st.plotly_chart(charts.category_bars(by_cat, colors, CUR), width="stretch", theme="streamlit")
    with right:
        st.subheader("Received vs spent, last 12 months")
        st.plotly_chart(charts.income_vs_spending(an.monthly_totals(df, 12), CUR),
                        width="stretch", theme="streamlit")

    st.subheader("Spending by category, last 6 months")
    st.plotly_chart(charts.category_trend(an.category_by_month(df, 6), colors, CUR),
                    width="stretch", theme="streamlit")

    left, right = st.columns(2)
    with left:
        st.subheader("Top merchants")
        tm = an.top_merchants(df, month, 10)
        if not tm.empty:
            st.plotly_chart(charts.single_series_bars(tm, "merchant", "total", CUR, horizontal=True,
                                                      height=max(220, 30 * len(tm) + 40)),
                            width="stretch", theme="streamlit")
    with right:
        st.subheader("By payment method")
        src = an.by_source(df, month)
        if not src.empty:
            src_mode = src.groupby("mode")["amount"].sum().reset_index()
            st.plotly_chart(charts.single_series_bars(src_mode, "mode", "amount", CUR, horizontal=True,
                                                      height=max(220, 34 * len(src_mode) + 40)),
                            width="stretch", theme="streamlit")

    left, right = st.columns(2)
    with left:
        st.subheader("Spending by day of week (all time)")
        st.plotly_chart(charts.single_series_bars(an.weekday_pattern(df), "weekday", "amount", CUR),
                        width="stretch", theme="streamlit")
    with right:
        st.subheader(f"Budgets, {month}")
        budgets = an.budget_status(df, P.store.list_categories(), month)
        if budgets.empty:
            st.caption("No budgets set. Add monthly budgets in Settings -> Categories.")
        for _, b in budgets.iterrows():
            over = b["spent"] > b["budget"]
            label = f"**{b['category']}**: {money(b['spent'])} of {money(b['budget'])}"
            label += "  :red[over budget]" if over else f"  ({b['used_pct']:.0f}%)"
            st.markdown(label)
            st.progress(min(1.0, b["spent"] / b["budget"]))

    unusual = an.unusual_transactions(df)
    if not unusual.empty:
        st.subheader("Unusually large spending")
        st.caption("More than 2 standard deviations above the normal amount for its category.")
        st.dataframe(clean_transactions(unusual)[["txn_date", "amount", "category", "merchant", "mode"]],
                     hide_index=True, width="stretch")


def cash_pocket(df: pd.DataFrame) -> None:
    """Cash in your pocket, when cash is counted as a pocket wallet."""
    from expense_agg import cash

    s = cash.get_settings(P.store)
    if note := st.session_state.pop("cash_note", None):
        st.success(note, icon=":material/payments:")
    if not s.wallet:
        return
    p = cash.pocket(df, s)
    with st.container(border=True, horizontal=True, vertical_alignment="center"):
        st.metric(f"Cash in pocket ({CUR})", compact(p["balance"]), width="content",
                  help=f"Since {s.since:%d %b %Y}: {money(p['opening'])} at the start + {money(p['withdrawn'])} "
                       f"withdrawn + {money(p['received'])} received in cash - {money(p['spent'])} "
                       "spent in cash. Withdrawals are not spending; your cash purchases are.")
        st.caption("Record cash purchases on the Add page with *Paid with: Cash*. "
                   "Now and then, count your cash so purchases you did not record are counted too.")
        with st.popover("Count my cash", icon=":material/calculate:"):
            actual = st.number_input(f"Cash in your pocket now ({CUR})", min_value=0.0, step=100.0,
                                     value=float(max(p["balance"], 0.0)), format="%.2f", key="cash_actual")
            gap = p["balance"] - actual
            if abs(gap) < 0.01:
                st.caption("That matches what the app expects. Nothing to record.")
            elif gap > 0:
                st.caption(f"{money(gap)} is missing: it will be recorded today as *Cash not recorded* "
                           "spending.")
            else:
                st.caption(f"You have {money(-gap)} more than expected: it will be recorded as cash received "
                           "(not counted as income).")
            if st.button("Record", type="primary", disabled=abs(gap) < 0.01):
                row = cash.count_cash(P.store, actual)
                st.session_state["cash_note"] = (
                    f"Recorded {money(row['amount'])} as {row['category']}. Cash in pocket is now {money(actual)}.")
                st.rerun()


def cash_section() -> None:
    from expense_agg import cash

    st.subheader("Cash")
    s = cash.get_settings(P.store)
    if note := st.session_state.pop("cash_saved", None):
        st.success(note)
    choice = st.segmented_control(
        "How to count cash withdrawals", ["simple", "wallet"], required=True, default=s.mode if s.mode in ("simple", "wallet")
        else "simple", format_func=lambda m: {"simple": "Spent when withdrawn",
                                              "wallet": "Pocket wallet: spent when I record purchases"}[m],
        key="cash_mode_choice")
    if choice == "simple" or choice is None:
        st.caption("An ATM withdrawal counts as spending the day you withdraw it. Do not also record what you "
                   "buy with that cash, or it is counted twice.")
        new = cash.CashSettings("simple", s.since, s.opening)
    else:
        st.caption("A withdrawal only moves money from the bank to your pocket. Record what you buy with "
                   "*Paid with: Cash*; that is the spending. Count your cash now and then so purchases "
                   "you did not record are counted too.")
        c1, c2 = st.columns(2)
        since = c1.date_input("Start from", s.since or date.today().replace(day=1),
                              help="Withdrawals before this day stay counted as spending, so past months "
                                   "keep their totals.")
        opening = c2.number_input(f"Cash in your pocket on that day ({CUR})", min_value=0.0, step=100.0,
                                  value=float(s.opening), format="%.2f")
        new = cash.CashSettings("wallet", since, opening)
    if new == s:
        return
    changes = cash.preview(P.store, new)
    if changes.empty:
        st.caption("No month's spending changes.")
    else:
        st.caption("Spending per month, now and after saving:")
        st.dataframe(changes, hide_index=True, width="content", column_config={
            "month": "Month",
            "now": st.column_config.NumberColumn(f"Now ({CUR})", format="%,.0f"),
            "after": st.column_config.NumberColumn(f"After ({CUR})", format="%,.0f"),
            "difference": st.column_config.NumberColumn("Difference", format="%+,.0f")})
    if st.button("Save cash setting", type="primary"):
        cash.save_settings(P.store, new)
        st.session_state["cash_saved"] = ("Cash is now counted as a pocket wallet from "
                                          f"{new.since:%d %b %Y}. See *Cash in pocket* on Overview."
                                          if new.wallet else "Cash withdrawals count as spending again.")
        st.rerun()


# ============================================================ Transactions
def transactions():
    st.title("Transactions")
    df = frame()
    if df.empty:
        st.info("No transactions yet.")
        return
    names = P.store.category_names()
    f1, f2, f3, f4, f5 = st.columns([2, 2, 2, 1, 2])
    lo, hi = df["txn_date"].min().date(), df["txn_date"].max().date()
    dates = f1.date_input("Dates", (lo, hi), min_value=lo, max_value=hi)
    cats = f2.multiselect("Categories", names)
    bank_label = df["bank"].fillna("").replace("", NO_SOURCE)
    banks = f3.multiselect("Bank / wallet", sorted(bank_label.unique()))
    direction = f4.selectbox("Type", ["All", "debit", "credit"])
    search = f5.text_input("Search merchant / description")

    view = df
    if isinstance(dates, tuple) and len(dates) == 2:
        view = view[(view["txn_date"].dt.date >= dates[0]) & (view["txn_date"].dt.date <= dates[1])]
    if cats:
        view = view[view["category"].isin(cats)]
    if banks:
        view = view[bank_label.loc[view.index].isin(banks)]
    if direction != "All":
        view = view[view["direction"] == direction]
    if search:
        hay = view["merchant"].fillna("") + " " + view["description"].fillna("") + " " + view["mode"].fillna("")
        view = view[hay.str.contains(search, case=False, regex=False)]

    st.caption(f"{len(view)} transactions - spent {money(an.spending(view)['amount'].sum())}, "
               f"received {money(an.income(view)['amount'].sum())}")
    from expense_agg.accounts import list_accounts
    from expense_agg.edits import NO_ACCOUNT, month_choices
    account_ids = {a.name: a.id for a in list_accounts(P.store)}
    names_by_id = {v: k for k, v in account_ids.items()}
    table = view[["id", "txn_date", "txn_time", "direction", "amount", "category", "merchant", "mode",
                  "report_month", "bank", "account", "origin", "category_source", "notes"]].copy()
    for col in ("txn_time", "bank", "account", "notes", "mode", "report_month"):
        table[col] = table[col].astype(object).fillna("")
    if account_ids:  # which of your accounts it belongs to; you can change it
        table.insert(table.columns.get_loc("account"), "account_name",
                     view["account_id"].map(names_by_id).fillna(NO_ACCOUNT))
    table.insert(0, "delete", False)
    edited = st.data_editor(
        table, hide_index=True, width="stretch", key="txn_editor", placeholder="",
        disabled=["id", "txn_date", "txn_time", "amount", "bank", "account", "origin", "category_source"],
        column_config={
            "id": None,
            "delete": st.column_config.CheckboxColumn("Delete", width="small"),
            "txn_date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
            "txn_time": "Time",
            "direction": st.column_config.SelectboxColumn(
                "Type", options=["debit", "credit"], required=True,
                help="debit = money out, credit = money in. Correct it here if the alert was misread."),
            "merchant": "Merchant",
            "mode": "Paid with",
            "report_month": st.column_config.SelectboxColumn(
                "Count in month", options=month_choices(df["txn_date"], df["report_month"]),
                format_func=lambda m: pd.Period(m, "M").strftime("%b %Y"),
                help="Empty: counts in the month of its date. Pick another month to move it there in the "
                     "monthly totals, charts and budgets; its date stays the same. Clear it to undo."),
            "account_name": st.column_config.SelectboxColumn(
                "Account", options=[NO_ACCOUNT, *account_ids], required=True,
                help="Your account or wallet (Settings -> Accounts). A change you make here is kept."),
            "bank": st.column_config.TextColumn("Bank / wallet", help="Named by the parser that read the alert, "
                                                "or the name you gave its sender on the Import page"),
            "account": st.column_config.TextColumn("A/C no.", help="The account or card number in the alert"),
            "origin": "Source",
            "notes": "Notes",
            "amount": st.column_config.NumberColumn(f"Amount ({CUR})", format="%,.2f"),
            "category": st.column_config.SelectboxColumn("Category", options=names, required=True),
            "category_source": st.column_config.TextColumn("Categorized by", help="user, memory, rule, llm"),
        },
    )
    from expense_agg.edits import apply_edits, describe_saved, plan_edits
    plan = plan_edits(table, edited, account_ids if account_ids else None)

    def save(plan) -> None:
        st.session_state["txn_saved"] = (describe_saved(apply_edits(P.store, plan, edited)), datetime.now())
        st.session_state.pop("txn_confirm_delete", None)
        st.rerun()

    if st.session_state.get("txn_confirm_delete"):
        if not plan.deletes:  # the Delete ticks were removed meanwhile
            st.session_state.pop("txn_confirm_delete")
        else:
            with st.container(border=True):
                lines = [f"- {pd.Timestamp(d['txn_date']):%d %b %Y} - {money(d['amount'])} - "
                         f"{d['merchant'] or '(no merchant)'} ({d['category']}, {d['origin']})"
                         for d in plan.deletes]
                st.warning("\n".join(lines) + "\n\nDeleted transactions cannot be brought back, and "
                           "re-importing the same alerts will not restore them.",
                           title=f"Delete {len(plan.deletes)} transaction(s)?", icon=":material/delete:")
                other = len(plan.updates)
                b1, b2, _ = st.columns([2, 1, 3])
                if b1.button(f"Yes, delete {len(plan.deletes)}" + (f" and save {other} change(s)" if other else ""),
                             type="primary", icon=":material/delete:"):
                    save(plan)
                if b2.button("Cancel"):
                    st.session_state.pop("txn_confirm_delete")
                    st.rerun()

    # Not popped on first sight: after a save the table can trigger one more rerun, which would
    # wipe the message at once. It stays until the next edit, or for 30 seconds.
    if saved := st.session_state.get("txn_saved"):
        if plan or (datetime.now() - saved[1]).total_seconds() > 30:
            st.session_state.pop("txn_saved")
        else:
            st.success(saved[0], icon=":material/check:")
    c1, c2, c3, _ = st.columns([1, 1, 1, 3])
    if c1.button("Save changes", type="primary"):
        if plan.deletes:
            st.session_state["txn_confirm_delete"] = True
            st.rerun()
        save(plan)
    c2.download_button("Download CSV", clean_transactions(view).to_csv(index=False).encode("utf-8-sig"),
                       "transactions.csv", "text/csv")
    buf = io.BytesIO()
    export_excel(P.store, buf)
    c3.download_button("Download Excel report", buf.getvalue(), "expenses.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ================================================================== Review
def review():
    from expense_agg.categorize import allowed_categories

    st.title("Review queue")
    st.caption("The agent was not confident about these. Your answer is saved and remembered for this merchant.")
    job_panel(("review_retry",))
    if note := st.session_state.pop("review_note", None):
        (st.success if note[0] == "ok" else st.warning)(note[1])
    items = P.pending_reviews()
    if not items:
        st.success("Nothing to review.")
        return
    busy = bool(JOBS.job and JOBS.job.running)
    no_llm = sum(str(i.get("reason") or "").startswith("LLM unavailable") for i in items)
    with st.container(border=True):
        st.markdown(f"**Ask the LLM again** - {len(items)} item(s) waiting"
                    + (f", {no_llm} of them because the LLM was not reachable" if no_llm else ""))
        st.caption("Was Ollama off when these came in, or have you since switched to a better model? Start the "
                   "LLM, then send the items back: the ones it is now sure about are stored, the rest stay here "
                   "with its new suggestion. Your rules and remembered merchants are used first.")
        c1, c2 = st.columns([2, 3])
        which = c1.radio("Which items", ["all", "unreachable"], horizontal=True, label_visibility="collapsed",
                         format_func={"all": f"All {len(items)}",
                                      "unreachable": f"Only LLM-unreachable ({no_llm})"}.get,
                         disabled=not no_llm, index=0)
        if c2.button("Ask the LLM again", type="primary", disabled=busy, key="retry_all"):
            ok, msg = P.check_llm()
            if not ok:
                st.error(f"The LLM is not reachable: {msg}. Start Ollama (or check Settings -> Model) and try again.")
            else:
                ids = None if which == "all" else [i["thread_id"] for i in items
                                                   if str(i.get("reason") or "").startswith("LLM unavailable")]
                start_job("review_retry", "Asking the LLM again",
                          lambda job, p: p.retry_reviews(ids, progress=job.write,
                                                         on_step=lambda n, t, k: job.progress(n, t, k)))
        if busy:
            st.caption("Another job is running; wait for it to finish.")
    for item in items:
        t = item["transaction"]
        with st.container(border=True):
            a, b = st.columns([3, 2])
            a.markdown(f"**{t.get('merchant') or t.get('mode') or 'Unknown'}** - "
                       f"{t['currency']} {t['amount']:,.2f} ({t['direction']})  \n"
                       f"{t['txn_date']} {t.get('txn_time') or ''} - {t.get('mode') or ''} {t.get('account') or ''}")
            a.caption(f"Suggestion: {item['suggested_category']} - {item.get('reason') or ''}")
            if item.get("direction_unsure"):
                a.warning("The message doesn't say whether money came in or went out. Check the type.")
            kind = b.selectbox("Type", ["debit", "credit"], index=int(t["direction"] == "credit"),
                               key=f"t_{item['thread_id']}",
                               format_func={"debit": "debit (money out)", "credit": "credit (money in)"}.get)
            choices = item["choices"] if kind == t["direction"] else \
                [c["name"] for c in allowed_categories(P.store.list_categories(), kind)]
            idx = choices.index(item["suggested_category"]) if item["suggested_category"] in choices else 0
            choice = b.selectbox("Category", choices, index=idx, key=f"c_{item['thread_id']}_{kind}_{item['suggested_category']}")
            s, r, d = b.columns(3)
            if s.button("Save", key=f"s_{item['thread_id']}", type="primary", width="stretch"):
                P.resolve_review(item["thread_id"], category=choice, direction=kind)
                st.rerun()
            if r.button("Ask LLM", key=f"r_{item['thread_id']}", width="stretch", disabled=busy,
                        help="Let the LLM categorize this one again"):
                with st.spinner("Asking the LLM..."):
                    res = P.retry_review(item["thread_id"])
                t2 = res.get("transaction") or {}
                if res.get("llm_failed"):
                    st.session_state["review_note"] = ("warn", "The LLM is still not reachable; the item stays.")
                elif res.get("status") == "stored":
                    st.session_state["review_note"] = ("ok", f"Stored as {t2.get('category')}.")
                else:
                    st.session_state["review_note"] = ("warn", f"The LLM suggests {t2.get('category')} but is not "
                                                               "sure; it stays here for you to confirm.")
                st.rerun()
            if d.button("Discard", key=f"d_{item['thread_id']}", width="stretch"):
                P.resolve_review(item["thread_id"], discard=True)
                st.rerun()


# ===================================================================== Add
def add():
    st.title("Add a transaction")
    tab_form, tab_paste = st.tabs(["Fill a form", "Paste an SMS or email"])
    with tab_form:
        with st.form("manual", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            d = c1.date_input("Date", date.today())
            t = c2.time_input("Time", datetime.now().time().replace(second=0, microsecond=0))
            amount = c3.number_input(f"Amount ({CUR})", min_value=0.0, step=100.0, format="%.2f")
            c1, c2, c3 = st.columns(3)
            direction = c1.radio("Type", ["debit", "credit"], horizontal=True,
                                 format_func=lambda x: "Spent" if x == "debit" else "Received")
            merchant = c2.text_input("Merchant / payee", placeholder="e.g. Corner Cafe")
            mode = c3.selectbox("Paid with", MODES, index=MODES.index("Cash"))
            c1, c2 = st.columns(2)
            category = c1.selectbox("Category", ["(auto-detect)"] + P.store.category_names())
            from expense_agg.accounts import list_accounts
            own = {a.name: a.id for a in list_accounts(P.store)}
            account = None
            if own:
                picked = c2.selectbox("Account", ["(none)", *own],
                                      help="Which of your accounts or wallets paid (Settings -> Accounts)")
                account_id = own.get(picked)
            else:
                account_id = None
                account = c2.text_input("Account / card (optional)")
            notes = st.text_input("Notes (optional)")
            if st.form_submit_button("Add", type="primary"):
                if amount <= 0:
                    st.error("Amount must be greater than zero.")
                else:
                    fields = {"txn_date": d.isoformat(), "txn_time": t.strftime("%H:%M"), "amount": amount,
                              "direction": direction, "merchant": merchant or None, "mode": mode,
                              "account": account or None, "account_id": account_id, "notes": notes or None,
                              "category": None if category == "(auto-detect)" else category}
                    with st.spinner("Categorizing..."):
                        result = P.add_manual({k: v for k, v in fields.items() if v is not None})
                    show_result(result)
    with tab_paste:
        st.caption("For banks that only send SMS: paste the message, the agent extracts the details.")
        text = st.text_area("Message text", height=180)
        if st.button("Process message", type="primary", disabled=not text.strip()):
            with st.spinner("Reading the message (the local model can take ~30s on CPU)..."):
                # A parser for alerts without a date uses when the message arrived: now.
                result = P.process_text(text, origin="manual", received_at=datetime.now().isoformat())
            show_result(result)


def show_result(result: dict) -> None:
    status = result.get("status")
    msg = summarize_result(result)
    if status == "stored":
        st.success(msg)
    elif status == "pending_review":
        st.warning("Added to the review queue - the agent is not sure about the category.")
    elif status in ("duplicate", "already_processed"):
        st.info("This transaction is already saved.")
    else:
        st.error(f"{msg} {'; '.join(result.get('errors') or [])}")
    with st.expander("What the agent did"):
        st.write(result.get("trace") or [])


# ================================================================== Import
def import_page():
    from expense_agg.importers import (TARGET_FIELDS, detect_message_columns, guess_mapping, import_frame,
                                       template_frame)

    st.title("Import from a file")
    st.download_button("Download a template CSV", template_frame().to_csv(index=False).encode("utf-8-sig"),
                       "expense_template.csv", "text/csv")
    up = st.file_uploader("CSV or Excel file: a bank statement, your own sheet, or an SMS export "
                          "(DateTime, Contact, Content)", type=["csv", "xlsx", "xls"])
    if not up:
        job_panel(("sms_import",))
        return
    df = pd.read_excel(up) if up.name.lower().endswith(("xlsx", "xls")) else pd.read_csv(up)
    if msg_cols := detect_message_columns(list(df.columns)):
        sms_import(df, msg_cols)   # shows the progress right under its button
        return
    job_panel(("sms_import",))
    st.dataframe(df.head(10), width="stretch")
    st.subheader("Match the columns")
    guessed = guess_mapping(list(df.columns))
    options = ["(none)"] + list(df.columns)
    mapping = {}
    cols = st.columns(4)
    for i, field in enumerate(TARGET_FIELDS):
        default = guessed.get(field, "(none)")
        choice = cols[i % 4].selectbox(field, options, index=options.index(default), key=f"map_{field}")
        if choice != "(none)":
            mapping[field] = choice
    dayfirst = st.checkbox("Dates are day-first (26/11/2026)", value=True)
    if st.button("Import", type="primary"):
        if "txn_date" not in mapping or not ({"amount", "debit_amount", "credit_amount"} & set(mapping)):
            st.error("Choose at least a date column and an amount (or debit/credit) column.")
            return
        bar = st.progress(0.0)
        counts = import_frame(P, df, mapping, dayfirst, progress=lambda i, n: bar.progress(i / n))
        st.success(f"Done: {counts}")


def sms_import(df: pd.DataFrame, cols: dict) -> None:
    """SMS export: no amount columns, so each message is read by the agent like an email."""
    from expense_agg.importers import SKIP_LABELS, import_messages, message_senders, skip_summary

    st.info(f"SMS export detected ({len(df)} messages). Each message is read by the agent, like an email: "
            "known formats by regex, others by the local LLM (about 15 s each). A quick check first skips "
            "messages with no amount, OTP/PIN codes, failed payments, promotions and due reminders.")
    senders = message_senders(df, cols, CFG.currency)
    st.caption("Tick the senders to import, and check each one's bank or wallet name: it is stored with "
               "its transactions (unless a parser gives its own), so you can tell them apart and link them "
               "to your accounts. Banks use short codes or names; phone numbers are usually people.")
    picked = st.data_editor(
        senders[["suggested", "contact", "name", "messages", "with_amount", "to_read"]]
        .rename(columns={"suggested": "import"}), hide_index=True, width="stretch", key="sms_senders",
        disabled=["contact", "messages", "with_amount", "to_read"],
        column_config={"contact": "Sender", "messages": "Messages", "with_amount": "With an amount",
                       "to_read": "Look like transactions",
                       "name": st.column_config.TextColumn("Bank / wallet", help="e.g. JazzCash"),
                       "import": st.column_config.CheckboxColumn("Import?")})
    chosen = set(picked.loc[picked["import"], "contact"])
    names = {r["contact"]: (r["name"] or "").strip() for _, r in picked.iterrows() if r["import"]}
    dayfirst = st.checkbox("Dates are day-first (26/11/2026)", value=True, key="sms_dayfirst")
    summary = skip_summary(df, cols, chosen, CFG.currency)
    todo = summary.pop("to_read", 0)
    if summary:
        st.caption("Skipped before the agent: " + ", ".join(f"{n} {SKIP_LABELS.get(k, k)}"
                                                           for k, n in summary.items()))
    busy = bool(JOBS.job and JOBS.job.running)
    if st.button(f"Read {todo} messages", type="primary", disabled=not todo or busy,
                 help="Another job is running" if busy else None):
        with st.spinner("Checking the local LLM..."):
            llm_ok, llm_msg = P.check_llm()
        if not llm_ok:
            st.error(f"{llm_msg} Start Ollama first (see `expense-agg doctor`): messages in a format "
                     "without a bank profile need the LLM.")
            return

        def work(job, pipeline):
            def stop_for_profile(made: list[dict]) -> bool:
                job.learned.extend(m["sender_key"] for m in made)
                return False  # stop: the user approves the profile, then the rest runs on regex
            return import_messages(pipeline, df, cols, chosen, dayfirst, progress=job.progress,
                                   on_suggestion=stop_for_profile, names=names)

        start_job("sms_import", f"SMS import ({todo} messages)", work)
    job_panel(("sms_import",))


# ===================================================================== Ask
def show_steps(steps: list[dict]) -> None:
    """The tool calls behind an answer, with the exact figures they returned."""
    if not steps:
        st.caption("No figures were looked up for this answer.")
        return
    for step in steps:
        args = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
        st.markdown(f"`{step['tool']}({args})`")
        result = step["result"]
        if not isinstance(result, dict):
            st.code(str(result)[:2000])
            continue
        if "error" in result:
            st.warning(result["error"])
            continue
        facts = []
        for key, value in result.items():
            if isinstance(value, dict) and "label" in value:
                facts.append(f"{key}: {value['label']} ({value['start']} to {value['end']})")
            elif isinstance(value, (int, float, str)) and value != "":
                facts.append(f"{key.replace('_', ' ')}: {money(value) if isinstance(value, float) else value}")
        if facts:
            st.caption(" | ".join(facts))
        for key, value in result.items():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                st.dataframe(pd.DataFrame(value), hide_index=True, width="stretch")


def ask_page():
    from expense_agg.assistant import ask

    st.title("Ask about your money")
    st.caption("A local tool-calling agent. It reads exact figures from your data; nothing leaves your computer.")
    view = st.session_state.setdefault("chat_view", [])
    for item in view:
        with st.chat_message(item["role"]):
            st.write(item["content"])
            if item["role"] == "assistant":
                with st.expander("Figures behind this answer", icon=":material/table_chart:"):
                    show_steps(item.get("steps", []))
    if not view:
        st.caption("Try: *Which merchants cost me the most this year?* - *How much did I spend last month?* - "
                   "*Did I spend more this month than last month?* - *Biggest purchases in the last 3 months?*")
    if view and st.button("New conversation", icon=":material/refresh:"):
        st.session_state["chat"], st.session_state["chat_view"] = [], []
        st.rerun()
    if q := st.chat_input("Your question"):
        view.append({"role": "user", "content": q})
        st.chat_message("user").write(q)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking (the local model can take a minute on CPU)..."):
                    answer, msgs, steps = ask(CFG, P.store, q, st.session_state.get("chat", []))
            except Exception as exc:
                st.error(f"The model could not answer: {exc}")
                view.pop()
                return
            st.session_state["chat"] = msgs
            view.append({"role": "assistant", "content": answer, "steps": steps})
            st.write(answer)
            with st.expander("Figures behind this answer", icon=":material/table_chart:"):
                show_steps(steps)


# ================================================================ Settings
def settings():
    from expense_agg.credentials import IMAP_PASSWORD, get_secret, set_secret
    from expense_agg.email_client import fetch_all, test_connection
    from expense_agg.llm import ollama_installed_models

    st.title("Settings")
    cfg = load_config()
    t_email, t_model, t_cat, t_prof, t_acc, t_data = st.tabs(
        ["Email", "Model", "Categories", "Bank profiles", "Accounts", "Data"])

    with t_email:
        st.caption("Read-only IMAP access. Use an app password; it is stored in your OS keyring, not in a file.")
        provider = st.selectbox("Provider", list(EMAIL_PRESETS) + ["other"],
                                index=next((i for i, (k, v) in enumerate(EMAIL_PRESETS.items())
                                            if v[0] == cfg.email.imap_host), len(EMAIL_PRESETS)))
        host, port = EMAIL_PRESETS.get(provider, (cfg.email.imap_host, cfg.email.imap_port))
        c1, c2 = st.columns([3, 1])
        host = c1.text_input("IMAP server", host, disabled=provider != "other")
        port = c2.number_input("Port", value=port, disabled=provider != "other")
        username = st.text_input("Email address", cfg.email.username)
        has_pw = bool(get_secret(IMAP_PASSWORD))
        password = st.text_input("App password", type="password",
                                 placeholder="(saved - leave empty to keep)" if has_pw else "")
        senders = st.text_input("Bank sender addresses or domains (comma separated)", ", ".join(cfg.email.senders),
                                help="Only emails from these senders are read, e.g. meezanbank.com")
        folder = st.text_input("Mail folder", cfg.email.folder,
                               help="'auto' searches All Mail on Gmail (alerts that skip the inbox are found too), "
                                    "otherwise INBOX. Or type a folder/label name.")
        # Clamp so a value saved by hand in config.yaml can never crash the page.
        lookback = st.number_input("First run: read emails from the last N days", 1, MAX_LOOKBACK_DAYS,
                                   min(max(cfg.email.initial_lookback_days, 1), MAX_LOOKBACK_DAYS))
        enabled = st.toggle("Fetch emails", cfg.email.enabled)
        c1, c2, c3 = st.columns(3)
        if c1.button("Save", type="primary", key="save_email"):
            cfg.email.imap_host, cfg.email.imap_port, cfg.email.username = host, int(port), username.strip()
            cfg.email.senders = [s.strip() for s in senders.split(",") if s.strip()]
            cfg.email.folder = folder.strip() or "auto"
            cfg.email.initial_lookback_days, cfg.email.enabled = int(lookback), enabled
            if password:
                set_secret(IMAP_PASSWORD, password.replace(" ", ""))
            save_config(cfg)
            reset_pipeline()
            st.success("Saved.")
        if c2.button("Test connection"):
            try:
                st.success(test_connection(cfg.email, password.replace(" ", "") or None))
            except Exception as exc:
                st.error(f"Login failed: {exc}")
        busy = bool(JOBS.job and JOBS.job.running)
        if c3.button("Fetch new emails now", disabled=not cfg.email.enabled or busy):
            start_job("email_fetch", "Email fetch", lambda job, p: fetch_all(p, progress=job.write))
        job_panel(("email_fetch", "email_reimport"))
        with st.expander("Re-import all bank emails"):
            st.caption("Use this after an app update improves how emails are read. It deletes the transactions "
                       "imported from email and reads every bank email in your mailbox again, of any date (the "
                       "'first run' days above do not apply). Manual entries, imported files and your category "
                       "choices are kept. Years of alerts can take a while: new merchants need the LLM.")
            sure = st.checkbox("I understand: email transactions are deleted and imported again")
            if st.button("Re-import now", disabled=not (sure and cfg.email.enabled) or busy):
                def reimport(job, p):
                    from expense_agg.email_client import ALL_DATES
                    job.write(f"Deleted {p.store.forget_email_imports()} email transactions.")
                    return fetch_all(p, progress=job.write, since=ALL_DATES)
                start_job("email_reimport", "Email re-import", reimport)

    with t_model:
        provider = st.radio("Provider", ["ollama", "openai_compatible"], horizontal=True,
                            index=0 if cfg.llm.provider == "ollama" else 1,
                            format_func=lambda p: "Ollama (native API)" if p == "ollama" else "OpenAI-compatible server")
        base_url = st.text_input("Server URL", cfg.llm.base_url)
        models = []
        if provider == "ollama":
            try:
                models = ollama_installed_models(base_url)
            except Exception:
                st.warning("Ollama is not reachable at this URL. Is the Ollama app running?")
        if models:
            model = st.selectbox("Model", models, index=models.index(cfg.llm.model) if cfg.llm.model in models else 0)
        else:
            model = st.text_input("Model", cfg.llm.model)
        c1, c2, c3 = st.columns(3)
        num_ctx = c1.number_input("Context window (tokens)", 2048, 32768, cfg.llm.num_ctx, step=1024)
        keep_alive = c2.text_input("Keep model loaded for", cfg.llm.keep_alive, help="e.g. 5m, 1h, 0 to free RAM at once")
        threshold = c3.slider("Ask me when confidence is below", 0.0, 1.0, cfg.review_threshold, 0.05)
        no_think = st.checkbox("Disable 'thinking' (faster for qwen3 and similar)", bool(cfg.llm.disable_thinking))
        if st.button("Save", type="primary", key="save_model"):
            cfg.llm.provider, cfg.llm.base_url, cfg.llm.model = provider, base_url, model
            cfg.llm.num_ctx, cfg.llm.keep_alive, cfg.review_threshold = int(num_ctx), keep_alive, threshold
            cfg.llm.disable_thinking = True if no_think else None
            save_config(cfg)
            reset_pipeline()
            st.success("Saved.")

    with t_cat:
        st.caption("Keywords are matched as whole words in the merchant, mode and description - no LLM needed. "
                   "kind: expense (money out), income (money in), transfer (moving your own money; excluded from totals).")
        cats = pd.DataFrame(P.store.list_categories())
        cats["keywords"] = cats["keywords"].apply(", ".join)
        edited = st.data_editor(
            cats[["name", "kind", "description", "keywords", "monthly_budget"]], num_rows="dynamic",
            hide_index=True, width="stretch", key="cat_editor",
            column_config={
                # Not `required`: Streamlit leaves a new row out of the result until every
                # required cell is filled, so a new category without a kind was silently lost.
                "kind": st.column_config.SelectboxColumn(options=["expense", "income", "transfer"], default="expense"),
                "monthly_budget": st.column_config.NumberColumn(f"Monthly budget ({CUR})", format="%,.0f"),
                "keywords": st.column_config.TextColumn(width="large"),
            })
        if saved := st.session_state.pop("cats_saved", None):
            st.success(saved)
        if st.button("Save categories", type="primary"):
            def text(v) -> str:
                return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()

            keep = set()
            for _, r in edited.iterrows():
                name = text(r["name"])
                if not name:
                    continue
                keep.add(name)
                budget = float(r["monthly_budget"]) if pd.notna(r["monthly_budget"]) and r["monthly_budget"] else None
                P.store.upsert_category(name, text(r["kind"]) or "expense", text(r["description"]),
                                        text(r["keywords"]).split(","), budget)
            added, removed = keep - set(cats["name"]), set(cats["name"]) - keep
            for old in removed:
                P.store.delete_category(old)
            parts = [f"added {', '.join(sorted(added))}" if added else "",
                     f"removed {', '.join(sorted(removed))}" if removed else ""]
            st.session_state["cats_saved"] = "Categories saved" + (": " + "; ".join(p for p in parts if p) if any(parts) else ".")
            st.session_state.pop("cat_editor", None)
            st.rerun()
        rules_section()
        own_accounts_section(cfg)

    with t_prof:
        from expense_agg.profiles import ParseError, find_profile
        for s in P.store.list_suggestions("pending"):
            with st.container(border=True):
                named = P.store.get_setting(f"source_name:{s['sender_key']}")
                st.markdown(f"**New parser suggested for `{s['sender_key']}`"
                            + (f" ({named})" if named else "") + ".** The agent wrote and tested it on "
                            f"messages the local model had read. Accept it and future messages from this "
                            "sender are read instantly, without the model. To check it first, accept it and "
                            "open it in the Parser workshop below.")
                if s["problems"]:
                    st.caption("Kinds it can't read yet (the local model reads those): "
                               + "; ".join(s["problems"][:5]))
                st.code(s["profile_yaml"], language="yaml")
                a, r, _ = st.columns([1, 1, 4])
                if a.button("Accept", key=f"acc_{s['sender_key']}", type="primary"):
                    st.success(f"Saved {P.accept_suggestion(s['sender_key'])}")
                    st.rerun()
                if r.button("Reject", key=f"rej_{s['sender_key']}"):
                    P.reject_suggestion(s["sender_key"])
                    st.rerun()
        failed_suggestions()
        add_account_section()
        st.subheader("Profiles in use")
        st.write("Built-in and your own bank profiles (fast regex parsing):")
        st.dataframe(pd.DataFrame([{"id": p.id, "bank / wallet": p.name, "currency": p.currency,
                                    "senders": ", ".join(p.match.senders)} for p in P.profiles]),
                     hide_index=True)
        own = user_profile_ids()
        if own:
            c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
            gone = c1.selectbox("Remove one of your profiles", own, index=None, placeholder="Choose a profile")
            if c2.button("Remove", disabled=not gone):
                P.delete_profile(gone)
                reset_pipeline()
                st.rerun()
        st.caption(f"Profiles are YAML files in {app_home() / 'profiles'}; you can also edit them by hand.")
        sample = st.text_area("Test a sample email", height=160)
        if sample.strip():
            prof = find_profile(P.profiles, None, sample)
            if not prof:
                st.warning("No profile matches - the LLM fallback would read this email.")
            else:
                try:
                    st.success(f"{prof.name}")
                    st.json(prof.parse(sample))
                except ParseError as exc:
                    st.error(f"{prof.name} matched but parsing failed: {exc}")

    with t_acc:
        accounts_section()

    with t_data:
        st.write(f"Your data folder: `{app_home()}`")
        st.caption("Back it up by copying this folder. Delete it to start over.")
        cash_section()
        duplicates_section()
        wrong_dates_section()
        st.subheader("Recently processed emails")
        st.dataframe(P.store.processing_log(), hide_index=True, width="stretch")


def accounts_section() -> None:
    """Settings -> Accounts: your bank accounts and wallets, and which transactions belong to each."""
    from expense_agg.accounts import (Account, apply_links, check_account, delete_account, known_sources,
                                      link_counts, list_accounts, plan_links, save_account)

    st.subheader("Your accounts")
    st.caption("Add each bank account and wallet you have. Transactions are linked to an account by the bank or "
               "wallet name their parser stores (and the last digits, if you have two accounts with one bank). "
               "The starting balance is used to work out each account's balance.")
    if note := st.session_state.pop("acc_note", None):
        st.success(note)
    accounts = list_accounts(P.store)
    stored = known_sources(P.store)
    if accounts:
        counts = {r["account"]: r["transactions"] for r in link_counts(P.store)}
        st.dataframe(pd.DataFrame([{
            "account": a.name, "kind": a.kind, "comes from": ", ".join(a.sources), "digits": a.digits or "",
            "opening": a.opening_balance, "on": a.opening_date or "", "linked": counts.get(a.name, 0)}
            for a in accounts]), hide_index=True, width="stretch", column_config={
            "account": "Account", "kind": "Type", "comes from": "Comes from", "digits": "Last digits",
            "opening": st.column_config.NumberColumn(f"Starting balance ({CUR})", format="%,.2f"),
            "on": "On", "linked": "Transactions"})
        if counts.get("(not linked)"):
            st.caption(f"{counts['(not linked)']} transaction(s) are not linked to any account (for example "
                       "cash, manual entries, or a bank you haven't added).")
    elif stored:
        st.info("Your transactions come from: " + ", ".join(f"**{b}** ({n})" for b, n in stored.items())
                + ". Add an account for each to link them.")

    by_name = {a.name: a for a in accounts}
    pick = st.selectbox("Add or change", ["New account"] + list(by_name), key="acc_pick")
    acc = by_name.get(pick) or Account(name="")
    options = list(dict.fromkeys([*acc.sources, *stored, *(p.name for p in P.profiles)]))
    # A new key after each save empties the form.
    with st.form(f"acc_form_{acc.id or 'new'}_{st.session_state.get('acc_form_n', 0)}"):
        c1, c2 = st.columns([2, 1])
        name = c1.text_input("Name", acc.name, placeholder="e.g. Meezan current account, JazzCash")
        kind = c2.radio("Type", ["bank", "wallet"], index=["bank", "wallet"].index(acc.kind), horizontal=True,
                        format_func=str.title)
        sources = st.multiselect(
            "Comes from", options, default=acc.sources, accept_new_options=True,
            help="The bank or wallet name its transactions carry: your parser's name, as shown in the Bank "
                 "column of the export. You can type a new one.")
        c1, c2, c3 = st.columns(3)
        digits = c1.text_input("Last digits (optional)", acc.digits or "", max_chars=8,
                               help="Only needed when you have two accounts with the same bank: the last "
                                    "digits of the account, card or phone number in its alerts.")
        opening = c2.number_input(f"Starting balance ({CUR})", value=float(acc.opening_balance), step=1000.0,
                                  format="%.2f")
        on = c3.date_input("On", date.fromisoformat(acc.opening_date) if acc.opening_date else None,
                           format="DD/MM/YYYY", help="The day the starting balance is for (before that day's "
                                                     "transactions).")
        sure = st.checkbox("Remove this account (its transactions stay, unlinked)") if acc.id else False
        with st.container(horizontal=True):
            save = st.form_submit_button("Save account", type="primary")
            remove = st.form_submit_button("Remove") if acc.id else False
    if save:
        new = Account(id=acc.id, name=name.strip(), kind=kind, sources=sources, digits=digits.strip() or None,
                      opening_balance=opening, opening_date=on.isoformat() if on else None)
        if problem := check_account(new, accounts):
            st.error(problem)
        else:
            save_account(P.store, new)
            st.session_state["acc_form_n"] = st.session_state.get("acc_form_n", 0) + 1
            st.session_state["acc_note"] = f"Saved {new.name}. Check the links below."
            st.rerun()
    if remove:
        if not sure:
            st.warning("Tick *Remove this account* first.")
        else:
            n = delete_account(P.store, acc.id)
            st.session_state.pop("acc_pick", None)
            st.session_state["acc_note"] = f"Removed {acc.name}; {n} transaction(s) are now unlinked."
            st.rerun()

    changes = plan_links(P.store)
    if not changes:
        if accounts:
            st.caption("All transactions are linked as your accounts say.")
        return
    st.write(f"**{len(changes)} transaction(s) would be linked differently** by your accounts. "
             "Links you set yourself on the Transactions page are kept.")
    view = pd.DataFrame(changes).drop(columns=["id", "new_id"])
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
        "amount": st.column_config.NumberColumn(f"Amount ({CUR})", format="%,.2f"),
        "direction": "Type", "merchant": "Merchant", "from": "Comes from", "now": "Now", "will_be": "Will be"})
    if st.button(f"Link {len(changes)} transaction(s)", type="primary"):
        n = apply_links(P.store, changes)
        st.session_state["acc_note"] = f"Linked {n} transaction(s)."
        st.rerun()


def user_profile_ids() -> list[str]:
    import yaml
    ids = []
    for path in sorted((app_home() / "profiles").glob("*.y*ml")):
        try:
            ids.append((yaml.safe_load(path.read_text(encoding="utf-8")) or {})["id"])
        except Exception:
            continue
    return ids


def failed_suggestions() -> None:
    """Senders the agent tried and failed to learn a parser for: open them in the workshop."""
    from expense_agg.profile_builder import starter_profile, profile_to_yaml

    failed = P.store.list_suggestions("failed")
    if not failed:
        return
    with st.expander(f"Parsers the app couldn't learn ({len(failed)})", icon=":material/help:"):
        st.caption("The agent tried to learn a parser from messages the local model read, but its draft "
                   "misread some or read too few of them. Open one in the workshop to finish it yourself: "
                   "its messages are loaded as samples.")
        for s in failed:
            key = s["sender_key"]
            name = P.store.get_setting(f"source_name:{key}") or key.removeprefix("sms:")
            c1, c2, c3, c4 = st.columns([3, 1, 1, 1], vertical_alignment="center")
            c1.markdown(f"**{name}** (`{key}`): " + ("; ".join(s["problems"][:3]) or "no draft"))
            if c4.button("Try again", key=f"ws_retry_{key}",
                         help="Let the agent try again now, e.g. after an app update"):
                with st.spinner("Learning a parser... (can take a few minutes on CPU)"):
                    made = P.suggest_profiles(progress=lambda *_: None, keys=[key])
                st.session_state["account_saved"] = (
                    "A parser is ready for your approval above." if made and made[0]["status"] == "pending"
                    else "Still couldn't learn one: open it in the workshop to finish it yourself.")
                st.rerun()
            if c2.button("Open in workshop", key=f"ws_open_{key}"):
                samples = [x["text"] for x in P.store.llm_samples(key, limit=MAX_SAMPLES)]
                channel = "sms" if key.startswith("sms:") else "email"
                text = s["profile_yaml"] or profile_to_yaml(starter_profile(name, key))
                from expense_agg.profile_builder import finalize_profile
                text = profile_to_yaml(finalize_profile(text, name, channel, key))
                _ws_set(name=name, channel=channel, sender=key.removeprefix("sms:"), samples=samples,
                        profile_yaml=text, id=yaml_id(text), passed=False, problems=s["problems"], drafted=True)
                st.session_state["ws_start"] = "New bank or wallet"
                st.rerun()
            if c3.button("Dismiss", key=f"ws_dismiss_{key}"):
                P.reject_suggestion(key)
                st.rerun()


def yaml_id(text: str) -> str:
    import yaml
    return (yaml.safe_load(text) or {}).get("id", "")


def add_account_section() -> None:
    """Parser workshop: draft, read, edit and test a parser for a bank or wallet, then save it."""
    st.subheader("Parser workshop")
    st.caption("A parser reads one bank's or wallet's alerts in a fraction of a second, without the local model. "
               "Draft one from a few sample alerts, or open a saved one. Check what it reads and how, edit it, "
               "test it on your real messages, then save it.")
    if saved := st.session_state.pop("account_saved", None):
        st.success(saved)
    start = st.segmented_control("Start from", ["New bank or wallet", "A saved parser"], required=True,
                                 default="New bank or wallet", key="ws_start")
    if start == "A saved parser":
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        names = {p.id: f"{p.name} ({p.id})" for p in P.profiles}
        pick = c1.selectbox("Parser", list(names), format_func=names.get, index=None,
                            placeholder="Choose a parser")
        if c2.button("Open", disabled=not pick):
            open_parser(pick)
            st.rerun()
    else:
        draft_form()
    if st.session_state.get("ws"):
        workshop_panel()


def _ws_set(**state) -> None:
    """Load a parser into the workshop (also resets the edit boxes)."""
    from expense_agg.profile_builder import load_profile_yaml, preview_profile
    profile, _ = load_profile_yaml(state["profile_yaml"])
    state.setdefault("preview", preview_profile(profile, state["samples"]) if profile else [])
    state.pop("real", None)
    st.session_state["ws"] = state
    st.session_state["ws_yaml"] = state["profile_yaml"]
    st.session_state["ws_samples"] = "\n---\n".join(state["samples"])


def open_parser(profile_id: str) -> None:
    from expense_agg.profile_builder import profile_to_yaml
    prof = next(p for p in P.profiles if p.id == profile_id)
    sender = prof.match.senders[0] if prof.match.senders else ""
    channel = "sms" if sender.startswith("sms:") or profile_id.endswith("_sms") else "email"
    _ws_set(name=prof.name, channel=channel, sender=sender.removeprefix("sms:"), samples=[],
            profile_yaml=profile_to_yaml(prof), id=prof.id, passed=True, problems=[], drafted=False)


def draft_form() -> None:
    with st.form("add_account"):
        c1, c2, c3 = st.columns([2, 1, 2])
        name = c1.text_input("Name", placeholder="e.g. JazzCash")
        channel = c2.radio("Alerts come by", ["email", "sms"], horizontal=True,
                           format_func=lambda c: "Email" if c == "email" else "SMS")
        sender = c3.text_input("Sender", placeholder="email address, or SMS sender name/number",
                               help="Email: the From address of the alerts, e.g. alerts@wallet.com - it is added "
                                    "to the senders the app reads. SMS: the sender exactly as it appears in your "
                                    "SMS export, e.g. 8558 or JazzCash.")
        pasted = st.text_area("Sample alerts (put a line with --- between them)", height=220,
                              placeholder="Rs 1,000.00 sent to ... on 01-Dec-2026\n---\nRs 500.00 received from ...",
                              help="2 to 10 alerts. Include each kind you get: money out, money in, bill, "
                                   "top-up, fee, and one that shows the balance if your alerts do.")
        go = st.form_submit_button("Draft parser", type="primary")
    if not go:
        return
    from expense_agg.profile_builder import split_samples
    samples = split_samples(pasted)
    if not name.strip() or not sender.strip():
        st.warning("Fill in the name and the sender.")
        return
    if not 2 <= len(samples) <= MAX_SAMPLES:
        st.warning(f"Paste 2 to {MAX_SAMPLES} alerts separated by a line with --- (found {len(samples)}).")
        return
    ok, msg = P.check_llm()
    if not ok:
        st.error(f"The local model is needed to draft a parser: {msg}")
        return
    with st.spinner("Reading the samples and drafting a parser... (up to a few minutes on CPU)"):
        draft = P.draft_profile(name.strip(), channel, sender.strip(), samples)
    if not draft.get("profile_yaml"):
        st.error("Could not draft a parser from these samples.")
        for problem in draft["problems"]:
            st.write(f"- {problem}")
        st.caption("Try other samples (each must contain the amount and a date), or a bigger model.")
        return
    _ws_set(name=name.strip(), channel=channel, sender=sender.strip(), samples=samples,
            profile_yaml=draft["profile_yaml"], id=draft["id"], passed=draft["passed"],
            problems=draft["problems"], preview=draft["preview"], drafted=True)
    st.rerun()


MAX_SAMPLES = 10
RESULT_LABELS = {"read": "Read", "failed": "Failed", "skipped": "Skipped", "not recognised": "Not recognised"}


def workshop_panel() -> None:
    from expense_agg.profile_builder import load_profile_yaml, pattern_rows

    ws = st.session_state["ws"]
    profile, error = load_profile_yaml(ws["profile_yaml"])
    with st.container(border=True):
        st.markdown(f"**{ws['name']}** · {'SMS' if ws['channel'] == 'sms' else 'email'} from "
                    f"`{ws['sender'] or 'any sender'}` · id `{ws['id']}`")
        if error:
            st.error(error)
        elif not ws["samples"]:
            st.info("No samples yet: add some under **Edit**, or test it on your real messages.")
        elif ws["passed"]:
            st.success(f"Reads all {len(ws['samples'])} samples. Check the values below.")
        else:
            st.warning("Problems on some samples:\n\n- " + "\n- ".join(ws["problems"]))
        t_read, t_how, t_edit, t_real = st.tabs(["What it read", "How it reads", "Edit", "Test on real messages"])
        with t_read:
            if ws["preview"]:
                st.dataframe(pd.DataFrame(ws["preview"]), hide_index=True, width="stretch",
                             column_config=read_columns())
            else:
                st.caption("Nothing to show: there are no samples.")
        with t_how:
            if profile:
                # st.table wraps long patterns instead of cutting them off.
                st.table(pd.DataFrame(pattern_rows(profile)).rename(
                    columns={"field": "Field", "how": "How", "pattern": "Pattern"}).set_index("Field"))
                st.caption("Patterns are Python regular expressions. Labels are the text before a colon in "
                           "lines such as `Merchant Name : SHOP`.")
        with t_edit:
            workshop_edit()
        with t_real:
            if profile:
                workshop_real(profile)
        save_bar(ws, profile)


def read_columns() -> dict:
    return {"amount": st.column_config.NumberColumn("Amount", format="%,.2f"),
            "balance": st.column_config.NumberColumn("Balance after", format="%,.2f"),
            "direction": "Type", "date": "Date", "time": "Time", "merchant": "Merchant", "mode": "Mode",
            "account": "Account", "reference": "Reference", "problem": "Problem"}


def workshop_edit() -> None:
    from expense_agg.profile_builder import check_profile, load_profile_yaml, preview_profile, split_samples

    st.text_area("Sample alerts (a line with --- between them)", height=180, key="ws_samples")
    st.text_area("Parser (YAML)", height=420, key="ws_yaml",
                 help="See docs/bank-profiles.md for every key. Changes count only after Test again.")
    if not st.button("Test again", type="primary"):
        return
    ws = st.session_state["ws"]
    samples = split_samples(st.session_state["ws_samples"])
    text = st.session_state["ws_yaml"]
    profile, error = load_profile_yaml(text)
    ws.update(samples=samples, profile_yaml=text)
    ws.pop("real", None)
    if profile:
        ws["problems"] = check_profile(profile, samples, sender=ws_sender_key(ws))
        ws.update(passed=not ws["problems"], preview=preview_profile(profile, samples), id=profile.id)
    else:
        ws.update(passed=False, problems=[error], preview=[])
    st.rerun()


def ws_sender_key(ws: dict) -> str | None:
    """The sender as a real message carries it ('sms:8558', or the email address)."""
    if not ws.get("sender"):
        return None
    return f"sms:{ws['sender'].strip().lower()}" if ws["channel"] == "sms" else ws["sender"].strip()


def workshop_real(profile) -> None:
    """Run the parser on real messages from its sender; nothing is saved."""
    from expense_agg.profile_builder import try_on_messages

    ws = st.session_state["ws"]
    st.caption("Runs the parser, as last tested, on your real messages from this sender, like an import "
               "would. Nothing is saved.")
    if ws["channel"] == "sms":
        from expense_agg.importers import detect_message_columns, message_senders, sender_messages
        up = st.file_uploader("Your SMS export (CSV or Excel)", type=["csv", "xlsx", "xls"], key="ws_sms_file")
        if not up:
            return
        df = pd.read_excel(up) if up.name.lower().endswith(("xlsx", "xls")) else pd.read_csv(up)
        cols = detect_message_columns(list(df.columns))
        if not cols or not cols.get("sender"):
            st.error("This file has no sender and message columns (e.g. Contact and Content).")
            return
        senders = message_senders(df, cols, CFG.currency)["contact"].tolist()
        lower = [s.lower() for s in senders]
        default = lower.index(ws["sender"].lower()) if ws["sender"].lower() in lower else None
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        contact = c1.selectbox("Sender in the file", senders, index=default, placeholder="Choose the sender")
        if c2.button("Run test", type="primary", disabled=not contact):
            messages, skipped = sender_messages(df, cols, contact, CFG.currency)
            ws["real"] = {**try_on_messages(profile, messages), "pre_skipped": skipped,
                          "source": f"{contact} in {up.name}"}
    else:
        c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
        days = c1.number_input("Days back", 1, MAX_LOOKBACK_DAYS, 90)
        limit = c2.number_input("At most", 10, 1000, 200, step=50)
        if c3.button("Run on my inbox", type="primary", disabled=not ws["sender"]):
            from datetime import timedelta
            from expense_agg.email_client import fetch_messages
            ecfg = CFG.email.model_copy(update={"senders": [ws["sender"]], "max_per_run": int(limit)})
            try:
                with st.spinner(f"Reading emails from {ws['sender']} (read-only)..."):
                    mails = list(fetch_messages(ecfg, date.today() - timedelta(days=int(days))))
            except Exception as exc:
                st.error(f"Could not read the mailbox: {exc}. Check Settings -> Email.")
                return
            ws["real"] = {**try_on_messages(profile, [(m.sender, m.text) for m in mails]), "pre_skipped": {},
                          "source": f"{len(mails)} email(s) from {ws['sender']} in the last {days} days"}
        if not CFG.email.enabled:
            st.caption("Email isn't set up yet: fill in Settings -> Email first.")
    real_results(ws.get("real"))


def real_results(real: dict | None) -> None:
    from expense_agg.importers import SKIP_LABELS

    if not real:
        return
    counts = real["counts"]
    total = sum(counts.values())
    st.markdown(f"**{total} message(s)** from {real['source']}")
    with st.container(horizontal=True):
        for key, label in RESULT_LABELS.items():
            st.metric(label, counts[key], border=True)
        st.metric("Time per message", f"{real['ms_per_message']:.1f} ms", border=True)
    if real["pre_skipped"]:
        st.caption("Also skipped before any parser, as an import does: " + ", ".join(
            f"{n} {SKIP_LABELS.get(k, k)}" for k, n in real["pre_skipped"].items()))
    st.caption("For comparison, the local model takes about 30-60 s per message on this computer.")
    if not total:
        return
    rows = pd.DataFrame(real["rows"])
    shown = st.segmented_control("Show", list(RESULT_LABELS), format_func=RESULT_LABELS.get, required=True,
                                 default="failed" if counts["failed"] else "read", key="ws_real_filter")
    view = rows[rows["result"] == shown]
    if view.empty:
        st.caption("None.")
        return
    view = view[["amount", "direction", "date", "merchant", "balance", "time", "mode", "account", "reference",
                 "message"] if shown == "read" else ["why", "message"]]
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        **read_columns(), "why": "Why", "message": st.column_config.TextColumn("Message", width="large")})
    if shown in ("failed", "not recognised"):
        st.caption("In an import these go to the local model instead (slow). To have the parser read them, "
                   "paste one or two into the samples under Edit, adjust the parser, and Test again.")


def save_bar(ws: dict, profile) -> None:
    builtin = ws["id"] not in user_profile_ids() and any(p.id == ws["id"] for p in P.profiles)
    exists = ws["id"] in user_profile_ids()
    if builtin:
        st.caption("This is a built-in parser: saving keeps your copy, which is used instead of the built-in one.")
    replace = st.checkbox(f"Replace my saved parser '{ws['id']}'") if exists else True
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("Save parser", type="primary", disabled=not (profile and replace)):
        path = P.save_profile(ws["profile_yaml"], ws["channel"], ws["sender"])
        st.session_state.pop("ws")
        note = " Its sender is in Settings -> Email." if ws["channel"] == "email" else \
            " Import its SMS on the Import page."
        st.session_state["account_saved"] = f"Saved {path}.{note}"
        reset_pipeline()
        st.rerun()
    if c2.button("Close" if not ws.get("drafted") else "Discard"):
        st.session_state.pop("ws")
        st.rerun()


def rules_section() -> None:
    """The user's own category rules: 'alert contains X -> category Y'."""
    from expense_agg.categorize import apply_user_rules, check_rule, describe_rule

    st.subheader("Your rules")
    st.caption("Rules decide a category from the text of the alert, before anything the app learned. Use them "
               "when one merchant means different things, e.g. *1BILL INVOICES* for school fees and for "
               "electricity: a rule on the school's consumer number or name sends only those to Education.")
    if note := st.session_state.pop("rules_note", None):
        st.success(note)
    rules = P.store.list_rules()
    for rule in rules:
        c1, c2 = st.columns([6, 1], vertical_alignment="center")
        c1.markdown(f"- {describe_rule(rule)}")
        if c2.button("Delete", key=f"del_rule_{rule['id']}"):
            P.store.delete_rule(rule["id"])
            st.session_state["rules_note"] = "Rule deleted. Transactions it filed keep their category."
            st.rerun()
    with st.form("add_rule", clear_on_submit=True):
        c1, c2, c3 = st.columns([3, 1, 2])
        contains = c1.text_input("When the alert contains", placeholder="e.g. 1BILL, 10045",
                                 help="Words or numbers from the alert, separated by commas: ALL must appear "
                                      "(capitals don't matter). Example: '1BILL, 10045' matches 1BILL payments "
                                      "whose consumer number contains 10045.")
        direction = c2.selectbox("Money", ["any", "debit", "credit"],
                                 format_func={"any": "in or out", "debit": "out", "credit": "in"}.get)
        category = c3.selectbox("Category", P.store.category_names())
        is_regex = st.checkbox("Advanced: the text is a regular expression")
        if st.form_submit_button("Add rule", type="primary"):
            if problem := check_rule(contains, is_regex):
                st.error(problem)
            else:
                P.store.add_rule(contains, category, None if direction == "any" else direction, is_regex)
                st.session_state["rules_note"] = "Rule added. New alerts follow it from now on."
                st.rerun()
    changes = apply_user_rules(P.store)
    if not changes:
        if rules:
            st.caption("Your stored transactions already follow your rules.")
        return
    st.write(f"**{len(changes)} stored transaction(s) match your rules but have another category.** "
             "Untick any you want to keep as they are.")
    view = pd.DataFrame(changes)
    view.insert(0, "change", True)
    edited = st.data_editor(
        view, hide_index=True, width="stretch", key="rule_changes",
        disabled=[c for c in view.columns if c != "change"],
        column_config={"id": None, "change": st.column_config.CheckboxColumn("Change"),
                       "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                       "amount": st.column_config.NumberColumn(f"Amount ({CUR})", format="%,.2f"),
                       "direction": "Type", "merchant": "Merchant", "from": "Now", "to": "Will be",
                       "set_by": "Set by", "why": "Rule"})
    ids = edited.loc[edited["change"], "id"].tolist()
    if st.button(f"Apply rules to {len(ids)} transaction(s)", disabled=not ids):
        apply_user_rules(P.store, apply_ids=ids)
        st.session_state["rules_note"] = f"Re-filed {len(ids)} transaction(s) by your rules."
        st.session_state.pop("rule_changes", None)
        st.rerun()
    st.caption("Only text the app kept can be matched. Email transactions imported before this update kept just "
               "the merchant and mode: run Settings -> Email -> Re-import all bank emails once so rules can see "
               "the full alert (e.g. a consumer number).")


def own_accounts_section(cfg) -> None:
    """Names of the user's own accounts: transfers between them are not spending."""
    from expense_agg.categorize import recheck_transfers

    st.subheader("Your own accounts")
    st.caption("Money sent to or received from these names is filed as **Transfers** and left out of spending "
               "and income. Any other transfer (IBFT, RAAST, Funds Transfer) to a person counts as spending. "
               "One per line, as the name appears in bank messages, e.g. `M.ALI`. Dots and spaces don't "
               "matter, and a single word matches any name containing it.")
    text = st.text_area("Names of your own accounts and wallets", "\n".join(cfg.own_accounts), height=120,
                        key="own_accounts_text")
    if st.button("Save own accounts", type="primary"):
        cfg.own_accounts = [line.strip() for line in text.splitlines() if line.strip()]
        save_config(cfg)
        reset_pipeline()
        st.rerun()
    if done := st.session_state.pop("own_refiled", None):
        st.success(f"Re-filed {done} transaction(s).")
    changes = recheck_transfers(P.store, cfg.own_accounts)
    if not changes:
        st.caption("Your stored transactions already follow this list.")
        return
    st.write(f"**{len(changes)} stored transaction(s) would be re-filed** to follow this list. "
             "Only automatic choices are changed; categories you picked yourself are kept.")
    view = pd.DataFrame(changes).drop(columns=["id"])
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
        "direction": "Type", "merchant": "Merchant", "mode": "Paid with",
        "amount": st.column_config.NumberColumn(f"Amount ({CUR})", format="%,.2f"),
        "from": "Now", "to": "Will be", "why": "Why"})
    if st.button(f"Re-file {len(changes)} transaction(s)"):
        st.session_state["own_refiled"] = len(recheck_transfers(P.store, cfg.own_accounts, apply=True))
        st.rerun()


def wrong_dates_section() -> None:
    """Transactions whose date is not the one written in their alert (a model's guess)."""
    from expense_agg.dates import fix_dates, wrong_dates

    st.subheader("Dates that don't match their message")
    if done := st.session_state.pop("dates_fixed", None):
        st.success(f"Fixed the date of {done} transaction(s).")
    rows = wrong_dates(P.store)
    if not rows:
        st.caption("None found: every transaction's date is the one written in its message. Import an SMS file "
                   "again to also check older rows against the day each SMS arrived (nothing is added twice).")
        return
    st.write(f"**{len(rows)}** transaction(s) have a date that isn't written in their message, usually because "
             "the local model guessed (often the day you imported), or its day and month were swapped. **Use** is "
             "the date in the message. A date like 12/09/2026 is matched to when the SMS arrived, else read "
             "day-first (12 Sep); the other reading is shown, and you can change **Use**. "
             "Untick any row to keep its date.")
    table = pd.DataFrame(rows)
    table.insert(0, "change", True)
    picked = st.data_editor(
        table[["change", "stored", "fix", "other", "time", "amount", "direction", "merchant", "bank", "message",
               "id"]],
        hide_index=True, width="stretch", key="dates_editor",
        disabled=["stored", "other", "time", "amount", "direction", "merchant", "bank", "message", "id"],
        column_config={
            "change": st.column_config.CheckboxColumn("Fix"),
            "stored": st.column_config.DateColumn("Stored date", format="DD MMM YYYY"),
            "fix": st.column_config.DateColumn("Use", format="DD MMM YYYY", required=True),
            "other": "Other reading", "time": "Time",
            "amount": st.column_config.NumberColumn(f"Amount ({CUR})", format="%,.2f"),
            "direction": "Type", "merchant": "Merchant", "bank": "Bank / wallet",
            "message": st.column_config.TextColumn("Message", width="large"), "id": None})
    chosen = picked[picked["change"]]
    if st.button(f"Fix {len(chosen)} date(s)", type="primary", disabled=chosen.empty):
        n = fix_dates(P.store, {r["id"]: pd.Timestamp(r["fix"]).date() for _, r in chosen.iterrows()})
        st.session_state["dates_fixed"] = n
        st.session_state.pop("dates_editor", None)
        st.rerun()


def duplicates_section() -> None:
    """SMS copies of transactions already stored from email (e.g. imported before
    the duplicate check knew about misread directions)."""
    st.subheader("Duplicates between email and SMS")
    if removed := st.session_state.pop("dups_removed", None):
        st.success(f"Removed {removed} duplicate SMS transaction(s). Importing the SMS file again will not "
                   "bring them back.")
    dups = P.store.cross_channel_duplicates()
    if not dups:
        st.caption("None found: every SMS transaction is different from your email ones.")
        return
    st.write(f"**{len(dups)}** SMS transaction(s) repeat one already stored from email: same day, amount and "
             "minute. The email copy is kept; untick any SMS row you want to keep.")
    table = pd.DataFrame(dups)
    table.insert(0, "remove", True)
    picked = st.data_editor(
        table[["remove", "txn_date", "txn_time", "amount", "direction", "merchant", "email_direction",
               "email_merchant", "id"]],
        hide_index=True, width="stretch", key="dup_editor",
        disabled=["txn_date", "txn_time", "amount", "direction", "merchant", "email_direction",
                  "email_merchant", "id"],
        column_config={"remove": st.column_config.CheckboxColumn("Remove SMS copy"),
                       "txn_date": "Date", "txn_time": "Time",
                       "amount": st.column_config.NumberColumn(f"Amount ({CUR})", format="%,.2f"),
                       "direction": "SMS read as", "merchant": "SMS merchant",
                       "email_direction": "Email says", "email_merchant": "Email merchant", "id": None})
    ids = list(picked.loc[picked["remove"], "id"])
    if st.button(f"Remove {len(ids)} SMS copies", type="primary", disabled=not ids):
        n = P.store.delete_transactions(ids)
        st.session_state["dups_removed"] = n
        st.rerun()


PAGES = {
    "overview": st.Page(overview, title="Overview", icon=":material/dashboard:", default=True),
    "transactions": st.Page(transactions, title="Transactions", icon=":material/receipt_long:"),
    "review": st.Page(review, title="Review", icon=":material/rule:"),
    "add": st.Page(add, title="Add", icon=":material/add_circle:"),
    "import": st.Page(import_page, title="Import", icon=":material/upload_file:", url_path="import"),
    "ask": st.Page(ask_page, title="Ask", icon=":material/chat:", url_path="ask"),
    "settings": st.Page(settings, title="Settings", icon=":material/settings:"),
}

@st.fragment(run_every=3)
def sidebar_job() -> None:
    """The running job's progress, on every page (refreshes itself)."""
    job = JOBS.job
    if job and job.running:
        st.caption(f":material/sync: {job.title}: {job.done}/{job.total or '?'}")
    elif job and st.session_state.get("job_seen_running") == id(job):
        st.session_state.pop("job_seen_running")
        st.rerun()   # it just finished: refresh the page (new rows, buttons enabled again)
    if job and job.running:
        st.session_state["job_seen_running"] = id(job)


with st.sidebar:
    n = len(P.pending_reviews())
    st.caption(f"Model: {CFG.llm.model} - {'email on' if CFG.email.enabled else 'email off'}"
               + (f" - **{n} to review**" if n else ""))
    sidebar_job()
    st.caption(f"Data: `{app_home()}`")

st.navigation(list(PAGES.values())).run()
