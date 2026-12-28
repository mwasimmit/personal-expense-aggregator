"""The LangGraph workflow that turns one raw item into one stored transaction.

    START --manual entry--------------------------------------------> validate
    START --email/text--> match_profile --known bank--> regex_parse --ok--> validate
                                        --unknown-----> llm_extract --ok--> validate
                          regex_parse --failed--> llm_extract
    validate --> dedupe --new--> categorize --confident--> store --> learn --> END
                                            --unsure-----> human_review (interrupt) --> store
    (not a transaction / invalid / duplicate / discarded all end the run early)

    See docs/architecture.md for the rendered diagram.

Every node is a plain function ``state -> partial state update``. Routing
decisions live in small ``route_*`` functions used by conditional edges, so
the whole flow can be read in :func:`build_graph`.
"""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from . import categorize as cat
from .config import AppConfig
from .dates import check_date, swapped_date
from .db import Store
from .models import Transaction, merchant_key, sender_key
from .profiles import BankProfile, ParseError, direction_from_words, find_profile


MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
DATE_IN_TEXT = re.compile(
    rf"\b\d{{4}}-\d{{1,2}}-\d{{1,2}}\b|\b\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}\b"
    rf"|\b\d{{1,2}}[-/ ]{MONTHS}\b|\b{MONTHS}[-/ ]\d{{1,2}}\b", re.IGNORECASE)
TIME_IN_TEXT = re.compile(r"\b\d{1,2}:\d{2}\b")

class PipelineState(TypedDict, total=False):
    # ---- input
    origin: Literal["email", "sms", "manual", "import"]
    source_id: str | None
    sender: str | None
    subject: str | None
    text: str | None          # email/SMS body as plain text
    received_at: str | None   # when the email/SMS arrived (ISO); fallback date/time
    source_name: str | None   # bank / wallet the sender is (e.g. JazzCash), for model-read messages
    manual: dict | None       # already-structured fields (manual form / CSV row)
    # ---- working data
    profile_id: str | None
    extracted: dict | None    # raw fields before validation
    parse_method: str | None  # regex | llm | manual
    force_review: bool        # set when an LLM answer failed a grounding check
    direction_unsure: bool    # the text doesn't say if money came in or went out: ask the user
    retry: bool               # the user asked to categorize a review item again (LLM back on)
    llm_failed: bool          # the last categorize step could not reach the LLM
    transaction: dict | None  # validated Transaction (JSON-safe)
    txn_id: str | None
    # ---- outcome
    status: str               # stored | duplicate | not_transaction | invalid | discarded | llm_error
    # Reducers: every node's list is appended, giving a readable trace.
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]


def build_graph(cfg: AppConfig, store: Store, llm, profiles: list[BankProfile], checkpointer=None):
    """Wire the nodes together. `llm` is an LLMBackend (or a fake in tests)."""
    by_id = {p.id: p for p in profiles}

    # ------------------------------------------------------------- nodes
    def match_profile(state: PipelineState) -> dict:
        prof = find_profile(profiles, state.get("sender"), state.get("text") or "")
        return {"profile_id": prof.id if prof else None,
                "trace": [f"match_profile: {prof.name if prof else 'no profile'}"]}

    def regex_parse(state: PipelineState) -> dict:
        prof = by_id[state["profile_id"]]
        text = state.get("text") or ""
        if prof.should_ignore(text):
            return {"status": "not_transaction", "trace": ["regex_parse: ignored (not a transaction)"]}
        if not re.search(prof.amount_regex, text):
            # A known bank's email with no money amount in it (login alert, biller
            # registration, newsletter) is not a transaction: skip it, no LLM call.
            return {"status": "not_transaction", "trace": ["regex_parse: no amount -> not a transaction"]}
        try:
            fields = prof.parse(text)
        except ParseError as exc:
            return {"errors": [f"regex_parse: {exc}"], "trace": ["regex_parse: failed -> LLM fallback"]}
        note = ""
        if swapped := swapped_date(fields.get("txn_date"), text, state.get("received_at")):
            note = f" (date {fields['txn_date']} read the wrong way round -> {swapped})"
            fields["txn_date"] = swapped.isoformat()
        return {"extracted": fields, "parse_method": "regex", "trace": ["regex_parse: ok" + note]}

    def llm_extract(state: PipelineState) -> dict:
        try:
            result = llm.extract(state.get("text") or "", cfg.currency)
        except Exception as exc:  # model down, timeout, bad JSON...
            # 'llm_error' (not 'invalid'): the email is retried on the next fetch.
            return {"status": "llm_error", "errors": [f"llm_extract: {type(exc).__name__}: {exc}"[:300]],
                    "trace": ["llm_extract: LLM unavailable -> will retry next run"]}
        if not result.is_transaction:
            return {"status": "not_transaction", "trace": ["llm_extract: not a transaction"]}
        fields = result.model_dump(exclude={"is_transaction"})
        # Small models sometimes write the word "null" instead of leaving a field empty.
        fields = {k: (None if isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a") else v)
                  for k, v in fields.items()}
        fields["txn_date"] = fields.pop("date")
        fields["txn_time"] = fields.pop("time")
        if prof := by_id.get(state.get("profile_id") or ""):
            fields["bank"] = prof.name
        elif state.get("source_name"):
            fields["bank"] = state["source_name"]

        # Grounding checks: never trust LLM output that is not in the source text.
        text = state.get("text") or ""
        notes, force_review = [], False
        # The model's date must be written in the text. A guess (often "today", for an
        # ambiguous 12/09/2026) is replaced by the text's date nearest to when the message
        # arrived; no date in the text at all -> validate uses when it arrived.
        checked, note = check_date(fields.get("txn_date"), text, state.get("received_at"))
        if note:
            notes.append(note)
        fields["txn_date"] = checked.isoformat() if checked else None
        if fields.get("txn_time") and not TIME_IN_TEXT.search(text):
            fields["txn_time"] = None
        # Direction: the wording beats the model ("sent from your A/C" is never income).
        worded = direction_from_words(text)
        if worded and fields.get("direction") != worded:
            notes.append(f"direction {fields.get('direction')} contradicts the wording -> {worded}")
            fields["direction"] = worded
            if worded == "debit" and fields.get("mode") == "Account Credit":
                fields["mode"] = None
        elif not worded:  # only the model's guess: a wrong one turns spending into income
            force_review = True
            notes.append("the text doesn't say money in or out -> needs review")
        cur = (fields.get("currency") or "").upper()
        if not cur or cur not in text.upper():
            fields["currency"] = prof.currency if prof else cfg.currency
            if cur:
                notes.append(f"currency {cur} not in text -> {fields['currency']}")
        if fields.get("amount") is not None:
            plain = text.replace(",", "")
            amt = float(fields["amount"])
            if not any(s in plain for s in {f"{amt:.2f}", f"{amt:.1f}", f"{amt:g}", str(int(amt))}):
                force_review = True
                notes.append(f"amount {amt} not found in text -> needs review")
        trace = ["llm_extract: ok" + (f" ({'; '.join(notes)})" if notes else "")]
        extracted = {k: v for k, v in fields.items() if v is not None}

        # Remember good LLM reads from an unknown sender: after a few of them the
        # profile builder agent drafts a regex profile, so future emails skip the LLM.
        key = sender_key(state.get("sender"))
        if key and not prof and not force_review:
            store.add_llm_sample(key, text, extracted)
            trace.append(f"llm_extract: saved as profile sample for '{key}'")
        return {"extracted": extracted,
                "parse_method": "llm", "force_review": force_review, "direction_unsure": not worded, "trace": trace}

    def validate(state: PipelineState) -> dict:
        fields = dict(state.get("manual") or state.get("extracted") or {})
        fields.setdefault("currency", cfg.currency)
        # Many SMS alerts carry no date ("Rs.500 paid at X"): use when it arrived.
        if received := state.get("received_at"):
            if not fields.get("txn_date"):
                fields["txn_date"] = received[:10]
                if not fields.get("txn_time") and len(received) >= 16:
                    fields["txn_time"] = received[11:16]
            if state.get("origin") == "sms":
                fields["received_at"] = received
        fields["origin"] = state.get("origin", "email")
        fields["source_id"] = state.get("source_id")
        try:
            txn = Transaction.model_validate(fields)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return {"status": "invalid", "errors": [f"validate: {problems}"], "trace": ["validate: invalid"]}
        update = {"transaction": txn.model_dump(mode="json"), "txn_id": txn.fingerprint(), "trace": ["validate: ok"]}
        if state.get("manual"):
            update["parse_method"] = "manual"
        return update

    def dedupe(state: PipelineState) -> dict:
        if store.exists(state["txn_id"]):
            return {"status": "duplicate", "trace": ["dedupe: already stored"]}
        txn = state["transaction"]
        # Banks often send the same transaction by email AND by SMS, worded
        # differently. Same day, amount, direction and minute from the other
        # channel is the same transaction.
        if txn["origin"] in ("email", "sms") and store.similar_exists(txn, other_origin=True):
            return {"status": "duplicate", "trace": ["dedupe: same transaction already stored from the other channel"]}
        return {"trace": ["dedupe: new"]}

    def categorize(state: PipelineState) -> dict:
        txn = dict(state["transaction"])
        categories = store.list_categories()
        if state.get("retry"):
            return recategorize(txn, categories, state.get("text"))
        if txn.get("category"):  # chosen by the user in the manual form
            guess = cat.Guess(txn["category"], 1.0, "user", "chosen by you")
        else:
            guess = cat.categorize_without_llm(txn, categories, cfg.own_accounts, store.recall,
                                               rules=store.list_rules(), text=state.get("text"))
            if guess is None:
                allowed = cat.llm_choices(categories, txn["direction"])
                try:
                    r = llm.categorize(txn, allowed, store.memory_examples())
                    guess = cat.Guess(r["category"], r["confidence"], "llm", r.get("reason", ""))
                except Exception as exc:
                    guess = cat.fallback(txn, categories)
                    guess.reason = f"LLM unavailable ({type(exc).__name__})"
        txn.update(category=guess.category, category_confidence=round(guess.confidence, 2),
                   category_source=guess.source, category_reason=guess.reason)
        return {"transaction": txn, "llm_failed": guess.reason.startswith("LLM unavailable"),
                "trace": [f"categorize: {guess.category} via {guess.source} ({guess.confidence:.2f})"]}

    def recategorize(txn: dict, categories: list[dict], text: str | None) -> dict:
        """A review item sent back by the user: your rules, memory and own accounts
        first (added since?), then straight to the LLM - not the keyword guess that
        sent it to review. If the LLM still fails, the old suggestion stays."""
        guess = (cat.from_user_rules(txn, categories, store.list_rules(), text)
                 or cat.from_memory(txn, store.recall)
                 or cat.from_own_accounts(txn, categories, cfg.own_accounts))
        failed = False
        if guess is None:
            try:
                r = llm.categorize(txn, cat.llm_choices(categories, txn["direction"]), store.memory_examples())
                guess = cat.Guess(r["category"], r["confidence"], "llm", r.get("reason", ""))
            except Exception as exc:
                failed = True
                txn["category_reason"] = f"LLM unavailable ({type(exc).__name__}); kept the earlier suggestion"
        if guess is not None:
            txn.update(category=guess.category, category_confidence=round(guess.confidence, 2),
                       category_source=guess.source, category_reason=guess.reason)
        return {"transaction": txn, "retry": False, "llm_failed": failed,
                "trace": [f"categorize (retry): {txn['category']} via {txn.get('category_source')}"
                          + (" - LLM failed" if failed else "")]}

    def human_review(state: PipelineState) -> dict:
        txn = state["transaction"]
        # The graph PAUSES here. The checkpointer saves the state; the dashboard
        # (or CLI) later resumes it with Command(resume={...}).
        decision = interrupt({
            "transaction": txn,
            "suggested_category": txn.get("category"),
            "reason": txn.get("category_reason"),
            "direction_unsure": bool(state.get("direction_unsure")),
            "choices": [c["name"] for c in cat.allowed_categories(store.list_categories(), txn["direction"])],
        })
        if decision.get("discard"):
            return {"status": "discarded", "trace": ["human_review: discarded by user"]}
        if decision.get("retry"):
            return {"retry": True, "trace": ["human_review: categorize again"]}
        txn = dict(txn)
        if decision.get("direction") in ("debit", "credit") and decision["direction"] != txn["direction"]:
            txn["direction"] = decision["direction"]
            if txn["direction"] == "debit" and txn.get("mode") == "Account Credit":
                txn["mode"] = None
        txn.update(category=decision["category"], category_source="user",
                   category_confidence=1.0, category_reason="confirmed by you")
        return {"transaction": txn, "trace": [f"human_review: {decision['category']}"]}

    def store_txn(state: PipelineState) -> dict:
        text = (state.get("text") or "").strip()[:20_000] or None
        txn = Transaction.model_validate({**state["transaction"], "source_text": text})
        txn_id = store.insert_transaction(txn)
        return {"txn_id": txn_id, "status": "stored", "trace": ["store: saved"]}

    def learn(state: PipelineState) -> dict:
        txn = state["transaction"]
        if txn.get("category_source") == "user":
            key = merchant_key(txn.get("merchant"), txn.get("mode"))
            store.remember(key, txn["category"])
            return {"trace": [f"learn: remembered '{key}' -> {txn['category']}"]}
        return {"trace": ["learn: nothing new"]}

    # ------------------------------------------------------------ routing
    def route_source(state: PipelineState) -> str:
        return "validate" if state.get("manual") else "match_profile"

    def route_after_match(state: PipelineState) -> str:
        return "regex_parse" if state.get("profile_id") else "llm_extract"

    def route_after_regex(state: PipelineState) -> str:
        if state.get("status") == "not_transaction":
            return END
        return "validate" if state.get("extracted") else "llm_extract"

    def route_after_llm(state: PipelineState) -> str:
        return "validate" if state.get("extracted") and not state.get("status") else END

    def route_after_validate(state: PipelineState) -> str:
        return "dedupe" if state.get("transaction") and state.get("status") != "invalid" else END

    def route_after_dedupe(state: PipelineState) -> str:
        return END if state.get("status") == "duplicate" else "categorize"

    def route_after_categorize(state: PipelineState) -> str:
        confident = state["transaction"]["category_confidence"] >= cfg.review_threshold
        return "store" if confident and not state.get("force_review") else "human_review"

    def route_after_review(state: PipelineState) -> str:
        if state.get("status") == "discarded":
            return END
        return "categorize" if state.get("retry") else "store"

    # -------------------------------------------------------------- graph
    g = StateGraph(PipelineState)
    for name, fn in [
        ("match_profile", match_profile), ("regex_parse", regex_parse), ("llm_extract", llm_extract),
        ("validate", validate), ("dedupe", dedupe), ("categorize", categorize),
        ("human_review", human_review), ("store", store_txn), ("learn", learn),
    ]:
        g.add_node(name, fn)

    g.add_conditional_edges(START, route_source, ["validate", "match_profile"])
    g.add_conditional_edges("match_profile", route_after_match, ["regex_parse", "llm_extract"])
    g.add_conditional_edges("regex_parse", route_after_regex, ["validate", "llm_extract", END])
    g.add_conditional_edges("llm_extract", route_after_llm, ["validate", END])
    g.add_conditional_edges("validate", route_after_validate, ["dedupe", END])
    g.add_conditional_edges("dedupe", route_after_dedupe, ["categorize", END])
    g.add_conditional_edges("categorize", route_after_categorize, ["store", "human_review"])
    g.add_conditional_edges("human_review", route_after_review, ["store", "categorize", END])
    g.add_edge("store", "learn")
    g.add_edge("learn", END)
    return g.compile(checkpointer=checkpointer)


def summarize_result(result: dict[str, Any]) -> str:
    status = result.get("status") or ("pending_review" if result.get("__interrupt__") else "unknown")
    txn = result.get("transaction") or {}
    if txn:
        return (f"{status}: {txn.get('txn_date')} {txn.get('direction')} {txn.get('currency')} "
                f"{txn.get('amount'):,.2f} {txn.get('merchant') or txn.get('mode') or ''} -> {txn.get('category')}")
    return status
