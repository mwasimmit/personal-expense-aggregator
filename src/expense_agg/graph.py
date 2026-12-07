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
from .db import Store
from .models import Transaction, merchant_key, sender_key
from .profiles import BankProfile, ParseError, find_profile


MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
DATE_IN_TEXT = re.compile(
    rf"\b\d{{4}}-\d{{1,2}}-\d{{1,2}}\b|\b\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}\b"
    rf"|\b\d{{1,2}}[-/ ]{MONTHS}\b|\b{MONTHS}[-/ ]\d{{1,2}}\b", re.IGNORECASE)
TIME_IN_TEXT = re.compile(r"\b\d{1,2}:\d{2}\b")

# Words that say which way the money moved. Used to check the LLM's direction:
# "PKR 202,000 sent from your A/C to K.AND" is a payment, whatever the model says.
DEBIT_WORDS = re.compile(r"\b(?:sent|paid|debited|deducted|withdrawn|withdrawal|spent|charged|purchase[d]?"
                         r"|transferred to|payment of|used for)\b", re.IGNORECASE)
CREDIT_WORDS = re.compile(r"\b(?:received|credited|deposited|refund(?:ed)?|reversed|reversal)\b", re.IGNORECASE)
_AMOUNT_IN_TEXT = re.compile(r"(?:PKR|Rs\.?|USD|EUR|GBP|AED|SAR|INR)\s?\d[\d,]*(?:\.\d+)?", re.IGNORECASE)


def direction_from_words(text: str) -> str | None:
    """'debit' / 'credit' from the sentence holding the first amount (else the
    whole text); the earliest direction word wins. None when there is none."""
    m = _AMOUNT_IN_TEXT.search(text)
    scopes = [text]
    if m:
        start = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start())) + 1
        ends = [i for i in (text.find(". ", m.end()), text.find("\n", m.end())) if i != -1]
        scopes.insert(0, text[start:min(ends) if ends else len(text)])
    for scope in scopes:
        d, c = DEBIT_WORDS.search(scope), CREDIT_WORDS.search(scope)
        if d or c:
            if d and (not c or d.start() < c.start()):
                return "debit"
            return "credit"
    return None


class PipelineState(TypedDict, total=False):
    # ---- input
    origin: Literal["email", "sms", "manual", "import"]
    source_id: str | None
    sender: str | None
    subject: str | None
    text: str | None          # email/SMS body as plain text
    received_at: str | None   # when the email/SMS arrived (ISO); fallback date/time
    manual: dict | None       # already-structured fields (manual form / CSV row)
    # ---- working data
    profile_id: str | None
    extracted: dict | None    # raw fields before validation
    parse_method: str | None  # regex | llm | manual
    force_review: bool        # set when an LLM answer failed a grounding check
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
        return {"extracted": fields, "parse_method": "regex", "trace": ["regex_parse: ok"]}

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

        # Grounding checks: never trust LLM output that is not in the source text.
        text = state.get("text") or ""
        notes, force_review = [], False
        # No date/time in the text at all (common in SMS)? Then a date from the model
        # is a guess (often "today"): drop it, so validate uses when the message arrived.
        if fields.get("txn_date") and not DATE_IN_TEXT.search(text):
            fields["txn_date"] = None
            notes.append("no date in text -> date the message arrived")
        if fields.get("txn_time") and not TIME_IN_TEXT.search(text):
            fields["txn_time"] = None
        # Direction: the wording beats the model ("sent from your A/C" is never income).
        worded = direction_from_words(text)
        if worded and fields.get("direction") != worded:
            notes.append(f"direction {fields.get('direction')} contradicts the wording -> {worded}")
            fields["direction"] = worded
            if worded == "debit" and fields.get("mode") == "Account Credit":
                fields["mode"] = None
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
                "parse_method": "llm", "force_review": force_review, "trace": trace}

    def validate(state: PipelineState) -> dict:
        fields = dict(state.get("manual") or state.get("extracted") or {})
        fields.setdefault("currency", cfg.currency)
        # Many SMS alerts carry no date ("Rs.500 paid at X"): use when it arrived.
        if received := state.get("received_at"):
            if not fields.get("txn_date"):
                fields["txn_date"] = received[:10]
                if not fields.get("txn_time") and len(received) >= 16:
                    fields["txn_time"] = received[11:16]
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
        if txn.get("category"):  # chosen by the user in the manual form
            guess = cat.Guess(txn["category"], 1.0, "user", "chosen by you")
        else:
            guess = cat.from_memory(txn, store.recall) or cat.from_rules(txn, categories)
            if guess is None:
                allowed = cat.allowed_categories(categories, txn["direction"])
                try:
                    r = llm.categorize(txn, allowed, store.memory_examples())
                    guess = cat.Guess(r["category"], r["confidence"], "llm", r.get("reason", ""))
                except Exception as exc:
                    guess = cat.fallback(txn, categories)
                    guess.reason = f"LLM unavailable ({type(exc).__name__})"
        txn.update(category=guess.category, category_confidence=round(guess.confidence, 2),
                   category_source=guess.source, category_reason=guess.reason)
        return {"transaction": txn,
                "trace": [f"categorize: {guess.category} via {guess.source} ({guess.confidence:.2f})"]}

    def human_review(state: PipelineState) -> dict:
        txn = state["transaction"]
        # The graph PAUSES here. The checkpointer saves the state; the dashboard
        # (or CLI) later resumes it with Command(resume={...}).
        decision = interrupt({
            "transaction": txn,
            "suggested_category": txn.get("category"),
            "reason": txn.get("category_reason"),
            "choices": [c["name"] for c in cat.allowed_categories(store.list_categories(), txn["direction"])],
        })
        if decision.get("discard"):
            return {"status": "discarded", "trace": ["human_review: discarded by user"]}
        txn = dict(txn)
        txn.update(category=decision["category"], category_source="user",
                   category_confidence=1.0, category_reason="confirmed by you")
        return {"transaction": txn, "trace": [f"human_review: {decision['category']}"]}

    def store_txn(state: PipelineState) -> dict:
        txn = Transaction.model_validate(state["transaction"])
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
        return END if state.get("status") == "discarded" else "store"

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
    g.add_conditional_edges("human_review", route_after_review, ["store", END])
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
