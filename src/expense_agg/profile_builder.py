"""Profile builder agent: teach the app a new bank from a few sample emails.

Two strategies, cheapest first:

1. **infer** (no LLM): when we already know what each sample contains - the
   fields the LLM extracted when it read those emails - plain Python finds
   *where* each known value sits in the text (the word before the amount is
   the currency token, the phrase shared by all samples is the signature, the
   date format is the one that reproduces the known date...). This is
   "learning from examples", and it is reliable even with a 3B model.
2. **draft** (LLM): otherwise, or if inference fails its tests, the LLM answers
   simple, checkable questions. Small models are bad at writing regex, so it
   never writes regex itself; Python does. Test failures are fed back to the
   LLM for another try - a generate -> test -> refine loop.

    START --examples known--> infer --> build_and_test --passed / out of tries--> END
    START --raw samples-----> draft --> build_and_test --failed--> draft (retry)
"""

from __future__ import annotations

import operator
import re
import time
from typing import Annotated, TypedDict

import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .profiles import BankProfile, ParseError

MAX_ATTEMPTS = 3


class ProfileDraft(BaseModel):
    bank_name: str = Field(description="Bank name, e.g. 'Meezan Bank'")
    currency: str = Field(description="ISO currency code, e.g. PKR")
    currency_tokens: list[str] = Field(description="How the currency is written before amounts, e.g. ['PKR', 'Rs.']")
    debit_words: list[str] = Field(description="Words in the text that mean money left the account, e.g. ['debited']")
    credit_words: list[str] = Field(description="Words that mean money came in, e.g. ['received', 'credited']")
    signature_phrase: str | None = Field(None, description="A short exact phrase (3-8 words) copied from the text that appears in EVERY sample, or null if there is none")
    date_key: str | None = Field(None, description="Label before the date if written as 'Label : value', else null")
    date_example: str | None = Field(None, description="The date exactly as written in the first sample that has one, or null if no sample shows a date")
    date_format: str | None = Field(None, description="Python strptime format of date_example, e.g. '%d-%b-%Y' for 26-Nov-2026, or null")
    time_key: str | None = Field(None, description="Label before the time if 'Label : value', else null")
    merchant_keys: list[str] = Field(default_factory=list, description="Labels whose value is the merchant/payee")
    merchant_after_word: str | None = Field(None, description="If there are no labels: the word right before the merchant name, e.g. 'at' (several: 'to|from')")
    mode_key: str | None = Field(None, description="Label for the channel/mode, if any")
    reference_key: str | None = Field(None, description="Label for transaction/reference ID, if any")


SYSTEM = """You help configure a parser for bank transaction alert emails.
Answer ONLY from the sample texts. Copy labels and words exactly as they appear
(same spelling, without the colon). Use null when something is not present."""


# "Avl Bal: Rs. 1,234.50", "New balance is PKR 500", "Available Balance Rs 2,000".
BALANCE_REGEX = (r"(?i)\b(?:(?:avl|avail|available|new|current|remaining|total)\.?\s+)?bal(?:ance)?\b\.?"
                 r"[\s:=]*(?:is\s+|of\s+)?[\s:=]*(?:(?:PKR|Rs)\.?\s*)?(?P<balance>\d[\d,]*(?:\.\d{1,2})?)")


def add_balance(profile: BankProfile, samples: list[str]) -> BankProfile:
    """Give the profile the generic balance pattern when the samples show a balance."""
    if profile.balance_regex or "balance" in profile.fields:
        return profile
    if any(re.search(BALANCE_REGEX, s) for s in samples):
        return profile.model_copy(update={"balance_regex": BALANCE_REGEX})
    return profile


def format_to_regex(fmt: str) -> str:
    """Turn a strptime format into a regex: '%d-%b-%Y' -> '\\d{1,2}-[A-Za-z]{3}-\\d{4}'."""
    table = {"%d": r"\d{1,2}", "%m": r"\d{1,2}", "%Y": r"\d{4}", "%y": r"\d{2}", "%b": r"[A-Za-z]{3}",
             "%B": r"[A-Za-z]+", "%H": r"\d{1,2}", "%I": r"\d{1,2}", "%M": r"\d{2}", "%S": r"\d{2}",
             "%p": r"[AaPp]\.?[Mm]\.?"}
    out, i = "", 0
    while i < len(fmt):
        piece = fmt[i:i + 2]
        if piece in table:
            out += table[piece]
            i += 2
        else:
            out += re.escape(fmt[i])
            i += 1
    return out


def draft_to_profile(d: ProfileDraft, sender: str | None = None) -> BankProfile:
    slug = re.sub(r"[^a-z0-9]+", "_", d.bank_name.lower()).strip("_") or "my_bank"
    tokens = "|".join(re.escape(t) for t in d.currency_tokens if t) or re.escape(d.currency)
    fields: dict[str, list[str]] = {}
    for target, keys in [("date", [d.date_key]), ("time", [d.time_key]), ("merchant", d.merchant_keys),
                         ("mode", [d.mode_key]), ("reference", [d.reference_key])]:
        keys = [k.strip().rstrip(":").strip() for k in keys if k]
        if keys:
            fields[target] = keys
    sms = bool(sender and sender.startswith("sms:"))
    return BankProfile(
        id=slug,
        name=d.bank_name,
        currency=d.currency.upper(),
        match={"senders": [sender] if sender else [],
               "body_regex": ["(?i)" + re.escape(d.signature_phrase.strip())] if d.signature_phrase else []},
        ignore_regex=[r"(?i)\bOTP\b", "(?i)one[- ]time password"],
        amount_regex=rf"(?i)(?P<currency>{tokens})\s*(?P<amount>[\d,]+(?:\.\d{{1,2}})?)",
        account_regex=r"(?i)(?:account|a/c|card)(?:\s+(?:no\.?|number|ending(?:\s+(?:in|with))?))?\s*(?P<account>[xX*]*\d{3,})",
        direction_words={"debit": [w.lower() for w in d.debit_words], "credit": [w.lower() for w in d.credit_words]},
        fields=fields,
        date_regex=format_to_regex(d.date_format) if d.date_format else None,
        date_from_arrival=sms,  # emails need a date in the text
        time_regex=r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp][Mm])?\b",
        merchant_regex=(rf"(?i)\b(?:{'|'.join(re.escape(w) for w in d.merchant_after_word.split('|') if w)})\s+"
                        r"(?P<merchant>[A-Z0-9][A-Za-z0-9&.'\- ]{2,40}?)"
                        r"(?=\s+(?:on|dated|from|to|in|via|at|ref|tid)\b|\s+\d|,|\.(?:\s|$)|$)"
                        if d.merchant_after_word and not d.merchant_keys else None),
        date_formats=list(dict.fromkeys([f for f in (d.date_format, "%d-%b-%Y", "%d/%m/%Y", "%Y-%m-%d") if f])),
        time_formats=["%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p"],
    )


def check_profile(profile: BankProfile, samples: list[str], expected: list[dict] | None = None,
                  sender: str | None = None) -> list[str]:
    """Run the profile on every sample; return human-readable problems (empty = all good)."""
    unread, wrong = check_profile_detail(profile, samples, expected, sender)
    return unread + wrong


def profile_verdict(profile: BankProfile, samples: list[str], expected: list[dict] | None = None,
                    sender: str | None = None) -> tuple[bool, list[str]]:
    """Good enough to suggest? Nothing may be read WRONG; a sample it can't read is fine
    (the local model reads that kind), as long as it reads at least half of them."""
    unread, wrong = check_profile_detail(profile, samples, expected, sender)
    read = len(samples) - len(unread)
    return (not wrong and read >= max(1, (len(samples) + 1) // 2)), unread + wrong


def check_profile_detail(profile: BankProfile, samples: list[str], expected: list[dict] | None = None,
                         sender: str | None = None) -> tuple[list[str], list[str]]:
    """(samples it can't read, samples it reads wrong) as human-readable problems.

    `expected` (optional) holds what the LLM extracted from each sample earlier.
    The regex result must agree with it on amount, direction and date - two
    independent methods agreeing is strong evidence the profile is right.
    `sender` (e.g. 'sms:8558') is matched like a real message's sender."""
    unread, problems = [], []
    for n, text in enumerate(samples, 1):
        if not profile.matches(sender, text):
            unread.append(f"sample {n}: not recognised - neither the sender nor the phrase matches")
            continue
        try:
            fields = profile.parse(text)
        except ParseError as exc:
            unread.append(f"sample {n}: {exc}")
            continue
        amt = fields["amount"]
        plain = text.replace(",", "")
        # "Rs. 260", "Rs 260.00", "Rs 1,200.5": any of these spellings is the parsed amount.
        if not any(re.search(rf"(?<![\d.]){re.escape(v)}(?![\d])", plain)
                   for v in {f"{amt:.2f}", f"{amt:.1f}", f"{amt:g}", str(int(amt)) if amt == int(amt) else ""} if v):
            problems.append(f"sample {n}: parsed amount {fields['amount']} does not appear in the text")
        if expected and n <= len(expected):
            exp = expected[n - 1]
            if exp.get("amount") is not None and abs(float(exp["amount"]) - fields["amount"]) > 0.01:
                problems.append(f"sample {n}: amount {fields['amount']} but expected {exp['amount']}")
            if exp.get("direction") and exp["direction"] != fields["direction"]:
                problems.append(f"sample {n}: direction {fields['direction']} but expected {exp['direction']} "
                                "- check debit_words / credit_words")
            if exp.get("txn_date") and exp["txn_date"] != fields.get("txn_date"):
                problems.append(f"sample {n}: date {fields.get('txn_date')} but expected {exp['txn_date']} "
                                "- check date_format")
    return unread, problems


# ------------------------------------------------- inference from examples
DEBIT_VOCAB = ["debited", "deducted", "withdrawn", "withdrawal", "used", "paid", "spent", "purchase",
               "purchased", "charged", "sent", "transferred"]
CREDIT_VOCAB = ["received", "credited", "deposited", "refund", "refunded", "reversed"]
DATE_FORMATS = ["%d-%b-%Y", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d.%m.%Y", "%Y-%m-%d", "%m/%d/%Y",
                "%d/%m/%y", "%d-%b-%y", "%b %d, %Y", "%d %B %Y"]


def _key_values(text: str) -> dict[str, str]:
    from .profiles import KEY_VALUE_LINE
    return {m.group("key").strip(): m.group("value").strip() for m in KEY_VALUE_LINE.finditer(text)}


def _key_for(samples: list[str], values: list[str | None]) -> str | None:
    """The 'Key :' label whose value equals the known value in every sample."""
    keys = None
    for text, value in zip(samples, values):
        if not value:
            return None
        found = {k for k, v in _key_values(text).items() if v.strip().lower() == str(value).strip().lower()}
        keys = found if keys is None else keys & found
    return sorted(keys)[0] if keys else None


def _common_phrase(samples: list[str]) -> str | None:
    """Longest run of 3-8 words (no digits) that appears in every sample."""
    words = samples[0].split()
    for n in range(8, 2, -1):
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i + n])
            if any(ch.isdigit() for ch in phrase):
                continue
            if all(phrase.lower() in " ".join(s.split()).lower() for s in samples):
                return phrase
    return None


def _amount_positions(text: str, amount: float) -> list[int]:
    variants = {f"{amount:,.2f}", f"{amount:.2f}", f"{amount:,.0f}", f"{amount:.0f}", f"{amount:,.1f}"}
    return [m.start() for v in variants for m in re.finditer(rf"(?<![\d,.]){re.escape(v)}(?![\d])", text)]


def infer_draft(samples: list[str], expected: list[dict], sender: str | None = None) -> ProfileDraft | None:
    """Build a ProfileDraft from samples whose correct fields are already known. No LLM."""
    if not samples or len(samples) != len(expected):
        return None
    sms = bool(sender and sender.startswith("sms:"))
    signature = _common_phrase(samples)
    if not signature and not sms:  # an SMS parser is recognised by its sender instead
        return None

    tokens: set[str] = set()
    for text, exp in zip(samples, expected):
        if exp.get("amount") is None:
            return None
        for pos in _amount_positions(text, float(exp["amount"]))[:1]:
            before = text[:pos].rstrip().split()
            if before and re.fullmatch(r"[A-Za-z]{2,4}\.?", before[-1]):
                tokens.add(before[-1])
    currency = (expected[0].get("currency") or "PKR").upper()
    if not tokens:
        tokens = {currency}

    def vocab_in_all(vocab, texts):
        return [w for w in vocab if texts and all(re.search(rf"\b{w}\b", t, re.I) for t in texts)]
    debit_texts = [t for t, e in zip(samples, expected) if e.get("direction") == "debit"]
    credit_texts = [t for t, e in zip(samples, expected) if e.get("direction") == "credit"]
    debit_words = vocab_in_all(DEBIT_VOCAB, debit_texts) or ["debited", "deducted", "withdrawn"]
    credit_words = vocab_in_all(CREDIT_VOCAB, credit_texts) or ["credited", "received", "deposited"]
    if set(debit_words) & set(credit_words):
        return None

    # The date format that reproduces every known date. SMS alerts often have no
    # date (the message's arrival is used): only samples with a date count there.
    dated = [(t, e) for t, e in zip(samples, expected) if e.get("txn_date")] if sms else list(zip(samples, expected))
    date_format = date_example = None
    for fmt in DATE_FORMATS if dated else []:
        pattern = format_to_regex(fmt)
        ok, first = True, None
        for text, exp in dated:
            hits = [m.group(0) for m in re.finditer(pattern, text)
                    if _parses_to(m.group(0), fmt, exp.get("txn_date"))]
            if not hits:
                ok = False
                break
            first = first or hits[0]
        if ok:
            date_format, date_example = fmt, first
            break
    if not date_format and not sms:
        return None

    merchants = [e.get("merchant") for e in expected]
    merchant_keys, after_word = [], None
    if all(merchants):
        if key := _key_for(samples, merchants):
            merchant_keys = [key]
        else:
            befores = set()
            for text, m in zip(samples, merchants):
                hit = re.search(rf"(\w+)\s+{re.escape(m)}", text)
                befores.add(hit.group(1).lower() if hit else None)
            # "sent to X" / "received from Y": a few different words are fine.
            if None not in befores and 1 <= len(befores) <= 3:
                after_word = "|".join(sorted(befores))

    name = (sender or "my bank").split(".")[0]
    return ProfileDraft(
        bank_name=name.upper() if len(name) <= 4 else name.title(),
        currency=currency, currency_tokens=sorted(tokens), debit_words=debit_words, credit_words=credit_words,
        signature_phrase=signature,
        date_key=_key_for(samples, [_raw_date(t, date_format) for t in samples]) if date_format and not sms else None,
        date_example=date_example, date_format=date_format,
        time_key=_key_for(samples, [e.get("txn_time") for e in expected]),
        merchant_keys=merchant_keys, merchant_after_word=after_word,
        mode_key=next((k for k in _key_values(samples[0]) if re.search(r"(?i)mode|channel", k)), None),
        reference_key=_key_for(samples, [e.get("reference") for e in expected]),
    )


def _parses_to(text: str, fmt: str, iso_date: str | None) -> bool:
    from datetime import datetime
    try:
        return iso_date is not None and datetime.strptime(text, fmt).date().isoformat() == iso_date
    except ValueError:
        return False


def _raw_date(text: str, fmt: str) -> str | None:
    m = re.search(format_to_regex(fmt), text)
    return m.group(0) if m else None


class BuilderState(TypedDict, total=False):
    samples: list[str]
    expected: list[dict] | None   # LLM extractions of the samples, for cross-checking
    sender: str | None            # sender domain, added to the profile's match rules
    draft: dict | None
    profile_yaml: str | None
    problems: list[str]
    attempts: int
    passed: bool
    log: Annotated[list[str], operator.add]


def build_profile_agent(model):
    structured = model.with_structured_output(ProfileDraft, method="json_schema") if model is not None else None

    def infer(state: BuilderState) -> dict:
        try:
            d = infer_draft(state["samples"], state.get("expected") or [], state.get("sender"))
        except Exception:
            d = None
        if d is None:
            return {"log": ["infer: not enough evidence -> ask the LLM"]}
        return {"draft": d.model_dump(), "log": ["infer: drafted from known fields (no LLM)"]}

    def draft(state: BuilderState) -> dict:
        if structured is None:
            if state.get("profile_yaml"):  # keep the no-model draft and its real problems
                return {"attempts": MAX_ATTEMPTS, "log": ["no model to improve the draft"]}
            raise RuntimeError("no model available for drafting")
        samples = "\n\n".join(f"--- sample {i} ---\n{s.strip()}" for i, s in enumerate(state["samples"], 1))
        prompt = f"Sample alert emails from one bank:\n\n{samples}"
        if state.get("problems"):
            prompt += ("\n\nYour previous answer produced these problems when tested:\n- "
                       + "\n- ".join(state["problems"])
                       + f"\nPrevious answer: {state.get('draft')}\nFix the answer.")
        result = structured.invoke([SystemMessage(SYSTEM), HumanMessage(prompt)])
        attempt = state.get("attempts", 0) + 1
        return {"draft": result.model_dump(), "attempts": attempt, "log": [f"attempt {attempt}: drafted"]}

    def build_and_test(state: BuilderState) -> dict:
        try:
            profile = draft_to_profile(ProfileDraft.model_validate(state["draft"]), state.get("sender"))
            profile = add_balance(profile, state["samples"])
            passed, problems = profile_verdict(profile, state["samples"], state.get("expected"),
                                               state.get("sender"))
        except Exception as exc:
            return {"problems": [f"invalid draft: {exc}"], "passed": False, "log": [f"build failed: {exc}"]}
        data = profile.model_dump(exclude_none=True)
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        return {"profile_yaml": text, "problems": problems, "passed": passed,
                "log": ["all samples parsed" if not problems else f"{len(problems)} problem(s)"]}

    def route(state: BuilderState) -> str:
        if state.get("passed") or state.get("attempts", 0) >= MAX_ATTEMPTS:
            return END
        return "draft"

    def route_start(state: BuilderState) -> str:
        return "infer" if state.get("expected") else "draft"

    def route_after_infer(state: BuilderState) -> str:
        return "build_and_test" if state.get("draft") else "draft"

    g = StateGraph(BuilderState)
    g.add_node("infer", infer)
    g.add_node("draft", draft)
    g.add_node("build_and_test", build_and_test)
    g.add_conditional_edges(START, route_start, ["infer", "draft"])
    g.add_conditional_edges("infer", route_after_infer, ["build_and_test", "draft"])
    g.add_edge("draft", "build_and_test")
    g.add_conditional_edges("build_and_test", route, ["draft", END])
    return g.compile()


# ------------------------------------------- "Add a bank or wallet" (UI/CLI)
CHANNELS = ("email", "sms")


def split_samples(text: str) -> list[str]:
    """Pasted alerts separated by a line of dashes ('---') -> list of samples."""
    parts = re.split(r"(?m)^\s*-{3,}\s*$", text or "")
    return [p.strip() for p in parts if p.strip()]


def profile_id_for(name: str, channel: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_") or "my_account"
    return f"{slug}_{channel}"


def finalize_profile(profile_yaml: str, name: str, channel: str, sender_key: str | None) -> BankProfile:
    """Give a drafted profile the user's name, a per-channel id and the sender to match."""
    data = yaml.safe_load(profile_yaml)
    data["id"] = profile_id_for(name, channel)
    data["name"] = name.strip()
    match = data.setdefault("match", {})
    match["senders"] = [sender_key] if sender_key else []
    return BankProfile.model_validate(data)


def profile_to_yaml(profile: BankProfile) -> str:
    return yaml.safe_dump(profile.model_dump(exclude_none=True), sort_keys=False, allow_unicode=True)


def preview_profile(profile: BankProfile, samples: list[str]) -> list[dict]:
    """What the profile reads from each sample, for the user to check."""
    rows = []
    for n, text in enumerate(samples, 1):
        row = {"sample": n, **read_fields(profile, text)}
        rows.append(row)
    return rows


# Most useful first: the browser pane is often narrow.
READ_COLUMNS = ["problem", "amount", "direction", "date", "merchant", "balance", "time", "mode", "account",
                "reference"]


def read_fields(profile: BankProfile, text: str) -> dict:
    """One row of what the profile reads from `text` (all READ_COLUMNS; 'problem' when it fails)."""
    row = dict.fromkeys(READ_COLUMNS)
    try:
        f = profile.parse(text)
    except ParseError as exc:
        row["problem"] = str(exc)
        return row
    row.update(amount=f["amount"], direction=f["direction"], date=f.get("txn_date"), time=f.get("txn_time"),
               merchant=f.get("merchant"), mode=f.get("mode"), account=f.get("account"),
               reference=f.get("reference"), balance=f.get("balance_after"))
    return row


# ------------------------------------------------------- parser workshop
def load_profile_yaml(text: str) -> tuple[BankProfile | None, str | None]:
    """(profile, None) when the YAML is a valid profile, else (None, what is wrong)."""
    try:
        data = yaml.safe_load(text or "")
    except yaml.YAMLError as exc:
        return None, f"The YAML can't be read: {exc}"
    if not isinstance(data, dict):
        return None, "The YAML must be a set of 'key: value' lines."
    try:
        profile = BankProfile.model_validate(data)
    except Exception as exc:
        return None, f"The profile is incomplete: {exc}"
    for name, pattern in _patterns(profile):
        try:
            re.compile(pattern)
        except re.error as exc:
            return None, f"The pattern for {name} is not a valid regular expression: {exc}"
    return profile, None


def _patterns(profile: BankProfile) -> list[tuple[str, str]]:
    found = [("amount", profile.amount_regex)]
    found += [("recognised by", p) for p in profile.match.body_regex]
    found += [("skipped when", p) for p in profile.ignore_regex]
    for name in ("account", "date", "time", "merchant", "balance"):
        if pattern := getattr(profile, f"{name}_regex"):
            found.append((name, pattern))
    found += [("mode", r.pattern) for r in profile.mode_labels + profile.sentence_modes]
    return found


def pattern_rows(profile: BankProfile) -> list[dict]:
    """How the profile finds each field, one row per field, in plain words plus the pattern."""
    def labels(target: str) -> str | None:
        keys = profile.fields.get(target)
        return f"the line labelled {' / '.join(repr(k) for k in keys)}" if keys else None

    rows = [{"field": "Recognised by",
             "how": "; ".join(filter(None, [
                 f"sender contains {', '.join(profile.match.senders)}" if profile.match.senders else None,
                 "or the text matches" if profile.match.senders and profile.match.body_regex else
                 ("text matches" if profile.match.body_regex else None)])) or "nothing (it never matches)",
             "pattern": "\n".join(profile.match.body_regex)},
            {"field": "Skipped (not a transaction)", "how": "text matches" if profile.ignore_regex else "never",
             "pattern": "\n".join(profile.ignore_regex)},
            {"field": "Amount", "how": "the first amount with its currency", "pattern": profile.amount_regex},
            {"field": "Money out / in",
             "how": f"out: {', '.join(profile.direction_words.get('debit', [])) or '-'}; "
                    f"in: {', '.join(profile.direction_words.get('credit', [])) or '-'}",
             "pattern": ""}]
    for name, regex, extra in [
            ("Date", profile.date_regex, f"formats {', '.join(profile.date_formats)}"),
            ("Time", profile.time_regex, None),
            ("Merchant", profile.merchant_regex, None),
            ("Account", profile.account_regex, None),
            ("Balance after", profile.balance_regex, None)]:
        target = {"Balance after": "balance"}.get(name, name.lower())
        how = labels(target) or ("text matches" if regex else "not read")
        if labels(target) and regex:
            how += ", else the pattern"
        rows.append({"field": name, "how": how + (f" ({extra})" if extra and how != "not read" else ""),
                     "pattern": regex or ""})
    for target in ("mode", "reference", "description"):
        if target == "mode" and (profile.mode_labels or profile.sentence_modes):
            rules = [f"{r.pattern} -> {r.label}" for r in profile.mode_labels + profile.sentence_modes]
            rows.append({"field": "Mode", "how": (labels("mode") or "the sentence with the amount")
                         + ", turned into a label", "pattern": "\n".join(rules)})
        else:
            rows.append({"field": target.title(), "how": labels(target) or "not read", "pattern": ""})
    return rows


def try_on_messages(profile: BankProfile, messages: list[tuple[str | None, str]]) -> dict:
    """Run the profile on real messages [(sender, text)], the way an import would.

    Returns {'counts': {...}, 'rows': [...], 'ms_per_message': float}. Each row has
    'result': read | failed | skipped | not recognised, plus what was read."""

    counts = {"read": 0, "failed": 0, "skipped": 0, "not recognised": 0}
    rows = []
    started = time.perf_counter()
    for sender, text in messages:
        row = {"result": None, "why": None, **dict.fromkeys(c for c in READ_COLUMNS if c != "problem"), "message": text}
        if not profile.matches(sender, text):
            row.update(result="not recognised", why="sender and text don't match this parser: the model would read it")
        elif profile.should_ignore(text):
            row.update(result="skipped", why="matches 'skipped when' (e.g. an OTP)")
        elif not re.search(profile.amount_regex, text):
            row.update(result="skipped", why="no amount: not a transaction")
        else:
            got = read_fields(profile, text)
            problem = got.pop("problem")
            row.update(got)
            row.update(result="failed" if problem else "read", why=problem)
        counts[row["result"]] += 1
        rows.append(row)
    took = time.perf_counter() - started
    return {"counts": counts, "rows": rows, "ms_per_message": took * 1000 / max(len(messages), 1)}


def starter_profile(name: str, sender_key: str | None) -> BankProfile:
    """A generic parser to start from in the workshop: any 'Rs/PKR amount', the usual
    direction words, the arrival date for SMS. Edit it to fit the sender's messages."""
    sms = bool(sender_key and sender_key.startswith("sms:"))
    return BankProfile(
        id=re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "my_account",
        name=name,
        match={"senders": [sender_key] if sender_key else []},
        ignore_regex=[r"(?i)\bOTP\b", "(?i)one[- ]time password"],
        amount_regex=r"(?i)(?P<currency>PKR|Rs\.?)\s*(?P<amount>[\d,]+(?:\.\d{1,2})?)",
        direction_words={"debit": ["sent", "paid", "purchased", "transferred", "deducted", "debited"],
                         "credit": ["received", "added", "credited", "deposited"]},
        date_regex=None if sms else format_to_regex("%d-%b-%Y"),
        date_from_arrival=sms,
        balance_regex=BALANCE_REGEX,
    )
