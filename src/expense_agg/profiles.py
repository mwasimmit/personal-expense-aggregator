"""Bank profiles: fast, exact, LLM-free parsing for known banks.

A profile is a small YAML file (see ``bank_profiles/meezan.yaml``) that says
how to recognise a bank's alert email and where each field is. Built-in
profiles ship with the package; users can add their own in
``<app home>/profiles/`` - or let the profile builder agent draft one.
"""

from __future__ import annotations

import re
from datetime import datetime
from importlib import resources
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .config import user_profiles_dir
from .models import strip_long_numbers

# Words that say which way the money moved. Used to check the LLM's direction:
# "PKR 202,000 sent from your A/C to H.OWNER" is a payment, whatever the model says.
DEBIT_WORDS = re.compile(r"\b(?:sent|paid|debited|deducted|withdrawn|withdrawal|spent|charged|purchase[d]?"
                         r"|transferred to|payment of|used for)\b", re.IGNORECASE)
CREDIT_WORDS = re.compile(r"\b(?:received|credited|deposited|refund(?:ed)?|reversed|reversal)\b", re.IGNORECASE)
# Wordings without any of those words, tried after them.
#   "Your transaction of PKR 1700.00 with SOME SHOP was successful", "Your payment against ...",
#   "INWARD CLEARING VIA CHEQUE" (a cheque you wrote was cashed)
DEBIT_PHRASES = re.compile(r"\btransaction of\s+(?:[A-Z]{2,3}\.?\s*)?\d[\d,]*(?:\.\d+)?\s+(?:with|at|to)\b"
                           r"|\byour payment\b|\binward clearing\b|\btransaction debit\b"
                           r"|\bcard\b[^\n]{0,20}?\bused\b", re.IGNORECASE)
#   "JazzCash has added Rs 50.00 in your Mobile Account", "TRANSACTION CREDIT of PKR ..."
CREDIT_PHRASES = re.compile(r"\badded\b[^\n]{0,40}?\b(?:to|in|into) your\b|\btransaction credit\b", re.IGNORECASE)
_AMOUNT_IN_TEXT = re.compile(r"(?:PKR|Rs\.?|USD|EUR|GBP|AED|SAR|INR)\s?\d[\d,]*(?:\.\d+)?", re.IGNORECASE)


def direction_from_words(text: str) -> str | None:
    """'debit' / 'credit' from the sentence holding the first amount (else the
    whole text); the earliest direction word wins, then a known phrase. None when
    the text doesn't say."""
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
    if DEBIT_PHRASES.search(text):
        return "debit"
    if CREDIT_PHRASES.search(text):
        return "credit"
    return None


KEY_VALUE_LINE = re.compile(r"^\s*(?P<key>[A-Za-z][A-Za-z #/.()-]{1,40}?)\s*:\s*(?P<value>.*?)\s*$", re.MULTILINE)


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


class ParseError(ValueError):
    """The email looked like this bank's alert but a required field was missing."""


class MatchRules(BaseModel):
    senders: list[str] = Field(default_factory=list)
    body_regex: list[str] = Field(default_factory=list)


class ModeLabel(BaseModel):
    pattern: str
    label: str
    use_as_merchant: bool = False


class BankProfile(BaseModel):
    id: str
    name: str
    country: str | None = None
    currency: str = "PKR"
    match: MatchRules = Field(default_factory=MatchRules)
    ignore_regex: list[str] = Field(default_factory=list)
    amount_regex: str
    account_regex: str | None = None
    direction_words: dict[str, list[str]]
    fields: dict[str, list[str]] = Field(default_factory=dict)
    # For one-line/SMS style alerts without "Key : Value" lines:
    date_regex: str | None = None       # group 0 is the date text
    time_regex: str | None = None       # group 0 is the time text
    merchant_regex: str | None = None   # named group "merchant"
    # Balance after the transaction ("Avl Bal Rs. 1,234.50"): named group "balance".
    # A "Key : Value" line can be used instead: fields: {balance: [Available Balance]}.
    balance_regex: str | None = None
    date_formats: list[str] = Field(default_factory=lambda: ["%d-%b-%Y"])
    # Many SMS alerts have no date: then the date (and time) the message arrived is used.
    date_from_arrival: bool = False
    time_formats: list[str] = Field(default_factory=lambda: ["%H:%M"])
    mode_labels: list[ModeLabel] = Field(default_factory=list)
    # When there is no "Mode" line: labels matched against the sentence that
    # holds the amount, e.g. "PKR 500 sent from your account" -> Funds Transfer.
    sentence_modes: list[ModeLabel] = Field(default_factory=list)

    # ---------------------------------------------------------------- match
    def matches(self, sender: str | None, text: str) -> bool:
        sender = (sender or "").lower()
        if sender and any(s.lower() in sender for s in self.match.senders):
            return True
        return any(re.search(p, text) for p in self.match.body_regex)

    def should_ignore(self, text: str) -> bool:
        return any(re.search(p, text) for p in self.ignore_regex)

    # ---------------------------------------------------------------- parse
    def parse(self, text: str) -> dict:
        """Return a dict of Transaction fields, or raise ParseError."""
        amount_m = re.search(self.amount_regex, text)
        if not amount_m:
            raise ParseError("amount not found")
        amount = float(amount_m.group("amount").replace(",", ""))
        currency = self.currency
        if "currency" in amount_m.groupdict() and amount_m.group("currency"):
            raw = amount_m.group("currency").upper().rstrip(".")
            currency = self.currency if raw in ("RS", "") else raw

        # The sentence with the amount says what happened ("PKR 500 sent from your
        # account"). Look there first, so words in a footer such as "if you have
        # received this message in error" cannot flip a payment into income.
        line_start = text.rfind("\n", 0, amount_m.start()) + 1
        line_end = text.find("\n", amount_m.end())
        sentence = text[line_start:line_end if line_end != -1 else len(text)]
        # A profile's own words first; then the generic wording, so a learned profile
        # that never saw "sent to ... from your AC" still reads it as a payment.
        direction = self._direction(sentence) or self._direction(text) or direction_from_words(text)
        if not direction:
            raise ParseError("could not tell debit from credit")

        pairs = self._key_values(text)
        out: dict = {
            "amount": amount,
            "currency": currency,
            "direction": direction,
            "bank": self.name,
        }
        if self.account_regex and (m := re.search(self.account_regex, text)):
            out["account"] = m.group("account")
        for target, keys in self.fields.items():
            for key in keys:
                value = pairs.get(key.lower())
                if value:
                    out[target] = value
                    break
        if "date" not in out and self.date_regex and (m := re.search(self.date_regex, text)):
            out["date"] = m.group(0)
        if "time" not in out and self.time_regex and (m := re.search(self.time_regex, text)):
            out["time"] = m.group(0)
        if "merchant" not in out and self.merchant_regex and (m := re.search(self.merchant_regex, text)):
            out["merchant"] = m.group("merchant").strip()
        balance = out.pop("balance", None)
        if balance is None and self.balance_regex and (m := re.search(self.balance_regex, text)):
            balance = m.group("balance")
        if balance is not None and (num := _NUMBER.search(str(balance))):
            out["balance_after"] = float(num.group(0).replace(",", ""))

        if "date" in out:
            out["txn_date"] = self._parse_dt(out.pop("date"), self.date_formats).date().isoformat()
        elif not self.date_from_arrival:
            raise ParseError("transaction date not found")
        if "time" in out:
            try:
                out["txn_time"] = self._parse_dt(out.pop("time"), self.time_formats).time().strftime("%H:%M")
            except ParseError:
                out.pop("time", None)

        raw_mode = out.get("mode")
        if not raw_mode:
            for rule in self.sentence_modes:
                if re.search(rule.pattern, sentence):
                    out["mode"] = rule.label
                    break
        if raw_mode:
            for rule in self.mode_labels:
                if re.search(rule.pattern, raw_mode):
                    out["mode"] = rule.label
                    if rule.use_as_merchant and not out.get("merchant"):
                        out["merchant"] = strip_long_numbers(raw_mode)
                    break
        if "merchant" in out:
            out["merchant"] = strip_long_numbers(out["merchant"])
        return out

    def _direction(self, text: str) -> str | None:
        lowered = text.lower()
        best: tuple[int, str] | None = None
        for direction, words in self.direction_words.items():
            for word in words:
                m = re.search(rf"\b{re.escape(word.lower())}\b", lowered)
                if m and (best is None or m.start() < best[0]):
                    best = (m.start(), direction)
        return best[1] if best else None

    @staticmethod
    def _key_values(text: str) -> dict[str, str]:
        pairs: dict[str, str] = {}
        for m in KEY_VALUE_LINE.finditer(text):
            key = m.group("key").strip().lower()
            value = m.group("value").strip().lstrip(":").strip()  # "Title: : Z.KHAN"
            if re.fullmatch(r"[\W_]*", value):  # "Narration : ." means empty
                continue
            pairs.setdefault(key, value)
        return pairs

    @staticmethod
    def _parse_dt(value: str, formats: list[str]) -> datetime:
        for fmt in formats:
            try:
                return datetime.strptime(value.strip(), fmt)
            except ValueError:
                continue
        raise ParseError(f"'{value}' does not match any of {formats}")


# ------------------------------------------------------------------ loading
def _load_file(path: Path | str, text: str) -> BankProfile:
    data = yaml.safe_load(text)
    try:
        return BankProfile.model_validate(data)
    except Exception as exc:  # pragma: no cover - surfaced to the user
        raise ValueError(f"Invalid bank profile {path}: {exc}") from exc


def load_profiles(extra_dir: Path | None = None) -> list[BankProfile]:
    """Built-in profiles plus the user's own (user profiles win on equal id)."""
    found: dict[str, BankProfile] = {}
    pkg_dir = resources.files("expense_agg").joinpath("bank_profiles")
    for entry in sorted(pkg_dir.iterdir(), key=lambda p: p.name):
        if entry.name.endswith((".yaml", ".yml")):
            prof = _load_file(entry.name, entry.read_text(encoding="utf-8"))
            found[prof.id] = prof
    user_dir = extra_dir or user_profiles_dir()
    for path in sorted(Path(user_dir).glob("*.y*ml")):
        prof = _load_file(path, path.read_text(encoding="utf-8"))
        found[prof.id] = prof
    return list(found.values())


def find_profile(profiles: list[BankProfile], sender: str | None, text: str) -> BankProfile | None:
    for prof in profiles:
        if prof.matches(sender, text):
            return prof
    return None
