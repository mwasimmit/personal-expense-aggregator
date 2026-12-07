"""Import transactions from a CSV/Excel file (bank statement or your own sheet).

Each row goes through the same graph as manual entries (validate -> dedupe ->
categorize -> store), so imported data is cleaned and categorized the same
way as email data.
"""

from __future__ import annotations

import hashlib
import re
from typing import Callable

import pandas as pd

TARGET_FIELDS = ["txn_date", "txn_time", "amount", "debit_amount", "credit_amount", "direction",
                 "merchant", "description", "mode", "account", "category", "currency", "reference"]

TEMPLATE_COLUMNS = ["date", "time", "amount", "direction", "merchant", "mode", "account", "category", "notes"]


def template_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {"date": "2026-11-26", "time": "13:30", "amount": 850, "direction": "debit", "merchant": "Corner Cafe",
         "mode": "Cash", "account": "", "category": "Food & Dining", "notes": "lunch with team"},
        {"date": "2026-11-27", "time": "", "amount": 5000, "direction": "credit", "merchant": "Freelance client",
         "mode": "Funds Transfer", "account": "", "category": "", "notes": "leave category empty to auto-categorize"},
    ], columns=TEMPLATE_COLUMNS)


def guess_mapping(columns: list[str]) -> dict[str, str]:
    """Best-effort column mapping: target field -> file column."""
    lowered = {c.lower().strip(): c for c in columns}
    candidates = {
        "txn_date": ["date", "transaction date", "txn date", "value date", "posting date"],
        "txn_time": ["time", "transaction time"],
        "amount": ["amount", "amt"],
        "debit_amount": ["debit", "withdrawal", "withdrawals", "dr"],
        "credit_amount": ["credit", "deposit", "deposits", "cr"],
        "direction": ["direction", "type", "dr/cr"],
        "merchant": ["merchant", "payee", "beneficiary", "name"],
        "description": ["description", "narration", "details", "particulars", "notes", "remarks"],
        "mode": ["mode", "channel", "method"],
        "account": ["account", "account no", "card"],
        "category": ["category"],
        "currency": ["currency", "ccy"],
        "reference": ["reference", "ref", "transaction id", "cheque no"],
    }
    mapping = {}
    for field, names in candidates.items():
        for name in names:
            if name in lowered:
                mapping[field] = lowered[name]
                break
    return mapping


def _num(value) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).replace(",", "").strip()
    if not text or text in ("-", "nan"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def row_to_fields(row: pd.Series, mapping: dict[str, str], dayfirst: bool = True) -> dict:
    get = lambda f: row.get(mapping[f]) if f in mapping else None  # noqa: E731
    fields: dict = {}
    raw_date = get("txn_date")
    fields["txn_date"] = pd.to_datetime(raw_date, dayfirst=dayfirst).date().isoformat() if raw_date is not None else None
    if (t := get("txn_time")) is not None and str(t).strip() and str(t) != "nan":
        fields["txn_time"] = pd.to_datetime(str(t)).strftime("%H:%M")

    debit, credit, amount = _num(get("debit_amount")), _num(get("credit_amount")), _num(get("amount"))
    if debit:
        fields.update(amount=abs(debit), direction="debit")
    elif credit:
        fields.update(amount=abs(credit), direction="credit")
    elif amount is not None:
        direction = str(get("direction") or "").strip().lower()
        if direction in ("credit", "cr", "c", "in", "income"):
            fields["direction"] = "credit"
        elif direction in ("debit", "dr", "d", "out", "expense"):
            fields["direction"] = "debit"
        else:  # no usable direction column: treat as spending
            fields["direction"] = "debit"
        fields["amount"] = abs(amount)

    for f in ("merchant", "description", "mode", "account", "category", "currency", "reference"):
        v = get(f)
        if v is not None and str(v).strip() and str(v) != "nan":
            fields[f] = str(v).strip()
    if "notes" in row and str(row["notes"]).strip() not in ("", "nan"):
        fields["notes"] = str(row["notes"]).strip()
    return fields


def import_frame(pipeline, df: pd.DataFrame, mapping: dict[str, str], dayfirst: bool = True,
                 progress: Callable[[int, int], None] | None = None) -> dict[str, int]:
    counts: dict[str, int] = {}
    valid_categories = set(pipeline.store.category_names())
    for i, (_, row) in enumerate(df.iterrows()):
        try:
            fields = row_to_fields(row, mapping, dayfirst)
        except Exception:
            counts["invalid"] = counts.get("invalid", 0) + 1
            continue
        if fields.get("category") not in valid_categories:
            fields.pop("category", None)  # let the categorizer decide
        row_id = hashlib.sha256(row.to_json(date_format="iso").encode()).hexdigest()[:16]
        result = pipeline.add_manual(fields, origin="import", source_id=f"import:{row_id}")
        status = result.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
        if progress:
            progress(i + 1, len(df))
    return counts


# ------------------------------------------------------------ SMS / message exports
# An SMS backup (e.g. "SMS Backup & Restore", phone export tools) has one row per
# message: when it arrived, who sent it, and the full text. There are no amount or
# merchant columns: the text goes through the same agent as an email body
# (regex bank profile, else the local LLM).

_TEXT_COLS = ["content", "body", "message", "text", "sms", "msg", "message body"]
_SENDER_COLS = ["contact", "address", "from", "sender", "number", "phone", "contact name", "name"]
_DATE_COLS = ["datetime", "date time", "timestamp", "date", "received", "date sent", "time"]

# "PKR 1,650.00", "Rs.500", "Rs 1,200" or "1,650 PKR": cheap test run before the LLM,
# so personal chats never reach it.
_AMOUNT = r"(?:PKR|Rs\.?|USD|EUR|GBP|AED|SAR|INR|{cur})\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:PKR|Rs\b|{cur}\b)"


def detect_message_columns(columns: list[str]) -> dict[str, str] | None:
    """{'text': col, 'sender': col, 'datetime': col} if this looks like a message export, else None."""
    lowered = {c.lower().strip(): c for c in columns}

    def pick(names):
        return next((lowered[n] for n in names if n in lowered), None)

    text = pick(_TEXT_COLS)
    if not text or pick(["amount", "debit", "credit"]):
        return None
    return {"text": text, "sender": pick(_SENDER_COLS), "datetime": pick(_DATE_COLS)}


def mentions_amount(text: str, currency: str = "PKR") -> bool:
    return bool(re.search(_AMOUNT.format(cur=re.escape(currency)), text or "", re.IGNORECASE))


def _clean(value) -> str:
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value).strip()


def looks_like_person(contact: str) -> bool:
    """Phone numbers (+92 300 1234567) are usually people; banks use short codes
    (8079) or names (MEEZANBANK)."""
    digits = re.sub(r"\D", "", contact)
    return len(digits) >= 10


def message_senders(df: pd.DataFrame, cols: dict[str, str], currency: str = "PKR") -> pd.DataFrame:
    """One row per contact: how many messages, how many mention an amount, and
    whether it looks like a bank (suggested for import)."""
    sender_col = cols.get("sender")
    texts = df[cols["text"]].map(_clean)
    contacts = df[sender_col].map(_clean) if sender_col else pd.Series(["(unknown)"] * len(df), index=df.index)
    has_amount = texts.map(lambda t: mentions_amount(t, currency))
    out = (pd.DataFrame({"contact": contacts, "with_amount": has_amount})
           .groupby("contact").agg(messages=("with_amount", "size"), with_amount=("with_amount", "sum"))
           .reset_index().sort_values("with_amount", ascending=False))
    out["suggested"] = (out["with_amount"] >= 1) & ~out["contact"].map(looks_like_person)
    return out


def _received(value, dayfirst: bool) -> str | None:
    text = _clean(value)
    if not text:
        return None
    try:
        iso = bool(re.match(r"\d{4}-\d{2}-\d{2}", text))  # 2026-11-26 is never day-first
        return pd.to_datetime(text, dayfirst=dayfirst and not iso).strftime("%Y-%m-%dT%H:%M")
    except (ValueError, OverflowError):
        return None


def import_messages(pipeline, df: pd.DataFrame, cols: dict[str, str], contacts: set[str] | None = None,
                    dayfirst: bool = True, progress: Callable[[int, int, str], None] | None = None,
                    learn_every: int = 5, on_suggestion: Callable[[list[dict]], bool] | None = None
                    ) -> dict[str, int]:
    """Run each SMS through the agent. Returns status counts.

    * Only messages from `contacts` (all when None) that mention an amount are read.
    * Re-importing the same file is safe: each message has a stable id.
    * Every `learn_every` LLM reads, the agent tries to learn a regex profile for
      that sender. When one passes its tests, `on_suggestion(suggestions)` is
      called; if it returns False the import stops so the user can approve the
      profile first (the rest then runs on regex, far faster). The result then
      has a 'stopped_for_profile' count.
    """
    currency = pipeline.cfg.currency
    counts: dict[str, int] = {}
    rows = []
    for _, row in df.iterrows():
        text = _clean(row[cols["text"]])
        contact = _clean(row[cols["sender"]]) if cols.get("sender") else "(unknown)"
        if contacts is not None and contact not in contacts:
            continue
        if not mentions_amount(text, currency):
            counts["skipped_no_amount"] = counts.get("skipped_no_amount", 0) + 1
            continue
        rows.append((text, contact, row[cols["datetime"]] if cols.get("datetime") else None))

    llm_reads = 0
    for i, (text, contact, when) in enumerate(rows):
        received = _received(when, dayfirst)
        key = hashlib.sha256(f"{received}|{contact}|{text}".encode("utf-8")).hexdigest()[:16]
        result = pipeline.process_text(text, sender=f"sms:{contact.lower()}", source_id=f"sms:{key}",
                                       origin="sms", received_at=received)
        status = result.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
        if progress:
            progress(i + 1, len(rows), status)
        if result.get("parse_method") == "llm":
            llm_reads += 1
            if on_suggestion and llm_reads % learn_every == 0 and pipeline.check_llm()[0]:
                if progress:
                    progress(i + 1, len(rows), "learning a bank profile for this sender (can take a few minutes)")
                made = [m for m in pipeline.suggest_profiles(progress=lambda *_: None) if m["status"] == "pending"]
                if made and not on_suggestion(made):
                    counts["stopped_for_profile"] = len(rows) - i - 1
                    break
    return counts
