"""Dates written in an alert, and checking a date the local model gave against them.

A small model sometimes answers with today's date when an alert's date is
ambiguous ("12/09/2026": 12 Sep or 9 Dec?). Python reads every date in the
text, both ways round, and only accepts a date that is really written there.
"""

from __future__ import annotations

import re
from datetime import date, datetime

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_ISO = re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")
_NUMERIC = re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})\b")
_DAY_MON = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[-/ ]{_MON}[-/ ,]*(\d{{4}}|\d{{2}})?\b", re.IGNORECASE)
_MON_DAY = re.compile(rf"\b{_MON}[-/ ](\d{{1,2}})(?:st|nd|rd|th)?(?:,?[-/ ](\d{{4}}))?\b", re.IGNORECASE)


def _year(text: str | None, fallback: int) -> int:
    if not text:
        return fallback
    y = int(text)
    return y + 2000 if y < 100 else y


def _make(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def dates_in_text(text: str, around: date | None = None) -> list[date]:
    """Every date the text could mean. '12/09/2026' gives both 12 Sep and 9 Dec.
    A date without a year takes the year of `around` (default: today)."""
    year = (around or date.today()).year
    found: list[date | None] = []
    spans = []
    for m in _ISO.finditer(text):
        found.append(_make(int(m[1]), int(m[2]), int(m[3])))
        spans.append(m.span())
    for m in _NUMERIC.finditer(text):
        if any(a <= m.start() < b for a, b in spans):
            continue
        a, b, y = int(m[1]), int(m[2]), _year(m[3], year)
        found += [_make(y, b, a), _make(y, a, b)]  # day-first, then month-first
    for m in _DAY_MON.finditer(text):
        found.append(_make(_year(m[3], year), _MONTHS[m[2][:3].lower()], int(m[1])))
    for m in _MON_DAY.finditer(text):
        found.append(_make(_year(m[3], year), _MONTHS[m[1][:3].lower()], int(m[2])))
    return list(dict.fromkeys(d for d in found if d))


def _as_date(value) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def swapped_date(given, text: str, arrived) -> date | None:
    """The same date with day and month swapped, when only that is written in the text and
    matches the day the message arrived ("12/03/26" read as 12 March, arrived 3 December)."""
    given, arrived = _as_date(given), _as_date(arrived)
    if not given or not arrived or given.day > 12 or abs((given - arrived).days) <= 1:
        return None
    swapped = date(given.year, given.day, given.month)
    return swapped if abs((swapped - arrived).days) <= 1 and swapped in dates_in_text(text, arrived) else None


def check_date(model_date, text: str, arrived=None) -> tuple[date | None, str | None]:
    """The date to store for a model-read alert, and a note when it differs from the model's.

    * the model's date, if the text really says it (day and month swapped when only
      that matches the day the message arrived);
    * else the date in the text nearest to when the message arrived (the first one
      if the arrival is unknown);
    * else None: the caller uses when the message arrived."""
    given, arrived = _as_date(model_date), _as_date(arrived)
    written = dates_in_text(text, arrived)
    if given and given in written:
        if swapped := swapped_date(given, text, arrived):
            return swapped, f"date {given} read the wrong way round -> {swapped}"
        return given, None
    if not written:
        return None, ("no date in text -> date the message arrived" if given else None)
    pick = min(written, key=lambda d: abs((d - arrived).days)) if arrived else written[0]
    note = f"date {given} is not in the text -> {pick}" if given else f"date from the text: {pick}"
    return pick, note


def wrong_dates(store) -> list[dict]:
    """Stored transactions whose date is not one written in their alert text, or was read
    with day and month swapped (known when the arrival is). 'fix' is the date in the text:
    the one nearest to the arrival, else read day-first."""
    rows = store.conn.execute(
        "SELECT id, txn_date, txn_time, amount, direction, merchant, bank, origin, source_text, received_at FROM transactions "
        "WHERE source_text IS NOT NULL AND source_text != '' ORDER BY txn_date DESC").fetchall()
    out = []
    for r in rows:
        stored = _as_date(r["txn_date"])
        written = dates_in_text(r["source_text"], stored)
        if stored in written:
            fix = swapped_date(stored, r["source_text"], r["received_at"])
        else:
            fix = check_date(stored, r["source_text"], r["received_at"])[0]
        if not fix:
            continue
        out.append({"id": r["id"], "stored": stored, "fix": fix,
                    "other": ", ".join(d.isoformat() for d in written if d != fix) or None,
                    "time": r["txn_time"], "amount": r["amount"], "direction": r["direction"],
                    "merchant": r["merchant"], "bank": r["bank"], "origin": r["origin"],
                    "message": r["source_text"]})
    return out


def fix_dates(store, changes: dict[str, date]) -> int:
    """Set these transactions' dates (id -> date)."""
    for txn_id, new in changes.items():
        store.update_transaction(txn_id, txn_date=new.isoformat())
    return len(changes)
