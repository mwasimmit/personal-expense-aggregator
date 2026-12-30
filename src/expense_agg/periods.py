"""Turn words like "this_year" or "2026-11" into exact dates.

The Q&A agent passes a period word to its tools and Python works out the dates: small
local models are unreliable at date arithmetic, this code is not.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta

PERIOD_HELP = ("this_month, last_month, this_year, last_year, this_week, last_week, last_N_days, "
               "last_N_months (this month and the N-1 before), all_time, a year (2026), a month (2026-11), "
               "a quarter (2026-Q4), a month name (november, november 2026), or a range "
               "(2026-01-01..2026-03-31)")

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})


@dataclass(frozen=True)
class Period:
    start: date | None  # None = from the beginning
    end: date | None    # None = up to today
    label: str
    by_month: bool = False  # made of calendar months, not days or weeks

    def as_dict(self) -> dict:
        return {"label": self.label, "start": self.start.isoformat() if self.start else "first transaction",
                "end": self.end.isoformat() if self.end else "today"}


def _month(y: int, m: int) -> tuple[date, date]:
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


def _shift_months(d: date, n: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    return date(y, m + 1, 1)


def resolve_period(period: str | None, today: date | None = None) -> Period:
    """Raises ValueError listing the accepted forms if `period` is not understood."""
    today = today or date.today()
    raw = (period or "all_time").strip()
    p = re.sub(r"[\s\-]+", "_", raw.lower())
    if p in ("", "all", "all_time", "ever", "alltime", "none"):
        return Period(None, None, "all time")
    if p in ("this_month", "current_month", "month"):
        return Period(today.replace(day=1), today, f"{today:%B %Y} so far", by_month=True)
    if p in ("last_month", "previous_month"):
        prev = _shift_months(today, -1)
        s, e = _month(prev.year, prev.month)
        return Period(s, e, f"{s:%B %Y}", by_month=True)
    if p in ("this_year", "current_year", "year", "ytd", "year_to_date"):
        return Period(date(today.year, 1, 1), today, f"{today.year} so far", by_month=True)
    if p in ("last_year", "previous_year"):
        return Period(date(today.year - 1, 1, 1), date(today.year - 1, 12, 31), str(today.year - 1), by_month=True)
    if p in ("this_week", "current_week", "week"):
        s = today - timedelta(days=today.weekday())
        return Period(s, today, f"this week ({s:%d %b} - {today:%d %b %Y})")
    if p in ("last_week", "previous_week"):
        s = today - timedelta(days=today.weekday() + 7)
        return Period(s, s + timedelta(days=6), f"last week ({s:%d %b} - {s + timedelta(days=6):%d %b %Y})")
    if p in ("today",):
        return Period(today, today, f"today ({today:%d %b %Y})")
    if m := re.fullmatch(r"(?:last|past)_(\d{1,4})_days?", p):
        n = int(m.group(1))
        return Period(today - timedelta(days=n - 1), today, f"last {n} days")
    if m := re.fullmatch(r"(?:last|past)_(\d{1,3})_months?", p):
        n = max(1, int(m.group(1)))
        s = _shift_months(today, -(n - 1))
        return Period(s, today, f"last {n} months ({s:%b %Y} - {today:%b %Y})", by_month=True)
    if re.fullmatch(r"\d{4}", p):
        y = int(p)
        return Period(date(y, 1, 1), min(date(y, 12, 31), today) if y == today.year else date(y, 12, 31),
                      f"{y} so far" if y == today.year else str(y), by_month=True)
    if m := re.fullmatch(r"(\d{4})_(\d{1,2})", p):
        s, e = _month(int(m.group(1)), int(m.group(2)))
        return Period(s, e, f"{s:%B %Y}", by_month=True)
    if m := re.fullmatch(r"(\d{4})_?q([1-4])", p):
        y, q = int(m.group(1)), int(m.group(2))
        s, e = date(y, 3 * q - 2, 1), _month(y, 3 * q)[1]
        return Period(s, e, f"Q{q} {y}", by_month=True)
    if m := re.fullmatch(r"([a-z]+)(?:_(\d{4}))?", p):
        if (name := m.group(1)) in _MONTHS:
            month = _MONTHS[name]
            year = int(m.group(2)) if m.group(2) else (today.year if month <= today.month else today.year - 1)
            s, e = _month(year, month)
            return Period(s, e, f"{s:%B %Y}", by_month=True)
    if m := re.fullmatch(r"(\d{4}-\d{2}-\d{2})\s*(?:\.\.|to|_to_|/|,)\s*(\d{4}-\d{2}-\d{2})", raw.lower()):
        s, e = date.fromisoformat(m.group(1)), date.fromisoformat(m.group(2))
        if e < s:
            s, e = e, s
        return Period(s, e, f"{s:%d %b %Y} - {e:%d %b %Y}",
                      by_month=s.day == 1 and e == _month(e.year, e.month)[1])
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        d = date.fromisoformat(raw)
        return Period(d, d, f"{d:%d %b %Y}")
    raise ValueError(f"Unknown period {period!r}. Use one of: {PERIOD_HELP}.")
