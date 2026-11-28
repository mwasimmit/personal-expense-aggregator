"""Import transactions from a CSV/Excel file (bank statement or your own sheet).

Each row goes through the same graph as manual entries (validate -> dedupe ->
categorize -> store), so imported data is cleaned and categorized the same
way as email data.
"""

from __future__ import annotations

import hashlib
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
