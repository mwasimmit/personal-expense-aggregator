"""Excel / CSV export ("put the clean data into sheets")."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from . import analytics as an
from .db import Store

EXPORT_COLUMNS = ["txn_date", "txn_time", "report_month", "direction", "amount", "currency", "category", "merchant", "mode",
                  "account", "bank", "description", "reference", "origin", "category_source", "notes", "id"]


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df[[c for c in EXPORT_COLUMNS if c in df.columns]].copy()
    if not out.empty:
        out["txn_date"] = pd.to_datetime(out["txn_date"]).dt.date
    return out


def export_excel(store: Store, path, month: str | None = None):
    """Workbook with one sheet per report. Opens in Excel, LibreOffice or Google Sheets.
    `path` may be a file path or a binary buffer (io.BytesIO) for downloads."""
    path = Path(path) if isinstance(path, (str, Path)) else path
    df = an.load_frame(store)
    month = month or date.today().strftime("%Y-%m")
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        clean_transactions(df).to_excel(xl, sheet_name="Transactions", index=False)
        an.monthly_totals(df, months=36).to_excel(xl, sheet_name="Monthly Summary", index=False)
        an.by_category(df).to_excel(xl, sheet_name="By Category (all time)", index=False)
        an.by_category(df, month).to_excel(xl, sheet_name=f"By Category {month}", index=False)
        an.top_merchants(df, n=50).to_excel(xl, sheet_name="Top Merchants", index=False)
        an.budget_status(df, store.list_categories(), month).to_excel(xl, sheet_name=f"Budget {month}", index=False)
        for sheet in xl.book.worksheets:  # readable column widths
            for col in sheet.columns:
                width = max(len(str(c.value or "")) for c in col[:200])
                sheet.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 45)
    return path


def export_csv(store: Store, path: str | Path) -> Path:
    path = Path(path)
    clean_transactions(an.load_frame(store)).to_csv(path, index=False, encoding="utf-8-sig")
    return path
