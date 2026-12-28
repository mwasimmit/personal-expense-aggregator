"""Core data model: one bank transaction.

Every source (email, manual form, CSV import) ends up as this one shape, so
the rest of the system never needs to know where a transaction came from.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, time
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Direction = Literal["debit", "credit"]

# Standard payment methods ("deduction source"). Bank profiles map their raw
# text to these; the LLM must pick one of them.
MODES = ["Card Purchase", "ATM Withdrawal", "Funds Transfer", "Mobile Top-up", "Bill Payment",
         "Online Payment", "Cash", "Account Credit", "Other"]
Mode = Literal["Card Purchase", "ATM Withdrawal", "Funds Transfer", "Mobile Top-up", "Bill Payment",
               "Online Payment", "Cash", "Account Credit", "Other"]
Origin = Literal["email", "sms", "manual", "import"]
CategorySource = Literal["user", "memory", "rule", "llm", "default"]


class Transaction(BaseModel):
    txn_date: date
    txn_time: time | None = None
    amount: float = Field(gt=0, description="Always positive; see `direction`.")
    currency: str = "PKR"
    direction: Direction = "debit"
    account: str | None = Field(None, description="Masked account/card, e.g. xxx1234")
    mode: str | None = Field(None, description="How money moved: Card Purchase, ATM, Mobile Top-up...")
    merchant: str | None = Field(None, description="Who you paid, or who paid you")
    description: str | None = None
    reference: str | None = Field(None, description="Bank transaction ID if present")
    bank: str | None = None
    category: str | None = None
    category_source: CategorySource | None = None
    category_confidence: float = 0.0
    category_reason: str | None = None
    origin: Origin = "email"
    source_id: str | None = Field(None, description="Email Message-ID, import row hash...")
    notes: str | None = None
    # The account balance the alert reports after this transaction, when it shows one.
    balance_after: float | None = Field(None, description="Balance after this transaction, if the alert shows it")
    # One of your accounts (Settings -> Accounts). Set by you; otherwise linked by its rules when stored.
    account_id: int | None = None
    received_at: str | None = Field(None, description="When the SMS arrived (ISO), to check its date")
    # The alert as received (email/SMS text), kept locally so your category rules
    # can match details the cleaned fields drop, such as a 1BILL consumer number.
    source_text: str | None = Field(None, max_length=20_000)

    @field_validator("currency")
    @classmethod
    def _upper(cls, value: str) -> str:
        return (value or "PKR").strip().upper()

    @field_validator("amount")
    @classmethod
    def _round(cls, value: float) -> float:
        return round(float(value), 2)

    @field_validator("balance_after", mode="before")
    @classmethod
    def _balance(cls, value):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return round(float(str(value).replace(",", "")), 2)

    def fingerprint(self) -> str:
        """Stable ID used to detect duplicates (same alert fetched twice, etc.)."""
        parts = [
            (self.bank or "").lower(),
            self.txn_date.isoformat(),
            self.txn_time.strftime("%H:%M") if self.txn_time else "",
            f"{self.amount:.2f}",
            self.direction,
            (self.account or "").lower(),
            (self.reference or self.merchant or self.mode or "").lower().strip(),
        ]
        # Two identical manual entries are allowed (two coffees on one day).
        if self.origin == "manual" and self.source_id:
            parts.append(self.source_id)
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


_DIGITS = re.compile(r"\d{3,}")
_SPACES = re.compile(r"\s+")


def merchant_key(merchant: str | None, mode: str | None = None) -> str | None:
    """Normalize a merchant name so 'JAZZ PREPAID 0300...' and 'Jazz Prepaid 0333...'
    are remembered as the same thing ('jazz prepaid')."""
    base = merchant or mode
    if not base:
        return None
    key = _DIGITS.sub(" ", base.lower())
    key = re.sub(r"[^a-z0-9&@.\- ]", " ", key)
    key = _SPACES.sub(" ", key).strip()
    return key or None


def sender_key(sender: str | None) -> str | None:
    """'Alerts <alerts@HBL.com>' -> 'hbl.com' (banks send from several addresses, one domain).
    SMS senders are passed as 'sms:<contact>' and kept as they are."""
    if sender and sender.strip().lower().startswith("sms:"):
        return sender.strip().lower()
    if not sender or "@" not in sender:
        return None
    return sender.strip().strip("<>").rsplit("@", 1)[-1].strip(" >").lower() or None


def strip_long_numbers(text: str) -> str:
    """Remove phone/card numbers from free text (privacy + better grouping)."""
    return _SPACES.sub(" ", re.sub(r"\d{7,}", "", text)).strip()
