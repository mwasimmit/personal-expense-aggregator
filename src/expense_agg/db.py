"""SQLite storage - the single source of truth.

Why SQLite and not a spreadsheet? It is one local file, needs no server,
handles duplicates with a primary key, and can be queried with SQL. Excel/CSV
are produced from it on demand (see :mod:`expense_agg.export`).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .config import db_path
from .models import Transaction

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id                  TEXT PRIMARY KEY,
    txn_date            TEXT NOT NULL,
    txn_time            TEXT,
    amount              REAL NOT NULL,
    currency            TEXT NOT NULL,
    direction           TEXT NOT NULL CHECK (direction IN ('debit','credit')),
    account             TEXT,
    mode                TEXT,
    merchant            TEXT,
    description         TEXT,
    reference           TEXT,
    bank                TEXT,
    category            TEXT,
    category_source     TEXT,
    category_confidence REAL,
    category_reason     TEXT,
    origin              TEXT NOT NULL,
    source_id           TEXT,
    notes               TEXT,
    source_text         TEXT,
    balance_after       REAL,
    account_id          INTEGER,               -- your account (accounts.id) it belongs to
    account_source      TEXT,                  -- rule | user: who linked it
    received_at         TEXT,                  -- when the SMS arrived (ISO)
    report_month        TEXT,                  -- YYYY-MM it counts in, when you moved it (else its own month)
    created_at          TEXT NOT NULL,
    updated_at          TEXT
);
CREATE INDEX IF NOT EXISTS idx_txn_date ON transactions(txn_date);

CREATE TABLE IF NOT EXISTS categories (
    name           TEXT PRIMARY KEY,
    kind           TEXT NOT NULL DEFAULT 'expense',
    description    TEXT,
    keywords       TEXT NOT NULL DEFAULT '[]',
    monthly_budget REAL
);

-- What the user taught us: merchant -> category.
CREATE TABLE IF NOT EXISTS merchant_memory (
    merchant_key    TEXT PRIMARY KEY,
    category        TEXT NOT NULL,
    times_confirmed INTEGER NOT NULL DEFAULT 1,
    updated_at      TEXT NOT NULL
);

-- Every email we looked at, so it is never processed twice.
-- status 'llm_error' is retried on later runs (up to MAX_LLM_ATTEMPTS).
CREATE TABLE IF NOT EXISTS processed_messages (
    message_id   TEXT PRIMARY KEY,
    status       TEXT NOT NULL,
    detail       TEXT,
    attempts     INTEGER NOT NULL DEFAULT 1,
    processed_at TEXT NOT NULL
);

-- Emails from unknown senders that the LLM read successfully: training
-- samples for automatic bank-profile suggestions.
CREATE TABLE IF NOT EXISTS llm_samples (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    sender_key TEXT NOT NULL,
    text       TEXT NOT NULL,
    fields     TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Bank profiles drafted by the profile builder agent, waiting for approval.
CREATE TABLE IF NOT EXISTS profile_suggestions (
    sender_key   TEXT PRIMARY KEY,
    profile_yaml TEXT,
    problems     TEXT,
    status       TEXT NOT NULL,          -- pending | failed | accepted | rejected
    sample_count INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL
);

-- LangGraph threads paused at the human_review node.
CREATE TABLE IF NOT EXISTS pending_reviews (
    thread_id  TEXT PRIMARY KEY,
    payload    TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- The user's own category rules: "alert contains X -> category Y". They beat
-- the merchant memory, so one shared merchant (e.g. 1BILL) can be split.
CREATE TABLE IF NOT EXISTS category_rules (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    contains   TEXT NOT NULL,              -- comma-separated phrases (all must appear), or a regex
    is_regex   INTEGER NOT NULL DEFAULT 0,
    direction  TEXT,                       -- debit | credit | NULL (either)
    category   TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Your own bank accounts and wallets. Transactions are linked to one by the
-- parser name stored in transactions.bank (and the last digits, if given).
CREATE TABLE IF NOT EXISTS accounts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL UNIQUE,
    kind            TEXT NOT NULL DEFAULT 'bank',   -- bank | wallet
    sources         TEXT NOT NULL DEFAULT '[]',     -- JSON list of bank / wallet names in alerts
    digits          TEXT,                           -- last digits of the account or phone number
    opening_balance REAL NOT NULL DEFAULT 0,
    opening_date    TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

MAX_LLM_ATTEMPTS = 3  # an email whose LLM step keeps failing is retried on this many runs

TXN_COLUMNS = [
    "id", "txn_date", "txn_time", "amount", "currency", "direction", "account", "mode",
    "merchant", "description", "reference", "bank", "category", "category_source",
    "category_confidence", "category_reason", "origin", "source_id", "notes",
    "source_text", "balance_after", "account_id", "account_source", "received_at", "report_month",
    "created_at", "updated_at",
]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_default_categories() -> list[dict[str, Any]]:
    text = resources.files("expense_agg").joinpath("default_categories.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


class Store:
    """Small repository class: all SQL lives here."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else db_path()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        for table, column in [  # columns added after the first release
            ("processed_messages", "attempts INTEGER NOT NULL DEFAULT 1"),
            ("transactions", "source_text TEXT"),  # the alert as received, for your category rules
            ("transactions", "balance_after REAL"),  # balance the alert reports, if any
            ("transactions", "account_id INTEGER"),
            ("transactions", "account_source TEXT"),
            ("transactions", "received_at TEXT"),
            ("transactions", "report_month TEXT"),
        ]:
            try:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
            except sqlite3.OperationalError:
                pass
        if not self.conn.execute("SELECT 1 FROM categories LIMIT 1").fetchone():
            for cat in load_default_categories():
                self.upsert_category(**cat)

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------ transactions
    def exists(self, txn_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM transactions WHERE id=?", (txn_id,)).fetchone() is not None

    def similar_exists(self, txn: dict, other_origin: bool = True) -> bool:
        """Is this the same transaction as one already stored from the other
        email/SMS channel? Same day and amount, and either the same minute (the
        direction is then ignored: one of the two may have been misread) or, when
        a time is missing, the same direction."""
        sql = ("SELECT txn_time, direction FROM transactions WHERE txn_date=? AND ABS(amount-?)<0.005"
               " AND origin IN ('email','sms')")
        params: list = [txn["txn_date"], float(txn["amount"])]
        if other_origin:
            sql += " AND origin<>?"
            params.append(txn["origin"])
        mine = (txn.get("txn_time") or "")[:5]
        for other_time, other_direction in self.conn.execute(sql, params).fetchall():
            if mine and other_time:
                if other_time[:5] == mine:
                    return True
            elif other_direction == txn["direction"]:
                return True
        return False

    def cross_channel_duplicates(self) -> list[dict]:
        """SMS transactions that repeat one stored from email, by the same rule as
        :meth:`similar_exists`: same day and amount, and the same minute (any
        direction, since one may be misread) or, without a time, the same direction.
        One row per SMS copy, with the email row it repeats ('email_*' columns)."""
        rows = self.conn.execute(
            "SELECT s.id, s.txn_date, s.txn_time, s.amount, s.direction, s.merchant, "
            "e.id, e.txn_time, e.direction, e.merchant "
            "FROM transactions s JOIN transactions e "
            "ON e.origin='email' AND s.origin='sms' AND e.txn_date=s.txn_date AND ABS(e.amount-s.amount)<0.005 "
            "WHERE (s.txn_time IS NOT NULL AND s.txn_time<>'' AND e.txn_time IS NOT NULL AND e.txn_time<>'' "
            "       AND substr(s.txn_time,1,5)=substr(e.txn_time,1,5)) "
            "   OR ((s.txn_time IS NULL OR s.txn_time='' OR e.txn_time IS NULL OR e.txn_time='') "
            "       AND s.direction=e.direction) "
            "ORDER BY s.txn_date, s.txn_time").fetchall()
        out, seen = [], set()
        for (sid, day, time, amount, direction, merchant, eid, etime, edirection, emerchant) in rows:
            if sid in seen:
                continue
            seen.add(sid)
            out.append({"id": sid, "txn_date": day, "txn_time": time, "amount": amount,
                        "direction": direction, "merchant": merchant, "email_id": eid,
                        "email_time": etime, "email_direction": edirection, "email_merchant": emerchant})
        return out

    def delete_transactions(self, ids: list[str]) -> int:
        """Delete these rows. Their messages stay marked as processed, so importing
        the same file again does not bring them back."""
        n = 0
        for txn_id in ids:
            n += self.conn.execute("DELETE FROM transactions WHERE id=?", (txn_id,)).rowcount
        self.conn.commit()
        return n

    def insert_transaction(self, txn: Transaction) -> str:
        txn_id = txn.fingerprint()
        row = txn.model_dump(mode="json")
        row.update(id=txn_id, created_at=_now(), updated_at=None)
        if row.get("account_id"):
            row["account_source"] = "user"
        else:
            from .accounts import list_accounts, match_account
            if found := match_account(list_accounts(self), row.get("bank"), row.get("account")):
                row.update(account_id=found, account_source="rule")
        cols = [c for c in TXN_COLUMNS if c in row]
        self.conn.execute(
            f"INSERT OR IGNORE INTO transactions ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [row[c] for c in cols],
        )
        self.conn.commit()
        return txn_id

    def update_transaction(self, txn_id: str, **fields: Any) -> None:
        allowed = {k: v for k, v in fields.items() if k in TXN_COLUMNS and k not in ("id", "created_at")}
        if not allowed:
            return
        allowed["updated_at"] = _now()
        sets = ", ".join(f"{k}=?" for k in allowed)
        self.conn.execute(f"UPDATE transactions SET {sets} WHERE id=?", [*allowed.values(), txn_id])
        self.conn.commit()

    def name_source(self, source_id: str, name: str) -> int:
        """Give the bank / wallet name to the row stored from this message, if it has none.
        Returns 1 when a row was named."""
        n = self.conn.execute("UPDATE transactions SET bank=? WHERE source_id=? AND (bank IS NULL OR bank='')",
                              (name, source_id)).rowcount
        self.conn.commit()
        return n

    def note_arrival(self, source_id: str, received_at: str) -> None:
        """Remember when this message arrived, for a row stored before that was kept."""
        self.conn.execute("UPDATE transactions SET received_at=? WHERE source_id=? AND received_at IS NULL",
                          (received_at, source_id))
        self.conn.commit()

    def delete_transaction(self, txn_id: str) -> None:
        self.conn.execute("DELETE FROM transactions WHERE id=?", (txn_id,))
        self.conn.commit()

    def get_transaction(self, txn_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM transactions WHERE id=?", (txn_id,)).fetchone()
        return dict(row) if row else None

    def transactions_df(self, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        """All transactions as a DataFrame with typed columns. Dates are ISO strings (YYYY-MM-DD)."""
        sql, params = "SELECT * FROM transactions WHERE 1=1", []
        if start:
            sql += " AND txn_date >= ?"
            params.append(start)
        if end:
            sql += " AND txn_date <= ?"
            params.append(end)
        df = pd.read_sql_query(sql + " ORDER BY txn_date DESC, txn_time DESC", self.conn, params=params)
        if df.empty:
            return pd.DataFrame(columns=TXN_COLUMNS)
        df["txn_date"] = pd.to_datetime(df["txn_date"])
        return df

    # -------------------------------------------------------------- categories
    def list_categories(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM categories ORDER BY name").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["keywords"] = json.loads(d["keywords"] or "[]")
            out.append(d)
        return out

    def category_names(self, direction: str | None = None) -> list[str]:
        cats = self.list_categories()
        if direction == "debit":
            cats = [c for c in cats if c["kind"] in ("expense", "transfer")]
        elif direction == "credit":
            cats = [c for c in cats if c["kind"] in ("income", "transfer")]
        return [c["name"] for c in cats]

    def upsert_category(self, name: str, kind: str = "expense", description: str = "",
                        keywords: list[str] | None = None, monthly_budget: float | None = None) -> None:
        self.conn.execute(
            """INSERT INTO categories(name, kind, description, keywords, monthly_budget)
               VALUES (?,?,?,?,?)
               ON CONFLICT(name) DO UPDATE SET kind=excluded.kind, description=excluded.description,
                   keywords=excluded.keywords, monthly_budget=excluded.monthly_budget""",
            (name.strip(), kind, description, json.dumps([k.lower().strip() for k in keywords or [] if k.strip()]),
             monthly_budget),
        )
        self.conn.commit()

    def delete_category(self, name: str) -> None:
        self.conn.execute("DELETE FROM categories WHERE name=?", (name,))
        self.conn.commit()

    # ------------------------------------------------------- merchant memory
    def recall(self, key: str | None) -> dict | None:
        if not key:
            return None
        row = self.conn.execute("SELECT * FROM merchant_memory WHERE merchant_key=?", (key,)).fetchone()
        return dict(row) if row else None

    def remember(self, key: str | None, category: str) -> None:
        if not key:
            return
        existing = self.recall(key)
        if existing and existing["category"] == category:
            self.conn.execute(
                "UPDATE merchant_memory SET times_confirmed=times_confirmed+1, updated_at=? WHERE merchant_key=?",
                (_now(), key),
            )
        else:  # new merchant, or the user changed their mind
            self.conn.execute(
                "INSERT OR REPLACE INTO merchant_memory(merchant_key, category, times_confirmed, updated_at) VALUES (?,?,1,?)",
                (key, category, _now()),
            )
        self.conn.commit()

    def memory_examples(self, limit: int = 8) -> list[dict]:
        rows = self.conn.execute(
            "SELECT merchant_key, category FROM merchant_memory ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------ processed emails
    def is_processed(self, message_id: str) -> bool:
        """True if this email needs no more work. LLM failures stay retryable for a few runs."""
        row = self.conn.execute(
            "SELECT status, attempts FROM processed_messages WHERE message_id=?", (message_id,)).fetchone()
        if row is None:
            return False
        return not (row["status"] == "llm_error" and row["attempts"] < MAX_LLM_ATTEMPTS)

    def mark_processed(self, message_id: str, status: str, detail: str | None = None) -> None:
        self.conn.execute(
            """INSERT INTO processed_messages(message_id, status, detail, attempts, processed_at)
               VALUES (?,?,?,1,?)
               ON CONFLICT(message_id) DO UPDATE SET status=excluded.status, detail=excluded.detail,
                   attempts=processed_messages.attempts+1, processed_at=excluded.processed_at""",
            (message_id, status, detail, _now()),
        )
        self.conn.commit()

    def forget_email_imports(self) -> int:
        """Delete every transaction imported from email and the processing log, so
        the next fetch reads all bank emails again (e.g. after a bank profile fix).
        Manual and imported-file transactions, categories and the merchant memory
        (your category choices) are kept. Returns the number of deleted transactions."""
        n = self.conn.execute("DELETE FROM transactions WHERE origin='email'").rowcount
        self.conn.execute("DELETE FROM processed_messages")
        self.conn.execute("DELETE FROM pending_reviews WHERE thread_id LIKE 'msg:%'")
        self.conn.execute("DELETE FROM settings WHERE key IN ('last_fetch_date','retry_since_date','fetch_scope')")
        self.conn.commit()
        return n

    # ----------------------------------------- samples & profile suggestions
    def add_llm_sample(self, sender_key: str, text: str, fields: dict) -> None:
        self.conn.execute("INSERT INTO llm_samples(sender_key, text, fields, created_at) VALUES (?,?,?,?)",
                          (sender_key, text, json.dumps(fields, default=str), _now()))
        self.conn.commit()

    def llm_samples(self, sender_key: str, limit: int = 5) -> list[dict]:
        rows = self.conn.execute(
            "SELECT text, fields FROM llm_samples WHERE sender_key=? ORDER BY id DESC LIMIT ?",
            (sender_key, limit)).fetchall()
        return [{"text": r["text"], "fields": json.loads(r["fields"])} for r in rows]

    def senders_needing_profile(self, min_samples: int = 3) -> list[str]:
        """Senders with enough LLM samples and no suggestion yet - or a failed one
        that now has at least `min_samples` more samples to learn from."""
        rows = self.conn.execute(
            """SELECT s.sender_key, COUNT(*) AS n, p.status, p.sample_count
               FROM llm_samples s LEFT JOIN profile_suggestions p ON p.sender_key = s.sender_key
               GROUP BY s.sender_key""").fetchall()
        out = []
        for r in rows:
            if r["n"] < min_samples:
                continue
            if r["status"] is None or (r["status"] == "failed" and r["n"] >= r["sample_count"] + min_samples):
                out.append(r["sender_key"])
        return out

    def save_suggestion(self, sender_key: str, profile_yaml: str | None, problems: list[str],
                        status: str, sample_count: int) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO profile_suggestions(sender_key, profile_yaml, problems, status, sample_count, created_at)
               VALUES (?,?,?,?,?,?)""",
            (sender_key, profile_yaml, json.dumps(problems), status, sample_count, _now()))
        self.conn.commit()

    def list_suggestions(self, status: str | None = "pending") -> list[dict]:
        sql, params = "SELECT * FROM profile_suggestions", []
        if status:
            sql += " WHERE status=?"
            params.append(status)
        rows = self.conn.execute(sql + " ORDER BY created_at DESC", params).fetchall()
        return [{**dict(r), "problems": json.loads(r["problems"] or "[]")} for r in rows]

    def set_suggestion_status(self, sender_key: str, status: str) -> None:
        self.conn.execute("UPDATE profile_suggestions SET status=? WHERE sender_key=?", (status, sender_key))
        self.conn.commit()

    def processing_log(self, limit: int = 200) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT * FROM processed_messages ORDER BY processed_at DESC LIMIT ?", self.conn, params=[limit]
        )

    # -------------------------------------------------------- pending reviews
    def add_pending_review(self, thread_id: str, payload: dict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO pending_reviews(thread_id, payload, created_at) VALUES (?,?,?)",
            (thread_id, json.dumps(payload, default=str), _now()),
        )
        self.conn.commit()

    def list_pending_reviews(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM pending_reviews ORDER BY created_at").fetchall()
        return [{"thread_id": r["thread_id"], **json.loads(r["payload"])} for r in rows]

    def remove_pending_review(self, thread_id: str) -> None:
        self.conn.execute("DELETE FROM pending_reviews WHERE thread_id=?", (thread_id,))
        self.conn.commit()

    # ------------------------------------------------------- category rules
    def list_rules(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM category_rules ORDER BY id").fetchall()
        return [{**dict(r), "is_regex": bool(r["is_regex"])} for r in rows]

    def add_rule(self, contains: str, category: str, direction: str | None = None, is_regex: bool = False) -> int:
        cur = self.conn.execute(
            "INSERT INTO category_rules(contains, is_regex, direction, category, created_at) VALUES (?,?,?,?,?)",
            (contains.strip(), int(is_regex), direction or None, category, _now()))
        self.conn.commit()
        return cur.lastrowid

    def delete_rule(self, rule_id: int) -> None:
        self.conn.execute("DELETE FROM category_rules WHERE id=?", (rule_id,))
        self.conn.commit()

    # ---------------------------------------------------------------- settings
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?,?)", (key, value))
        self.conn.commit()
