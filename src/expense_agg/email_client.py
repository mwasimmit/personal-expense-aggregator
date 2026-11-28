"""Read bank alert emails over IMAP (works with Gmail, Outlook, Yahoo, iCloud...).

Design choices:
* The mailbox is opened READ-ONLY and bodies are fetched with BODY.PEEK, so
  nothing is marked as read, moved or deleted.
* Only messages FROM the configured senders are searched. The app never
  scans the whole inbox.
* HTML emails are converted to plain text with the standard library, keeping
  table rows on one line so "Mode : VISA ATM CW" stays parseable.
"""

from __future__ import annotations

import email
import imaplib
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from email.header import decode_header, make_header
from email.message import Message
from email.utils import parseaddr
from html.parser import HTMLParser
from typing import Iterator

from .config import EmailConfig
from .credentials import IMAP_PASSWORD, get_secret


@dataclass
class FetchedEmail:
    message_id: str
    sender: str
    subject: str
    received: str
    text: str


# ------------------------------------------------------------ html -> text
class _TextExtractor(HTMLParser):
    BLOCK = {"p", "div", "tr", "br", "li", "h1", "h2", "h3", "h4", "table", "section"}
    CELL = {"td", "th"}
    SKIP = {"style", "script", "head"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in self.CELL:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def message_text(msg: Message) -> str:
    """Best plain-text body of an email (prefers text/plain, falls back to HTML)."""
    plain, html = None, None
    for part in msg.walk() if msg.is_multipart() else [msg]:
        if part.get_content_maintype() == "multipart" or part.get("Content-Disposition", "").startswith("attachment"):
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        charset = part.get_content_charset() or "utf-8"
        body = payload.decode(charset, errors="replace")
        if part.get_content_type() == "text/plain" and plain is None:
            plain = body
        elif part.get_content_type() == "text/html" and html is None:
            html = body
    if plain and plain.strip():
        return plain.strip()
    return html_to_text(html or "")


def _decode(value: str | None) -> str:
    return str(make_header(decode_header(value))) if value else ""


# ------------------------------------------------------------------ fetch
def connect(cfg: EmailConfig, password: str | None = None) -> imaplib.IMAP4_SSL:
    password = password or get_secret(IMAP_PASSWORD)
    if not cfg.username or not password:
        raise RuntimeError("Email is not set up. Run `expense-agg init` or open Settings in the dashboard.")
    conn = imaplib.IMAP4_SSL(cfg.imap_host, cfg.imap_port)
    conn.login(cfg.username, password)
    return conn


def test_connection(cfg: EmailConfig, password: str | None = None) -> str:
    conn = connect(cfg, password)
    try:
        status, data = conn.select(f'"{cfg.folder}"', readonly=True)
        if status != "OK":
            raise RuntimeError(f"Folder {cfg.folder!r} not found")
        return f"Connected. {cfg.folder} has {int(data[0])} messages."
    finally:
        conn.logout()


def fetch_messages(cfg: EmailConfig, since: date | None = None) -> Iterator[FetchedEmail]:
    """Yield emails from the configured senders received on/after `since`."""
    if not cfg.senders:
        raise RuntimeError("No bank sender addresses configured (email.senders). Refusing to scan the whole inbox.")
    since = since or (datetime.now().date() - timedelta(days=cfg.initial_lookback_days))
    since_str = since.strftime("%d-%b-%Y")
    conn = connect(cfg)
    try:
        conn.select(f'"{cfg.folder}"', readonly=True)
        uids: list[bytes] = []
        for sender in cfg.senders:
            status, data = conn.uid("search", None, f'(SINCE {since_str} FROM "{sender}")')
            if status == "OK" and data and data[0]:
                uids.extend(data[0].split())
        for uid in sorted(set(uids), key=int)[-cfg.max_per_run:]:
            status, data = conn.uid("fetch", uid, "(BODY.PEEK[])")
            if status != "OK" or not data or not isinstance(data[0], tuple):
                continue
            msg = email.message_from_bytes(data[0][1])
            message_id = (msg.get("Message-ID") or f"uid-{uid.decode()}").strip()
            yield FetchedEmail(
                message_id=message_id,
                sender=parseaddr(msg.get("From", ""))[1].lower(),
                subject=_decode(msg.get("Subject")),
                received=msg.get("Date", ""),
                text=message_text(msg),
            )
    finally:
        try:
            conn.logout()
        except Exception:
            pass


def fetch_and_process(pipeline, since: date | None = None, progress=print,
                      suggest_profiles: bool = True) -> dict[str, int]:
    """Fetch new bank emails and run each through the pipeline. Returns status counts.

    1. Pre-flight: check the LLM first. If it is down, known-bank emails are still
       processed (regex, no LLM) and the rest are kept for the next run.
    2. Emails whose LLM step failed are NOT marked done, and the "since" date is
       not moved forward, so the next run picks them up again.
    3. Afterwards, unknown senders with enough LLM-read samples get a drafted
       bank profile for the user to approve.
    """
    store = pipeline.store
    llm_ok, llm_msg = pipeline.check_llm()
    progress(f"LLM: {llm_msg}" if llm_ok else
             f"WARNING: {llm_msg} Known-bank emails will still be processed; others will be retried next run.")
    if since is None and (retry_from := store.get_setting("retry_since_date")):
        since = date.fromisoformat(retry_from)
    elif since is None and (last := store.get_setting("last_fetch_date")):
        since = date.fromisoformat(last) - timedelta(days=1)  # overlap a day; dedupe handles repeats
    elif since is None:
        since = datetime.now().date() - timedelta(days=pipeline.cfg.email.initial_lookback_days)
    counts: dict[str, int] = {}
    started = datetime.now().date()
    for mail in fetch_messages(pipeline.cfg.email, since):
        if store.is_processed(mail.message_id):
            continue
        result = pipeline.process_text(mail.text, sender=mail.sender, subject=mail.subject,
                                       source_id=mail.message_id)
        status = result.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
        progress(f"{status:16} {mail.subject[:60]}")

    store.set_setting("last_fetch_date", started.isoformat())
    if counts.get("llm_error"):
        # Keep searching from the old date until those emails succeed (or run out of attempts).
        store.set_setting("retry_since_date", since.isoformat())
    else:
        store.set_setting("retry_since_date", "")
    if suggest_profiles and llm_ok:
        made = pipeline.suggest_profiles(progress=progress)
        if any(m["status"] == "pending" for m in made):
            progress("New bank profile suggestion(s) waiting for your approval: dashboard Settings -> Bank profiles, "
                     "or `expense-agg profile suggestions`.")
    return counts
