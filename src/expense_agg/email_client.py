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


def resolve_folder(conn: imaplib.IMAP4_SSL, folder: str) -> str:
    """Turn the configured folder into a real mailbox name.

    ``auto`` (the default) means the server's "All Mail" folder when it has one
    (Gmail: ``[Gmail]/All Mail``, whatever the language), otherwise INBOX.
    Searching All Mail matters because Gmail filters often archive bank alerts
    ("skip the inbox"), so they are no longer in INBOX at all.
    """
    if folder.strip().lower() != "auto":
        return folder
    status, data = conn.list()
    if status == "OK":
        for line in data or []:
            text = line.decode(errors="replace") if isinstance(line, bytes) else str(line)
            if "\\All" in text.split(")")[0]:
                name = re.search(r'"([^"]+)"\s*$', text) or re.search(r"(\S+)\s*$", text)
                if name:
                    return name.group(1)
    return "INBOX"


def _select(conn: imaplib.IMAP4_SSL, folder: str) -> str:
    name = resolve_folder(conn, folder)
    status, _ = conn.select(f'"{name}"', readonly=True)
    if status != "OK":
        raise RuntimeError(f"Mail folder {name!r} not found. Check email.folder (use 'auto' for All Mail).")
    return name


def _search(conn: imaplib.IMAP4_SSL, senders: list[str], since: date | None) -> list[bytes]:
    uids: set[bytes] = set()
    for sender in senders:
        criteria = f'(SINCE {since.strftime("%d-%b-%Y")} FROM "{sender}")' if since else f'(FROM "{sender}")'
        status, data = conn.uid("search", None, criteria)
        if status == "OK" and data and data[0]:
            uids.update(data[0].split())
    return sorted(uids, key=int)  # oldest first


def test_connection(cfg: EmailConfig, password: str | None = None) -> str:
    """Log in and report how many emails from the bank senders exist (all dates)."""
    conn = connect(cfg, password)
    try:
        name = _select(conn, cfg.folder)
        if not cfg.senders:
            return f"Connected to {name}. No bank sender addresses set yet."
        found = len(_search(conn, cfg.senders, None))
        msg = f"Connected to {name}. Found {found} emails from {', '.join(cfg.senders)}."
        if not found:
            msg += (" Check the sender address against the From line of a real alert, and set the folder to"
                    " 'auto' if Gmail files your alerts outside the inbox.")
        return msg
    finally:
        conn.logout()


def _message_ids(conn: imaplib.IMAP4_SSL, uids: list[bytes]) -> dict[bytes, str]:
    """Message-ID header of each uid, fetched in batches (headers only: fast)."""
    ids: dict[bytes, str] = {}
    for start in range(0, len(uids), 500):
        batch = uids[start:start + 500]
        status, data = conn.uid("fetch", b",".join(batch), "(UID BODY.PEEK[HEADER.FIELDS (MESSAGE-ID)])")
        if status != "OK":
            continue
        for item in data or []:
            if not isinstance(item, tuple):
                continue
            uid = re.search(rb"UID (\d+)", item[0])
            if uid:
                mid = email.message_from_bytes(item[1]).get("Message-ID")
                ids[uid.group(1)] = (mid or f"uid-{uid.group(1).decode()}").strip()
    return ids


def fetch_messages(cfg: EmailConfig, since: date | None = None, skip=None,
                   stats: dict | None = None) -> Iterator[FetchedEmail]:
    """Yield emails from the configured senders received on/after `since`, oldest first.

    `skip(message_id) -> bool` drops already-processed emails BEFORE the
    `max_per_run` cap is applied, so a large backlog is worked through over
    several runs instead of re-reading the newest emails every time.
    `stats` (optional dict) receives: folder, found, new, left.
    """
    if not cfg.senders:
        raise RuntimeError("No bank sender addresses configured (email.senders). Refusing to scan the whole inbox.")
    since = since or (datetime.now().date() - timedelta(days=cfg.initial_lookback_days))
    stats = stats if stats is not None else {}
    conn = connect(cfg)
    try:
        stats["folder"] = _select(conn, cfg.folder)
        uids = _search(conn, cfg.senders, since)
        stats["found"] = len(uids)
        if skip:
            ids = _message_ids(conn, uids)
            uids = [u for u in uids if not skip(ids.get(u, f"uid-{u.decode()}"))]
        stats["new"] = len(uids)
        stats["left"] = max(0, len(uids) - cfg.max_per_run)
        for uid in uids[:cfg.max_per_run]:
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
    from .importers import count_reader

    store = pipeline.store
    llm_ok, llm_msg = pipeline.check_llm()
    progress(f"LLM: {llm_msg}" if llm_ok else
             f"WARNING: {llm_msg} Known-bank emails will still be processed; others will be retried next run.")
    ecfg = pipeline.cfg.email
    # The dates remembered below only make sense for the same folder and senders.
    # After the user changes either, start again from the first-run lookback.
    scope = f"{ecfg.folder}|{','.join(sorted(s.lower() for s in ecfg.senders))}"
    same_scope = store.get_setting("fetch_scope") == scope
    if since is None and same_scope and (retry_from := store.get_setting("retry_since_date")):
        since = date.fromisoformat(retry_from)
    elif since is None and same_scope and (last := store.get_setting("last_fetch_date")):
        since = date.fromisoformat(last) - timedelta(days=1)  # overlap a day; dedupe handles repeats
    elif since is None:
        since = datetime.now().date() - timedelta(days=ecfg.initial_lookback_days)
    counts: dict[str, int] = {}
    stats: dict = {}
    started = datetime.now().date()
    progress(f"Searching for emails from {', '.join(ecfg.senders)} since {since.isoformat()}...")
    for mail in fetch_messages(ecfg, since, skip=store.is_processed, stats=stats):
        if store.is_processed(mail.message_id):
            continue
        result = pipeline.process_text(mail.text, sender=mail.sender, subject=mail.subject,
                                       source_id=mail.message_id)
        status = result.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
        count_reader(counts, result)
        progress(f"{status:16} {mail.subject[:60]}")

    if "found" in stats:
        progress(f"{stats['folder']}: {stats['found']} emails from your bank senders, {stats['new']} new.")
        if not stats["found"]:
            progress("No emails matched. Compare email.senders with the From line of a real alert; "
                     "set email.folder to 'auto' if Gmail files your alerts outside the inbox.")
    store.set_setting("fetch_scope", scope)
    store.set_setting("last_fetch_date", started.isoformat())
    if counts.get("llm_error") or stats.get("left"):
        # Keep searching from the old date until those emails succeed (or run out of
        # attempts), or until the backlog above max_per_run has been worked through.
        store.set_setting("retry_since_date", since.isoformat())
        if stats.get("left"):
            progress(f"{stats['left']} more emails are waiting: run fetch again to continue.")
    else:
        store.set_setting("retry_since_date", "")
    if suggest_profiles and llm_ok:
        made = pipeline.suggest_profiles(progress=progress)
        if any(m["status"] == "pending" for m in made):
            progress("New bank profile suggestion(s) waiting for your approval: dashboard Settings -> Bank profiles, "
                     "or `expense-agg profile suggestions`.")
    return counts


# "Every email": earlier than any bank alert, so a re-import never depends on
# the first-run lookback setting.
ALL_DATES = date(1990, 1, 1)


def fetch_all(pipeline, progress=print, max_batches: int = 50, since: date | None = None) -> dict[str, int]:
    """Run fetch_and_process repeatedly until no emails are waiting.

    One run reads at most ``email.max_per_run`` emails (oldest first); a first
    import of years of alerts needs several. ``since`` applies to the first
    batch; later batches continue from it (it is remembered as the retry date).
    Stops early when the LLM fails, so a broken Ollama does not loop.
    """
    total: dict[str, int] = {}
    for n in range(max_batches):
        batch = fetch_and_process(pipeline, since=since if n == 0 else None, progress=progress,
                                  suggest_profiles=False)
        for key, value in batch.items():
            total[key] = total.get(key, 0) + value
        waiting = bool(pipeline.store.get_setting("retry_since_date"))
        if waiting and batch.get("llm_error"):
            progress("Stopped early because the LLM failed on some emails. Check Ollama, then run "
                     "'Fetch new emails now' to continue with the emails still waiting.")
        if not batch or not waiting or batch.get("llm_error"):
            break
    if pipeline.check_llm()[0]:
        made = pipeline.suggest_profiles(progress=progress)
        if any(m["status"] == "pending" for m in made):
            progress("New bank profile suggestion(s) waiting for your approval: dashboard Settings -> Bank profiles.")
    return total
