"""LLM outages are retried, and LLM reads are turned into regex profiles."""

import re
from datetime import date

from expense_agg import email_client
from expense_agg.config import user_profiles_dir
from expense_agg.email_client import FetchedEmail, fetch_and_process
from expense_agg.profile_builder import ProfileDraft, check_profile, draft_to_profile

from .conftest import FakeLLM, extraction, fixture_text

HBL = [
    "Dear Client, your HBL Debit Card ending 4321 was used for Rs. 3,450.50 at CHASE UP F-10 on 27/11/2026 14:22.",
    "Dear Client, your HBL Debit Card ending 4321 was used for Rs. 999.00 at KFC BLUE AREA on 28/11/2026 20:05.",
    "Dear Client, your HBL Debit Card ending 4321 was used for Rs. 12,000.00 at DARAZ PK on 29/11/2026 09:10.",
]
NEW_HBL = "Dear Client, your HBL Debit Card ending 4321 was used for Rs. 640.00 at SHELL F-8 on 30/11/2026 18:45."


class DownLLM(FakeLLM):
    def extract(self, text, default_currency="PKR"):
        raise ConnectionError("Ollama is not running")


def read_hbl(text: str):
    """A correct 'LLM' for the HBL samples (what a good model would return)."""
    amt = float(re.search(r"Rs\. ([\d,.]+?)\s", text).group(1).replace(",", ""))
    d, m, y = re.search(r"(\d\d)/(\d\d)/(\d{4})", text).groups()
    merchant = re.search(r" at (.+?) on ", text).group(1)
    return extraction(amount=amt, currency="PKR", direction="debit", date=f"{y}-{m}-{d}",
                      merchant=merchant, mode="Card Purchase", account="4321")


class FakeChat:
    """Stands in for a chat model inside the profile builder agent."""

    def __init__(self, draft: ProfileDraft):
        self.draft = draft

    def with_structured_output(self, *a, **kw):
        return self

    def invoke(self, messages):
        return self.draft


class NoCallChat(FakeChat):
    def __init__(self):
        super().__init__(None)

    def invoke(self, messages):
        raise AssertionError("the LLM should not be needed")


GOOD_DRAFT = ProfileDraft(bank_name="HBL", currency="PKR", currency_tokens=["Rs."], debit_words=["used"],
                          credit_words=["credited"], signature_phrase="your HBL Debit Card ending",
                          date_example="27/11/2026", date_format="%d/%m/%Y", merchant_after_word="at")


# ------------------------------------------------------------- retries
def test_llm_outage_is_retried_not_lost(make_pipeline):
    p = make_pipeline(DownLLM())
    r = p.process_text(HBL[0], sender="alerts@hbl.com", source_id="<m1>")
    assert r["status"] == "llm_error"
    assert not p.store.is_processed("<m1>")          # will be retried

    p.llm = FakeLLM(read_hbl)                         # Ollama is back
    p.reload_profiles()
    r = p.process_text(HBL[0], sender="alerts@hbl.com", source_id="<m1>")
    assert r["status"] == "stored"
    assert p.store.is_processed("<m1>")


def test_retries_stop_after_three_attempts(make_pipeline):
    p = make_pipeline(DownLLM())
    for _ in range(3):
        assert p.process_text(HBL[0], source_id="<m2>")["status"] == "llm_error"
    assert p.store.is_processed("<m2>")              # give up, visible in the processing log


def test_known_bank_still_works_when_llm_is_down(make_pipeline):
    p = make_pipeline(DownLLM())
    assert p.process_text(fixture_text("meezan_debit_card.txt"))["status"] == "stored"


def test_fetch_keeps_since_date_until_failures_succeed(make_pipeline, monkeypatch):
    p = make_pipeline(DownLLM())
    p.cfg.email.senders = ["hbl.com"]
    seen_since = []

    def fake_fetch(cfg, since, **_):
        seen_since.append(since)
        yield FetchedEmail("<f1>", "alerts@hbl.com", "HBL alert", "", HBL[0])

    monkeypatch.setattr(email_client, "fetch_messages", fake_fetch)
    monkeypatch.setattr(p, "check_llm", lambda: (False, "Ollama is not running"))
    first = fetch_and_process(p, since=date(2026, 11, 1), progress=lambda *_: None)
    assert first == {"llm_error": 1}

    p.llm = FakeLLM(read_hbl)
    p.reload_profiles()
    monkeypatch.setattr(p, "check_llm", lambda: (True, "ok"))
    second = fetch_and_process(p, progress=lambda *_: None, suggest_profiles=False)
    assert seen_since[1] == date(2026, 11, 1)        # searched from the old date again
    assert second == {"stored": 1, "read_by_model": 1}
    assert p.store.get_setting("retry_since_date") == ""


# ------------------------------------------------- learning regex profiles
def test_llm_reads_become_a_profile_after_approval(make_pipeline):
    llm = FakeLLM(read_hbl)
    p = make_pipeline(llm)
    for i, text in enumerate(HBL):
        assert p.process_text(text, sender="Alerts <alerts@hbl.com>", source_id=f"<h{i}>")["status"] == "stored"
    assert llm.calls.count("extract") == 3

    # Inference from the LLM's earlier reads is enough: the model is never called.
    made = p.suggest_profiles(model=NoCallChat(), progress=lambda *_: None)
    assert made == [{"sender_key": "hbl.com", "status": "pending"}]
    [sugg] = p.store.list_suggestions("pending")
    assert "hbl.com" in sugg["profile_yaml"]

    path = p.accept_suggestion("hbl.com")
    assert path.startswith(str(user_profiles_dir()))

    llm.calls.clear()
    r = p.process_text(NEW_HBL, sender="alerts@hbl.com", source_id="<h-new>")
    assert r["status"] == "stored" and r["parse_method"] == "regex"
    assert "extract" not in llm.calls                # no LLM needed any more
    assert r["transaction"]["merchant"] == "SHELL F-8"


def test_profile_that_disagrees_with_llm_reads_is_rejected():
    expected = [read_hbl(t).model_dump() | {"txn_date": read_hbl(t).date} for t in HBL]
    good = draft_to_profile(GOOD_DRAFT, "hbl.com")
    assert check_profile(good, HBL, expected) == []
    # Debit/credit words swapped: the regex would call every purchase "money received"
    wrong = draft_to_profile(GOOD_DRAFT.model_copy(update={"debit_words": ["credited"], "credit_words": ["used"]}))
    problems = check_profile(wrong, HBL, expected)
    assert len(problems) == 3 and "direction credit but expected debit" in problems[0]


def test_failed_inference_falls_back_to_llm_and_waits_for_more_samples(make_pipeline):
    # Samples that share no common phrase -> inference gives up -> LLM drafts (badly: a date
    # format that reads no sample) -> 'failed'. The parser would match by sender; that's not enough.
    p = make_pipeline(FakeLLM(read_hbl))
    odd = ["Rs. 3,450.50 at CHASE UP F-10 on 27/11/2026 14:22 card used",
           "Card 4321 used: Rs. 999.00 at KFC BLUE AREA on 28/11/2026",
           "Purchase alert - Rs. 12,000.00 at DARAZ PK on 29/11/2026 09:10"]
    for i, text in enumerate(odd):
        p.process_text(text, sender="alerts@odd.com", source_id=f"<o{i}>")
    bad = GOOD_DRAFT.model_copy(update={"signature_phrase": "null", "date_format": "%Y-%m-%d"})
    assert p.suggest_profiles(model=FakeChat(bad), progress=lambda *_: None)[0]["status"] == "failed"
    assert p.store.list_suggestions("pending") == []
    assert p.suggest_profiles(model=FakeChat(GOOD_DRAFT), progress=lambda *_: None) == []  # waits for 3 more


def test_no_samples_from_known_banks_or_without_sender(make_pipeline):
    p = make_pipeline(FakeLLM(read_hbl))
    p.process_text(fixture_text("meezan_debit_card.txt"), sender="alerts@meezanbank.com")
    p.process_text(HBL[0])                            # pasted SMS: no sender
    assert p.store.senders_needing_profile(min_samples=1) == []


# ------------------------------------------------- fetch scope and backlog
class FakeIMAP:
    """Just enough IMAP for fetch_messages: LIST, SELECT, SEARCH, FETCH."""

    def __init__(self, mails: dict[bytes, str], has_all_mail=True):
        self.mails, self.has_all_mail, self.selected = mails, has_all_mail, None

    def list(self):
        rows = [rb'(\HasNoChildren) "/" "INBOX"']
        if self.has_all_mail:
            rows.append(rb'(\All \HasNoChildren) "/" "[Gmail]/All Mail"')
        return "OK", rows

    def select(self, name, readonly=True):
        self.selected = name
        return "OK", [str(len(self.mails)).encode()]

    def uid(self, cmd, *args):
        if cmd == "search":
            return "OK", [b" ".join(self.mails)]
        uids = args[0].split(b",") if isinstance(args[0], bytes) else [args[0]]
        out = []
        for u in uids:
            raw = f"Message-ID: <m{u.decode()}>\r\nFrom: alerts@hbl.com\r\nSubject: s{u.decode()}\r\n\r\n{self.mails[u]}"
            out.append((b"1 (UID " + u + b" BODY[] {1}", raw.encode()))
        return "OK", out

    def logout(self):
        pass


def test_fetch_uses_all_mail_and_works_through_a_backlog(make_pipeline, monkeypatch):
    p = make_pipeline(FakeLLM(read_hbl))
    p.cfg.email.senders, p.cfg.email.max_per_run = ["hbl.com"], 2
    imap = FakeIMAP({str(i).encode(): HBL[i] for i in range(3)})
    monkeypatch.setattr(email_client, "connect", lambda cfg, password=None: imap)
    monkeypatch.setattr(p, "check_llm", lambda: (True, "ok"))
    first = fetch_and_process(p, progress=lambda *_: None, suggest_profiles=False)
    assert imap.selected == '"[Gmail]/All Mail"'
    assert first == {"stored": 2, "read_by_model": 2}
    assert p.store.get_setting("retry_since_date")          # one email still waiting
    second = fetch_and_process(p, progress=lambda *_: None, suggest_profiles=False)
    assert second == {"stored": 1, "read_by_model": 1}                           # the remaining one, not the same two again
    assert p.store.get_setting("retry_since_date") == ""


def test_changing_senders_restarts_the_lookback(make_pipeline, monkeypatch):
    p = make_pipeline(FakeLLM(read_hbl))
    p.cfg.email.senders = ["hbl.com"]
    seen = []
    monkeypatch.setattr(email_client, "fetch_messages", lambda cfg, since, **_: seen.append(since) or iter(()))
    monkeypatch.setattr(p, "check_llm", lambda: (True, "ok"))
    fetch_and_process(p, progress=lambda *_: None, suggest_profiles=False)
    fetch_and_process(p, progress=lambda *_: None, suggest_profiles=False)
    p.cfg.email.senders = ["meezanbank.com"]
    fetch_and_process(p, progress=lambda *_: None, suggest_profiles=False)
    assert seen[1] > seen[0]       # same senders: continues from the last fetch
    assert seen[2] == seen[0]      # new senders: full first-run lookback again


def test_resolve_folder_falls_back_to_inbox():
    assert email_client.resolve_folder(FakeIMAP({}, has_all_mail=False), "auto") == "INBOX"
    assert email_client.resolve_folder(FakeIMAP({}), "Bank Alerts") == "Bank Alerts"


def test_fetch_all_reads_every_batch_and_reimport_starts_over(make_pipeline, monkeypatch):
    p = make_pipeline(FakeLLM(read_hbl))
    p.cfg.email.senders, p.cfg.email.max_per_run = ["hbl.com"], 2
    imap = FakeIMAP({str(i).encode(): HBL[i] for i in range(3)})
    monkeypatch.setattr(email_client, "connect", lambda cfg, password=None: imap)
    monkeypatch.setattr(p, "check_llm", lambda: (False, "skip profile suggestions"))
    assert email_client.fetch_all(p, progress=lambda *_: None) == {"stored": 3, "read_by_model": 3}
    p.add_manual({"amount": 500, "merchant": "Corner Cafe", "category": "Food & Dining", "txn_date": "2026-11-01"})
    assert p.store.forget_email_imports() == 3
    assert len(p.store.transactions_df()) == 1                 # the manual entry is kept
    assert email_client.fetch_all(p, progress=lambda *_: None) == {"stored": 3, "read_by_model": 3}


def test_reimport_reads_every_date_whatever_the_first_run_setting(make_pipeline, monkeypatch):
    """A 30-day first-run setting made 'Re-import all bank emails' read only the last month."""
    from expense_agg.email_client import ALL_DATES, fetch_all
    p = make_pipeline(FakeLLM(read_hbl))
    p.cfg.email.senders, p.cfg.email.initial_lookback_days = ["hbl.com"], 30
    seen = []

    def fake_fetch(cfg, since, skip=None, stats=None):
        seen.append(since)
        stats.update(folder="INBOX", found=2, new=3 - len(seen), left=1 if len(seen) == 1 else 0)
        n = len(seen) - 1
        return iter([FetchedEmail(message_id=f"<r{n}>", sender="alerts@hbl.com", subject="s", received="",
                                  text=HBL[n])])
    monkeypatch.setattr(email_client, "fetch_messages", fake_fetch)
    monkeypatch.setattr(p, "check_llm", lambda: (True, "ok"))
    p.store.forget_email_imports()
    fetch_all(p, progress=lambda *_: None, since=ALL_DATES)
    assert seen == [ALL_DATES, ALL_DATES]       # the second batch continues from the same date


# ------------------------------------------------ review items: ask the LLM again
class FlakyLLM(FakeLLM):
    """Down until switched on, like Ollama started after the first import."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.up = False

    def categorize(self, txn, categories, examples):
        if not self.up:
            self.calls.append("categorize-failed")
            raise ConnectionError("Ollama is not running")
        return super().categorize(txn, categories, examples)


def unknown_shop(i):
    return {"txn_date": "2026-11-05", "amount": 100 + i, "merchant": f"ZXQ TRADERS {chr(65 + i)}",
            "mode": "Online Payment", "direction": "debit"}


def test_retry_reviews_once_the_llm_is_back(make_pipeline, monkeypatch):
    llm = FlakyLLM(category="Groceries", confidence=0.95)
    p = make_pipeline(llm)
    for i in range(3):
        assert p.add_manual(unknown_shop(i))["status"] == "pending_review"
    assert len(p.pending_reviews()) == 3

    # LLM still off: nothing changes, nothing is lost
    monkeypatch.setattr(p, "check_llm", lambda: (False, "Ollama is not running"))
    assert p.retry_reviews(progress=lambda *_: None) == {"llm_error": 1}
    assert len(p.pending_reviews()) == 3

    # LLM on: one item by hand, then all the rest
    llm.up = True
    monkeypatch.setattr(p, "check_llm", lambda: (True, "ok"))
    first = p.pending_reviews()[0]["thread_id"]
    assert p.retry_review(first)["status"] == "stored"
    assert len(p.pending_reviews()) == 2
    assert p.retry_reviews(progress=lambda *_: None) == {"stored": 2}
    assert p.pending_reviews() == []
    df = p.store.transactions_df()
    assert set(df["category"]) == {"Groceries"} and set(df["category_source"]) == {"llm"}


def test_retry_keeps_unsure_items_in_review_with_the_new_suggestion(make_pipeline, monkeypatch):
    llm = FlakyLLM(category="Shopping", confidence=0.4)       # LLM answers, but is not sure
    p = make_pipeline(llm)
    p.add_manual(unknown_shop(0))
    llm.up = True
    monkeypatch.setattr(p, "check_llm", lambda: (True, "ok"))
    assert p.retry_reviews(progress=lambda *_: None) == {"still_in_review": 1}
    item = p.pending_reviews()[0]
    assert item["suggested_category"] == "Shopping" and item["reason"] == "fake"
    # the user can still answer it normally afterwards
    assert p.resolve_review(item["thread_id"], category="Groceries")["status"] == "stored"
    assert p.pending_reviews() == []


def test_retry_stops_when_the_llm_keeps_failing(make_pipeline, monkeypatch):
    llm = FlakyLLM(category="Groceries", confidence=0.95)
    p = make_pipeline(llm)
    for i in range(5):
        p.add_manual(unknown_shop(i))
    monkeypatch.setattr(p, "check_llm", lambda: (True, "ok"))   # health check passes, calls fail
    notes = []
    counts = p.retry_reviews(progress=notes.append, max_llm_failures=2)
    assert counts == {"llm_error": 2} and "Stopped" in notes[0]
    assert len(p.pending_reviews()) == 5                        # all still there
    assert "kept the earlier suggestion" in p.pending_reviews()[-1]["reason"]
