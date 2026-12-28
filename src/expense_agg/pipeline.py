"""High-level API used by the CLI and the dashboard.

:class:`Pipeline` owns the database, the LLM backend and the compiled graph,
and adds the bookkeeping around each graph run: remembering processed emails
and listing/resuming transactions that wait for human review.
"""

from __future__ import annotations

import hashlib
import sqlite3
import uuid
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .config import AppConfig, checkpoint_db_path, load_config
from .db import Store
from .graph import build_graph
from .llm import LLMBackend
from .profiles import load_profiles


class Pipeline:
    def __init__(self, cfg: AppConfig | None = None, store: Store | None = None, llm=None,
                 checkpoint_path: str | None = None):
        self.cfg = cfg or load_config()
        self.store = store or Store()
        self.llm = llm or LLMBackend(self.cfg.llm)
        self.profiles = load_profiles()
        conn = sqlite3.connect(checkpoint_path or checkpoint_db_path(), check_same_thread=False)
        self.checkpointer = SqliteSaver(conn)
        self.graph = build_graph(self.cfg, self.store, self.llm, self.profiles, self.checkpointer)

    # ------------------------------------------------------------- running
    def _run(self, payload: Any, thread_id: str) -> dict:
        config = {"configurable": {"thread_id": thread_id}}
        result = dict(self.graph.invoke(payload, config))
        if result.get("__interrupt__"):
            request = result["__interrupt__"][0].value
            self.store.add_pending_review(thread_id, request)
            result["status"] = "pending_review"
        return result

    def process_text(self, text: str, sender: str | None = None, subject: str | None = None,
                     source_id: str | None = None, origin: str = "email", received_at: str | None = None,
                     source_name: str | None = None) -> dict:
        """Process one email/SMS body. Safe to call twice: the second run is a no-op, except
        that its stored row gets the `source_name` (bank / wallet name) and arrival time if it had none.
        `source_name` names transactions the local model reads; a parser's own name wins."""
        source_id = source_id or "text:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        if self.store.is_processed(source_id):
            if received_at:
                self.store.note_arrival(source_id, received_at)
            named = self.store.name_source(source_id, source_name) if source_name else 0
            return {"status": "already_processed", "named": named}
        thread_id = f"msg:{source_id}"
        # A retry after an LLM error must start from a clean state, not the old checkpoint.
        self.checkpointer.delete_thread(thread_id)
        result = self._run(
            {"origin": origin, "source_id": source_id, "sender": sender, "subject": subject, "text": text,
             "received_at": received_at, "source_name": source_name},
            thread_id=thread_id,
        )
        detail = "; ".join(result.get("errors") or []) or None
        self.store.mark_processed(source_id, result.get("status", "unknown"), detail)
        return result

    def add_manual(self, fields: dict, origin: str = "manual", source_id: str | None = None) -> dict:
        """Add a transaction typed by the user (or one CSV row). `category` is optional."""
        source_id = source_id or f"manual:{uuid.uuid4().hex[:12]}"
        return self._run({"origin": origin, "source_id": source_id, "manual": fields},
                         thread_id=f"{origin}:{source_id}")

    # -------------------------------------------------------------- review
    def pending_reviews(self) -> list[dict]:
        return self.store.list_pending_reviews()

    def resolve_review(self, thread_id: str, category: str | None = None, discard: bool = False,
                       direction: str | None = None) -> dict:
        """`direction` ("debit" / "credit") corrects which way the money moved."""
        return self.resolve_review_decision(
            thread_id, {"discard": True} if discard else {"category": category, "direction": direction})

    def resolve_review_decision(self, thread_id: str, decision: dict) -> dict:
        result = self._run(Command(resume=decision), thread_id)
        if result.get("status") != "pending_review":
            self.store.remove_pending_review(thread_id)
            if thread_id.startswith("msg:"):
                self.store.mark_processed(thread_id[4:], result.get("status", "unknown"))
        return result

    def retry_review(self, thread_id: str) -> dict:
        """Categorize one review item again (e.g. the LLM was off when it came in).
        Confident now -> stored; otherwise it stays in Review with the new suggestion."""
        return self.resolve_review_decision(thread_id, {"retry": True})

    def retry_reviews(self, thread_ids: list[str] | None = None, progress=print, on_step=None,
                      max_llm_failures: int = 3) -> dict[str, int]:
        """Send review items (all, or these) back through categorization.
        Stops after ``max_llm_failures`` LLM failures in a row, so a dead Ollama does not
        walk through thousands of items."""
        ok, msg = self.check_llm()
        if not ok:
            progress(f"The LLM is not reachable: {msg}. Nothing was changed.")
            return {"llm_error": 1}
        wanted = set(thread_ids) if thread_ids is not None else None
        items = [i["thread_id"] for i in self.pending_reviews() if wanted is None or i["thread_id"] in wanted]
        counts: dict[str, int] = {}
        failures = 0
        for n, thread_id in enumerate(items, 1):
            result = self.retry_review(thread_id)
            key = result.get("status", "unknown")
            if key == "pending_review":
                key = "still_in_review"
            if result.get("llm_failed"):
                failures, key = failures + 1, "llm_error"
            else:
                failures = 0
            counts[key] = counts.get(key, 0) + 1
            if on_step:
                on_step(n, len(items), key)
            if failures >= max_llm_failures:
                progress(f"Stopped: the LLM failed {failures} times in a row. Check Ollama and try again; "
                         f"{len(items) - n} item(s) were not tried.")
                break
        return counts

    # --------------------------------------------------- LLM health check
    def check_llm(self) -> tuple[bool, str]:
        from .llm import check_llm
        return check_llm(self.cfg.llm)

    # -------------------------------------------- profile suggestions
    def suggest_profiles(self, min_samples: int = 3, model=None, progress=print,
                         keys: list[str] | None = None) -> list[dict]:
        """For every unknown sender with enough LLM-read samples, let the profile
        builder agent draft a regex profile and test it against those samples.
        Passing drafts are saved as 'pending' suggestions for the user to approve."""
        from .profile_builder import build_profile_agent, finalize_profile, profile_to_yaml

        made = []
        for key in keys if keys is not None else self.store.senders_needing_profile(min_samples):
            # Up to 10: senders such as wallets write many kinds of message.
            samples = self.store.llm_samples(key, limit=10)
            progress(f"Drafting a bank profile for {key} from {len(samples)} samples...")
            agent = build_profile_agent(model or self.llm.model)
            try:
                result = agent.invoke({"samples": [s["text"] for s in samples],
                                       "expected": [s["fields"] for s in samples],
                                       "sender": key, "attempts": 0})
            except Exception as exc:
                result = {"problems": [f"agent error: {exc}"[:300]], "passed": False}
            # Named as you named the sender on the Import page (e.g. JazzCash), like its transactions.
            if result.get("profile_yaml") and (name := self.store.get_setting(f"source_name:{key}")):
                channel = "sms" if key.startswith("sms:") else "email"
                result["profile_yaml"] = profile_to_yaml(finalize_profile(result["profile_yaml"], name, channel, key))
            status = "pending" if result.get("passed") else "failed"
            total = len(self.store.llm_samples(key, limit=10_000))
            self.store.save_suggestion(key, result.get("profile_yaml"), result.get("problems") or [], status, total)
            progress(f"  {key}: {'ready for your approval' if status == 'pending' else 'could not build a reliable profile'}")
            made.append({"sender_key": key, "status": status})
        return made

    def _expected_fields(self, text: str) -> dict | None:
        """The LLM's reading of one sample (amount, direction, date), grounded in the
        text, so the profile builder can infer the format instead of guessing it."""
        from .dates import check_date
        from .profiles import direction_from_words

        try:
            r = self.llm.extract(text, self.cfg.currency)
        except Exception:
            return None
        if not r.is_transaction or r.amount is None or str(r.amount) == "":
            return None
        amount = float(r.amount)
        plain = text.replace(",", "")
        if not any(s in plain for s in {f"{amount:.2f}", f"{amount:g}", str(int(amount))}):
            return None
        out = {"amount": amount, "currency": r.currency, "direction": direction_from_words(text) or r.direction,
               "txn_date": (d.isoformat() if (d := check_date(r.date, text)[0]) else None)}
        for field, value in (("merchant", r.merchant), ("txn_time", r.time), ("reference", r.reference)):
            if value and str(value) in text:  # only values really in the text
                out[field] = value
        return out

    def draft_profile(self, name: str, channel: str, sender: str, samples: list[str], model=None) -> dict:
        """Draft and test a profile for a new bank or wallet from pasted sample alerts.
        Nothing is saved: see :meth:`save_profile`."""
        from .models import sender_key
        from .profile_builder import build_profile_agent, finalize_profile, preview_profile, profile_to_yaml

        key = sender_key(f"sms:{sender.strip()}" if channel == "sms" else sender.strip())
        expected = [self._expected_fields(s) for s in samples]
        agent = build_profile_agent(model or getattr(self.llm, "model", None))
        state = {"samples": samples, "sender": key, "attempts": 0}
        if all(expected):
            state["expected"] = expected
        try:
            result = agent.invoke(state)
        except Exception as exc:
            result = {"problems": [f"agent error: {exc}"[:300]], "passed": False, "log": []}
        out = {"sender_key": key, "passed": bool(result.get("passed")), "log": result.get("log") or [],
               "problems": result.get("problems") or [], "profile_yaml": None, "preview": []}
        if result.get("profile_yaml"):
            profile = finalize_profile(result["profile_yaml"], name, channel, key)
            out.update(profile_yaml=profile_to_yaml(profile), id=profile.id,
                       preview=preview_profile(profile, samples))
        return out

    def save_profile(self, profile_yaml: str, channel: str, sender: str) -> str:
        """Save a drafted profile, start using it, and (email) read that sender's mail."""
        import yaml
        from .config import load_config, save_config, user_profiles_dir
        from .profiles import BankProfile

        profile = BankProfile.model_validate(yaml.safe_load(profile_yaml))
        path = user_profiles_dir() / f"{profile.id}.yaml"
        path.write_text(profile_yaml, encoding="utf-8")
        cfg = load_config()  # the file, not a possibly older copy in memory
        if channel == "email" and sender.strip() and \
                sender.strip().lower() not in [s.lower() for s in cfg.email.senders]:
            cfg.email.senders.append(sender.strip())
            save_config(cfg)
        self.cfg = cfg
        self.reload_profiles()
        return str(path)

    def delete_profile(self, profile_id: str) -> bool:
        """Remove one of the user's own profiles (built-in ones cannot be removed)."""
        from .config import user_profiles_dir

        removed = False
        for path in user_profiles_dir().glob("*.y*ml"):
            import yaml
            try:
                pid = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("id")
            except Exception:
                continue
            if pid == profile_id:
                path.unlink()
                removed = True
        if removed:
            self.reload_profiles()
        return removed

    def accept_suggestion(self, sender_key: str) -> str:
        """Save the suggested profile to the user profiles folder and start using it."""
        import yaml
        from .config import user_profiles_dir

        from .profile_builder import finalize_profile, profile_to_yaml

        [sugg] = [s for s in self.store.list_suggestions(None) if s["sender_key"] == sender_key]
        text = sugg["profile_yaml"]
        # Named as you named the sender on the Import page, even if you did that after it was drafted.
        if name := self.store.get_setting(f"source_name:{sender_key}"):
            channel = "sms" if sender_key.startswith("sms:") else "email"
            text = profile_to_yaml(finalize_profile(text, name, channel, sender_key))
        pid = yaml.safe_load(text)["id"]
        path = user_profiles_dir() / f"{pid}.yaml"
        path.write_text(text, encoding="utf-8")
        self.store.set_suggestion_status(sender_key, "accepted")
        self.reload_profiles()
        return str(path)

    def reject_suggestion(self, sender_key: str) -> None:
        self.store.set_suggestion_status(sender_key, "rejected")

    def reload_profiles(self) -> None:
        self.profiles = load_profiles()
        self.graph = build_graph(self.cfg, self.store, self.llm, self.profiles, self.checkpointer)

    def close(self) -> None:
        self.store.close()
