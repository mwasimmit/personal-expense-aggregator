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
                     source_id: str | None = None, origin: str = "email", received_at: str | None = None) -> dict:
        """Process one email/SMS body. Safe to call twice: the second run is a no-op."""
        source_id = source_id or "text:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        if self.store.is_processed(source_id):
            return {"status": "already_processed"}
        thread_id = f"msg:{source_id}"
        # A retry after an LLM error must start from a clean state, not the old checkpoint.
        self.checkpointer.delete_thread(thread_id)
        result = self._run(
            {"origin": origin, "source_id": source_id, "sender": sender, "subject": subject, "text": text,
             "received_at": received_at},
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

    def resolve_review(self, thread_id: str, category: str | None = None, discard: bool = False) -> dict:
        decision = {"discard": True} if discard else {"category": category}
        result = self._run(Command(resume=decision), thread_id)
        if result.get("status") != "pending_review":
            self.store.remove_pending_review(thread_id)
            if thread_id.startswith("msg:"):
                self.store.mark_processed(thread_id[4:], result.get("status", "unknown"))
        return result

    # --------------------------------------------------- LLM health check
    def check_llm(self) -> tuple[bool, str]:
        from .llm import check_llm
        return check_llm(self.cfg.llm)

    # -------------------------------------------- profile suggestions
    def suggest_profiles(self, min_samples: int = 3, model=None, progress=print) -> list[dict]:
        """For every unknown sender with enough LLM-read samples, let the profile
        builder agent draft a regex profile and test it against those samples.
        Passing drafts are saved as 'pending' suggestions for the user to approve."""
        from .profile_builder import build_profile_agent

        made = []
        for key in self.store.senders_needing_profile(min_samples):
            samples = self.store.llm_samples(key, limit=5)
            progress(f"Drafting a bank profile for {key} from {len(samples)} samples...")
            agent = build_profile_agent(model or self.llm.model)
            try:
                result = agent.invoke({"samples": [s["text"] for s in samples],
                                       "expected": [s["fields"] for s in samples],
                                       "sender": key, "attempts": 0})
            except Exception as exc:
                result = {"problems": [f"agent error: {exc}"[:300]], "passed": False}
            status = "pending" if result.get("passed") else "failed"
            total = len(self.store.llm_samples(key, limit=10_000))
            self.store.save_suggestion(key, result.get("profile_yaml"), result.get("problems") or [], status, total)
            progress(f"  {key}: {'ready for your approval' if status == 'pending' else 'could not build a reliable profile'}")
            made.append({"sender_key": key, "status": status})
        return made

    def accept_suggestion(self, sender_key: str) -> str:
        """Save the suggested profile to the user profiles folder and start using it."""
        import yaml
        from .config import user_profiles_dir

        [sugg] = [s for s in self.store.list_suggestions(None) if s["sender_key"] == sender_key]
        pid = yaml.safe_load(sugg["profile_yaml"])["id"]
        path = user_profiles_dir() / f"{pid}.yaml"
        path.write_text(sugg["profile_yaml"], encoding="utf-8")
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
