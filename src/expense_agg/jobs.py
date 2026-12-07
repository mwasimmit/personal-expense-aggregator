"""Background jobs for long work started from the dashboard (SMS import, email fetch).

Streamlit runs a page's script only while that page is shown: clicking another
page stops the script, so a long import started inside the page dies half-way.
A job runs in its own thread instead, with its own :class:`Pipeline` (its own
SQLite connections), and reports progress into a :class:`Job` object the pages
read. Leaving the page, or opening another one, does not touch it.

One job at a time: two imports writing at once would only compete for the LLM.
"""

from __future__ import annotations

import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable


@dataclass
class Job:
    kind: str                      # "sms_import" | "email_fetch" | "email_reimport"
    title: str
    state: str = "running"         # running | done | failed
    done: int = 0
    total: int = 0
    last_status: str = ""
    log: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    learned: list[str] = field(default_factory=list)   # senders with a new profile to approve
    started_at: datetime = field(default_factory=datetime.now)
    finished_at: datetime | None = None
    seen: bool = False             # the user has looked at the finished result

    # ---- called from the worker thread
    def progress(self, done: int, total: int, status: str = "") -> None:
        self.done, self.total, self.last_status = done, total, status

    def write(self, line: str) -> None:
        self.log.append(str(line))
        del self.log[:-200]        # keep the last 200 lines

    @property
    def running(self) -> bool:
        return self.state == "running"


class JobManager:
    """Holds the current (or last) job. Shared by all dashboard sessions."""

    def __init__(self):
        self._lock = threading.Lock()
        self.job: Job | None = None

    def start(self, kind: str, title: str, work: Callable[[Job], dict]) -> Job:
        """Run `work(job)` in a background thread. It returns the status counts."""
        with self._lock:
            if self.job and self.job.running:
                raise RuntimeError(f"Another job is still running: {self.job.title}")
            job = Job(kind=kind, title=title)
            self.job = job

        def run():
            try:
                job.counts = work(job) or {}
                job.state = "done"
            except Exception as exc:  # shown on the page; nothing is lost that was already stored
                job.error = f"{type(exc).__name__}: {exc}"
                job.write(traceback.format_exc(limit=3))
                job.state = "failed"
            finally:
                job.finished_at = datetime.now()

        threading.Thread(target=run, name=f"expense-agg-{kind}", daemon=True).start()
        return job
