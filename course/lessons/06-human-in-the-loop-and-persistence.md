# Lesson 06 - Human-in-the-loop and persistence

**Time:** ~90 minutes
**Files:** `src/expense_agg/graph.py` (`human_review`, `learn`, `llm_extract`), `src/expense_agg/pipeline.py`, `src/expense_agg/db.py`, `src/expense_agg/categorize.py`, `src/expense_agg/email_client.py` (`fetch_and_process`)

## Learning objectives

After this lesson you can:

- Pause a LangGraph run with `interrupt()` and explain what is saved and where.
- Configure a durable **checkpointer** (`SqliteSaver`) and choose good `thread_id`s.
- Resume a paused run with `Command(resume=...)`, hours or days later, from a different process.
- Close the loop: turn the human's answer into **merchant memory** so the same question is never asked twice.
- Make a failed run **retryable** instead of lost: a separate status, an attempt counter and a clean thread.

---

## 1. Why a human in the loop?

A 3B model categorizing "XYZ TRADERS" is guessing. Silently storing guesses makes the dashboard
wrong in ways you will not notice. Asking about *everything* makes the app useless. The middle
path:

- Store automatically when confidence >= `review_threshold` (default `0.7`, `config.py:70`) and no
  grounding check failed.
- Otherwise **pause** and put the transaction in the **review queue**.
- When the human answers, **remember** it (merchant memory), so next time the rule layer answers
  with high confidence and no LLM call.

Over time the review queue shrinks. The human teaches the system without writing rules.

## 2. `interrupt()`: pausing inside a node

```python
# src/expense_agg/graph.py:158-173
def human_review(state: PipelineState) -> dict:
    txn = state["transaction"]
    # The graph PAUSES here. The checkpointer saves the state; the dashboard
    # (or CLI) later resumes it with Command(resume={...}).
    decision = interrupt({
        "transaction": txn,
        "suggested_category": txn.get("category"),
        "reason": txn.get("category_reason"),
        "choices": [c["name"] for c in cat.allowed_categories(store.list_categories(), txn["direction"])],
    })
    if decision.get("discard"):
        return {"status": "discarded", "trace": ["human_review: discarded by user"]}
    txn = dict(txn)
    txn.update(category=decision["category"], category_source="user",
               category_confidence=1.0, category_reason="confirmed by you")
    return {"transaction": txn, "trace": [f"human_review: {decision['category']}"]}
```

How it works:

1. The first time the node runs, `interrupt(payload)` **stops the run**. `graph.invoke` returns
   the state so far plus a special `__interrupt__` key holding the payload. The payload is the
   question for the UI: the transaction, the suggestion, the reason, the valid choices.
2. The checkpointer has saved the full state under the run's `thread_id`.
3. Later, someone calls `graph.invoke(Command(resume=decision), config_with_same_thread_id)`.
4. LangGraph loads the checkpoint and **re-runs the `human_review` node from its first line**. This
   time `interrupt(...)` does not stop - it **returns** `decision`.

Because the node re-runs, code *before* `interrupt()` must be safe to run twice. Here it only reads
state and lists categories, so it is.

## 3. The checkpointer: durable pauses

```python
# src/expense_agg/pipeline.py:32-34
conn = sqlite3.connect(checkpoint_path or checkpoint_db_path(), check_same_thread=False)
self.checkpointer = SqliteSaver(conn)
self.graph = build_graph(self.cfg, self.store, self.llm, self.profiles, self.checkpointer)
```

The checkpoints live in their own file, `checkpoints.db` (`config.py`, `checkpoint_db_path()`),
separate from `expenses.db`. With an in-memory saver a paused run would be lost when the process
exits. With `SqliteSaver` you can fetch email in a scheduled task at 3 a.m. and answer the review
in the dashboard the next evening.

### Choosing `thread_id`s

A thread is one run's identity. The pipeline derives it from the source:

| Source | `thread_id` | Where |
|--------|-------------|-------|
| Email / pasted text | `msg:<Message-ID or text hash>` | `pipeline.py:52` |
| Manual entry | `manual:manual:<uuid>` | `pipeline.py:65-67` |
| CSV import row | `import:import:<row hash>` | `pipeline.py:67`, `importers.py:113-114` |

Deterministic IDs mean the same email always maps to the same thread, and the thread ID itself
tells you what to mark as processed after a review (`pipeline.py:78-79`).

## 4. The pipeline wrapper: run, detect pause, resume

```python
# src/expense_agg/pipeline.py:37-44
def _run(self, payload: Any, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    result = dict(self.graph.invoke(payload, config))
    if result.get("__interrupt__"):
        request = result["__interrupt__"][0].value
        self.store.add_pending_review(thread_id, request)
        result["status"] = "pending_review"
    return result
```

The interrupt payload is also copied into the `pending_reviews` table (`db.py:95-100`). Why
duplicate it? Listing "all threads paused at `human_review`" from the checkpointer would mean
scanning checkpoints; a small table makes the review queue a single cheap `SELECT`
(`db.py:336-338`).

Resuming is one line - the same `_run`, with a `Command` instead of an input dict:

```python
# src/expense_agg/pipeline.py:73-80
def resolve_review(self, thread_id: str, category: str | None = None, discard: bool = False) -> dict:
    decision = {"discard": True} if discard else {"category": category}
    result = self._run(Command(resume=decision), thread_id)
    if result.get("status") != "pending_review":
        self.store.remove_pending_review(thread_id)
        if thread_id.startswith("msg:"):
            self.store.mark_processed(thread_id[4:], result.get("status", "unknown"))
    return result
```

Both the CLI (`cli.py:163-186`) and the dashboard's Review page (`dashboard/app.py:238-262`) call
exactly this method. The UI is interchangeable; the graph does not care who answers.

```mermaid
sequenceDiagram
    participant F as fetch (scheduled)
    participant P as Pipeline
    participant G as Pipeline graph
    participant C as checkpoints.db
    participant D as expenses.db
    participant U as You (dashboard)
    F->>P: process_text(email)
    P->>G: invoke(input, thread_id=msg:ID)
    G->>G: ... categorize (confidence 0.4)
    G->>C: save state at human_review
    G-->>P: __interrupt__ {transaction, suggestion, choices}
    P->>D: add_pending_review(thread_id, payload)
    Note over F,U: hours later
    U->>P: resolve_review(thread_id, "Groceries")
    P->>G: invoke(Command(resume={"category": "Groceries"}), thread_id)
    C-->>G: load state
    G->>G: human_review -> store -> learn
    G->>D: insert transaction, remember merchant
    P->>D: remove_pending_review, mark_processed
```

## 5. Learning from corrections: merchant memory

After `store`, the `learn` node runs:

```python
# src/expense_agg/graph.py:180-186
def learn(state: PipelineState) -> dict:
    txn = state["transaction"]
    if txn.get("category_source") == "user":
        key = merchant_key(txn.get("merchant"), txn.get("mode"))
        store.remember(key, txn["category"])
        return {"trace": [f"learn: remembered '{key}' -> {txn['category']}"]}
    return {"trace": ["learn: nothing new"]}
```

Only **human** decisions are learned (`category_source == "user"`), never the LLM's own guesses -
otherwise the model would reinforce its own mistakes. The next transaction from the same merchant
hits `from_memory` first, with confidence `0.85 + 0.05 * times_confirmed` capped at `0.99`
(`categorize.py:35`) - above the review threshold, so it is stored without asking.

The test `test_low_confidence_pauses_then_learns` (`tests/test_pipeline.py:58-78`) walks through the
whole loop and ends with:

```python
# tests/test_pipeline.py:73-78
# Next time the same merchant is categorized from memory - no LLM call.
llm.calls.clear()
nxt = p.process_text(text.replace("17:15", "18:40"))
assert nxt["transaction"]["category"] == "Groceries"
assert nxt["transaction"]["category_source"] == "memory"
assert "categorize" not in llm.calls
```

## 6. Failures are not final: retries

Persistence has a second job: making sure an email is never **lost** because Ollama happened to be
closed at 3 a.m. Before this change a failed model call ended as `status="invalid"`, was marked
processed, and was never looked at again. Now four small pieces turn an outage into a delay:

1. **A distinct status.** When `llm.extract` raises, `llm_extract` returns `llm_error`, not
   `invalid` (`graph.py:77-83`). `invalid` means "the data is bad"; `llm_error` means "try again".
2. **An attempt counter.** `processed_messages` has an `attempts` column (`db.py:67-73`), and
   `mark_processed` adds 1 on every run (`db.py:266-274`). `is_processed` answers `False` for an
   `llm_error` row while `attempts < MAX_LLM_ATTEMPTS` (3), so the email is picked up again; after
   three failures it gives up and the row stays visible in the processing log:

   ```python
   # src/expense_agg/db.py:258-264
   def is_processed(self, message_id: str) -> bool:
       """True if this email needs no more work. LLM failures stay retryable for a few runs."""
       row = self.conn.execute(
           "SELECT status, attempts FROM processed_messages WHERE message_id=?", (message_id,)).fetchone()
       if row is None:
           return False
       return not (row["status"] == "llm_error" and row["attempts"] < MAX_LLM_ATTEMPTS)
   ```

3. **A clean thread.** The retry uses the same deterministic `thread_id` (`msg:<Message-ID>`), so
   the old checkpoint from the failed run is still there. `process_text` deletes it first, so the
   retry starts from `START` with a fresh state (`pipeline.py:52-54`):

   ```python
   thread_id = f"msg:{source_id}"
   # A retry after an LLM error must start from a clean state, not the old checkpoint.
   self.checkpointer.delete_thread(thread_id)
   ```

4. **A search window that waits.** `fetch_and_process` first runs a cheap pre-flight
   `pipeline.check_llm()` (is Ollama up and the model pulled? no generation) and warns if not -
   known-bank emails still go through regex. If any email ended as `llm_error`, it stores the old
   search date as the `retry_since_date` setting, and the next fetch searches from there again; once
   everything succeeds the setting is cleared (`email_client.py:167-192`).

`tests/test_resilience.py:62-107` checks all four: an outage gives `llm_error` and the email is not
marked done, the next run stores it, three failures give up, and the second fetch searches from
the first fetch's date.

---

## Run it

Create `scratch_06.py` in the project root. It uses the test `FakeLLM` so the result is predictable:

```python
from expense_agg.pipeline import Pipeline
from tests.conftest import FakeLLM, fixture_text

p = Pipeline(llm=FakeLLM(category="Shopping", confidence=0.4))
text = fixture_text("meezan_debit_card.txt").replace("LEOPARDS ABPARA", "XYZ TRADERS")
r = p.process_text(text, source_id="<lesson06@example.test>")
print(r["status"])
print(r["__interrupt__"][0].value["suggested_category"])

snap = p.graph.get_state({"configurable": {"thread_id": "msg:<lesson06@example.test>"}})
print("paused before:", snap.next)
```

```powershell
$env:EXPENSE_AGG_HOME = "C:\src\pea-sandbox"
python scratch_06.py
expense-agg review
```

The script prints `pending_review`, `Shopping` and `paused before: ('human_review',)`. The script's
process has ended - yet `expense-agg review` (a different process) shows the question and resumes
the thread from `checkpoints.db`. Pick `Groceries`. Then open the dashboard
(`expense-agg dashboard`) and check the Transactions page.

---

## Exercises

1. **(Easy)** Change `review_threshold` in your sandbox `config.yaml` to `0.95`. Process the four
   Meezan fixtures (new copies, so they are not `already_processed`). Which ones go to review now,
   and why? (Hint: rule confidence is `0.9`, `categorize.py:57`.)
2. **(Medium)** Add an "edit amount" option to the review: allow `Command(resume={"category": ...,
   "amount": 1234.0})`, apply it in `human_review`, and add a test. Which grounding-check case does this
   make much more useful?
3. **(Medium)** Make `learn` record *corrections*: if the user chose a category different from the
   LLM's suggestion, store the pair in a new `corrections` table. Later, these can be few-shot
   examples for the categorize prompt (see `store.memory_examples()`, `db.py:251-255`).
4. **(Stretch)** Add a second interrupt: when `dedupe` finds a *near* duplicate (same amount and
   date, different time), ask "Is this the same transaction?" before storing. Make sure the code
   before your `interrupt()` is safe to re-run.
5. **(Medium)** Simulate an outage: in a script, build `Pipeline(llm=...)` with a fake whose
   `extract` raises `ConnectionError` (see `DownLLM`, `tests/test_resilience.py:21-23`) and process
   one unknown-bank SMS with `source_id="<retry@example.test>"` four times. Print the status and
   `store.processing_log()` after each run. On which run does `is_processed` turn `True`? Then
   remove the `delete_thread` line from `process_text`, swap in a working fake after the first
   failure, and explain what changes (hint: on an existing thread the new input is merged into the
   old state - which old key is still set when `route_after_llm`, `graph.py:200-201`, reads it?).

---

## Quiz

1. What does `graph.invoke` return when a node calls `interrupt()`?
2. When a run is resumed, where does execution restart?
3. Why are checkpoints stored in SQLite instead of in memory?
4. Why does the app also keep a `pending_reviews` table?
5. Why does `learn` only remember decisions with `category_source == "user"`?
6. Why does an LLM outage produce `llm_error` instead of `invalid`, and what stops it retrying forever?

<details>
<summary>Answers</summary>

1. The state so far plus an `__interrupt__` entry whose first item's `.value` is the payload passed
   to `interrupt()` (`pipeline.py:40-41`).
2. At the beginning of the node that called `interrupt()` (`human_review`); this time `interrupt()`
   returns the resume value.
3. So paused runs survive process restarts: fetch runs in one process (e.g. a scheduled task), the
   answer comes later from the CLI or dashboard in another.
4. To list the review queue with one cheap query and show the question without loading checkpoints.
5. To learn from ground truth only; learning the model's own guesses would reinforce its mistakes.
6. `invalid` is final (the data is bad); `llm_error` means the email is fine but the model was not
   reachable, so `is_processed` keeps it retryable. The `attempts` column stops it after
   `MAX_LLM_ATTEMPTS` (3) runs (`db.py:108`, `db.py:258-264`).

</details>
