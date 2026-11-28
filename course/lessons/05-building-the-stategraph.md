# Lesson 05 - Building the LangGraph StateGraph

**Time:** ~120 minutes
**Files:** `src/expense_agg/graph.py` (all of it - 244 lines)

## Learning objectives

After this lesson you can:

- Define graph state as a `TypedDict` and explain **reducers** (`Annotated[list, operator.add]`).
- Write nodes as plain functions `state -> partial update`.
- Route with **conditional edges** and small `route_*` functions.
- Inject dependencies (config, store, LLM) into nodes with closures.
- Read `graph.py` top to bottom and render it with `graph.get_graph().draw_mermaid()`.

---

## 1. Why a graph at all?

You could write the pipeline as one long function with `if`/`else`. A graph gives you:

- **A picture of the control flow** you can render and review.
- **Pause and resume** for free (Lesson 06) - impossible with a plain function call stack.
- **Per-step state updates** you can stream, log and test.
- **Local reasoning**: each node does one thing and does not know who runs next.

## 2. The state

```python
# src/expense_agg/graph.py:34-53 (abridged)
class PipelineState(TypedDict, total=False):
    # ---- input
    origin: Literal["email", "manual", "import"]
    source_id: str | None
    sender: str | None
    text: str | None          # email/SMS body as plain text
    manual: dict | None       # already-structured fields (manual form / CSV row)
    # ---- working data
    profile_id: str | None
    extracted: dict | None    # raw fields before validation
    parse_method: str | None  # regex | llm | manual
    force_review: bool        # set when an LLM answer failed a grounding check
    transaction: dict | None  # validated Transaction (JSON-safe)
    txn_id: str | None
    # ---- outcome
    status: str               # stored | duplicate | not_transaction | invalid | discarded | llm_error
    # Reducers: every node's list is appended, giving a readable trace.
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
```

Key ideas:

- `total=False`: every key is optional. Nodes add keys as the run progresses.
- **Default merge = overwrite.** If a node returns `{"status": "invalid"}`, `status` is replaced.
- **Reducer = custom merge.** For `errors` and `trace`, LangGraph calls `operator.add(old, new)`,
  i.e. list concatenation. Each node returns only *its own* lines (`{"trace": ["dedupe: new"]}`)
  and the run accumulates a complete log - without nodes reading or copying the old list.
- State stays **JSON-safe**: `transaction` is `txn.model_dump(mode="json")`, not a Pydantic object.
  That matters when the checkpointer serialises state to SQLite in Lesson 06.
- `llm_error` is different from `invalid`: it means the model call itself failed (Ollama down,
  timeout), not that the email is bad. The pipeline retries such emails later (Lesson 06).

## 3. Nodes are plain functions, closures inject dependencies

```python
# src/expense_agg/graph.py:56-64
def build_graph(cfg: AppConfig, store: Store, llm, profiles: list[BankProfile], checkpointer=None):
    """Wire the nodes together. `llm` is an LLMBackend (or a fake in tests)."""
    by_id = {p.id: p for p in profiles}

    # ------------------------------------------------------------- nodes
    def match_profile(state: PipelineState) -> dict:
        prof = find_profile(profiles, state.get("sender"), state.get("text") or "")
        return {"profile_id": prof.id if prof else None,
                "trace": [f"match_profile: {prof.name if prof else 'no profile'}"]}
```

Nodes are defined *inside* `build_graph`, so they close over `cfg`, `store`, `llm` and `profiles`.
No globals, and tests can pass a `FakeLLM` and a temporary `Store`. Each node returns a **partial
update** - only the keys it changes.

The nodes, in order:

| Node | Lines | Job |
|------|-------|-----|
| `match_profile` | 61-64 | Find a bank profile by sender or body |
| `regex_parse` | 66-75 | Ignore OTPs, else parse with the profile; on `ParseError` record an error |
| `llm_extract` | 77-116 | Structured LLM extraction + grounding checks (Lesson 04); `llm_error` if the call fails; saves good reads from unknown senders as profile samples (Lesson 07) |
| `validate` | 118-131 | Build a `Transaction`; compute the fingerprint as `txn_id` |
| `dedupe` | 133-136 | Stop if `txn_id` already stored |
| `categorize` | 138-156 | User choice -> memory -> rules -> LLM -> fallback |
| `human_review` | 158-173 | `interrupt()` and wait for a person (Lesson 06) |
| `store` | 175-178 | Insert the row |
| `learn` | 180-186 | Update merchant memory if a user chose the category |

Look at `categorize` - the whole deterministic-first strategy in four lines:

```python
# src/expense_agg/graph.py:141-152
if txn.get("category"):  # chosen by the user in the manual form
    guess = cat.Guess(txn["category"], 1.0, "user", "chosen by you")
else:
    guess = cat.from_memory(txn, store.recall) or cat.from_rules(txn, categories)
    if guess is None:
        allowed = cat.allowed_categories(categories, txn["direction"])
        try:
            r = llm.categorize(txn, allowed, store.memory_examples())
            guess = cat.Guess(r["category"], r["confidence"], "llm", r.get("reason", ""))
        except Exception as exc:
            guess = cat.fallback(txn, categories)
            guess.reason = f"LLM unavailable ({type(exc).__name__})"
```

If Ollama is down, the transaction is not lost: it gets the fallback category with confidence
`0.0`, which sends it to the review queue.

## 4. Routing with conditional edges

Routing logic lives in tiny functions that read state and return the **name of the next node**:

```python
# src/expense_agg/graph.py:195-211
def route_after_regex(state: PipelineState) -> str:
    if state.get("status") == "not_transaction":
        return END
    return "validate" if state.get("extracted") else "llm_extract"

def route_after_llm(state: PipelineState) -> str:
    return "validate" if state.get("extracted") and not state.get("status") else END
...
def route_after_categorize(state: PipelineState) -> str:
    confident = state["transaction"]["category_confidence"] >= cfg.review_threshold
    return "store" if confident and not state.get("force_review") else "human_review"
```

Nodes *do work*; routers *decide*. Neither does the other's job. That makes both easy to test.

## 5. Assembling the graph

```python
# src/expense_agg/graph.py:217-235
g = StateGraph(PipelineState)
for name, fn in [
    ("match_profile", match_profile), ("regex_parse", regex_parse), ("llm_extract", llm_extract),
    ("validate", validate), ("dedupe", dedupe), ("categorize", categorize),
    ("human_review", human_review), ("store", store_txn), ("learn", learn),
]:
    g.add_node(name, fn)

g.add_conditional_edges(START, route_source, ["validate", "match_profile"])
g.add_conditional_edges("match_profile", route_after_match, ["regex_parse", "llm_extract"])
g.add_conditional_edges("regex_parse", route_after_regex, ["validate", "llm_extract", END])
...
g.add_conditional_edges("categorize", route_after_categorize, ["store", "human_review"])
g.add_conditional_edges("human_review", route_after_review, ["store", END])
g.add_edge("store", "learn")
g.add_edge("learn", END)
return g.compile(checkpointer=checkpointer)
```

Two details:

- The third argument to `add_conditional_edges` lists **every possible destination**. LangGraph
  cannot look inside your router function, so without this list the rendered diagram would not
  show the branches.
- Even `START` has a conditional edge: manual entries and CSV rows skip parsing and go straight to
  `validate` (`route_source`, `graph.py:189-190`). One graph serves all three sources.

The rendered graph:

```mermaid
flowchart TD
    S([START]) -->|manual / import| validate
    S -->|email / text| match_profile
    match_profile -->|known bank| regex_parse
    match_profile -->|no profile| llm_extract
    regex_parse -->|ok| validate
    regex_parse -->|ParseError| llm_extract
    regex_parse -->|ignored, e.g. OTP| E([END])
    llm_extract -->|extracted| validate
    llm_extract -->|not a transaction / llm_error| E
    validate -->|valid| dedupe
    validate -->|invalid| E
    dedupe -->|new| categorize
    dedupe -->|duplicate| E
    categorize -->|confident and grounded| store
    categorize -->|unsure or force_review| human_review
    human_review -->|category chosen| store
    human_review -->|discarded| E
    store --> learn --> E
```

---

## Run it

**1. Render the graph yourself.**

```powershell
$env:EXPENSE_AGG_HOME = "C:\src\pea-sandbox"
python -c "from expense_agg.config import AppConfig; from expense_agg.db import Store; from expense_agg.graph import build_graph; from expense_agg.profiles import load_profiles; print(build_graph(AppConfig(), Store(), None, load_profiles()).get_graph().draw_mermaid())"
```

Paste the output into <https://mermaid.live> (or a ```` ```mermaid ```` block on GitHub) and
compare it with the diagram above. Passing `llm=None` is fine: drawing does not run any node.

**2. Watch state updates node by node.** Create `scratch_05.py` in the project root:

```python
from expense_agg.pipeline import Pipeline
from tests.conftest import FakeLLM, fixture_text

p = Pipeline(llm=FakeLLM())
payload = {"origin": "email", "source_id": "demo-1", "text": fixture_text("meezan_debit_topup.txt")}
for update in p.graph.stream(payload, {"configurable": {"thread_id": "demo-1"}}, stream_mode="updates"):
    print(update)
```

```powershell
python scratch_05.py
```

Each printed dict is one node's partial update. Notice that `trace` updates contain only that
node's line - the reducer does the appending.

**3. Run the end-to-end tests.**

```powershell
pytest tests\test_pipeline.py -q
```

---

## Exercises

1. **(Easy)** Add `timings: Annotated[list[str], operator.add]` to `PipelineState` and make
   `llm_extract` append `"llm_extract: 12.3s"`. Print it from `expense-agg parse` (`cli.py:133-145`).
2. **(Medium)** Write unit tests for the routers without running the graph. Hint: the routers are
   closures; one approach is to move them to module level with `cfg` as a parameter. Is that
   refactor worth it? Argue both sides.
3. **(Medium)** Add a node `normalize_merchant` between `validate` and `dedupe` that title-cases the
   merchant ("LEOPARDS ABPARA" -> "Leopards Abpara"). What happens to the fingerprint and to
   existing rows? Where is the *right* place for this node - before or after `validate`?
4. **(Stretch)** Add a `budget_alert` node after `store`: if this month's spending in the
   transaction's category exceeds `monthly_budget`, append a line to `trace` and an entry to a new
   `alerts` list in state. Use `analytics.py` for the numbers. Update the Mermaid diagram.

---

## Quiz

1. What does `Annotated[list[str], operator.add]` change compared to `list[str]`?
2. Why are the nodes defined inside `build_graph` instead of at module level?
3. What is the third argument of `add_conditional_edges` for?
4. Which two conditions send a transaction to `human_review`?
5. How does a manual entry skip `match_profile` and the parsers?

<details>
<summary>Answers</summary>

1. Updates to that key are **merged with the reducer** (list concatenation) instead of overwriting,
   so each node appends its own lines.
2. They close over `cfg`, `store`, `llm` and `profiles` - simple dependency injection, which lets
   tests pass a `FakeLLM` and an isolated `Store`.
3. It declares all possible destinations of the router, so LangGraph can validate and draw the edges.
4. Category confidence below `cfg.review_threshold` (default 0.7), or `force_review` set by a failed
   grounding check (`graph.py:209-211`).
5. `route_source` returns `"validate"` when `state["manual"]` is set (`graph.py:189-190`), and
   `validate` reads fields from `manual` instead of `extracted` (`graph.py:119`).

</details>
