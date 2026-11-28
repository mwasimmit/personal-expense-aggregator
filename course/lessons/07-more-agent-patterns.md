# Lesson 07 - More agent patterns: tool calling and generate-test-refine

**Time:** ~120 minutes
**Files:** `src/expense_agg/assistant.py`, `src/expense_agg/analytics.py`, `src/expense_agg/profile_builder.py`, `src/expense_agg/pipeline.py` (`suggest_profiles`, `accept_suggestion`), `tests/test_resilience.py`

## Learning objectives

After this lesson you can:

- Build a **tool-calling agent** with `bind_tools`, `ToolNode` and `tools_condition`, and explain the agent loop.
- Design tools so a small model **cannot get numbers wrong**: it fetches exact figures, it never computes them.
- Build a **generate -> test -> refine** loop in which Python verifies the LLM's work and feeds errors back.
- Put a cheap **learning-from-examples** step before the LLM, and cross-check two independent methods.
- Close a self-improvement loop with a **human approval** step (pending suggestions).
- Decide which of the three patterns in this project (pipeline, tool loop, refine loop) fits a new problem.

---

## Three graphs, three patterns

| Pattern | File | Who decides the next step? | Loop? |
|---------|------|----------------------------|-------|
| Pipeline with branches | `graph.py` | Your router functions | No (fixed DAG + human pause) |
| Tool-calling agent | `assistant.py` | **The LLM** (which tool, or answer) | Yes, until no tool call |
| Infer, then generate-test-refine | `profile_builder.py` | A **Python test** of the inferred or LLM-drafted profile | Yes, until it passes or runs out of attempts |

---

## Part A - "Ask your money": a tool-calling agent

The module docstring sets the rule:

> The model never writes SQL and never does arithmetic itself. It can only call a few safe,
> read-only tools that return exact numbers ... then explain them in words. (`assistant.py:3-5`)

A 3B model adding up 40 transactions will get it wrong. pandas will not.

### The tools

Tools are plain functions with a docstring and type hints, wrapped with `@tool`. They close over
the `Store`, so the model never sees a connection or a file path:

```python
# src/expense_agg/assistant.py:41-50
def make_tools(store: Store):
    """Tools close over the store so the LLM never sees connection details."""

    def frame(start: str | None = None, end: str | None = None) -> pd.DataFrame:
        return an.load_frame(store, start, end)

    @tool
    def spending_by_category(month: str) -> str:
        """Total spending per category for one month. month format: YYYY-MM."""
        return _records(an.by_category(frame(), month))
```

The docstring and parameter types become the tool schema the model reads, so "month format:
YYYY-MM" is an instruction to the model. The six tools (`assistant.py:47-86`) are all read-only
wrappers around `analytics.py`, the same functions the dashboard uses - one source of truth for
numbers.

### The agent loop

```python
# src/expense_agg/assistant.py:93-112 (abridged)
def build_assistant(cfg: AppConfig, store: Store, model=None):
    tools = make_tools(store)
    llm = (model or get_chat_model(cfg.llm)).bind_tools(tools)
    system = SystemMessage(
        f"You are a careful personal finance assistant. Today is {date.today().isoformat()}; "
        ...
        "Always call a tool to get numbers - never guess or calculate totals yourself. "
        ...
    )

    def agent(state: ChatState) -> dict:
        return {"messages": [llm.invoke([system, *state["messages"]])]}

    g = StateGraph(ChatState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, ["tools", END])
    g.add_edge("tools", "agent")
    return g.compile()
```

```mermaid
flowchart LR
    S([START]) --> A[agent<br/>LLM with tools bound]
    A -->|AIMessage has tool_calls| T[tools<br/>ToolNode runs them]
    T -->|ToolMessages| A
    A -->|no tool calls: final answer| E([END])
```

- `ChatState` has one key, `messages`, with the `add_messages` reducer (`assistant.py:89-90`), which
  appends new messages to the conversation.
- `bind_tools` sends the tool schemas with every call.
- `ToolNode` executes every tool call in the last AI message and returns `ToolMessage`s.
- `tools_condition` is the prebuilt router: tools if the last message has tool calls, else `END`.
- The system prompt includes **today's date and the current month**, so "this month" can be turned
  into `YYYY-MM` without guessing.

A safety limit stops runaway loops:

```python
# src/expense_agg/assistant.py:119
result = graph.invoke({"messages": messages}, {"recursion_limit": 12})
```

On the author's CPU-only laptop, the agent answered a spending question correctly in about
**23 seconds**. Almost all of that is model time: a tool-using answer needs at least two model
calls (choose the tool, then explain the result), while the pandas query itself is instant.

---

## Part B - The profile builder: generate -> test -> refine

Writing a bank profile (Lesson 03) by hand needs regex skill. Can an agent do it? Small local
models are **bad at writing regexes** (`profile_builder.py:12`). So the design splits the work.
Every strategy fills in the same small form, `ProfileDraft` (`profile_builder.py:36-50`): bank
name, currency tokens, which words mean debit or credit, a signature phrase, the date format,
which label holds the merchant...

- **Python builds the regexes** from the form (`draft_to_profile`, `profile_builder.py:75-101`),
  and adds the sender domain to the profile's match rules. For example
  `format_to_regex("%d-%b-%Y")` produces `\d{1,2}\-[A-Za-z]{3}\-\d{4}` (`tests/test_misc.py:64-65`).
- **Python tests the profile** on every sample (`check_profile`, `profile_builder.py:104-133`),
  including a grounding check that the parsed amount appears in the text.
- Who fills in the form? First **plain Python, from examples** (`infer`); only if that fails, **the
  LLM** (`draft`), with test failures fed back to it.

### B1. A story: learning from examples beats asking a small model

The first version had only the `draft` node. On the author's laptop, `qwen2.5:3b` was given three
HBL card alerts and asked to fill in `ProfileDraft`. It answered with the signature phrase
`"null"` and the currency tokens `["00"]`. The profile was useless - and the test step **correctly
rejected it** every time. The safety net worked; the generator did not.

The fix was to notice that we already knew the answers. Each of those three alerts had been read
by the LLM earlier, one at a time, in the main pipeline - and reading **one** email is a task a
3B model does well. Those reads are saved (more in B4). With the correct amount, date, merchant
and direction of each sample in hand, finding *where* they sit in the text is a plain search
problem. `infer_draft` (`profile_builder.py:178-247`) does it with no LLM:

| Field | How it is inferred |
|-------|--------------------|
| `currency_tokens` | The word right before the known amount (`Rs.`, `PKR`) (lines 186-196) |
| `signature_phrase` | Longest run of 3-8 digit-free words shared by all samples (`_common_phrase`, lines 160-170) |
| `debit_words` / `credit_words` | Words from `DEBIT_VOCAB` / `CREDIT_VOCAB` present in every sample of that direction; overlap = give up (lines 137-139, 198-205) |
| `date_format` | The first entry of `DATE_FORMATS` whose regex finds a string that parses to the known date (lines 207-222) |
| `merchant_keys` / `merchant_after_word` | The `Key :` label whose value is the known merchant, else the one word before it (lines 224-235) |

Measured result: the three HBL alerts took about **11-14 s each** through the LLM; the profile was
inferred in **~0.0 s**, passed its tests and was accepted; the next HBL alert was parsed by regex
in **0.03 s** with **zero** LLM calls. The lesson generalizes: before asking a model to *generate*
structure, check whether you can *derive* it from examples you already trust.

### B2. The graph: infer -> build_and_test -> draft

```python
# src/expense_agg/profile_builder.py:278-285
def infer(state: BuilderState) -> dict:
    try:
        d = infer_draft(state["samples"], state.get("expected") or [], state.get("sender"))
    except Exception:
        d = None
    if d is None:
        return {"log": ["infer: not enough evidence -> ask the LLM"]}
    return {"draft": d.model_dump(), "log": ["infer: drafted from known fields (no LLM)"]}
```

```python
# src/expense_agg/profile_builder.py:287-298
def draft(state: BuilderState) -> dict:
    if structured is None:
        raise RuntimeError("no model available for drafting")
    samples = "\n\n".join(f"--- sample {i} ---\n{s.strip()}" for i, s in enumerate(state["samples"], 1))
    prompt = f"Sample alert emails from one bank:\n\n{samples}"
    if state.get("problems"):
        prompt += ("\n\nYour previous answer produced these problems when tested:\n- "
                   + "\n- ".join(state["problems"])
                   + f"\nPrevious answer: {state.get('draft')}\nFix the answer.")
    result = structured.invoke([SystemMessage(SYSTEM), HumanMessage(prompt)])
    attempt = state.get("attempts", 0) + 1
    return {"draft": result.model_dump(), "attempts": attempt, "log": [f"attempt {attempt}: drafted"]}
```

```python
# src/expense_agg/profile_builder.py:311-320
def route(state: BuilderState) -> str:
    if state.get("passed") or state.get("attempts", 0) >= MAX_ATTEMPTS:
        return END
    return "draft"

def route_start(state: BuilderState) -> str:
    return "infer" if state.get("expected") else "draft"

def route_after_infer(state: BuilderState) -> str:
    return "build_and_test" if state.get("draft") else "draft"
```

```mermaid
flowchart LR
    S([START]) -->|expected fields known| I[infer<br/>Python, no LLM]
    S -->|raw samples only| D[draft<br/>LLM answers ProfileDraft]
    I -->|draft found| B[build_and_test<br/>Python builds regexes, parses and cross-checks every sample]
    I -->|not enough evidence| D
    D --> B
    B -->|all samples pass| E([END])
    B -->|attempts >= 3| E
    B -->|problems: retry with feedback| D
```

The cheap path comes first; the LLM is the fallback, not the default. `infer` does not count as an
attempt, so an inferred draft that fails its tests still leaves the LLM three tries. The error
messages are written **for the model**: "signature phrase not found - pick a phrase present in
every sample" (`profile_builder.py:113`) tells it how to fix the answer, not just that it failed.

### B3. Two independent methods must agree

A profile can parse every sample and still be wrong - for example with the debit and credit words
swapped, every purchase becomes "money received". So when `expected` (the LLM's earlier reads) is
available, `check_profile` also compares the regex result with it:

```python
# src/expense_agg/profile_builder.py:123-132
if expected and n <= len(expected):
    exp = expected[n - 1]
    if exp.get("amount") is not None and abs(float(exp["amount"]) - fields["amount"]) > 0.01:
        problems.append(f"sample {n}: amount {fields['amount']} but expected {exp['amount']}")
    if exp.get("direction") and exp["direction"] != fields["direction"]:
        problems.append(f"sample {n}: direction {fields['direction']} but expected {exp['direction']} "
                        "- check debit_words / credit_words")
    if exp.get("txn_date") and exp["txn_date"] != fields.get("txn_date"):
        problems.append(f"sample {n}: date {fields.get('txn_date')} but expected {exp['txn_date']} "
                        "- check date_format")
```

An LLM reading free text and a regex built from a template fail in very different ways. When both
give the same amount, direction and date on every sample, that agreement is strong evidence.
`test_profile_that_disagrees_with_llm_reads_is_rejected` (`tests/test_resilience.py:134-141`)
swaps the words and expects three "direction credit but expected debit" problems.

### B4. Closing the loop: from LLM reads to an approved profile

The agent no longer waits for you to collect sample files. The pipeline feeds it:

1. **Collect.** When `llm_extract` reads an email from an unknown sender and the grounding checks
   pass, it saves the text and the extracted fields to `llm_samples`, keyed by the sender's domain
   (`models.sender_key()`, e.g. `alerts@hbl.com` -> `hbl.com`) (`graph.py:109-114`).
2. **Draft.** After each fetch, `Pipeline.suggest_profiles()` (`pipeline.py:88-110`) runs the agent
   for every sender with 3+ samples (`db.py:288-301`), passing the samples *and* the `expected`
   fields, so it starts at `infer`. A passing profile is saved in `profile_suggestions` as
   `pending`; a failing one as `failed`, and it is retried once 3 more samples have arrived.
3. **Approve.** A human decides. The Overview page shows a banner (`dashboard/app.py:72-75`), and
   Settings -> Bank profiles shows the YAML with Accept / Reject (`dashboard/app.py:485-497`); in
   the terminal, `expense-agg profile suggestions` (`cli.py:292-307`). `expense-agg profile suggest`
   runs step 2 on demand.
4. **Use.** `accept_suggestion()` writes the YAML to your user profiles folder and
   `reload_profiles()` rebuilds the graph (`pipeline.py:112-130`). The next email from that sender
   goes `match_profile -> regex_parse` and never reaches the LLM.

```mermaid
flowchart LR
    U[unknown bank email] --> L[llm_extract<br/>~11-14 s]
    L -->|grounded read| S[(llm_samples)]
    S -->|3 per sender| A[profile builder<br/>infer -> build_and_test]
    A -->|passed| P[(profile_suggestions: pending)]
    P -->|you accept| Y[user profile YAML]
    Y --> R[regex_parse<br/>0.03 s, no LLM]
```

This is the same human-in-the-loop idea as Lesson 06, one level up: the agent proposes, Python
verifies, a person approves, and the system gets faster. `test_llm_reads_become_a_profile_after_approval`
(`tests/test_resilience.py:111-131`) runs the whole loop with a `NoCallChat` model whose `invoke`
raises - proof that inference needed no LLM - and then checks that the next HBL alert is parsed by
regex with no `extract` call.

The manual path still exists: `expense-agg profile draft s1.txt s2.txt` runs the agent on raw sample
files (no `expected`, so it starts at `draft`), and saves the profile only after you confirm
(`cli.py:272-277`).

---

## Run it

```powershell
$env:EXPENSE_AGG_HOME = "C:\src\pea-sandbox"
# Make sure the sandbox has some data (Lessons 01 and 06 added a few rows).
Measure-Command { expense-agg ask "How much did I spend in November 2026, by category?" | Out-Host }
```

Then try the profile builder on two fake SMS-style alerts:

```powershell
Set-Content -Encoding utf8 -Path s1.txt -Value "Dear Client, your HBL Debit Card ending 4321 was used for Rs. 3,450.50 at CHASE UP F-10 on 27/11/2026 14:22."
Set-Content -Encoding utf8 -Path s2.txt -Value "Dear Client, your HBL Debit Card ending 4321 was used for Rs. 999.00 at KFC BLUE AREA on 28/11/2026 20:05."
expense-agg profile draft s1.txt s2.txt
```

Read the log: how many attempts were needed? (With raw files there is no `expected`, so this is
the LLM-only path from story B1 - a 3B model may well fail here.) If you save the profile, re-run
`expense-agg profile test s1.txt` - the SMS now parses with **no LLM**. The pure parts are tested
without a model in `test_drafted_profile_parses_sms_style_alert` (`tests/test_misc.py:68-81`).

To watch the automatic path instead, run the learning-loop test, which needs no Ollama:

```powershell
pytest tests/test_resilience.py -k "profile or inference" -v
```

---

## Exercises

1. **(Easy)** Ask the agent a question no tool can answer ("What is my credit card limit?"). Does it
   admit it, or invent something? Improve the system prompt and compare.
2. **(Medium)** Add a tool `spending_by_mode(month: str)` (card vs ATM vs transfer) using pandas in
   `analytics.py`. Write a unit test for the analytics function, and test the tool by calling it
   directly (`tool.invoke({"month": "2026-11"})`).
3. **(Medium)** Print the full message list returned by `ask()` (it returns `(answer, messages)`).
   Identify each `AIMessage` with `tool_calls`, each `ToolMessage`, and the final answer. Draw the
   sequence.
4. **(Stretch)** Make the profile builder check one more thing: `check_profile` should also verify
   that the parsed **date** appears in the text (via `date_example`). Write a test using a
   hand-made `ProfileDraft`, as in `tests/test_misc.py:68-81`, where the draft has the wrong date format.
5. **(Easy)** Your bank writes "Amount **debited** via **POS**" or "**billed**". Add the missing words
   to `DEBIT_VOCAB` (`profile_builder.py:137-138`) and write a test that calls `infer_draft` on
   three such samples with hand-written `expected` dicts and asserts the word is in
   `draft.debit_words`. Why must a word never appear in both vocabularies (lines 204-205)?
6. **(Medium)** Make the sample threshold configurable: add `profile_min_samples: int = 3` to
   `AppConfig` (`config.py:67-72`), use it in `fetch_and_process` when it calls
   `pipeline.suggest_profiles()` and as the default of `expense-agg profile suggest`, and add a
   test with a threshold of 2. What is the trade-off of a lower number?

---

## Quiz

1. In the Q&A agent, who decides whether to call a tool - the code or the model?
2. Why do the tools return pre-computed totals instead of raw rows for the model to add up?
3. What do `ToolNode` and `tools_condition` do?
4. Why does the profile builder not ask the LLM to write the regexes?
5. What ends the refine loop?
6. Why does the builder try `infer` before `draft`, and where do the "known values" come from?

<details>
<summary>Answers</summary>

1. The model: `tools_condition` routes to `tools` only if the model's message contains tool calls.
2. Small models are unreliable at arithmetic; pandas totals are exact. The model only explains them.
3. `ToolNode` executes the tool calls from the last AI message and returns `ToolMessage`s;
   `tools_condition` routes to `"tools"` if there are tool calls, else to `END`.
4. Small local models write poor regexes. They can answer simple questions copied from the text;
   Python turns those into regexes deterministically and tests them.
5. All samples pass (`passed`), or `attempts` reaches `MAX_ATTEMPTS` (3) (`profile_builder.py:311-314`).
6. Locating values you already know is deterministic, instant and reliable; asking a 3B model to
   generate the structure produced junk ("null", "00"). The known values are the LLM's earlier
   one-email-at-a-time reads, saved in `llm_samples` - which also gives `check_profile` an
   independent second method to cross-check against.

</details>
