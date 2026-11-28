# Blog series writing guide - Personal Expense Aggregator

A plan for a tutorial-style blog series about building the Personal Expense Aggregator. It is for
the author: what to write, in what order, which code and images to show, and how to publish.

Repository: <https://github.com/mwasimmit/personal-expense-aggregator>
Companion course: `course/README.md` (each post can link to the matching lessons).

---

## The one-paragraph pitch

> I built a personal expense tracker that reads my bank's transaction alert emails, turns each one
> into a categorized row in a local database, and shows me a dashboard - without sending a single
> transaction to the cloud. It runs a 3-billion-parameter model (qwen2.5:3b via Ollama) on a
> CPU-only laptop, orchestrated with LangGraph. The interesting part is not the LLM; it is
> everything around it: regex first, so known banks parse instantly with zero model calls; the LLM
> only as a fallback, with every answer checked against the source text; and a human review queue
> that teaches the system so it asks less over time. It even gets faster on its own: after the LLM
> has read a few alerts from a new bank, the app learns a regex profile for that bank (with my
> approval) and stops calling the model for it. This series walks through how it works, what
> broke, and how each failure was fixed - with all the code open source.

Use it (or a shortened form) as the series intro, in the GitHub README, and in the "About" box on
each platform.

## Series at a glance

| # | Working title | Core idea | Length | Course lessons |
|---|---------------|-----------|--------|----------------|
| 1 | My bank emails, my laptop, my LLM | The problem and the hybrid architecture | 1,200-1,800 words | 01 |
| 2 | Teaching a 3B model to read bank alerts | Structured output and grounding checks | 1,800-2,200 | 04 |
| 3 | Your first real LangGraph | StateGraph, reducers, conditional edges | 1,800-2,500 | 02, 05 |
| 4 | Pause, ask, remember | Human-in-the-loop with `interrupt` + `SqliteSaver` | 1,500-2,000 | 06 |
| 5 | Agents that check their own work | Tool-calling Q&A + a profile builder that learns new banks from examples | 1,800-2,200 | 03, 07 |
| 6 | Shipping a local AI app people actually use | Testing with fakes, dashboard, daily scheduling, lessons learned | 1,500-2,000 | 08 |

Publish roughly one post a week. Post 1 must stand alone; every later post starts with a
two-sentence recap and a link back to post 1.

---

## Post 1 - The problem and the architecture

- **Working title:** *My Bank Emails, My Laptop, My LLM: Building a Private Expense Tracker with LangGraph*
- **Alternatives:** *Why I Don't Send Every Email to the LLM* / *Regex First, LLM Second, Human Last: Designing a Local AI App*
- **Hook:** Open with the inbox: hundreds of "PKR 1,650.00 is Debited from your account xxx1234..."
  emails a month, all data, none of it usable. Then the obvious idea ("just ask ChatGPT") and why
  it fails for financial data.
- **Target reader:** Python developers who have used an LLM API and are curious about agents and local models.
- **Key points:**
  - Local-first: data, model and passwords stay on the machine; the mailbox is read-only.
  - The ladder: bank profile regex -> LLM fallback -> human review, for both extraction and categories.
  - The real numbers: regex is instant with zero LLM calls; LLM extraction of an unknown-bank SMS
    took 14-24 s at ~17 tokens/s on a CPU-only laptop.
  - Why LangGraph: a picture of the flow, pause/resume, testable steps.
- **Code to show:** the ASCII flow in the `graph.py` docstring (`graph.py:3-9`); the read-only IMAP
  guard (`email_client.py:123-124`); `Pipeline.process_text` (`pipeline.py:46-61`), briefly.
- **Visuals:** architecture Mermaid diagram (sources -> pipeline graph -> SQLite -> dashboard/Q&A),
  rendered as PNG; `docs/images/dashboard-overview.jpg` as the hero image.
- **Aha moment:** "The most important LLM design decision was deciding when *not* to call it."
- **Call to action:** star the repo, try `expense-agg parse tests\fixtures\meezan_debit_card.txt`,
  subscribe for post 2.
- **Length:** 1,200-1,800 words. A complete draft is in [post-01-draft.md](post-01-draft.md).

## Post 2 - Structured output and grounding

- **Working title:** *Teaching a 3B Model to Read Bank Alerts (and Catching It When It Lies)*
- **Alternatives:** *Structured Output with Ollama: Lessons from a Tiny Model* / *Grounding Checks: The Cheapest Hallucination Defence*
- **Hook:** The model read "Rs. 3,450.50" and confidently answered `"currency": "INR"`.
- **Target reader:** Developers using local models for extraction tasks.
- **Key points:**
  - The provider adapter `get_chat_model` (native Ollama vs OpenAI-compatible) and why `num_ctx` matters.
  - `with_structured_output(..., method="json_schema")` and field descriptions as prompt text.
  - Story: optional fields -> skipped keys, merchant in `reference` -> required-but-nullable fixed it.
  - Story: free-text modes polluted a chart -> `Literal` enum.
  - Grounding: repair the currency, escalate the amount to human review.
  - Story: a runaway generation -> `num_predict` output cap.
- **Code to show:** `get_chat_model` (`llm.py:29-45`), `ExtractedTransaction` (`llm.py:60-78`),
  `extract` (`llm.py:111-119`), grounding block (`graph.py:92-105`), the INR test (`tests/test_pipeline.py:26-37`).
- **Visuals:** Mermaid flow "LLM output -> schema -> currency check -> amount check -> validate";
  a side-by-side of the JSON schema with optional vs required fields.
- **Aha moment:** "A schema guarantees the shape of an answer, not its truth."
- **Call to action:** "Add one grounding check to your own extraction code today"; link to course Lesson 04.
- **Length:** 1,800-2,200 words.

## Post 3 - Your first real LangGraph

- **Working title:** *Your First Real LangGraph: A Nine-Node Pipeline, Line by Line*
- **Alternatives:** *StateGraph Explained with a Real App* / *Reducers, Routers and Nodes: LangGraph Without the Hype*
- **Hook:** "Most LangGraph tutorials stop at a two-node chatbot. Here is one that runs on my money every day."
- **Target reader:** People who know LangChain basics and want to understand LangGraph properly.
- **Key points:**
  - The `Transaction` model and the fingerprint for duplicate-safe storage (brief).
  - `PipelineState` with `total=False` and `operator.add` reducers for `trace`/`errors`.
  - Nodes as closures returning partial updates; routers as tiny `route_*` functions.
  - One graph serves email, manual entry and CSV import (conditional edge from `START`).
  - Rendering with `graph.get_graph().draw_mermaid()`.
- **Code to show:** `PipelineState` (`graph.py:34-53`), `categorize` node (`graph.py:138-156`),
  routers (`graph.py:189-214`), assembly (`graph.py:217-235`), fingerprint (`models.py:58-72`).
- **Visuals:** the full pipeline graph as Mermaid (render from `draw_mermaid()` output); an example
  `trace` printed by `expense-agg parse`.
- **Aha moment:** the trace list - every node appends one line and the reducer builds a free audit log.
- **Call to action:** "Render your own graph" one-liner; link to course Lesson 05.
- **Length:** 1,800-2,500 words.

## Post 4 - Human-in-the-loop

- **Working title:** *Pause, Ask, Remember: Human-in-the-Loop with LangGraph Interrupts*
- **Alternatives:** *The Review Queue That Makes Itself Smaller* / *Durable Agent Pauses with SqliteSaver*
- **Hook:** A 3 a.m. scheduled fetch finds "XYZ TRADERS". The model is 40% sure. What should happen?
- **Target reader:** Developers building agents that must not act on low-confidence guesses.
- **Key points:**
  - `interrupt(payload)` inside `human_review`; what is returned (`__interrupt__`).
  - `SqliteSaver` + deterministic `thread_id`s -> pauses survive restarts and different processes.
  - `Command(resume=...)` and the "node re-runs from the top" rule.
  - Merchant memory: learn only from humans; confidence grows with each confirmation.
  - Failures are not final: an LLM outage gives `llm_error`, the email is retried up to 3 times,
    the old checkpoint is deleted before the retry, and the fetch keeps its search date (`retry_since_date`).
- **Code to show:** `human_review` (`graph.py:158-173`), `Pipeline._run` and `resolve_review`
  (`pipeline.py:37-44`, `73-80`), `learn` (`graph.py:180-186`), the learning test (`tests/test_pipeline.py:58-78`),
  `is_processed` (`db.py:258-264`) and the retry test (`tests/test_resilience.py:62-72`).
- **Visuals:** `docs/images/review-queue.jpg`; a Mermaid sequence diagram (fetch -> pause -> user answers next day -> resume -> remember).
- **Aha moment:** the second transaction from the same merchant is categorized from memory with no LLM call and no question.
- **Call to action:** link to course Lesson 06; invite readers to share how they handle low-confidence agent actions.
- **Length:** 1,500-2,000 words.

## Post 5 - Two more agent patterns

- **Working title:** *Agents That Check Their Own Work: Tool Calling and Generate-Test-Refine on a Laptop*
- **Alternatives:** *Never Let a Small Model Do Arithmetic* / *An Agent That Writes Bank Parsers (and Tests Them)* / *Learning from Examples Beats Asking a Small Model*
- **Hook:** "Ask a 3B model to add up 40 numbers and it will get it wrong. Ask it which tool to call and it will get it right."
- **Target reader:** Developers choosing between agent architectures.
- **Key points:**
  - The Q&A agent: `bind_tools`, `ToolNode`, `tools_condition`; read-only tools over pandas; today's date in the system prompt; `recursion_limit`.
  - Measured: it answered a spending question correctly in ~23 s on CPU.
  - The profile builder: Python writes and tests the regexes; the form they are built from is filled
    first by `infer` (no LLM: find where the already-known values sit in the samples), and only if
    that fails by the LLM, with test errors fed back, max 3 attempts.
  - Story: the LLM-only version produced a signature phrase "null" and currency tokens "00"; the
    test step rejected it. Learning from the LLM's own earlier one-email reads fixed it (see moment 7).
  - Cross-checking: the regex result must agree with the LLM's reads on amount, direction and date.
  - The self-improving loop: LLM reads -> saved samples -> profile suggestion -> human approval ->
    regex. Measured: 3 HBL alerts at ~11-14 s each via LLM, profile inferred in ~0.0 s, next alert
    parsed by regex in 0.03 s with zero LLM calls.
  - A table comparing the three patterns in the project (pipeline, tool loop, refine loop).
- **Code to show:** `make_tools` excerpt (`assistant.py:41-50`), `build_assistant` (`assistant.py:93-112`),
  `infer` node (`profile_builder.py:278-285`), `draft` node with feedback (`profile_builder.py:287-298`),
  routers (`profile_builder.py:311-320`), the cross-check (`profile_builder.py:123-132`), the learning-loop test
  with `NoCallChat` (`tests/test_resilience.py:111-131`).
- **Visuals:** two small Mermaid loops (agent <-> tools; infer -> build_and_test -> draft retry); the
  learning loop as a flow (unknown bank -> LLM -> samples -> suggestion -> approve -> regex); screenshots
  of the Ask page and of a pending suggestion in Settings -> Bank profiles (sandbox data only).
- **Aha moment:** split the job so the LLM only does what is easy to verify, and Python verifies it -
  and before asking a model to *generate* structure, check whether you can *derive* it from examples.
- **Call to action:** "Draft a profile for your bank and open a PR" - link to the exercises.
- **Length:** 1,800-2,200 words.

## Post 6 - Shipping it

- **Working title:** *Shipping a Local AI App You Actually Use Every Day*
- **Alternatives:** *Testing LLM Code Without an LLM* / *Eight Bugs That Taught Me How to Build with Small Models*
- **Hook:** "34 tests, no model running. Here is how."
- **Target reader:** Developers moving from demo to daily-use tool.
- **Key points:**
  - `FakeLLM` and dependency injection; recording calls to assert the LLM was *not* used.
  - Resilience tests: a fake that raises proves retries and give-up; `NoCallChat` proves a learned
    profile needs no LLM (`tests/test_resilience.py`).
  - Isolated data folder per test (`EXPENSE_AGG_HOME`).
  - CLI + Streamlit as thin layers over one `Pipeline`; `st.cache_resource`.
  - Running daily: `expense-agg watch`, Windows Task Scheduler, `doctor`.
  - A recap of the lessons learned (see the list below).
- **Code to show:** `FakeLLM` (`tests/conftest.py:25-45`), `test_known_bank_never_calls_llm`
  (`tests/test_pipeline.py:8-14`), the `schtasks` command from course Lesson 08.
- **Visuals:** `docs/images/dashboard-charts.jpg`, `docs/images/transactions.jpg`; a terminal screenshot of `pytest` passing.
- **Aha moment:** every production bug became a fake-model test that reproduces it.
- **Call to action:** contribute a bank profile; follow for a possible follow-up on evaluation datasets.
- **Length:** 1,500-2,000 words.

---

## Social posts (max 280 characters each)

1. *Post 1:* I built an expense tracker that reads my bank alert emails and categorizes them with a local LLM - nothing leaves my laptop. The trick: regex first, LLM only as fallback, a human when unsure. Part 1 of a LangGraph series: [link] #LangGraph #Ollama #Python
2. *Post 2:* My 3B model read "Rs. 3,450.50" and said the currency was INR. Structured output gives you valid JSON, not true JSON. How grounding checks catch small-model mistakes: [link] #LLM #Ollama #AI
3. *Post 3:* Most LangGraph tutorials stop at a two-node chatbot. Here is a nine-node pipeline with reducers, routers and conditional edges that processes my real expenses every day, explained line by line: [link] #LangGraph #Python
4. *Post 4:* When my agent is only 40% sure, it pauses, saves its state to SQLite and asks me - maybe the next day. My answer is remembered, so it never asks about that merchant again. Human-in-the-loop with LangGraph: [link] #AgenticAI
5. *Post 5:* Never let a small model do arithmetic. My Q&A agent calls pandas tools for exact numbers, and a second agent drafts bank parsers, tests them and fixes its own mistakes. It learns new banks from its own reads: [link] #LangGraph #LocalLLM
6. *Post 6:* 34 tests, no LLM running. How I test an LLM app with a fake model, schedule it to run daily, and the bugs that shaped the design: [link] #Python #Testing #AI

## SEO keywords

Primary: `LangGraph tutorial`, `local LLM`, `Ollama structured output`, `human in the loop LangGraph`,
`personal finance app Python`, `expense tracker LLM`.

Secondary: `LangGraph interrupt`, `SqliteSaver checkpointer`, `LangGraph StateGraph example`,
`qwen2.5 3b`, `LLM grounding check`, `hallucination prevention`, `tool calling agent`,
`ToolNode tools_condition`, `privacy-first AI`, `local-first software`, `bank email parsing`,
`Streamlit dashboard`, `testing LLM applications`, `agentic AI project`, `Pakistan fintech`, `PKR`.

Use the primary keyword in the title or subtitle, the first paragraph and one heading. Add alt
text to every image.

## Lessons learned - as narrative moments

Each of these is a mini-story: **what I expected -> what happened -> how I noticed -> the fix ->
the general lesson.** Use them as section openers or pull-quotes.

1. **The merchant that moved into the wrong field** *(post 2)*
   I made the extraction fields optional to be "flexible". The 3B model took the flexibility: it
   skipped keys and put the merchant name into `reference`. I noticed because merchants were
   missing from the dashboard. Fix: every field required but nullable, so the model answers each
   key in order. *Lesson: with small models, strict schemas beat flexible ones.*
2. **Rs. is not always rupees from India** *(post 2)*
   For "Rs. 3,450.50" the model answered INR - reasonable worldwide, wrong for a Pakistani user.
   Fix in two layers: tell the model the home currency in the prompt, and a grounding check that
   rejects any currency not literally in the text. *Lesson: prompts reduce errors; checks catch the rest.*
3. **The salary that became a transfer** *(post 3 or 5)*
   A salary credit arrived via "Funds Transfer". The keyword rule matched the mode before the payer,
   and my income chart showed zero salary. Fix: search what the money was *for* (merchant,
   description) before *how it moved* (mode). *Lesson: deterministic rules need priorities too - and a regression test.*
4. **Fifteen ways to say "card"** *(post 2)*
   The model wrote modes like "HBL Debit Card" and "payment", and my payment-method chart grew a
   new slice for each. Fix: a `Literal` enum of nine allowed modes. *Lesson: if a value feeds a
   chart or a group-by, make it an enum.*
5. **The call that never came back** *(post 2 or 6)*
   One extraction never returned - the model kept generating. Fix: a hard output cap (`num_predict`)
   plus a timeout. *Lesson: every LLM call needs a token budget and a deadline.*
6. **The DLL that could not be found** *(post 6)*
   On Windows the app failed to import a compiled dependency. The cause was not the code: the venv
   sat in a very long folder path. Fix: keep the project and venv in a short path. *Lesson: when a
   fresh install fails mysteriously on Windows, check path length first.*
7. **The profile that said "null"** *(post 5 - the self-improving pipeline)*
   I asked qwen2.5:3b to look at three HBL alerts and describe the format so Python could build a
   regex profile. It answered with the signature phrase "null" and currency tokens "00". The test
   step rejected the profile every time - the safety net worked, the generator did not. The fix was
   to notice I already knew the answers: the LLM had read each alert correctly, one at a time, in
   the main pipeline. Plain Python found where those known values sat in the text; the profile was
   inferred in ~0.0 s, cross-checked against the LLM's reads, approved by me, and the next HBL alert
   parsed by regex in 0.03 s with zero LLM calls (the three LLM reads took ~11-14 s each). The app
   now gets faster the longer it runs. *Lesson: learning from examples beats asking a small model
   to generate structure - and two independent methods that agree are worth more than one clever one.*
   Possible section heading: "A pipeline that makes itself faster".
8. **The email that was lost because Ollama was closed** *(post 4 or 6)*
   A scheduled fetch ran while the model was not running. The extraction failed, the email was
   marked processed as `invalid`, and the next run skipped it for good. Fix: a separate `llm_error`
   status with up to 3 attempts, a clean checkpoint thread for each retry, a pre-flight LLM check,
   and a fetch window that keeps its start date until the failures succeed. *Lesson: an outage
   should cause a delay, never data loss - and "failed" needs more than one status.*

## Publishing checklist

Before each post goes live:

- [ ] Link to the repository (<https://github.com/mwasimmit/personal-expense-aggregator>) near the top and in the call to action.
- [ ] Every command is copy-pasteable and was re-run on a clean checkout (`pip install -e ".[dev]"`, `pytest`, `expense-agg ...`).
- [ ] Code excerpts match the current code; include `file:line` references or permalinks to a tagged commit (line numbers drift).
- [ ] Numbers are only the measured ones: ~17 tokens/s; 14-24 s per LLM extraction; regex instant with zero LLM calls; Q&A ~23 s; ~11-14 s per HBL alert via LLM, profile inferred in ~0.0 s, learned profile parses in 0.03 s; 34 tests (the earlier 26 ran in ~10 s - re-measure before quoting a time). State the hardware (CPU-only, 16 GB RAM laptop).
- [ ] Screenshots come from `docs/images/` or from a **sandbox** data folder (`EXPENSE_AGG_HOME`) with fake data.
- [ ] **Privacy:** never show real bank data. Use only the masked fixtures (`xxx1234`, `TID:000001`, `03001234567`, merchants from `tests/fixtures/`). No real email address, account number, balance, salary figure or phone number - check images, terminal output and code blocks, including the browser tab and the sidebar.
- [ ] Diagrams rendered to PNG/SVG for platforms that do not render Mermaid (Medium, LinkedIn); keep the Mermaid source in the repo.
- [ ] Alt text on all images; title under ~60 characters; meta description ~150 characters.
- [ ] Links to the previous and next posts and to the matching course lesson.
- [ ] Canonical URL set when cross-posting (see below).

## Where to publish

| Platform | Strengths | Notes |
|----------|-----------|-------|
| **Personal site** (e.g. Hugo/Astro on GitHub Pages) | You own the content and the canonical URL | Publish here first; renders Mermaid with a plugin |
| **dev.to** | Developer audience, good for tutorials, supports canonical URL and series | Use the series feature; tags `langgraph`, `python`, `ai`, `tutorial` |
| **Hashnode** | Custom domain blog for free, canonical URL, good SEO | Can be the "personal site" if you do not want to host one |
| **Medium** | Large general audience, publications such as *Towards Data Science* / *Level Up Coding* | No Mermaid - upload images; use "Import a story" to keep the canonical link |
| **LinkedIn articles** | Professional network, recruiters, Pakistani tech community | Shorter version (800-1,200 words) with a link to the full post |

Suggested flow: publish on your own site or Hashnode -> cross-post to dev.to and Medium with the
canonical URL -> share on LinkedIn and X with the social post -> post the repo in relevant
communities (r/LangChain, r/LocalLLaMA, LangChain Discord) once, with a short explanation rather than just a link.
