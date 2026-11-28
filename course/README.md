# Building a Local-First Agentic App with LangGraph

*A hands-on course built around the **Personal Expense Aggregator** project*
Repository: <https://github.com/mwasimmit/personal-expense-aggregator>

The Personal Expense Aggregator reads bank transaction alert emails over IMAP, extracts the
transactions, categorizes them, asks you when it is unsure, stores everything in SQLite and
shows a Streamlit dashboard. It runs on a **local** Ollama model (`qwen2.5:3b` by default) on a
CPU-only laptop, so your bank data never leaves your machine.

It also gets **faster over time**: alerts from an unknown bank are read by the LLM, and after a
few good reads the app learns a regex profile for that bank (you approve it), so later alerts are
parsed instantly with no LLM call.

In this course you study a complete, working agentic application instead of toy snippets.
Each lesson takes one part of the codebase, explains the idea behind it, walks through the real
code, has you run it, and then asks you to change it.

---

## What you will learn

By the end of the course you will be able to:

1. Design a **hybrid pipeline**: deterministic code first (regex, rules, memory), an LLM only
   where it adds value, and a human for the cases neither can settle.
2. Model data with **Pydantic** and store it in **SQLite** with idempotent, duplicate-safe writes.
3. Talk to a **local LLM** through a provider adapter, get **structured output** with a JSON
   schema, and protect yourself from hallucinations with **grounding checks**.
4. Build a **LangGraph `StateGraph`**: typed state, reducers, nodes, conditional edges, and
   rendering the graph as a diagram.
5. Add **human-in-the-loop** with `interrupt()`, persist paused runs with `SqliteSaver`, and
   resume them with `Command(resume=...)`.
6. Build two more agent patterns: a **tool-calling Q&A agent** and a
   **generate -> test -> refine** loop that first tries to learn from examples, and close a
   self-improvement loop (LLM reads -> regex profile -> human approval).
7. Test LLM code **without an LLM** using fakes, and ship the app as a CLI + dashboard that
   runs every day.

## Prerequisites

- Comfortable with Python (functions, classes, type hints, virtual environments).
- Basic LLM ideas: prompts, tokens, temperature, "the model can be wrong".
- No prior LangGraph experience needed.
- A computer with ~8 GB RAM (16 GB recommended). No GPU needed.

## Setup (do this before Lesson 1)

All commands are written for **Windows PowerShell**. On macOS/Linux, use `source .venv/bin/activate`
and `export VAR=value` instead.

1. **Install Python 3.10 or newer** from <https://python.org>.
2. **Install Ollama** from <https://ollama.com> and start it. Then download the model (about 1.9 GB):

   ```powershell
   ollama pull qwen2.5:3b
   ```

3. **Get the code and install it** in editable mode with the dev extras:

   ```powershell
   git clone https://github.com/mwasimmit/personal-expense-aggregator.git C:\src\pea
   cd C:\src\pea
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```

   > **Keep the project (and its `.venv`) in a short path** such as `C:\src\pea`. On Windows a
   > virtual environment inside a very long folder path can fail with a DLL load error caused by
   > the path length limit. This happened during development of this project.

4. **Use a sandbox data folder for the course.** The app keeps its config and databases in a
   per-user data folder. Point it somewhere disposable so experiments never touch real data:

   ```powershell
   $env:EXPENSE_AGG_HOME = "C:\src\pea-sandbox"
   ```

   Set this in every new terminal you open for the course (`config.py` reads it in `app_home()`).

5. **Run the tests.** They use a fake LLM, so they pass even when Ollama is not running:

   ```powershell
   pytest
   ```

   Expected: `34 passed`, in a few seconds to tens of seconds depending on your machine.

6. **Check the moving parts:**

   ```powershell
   expense-agg doctor
   ```

   This checks Python, the database, the bank profiles, Ollama, the model, and sends one test
   extraction prompt to the model.

## Lessons

| # | Lesson | Main files | Time |
|---|--------|-----------|------|
| 01 | [The problem and the architecture](lessons/01-problem-and-architecture.md) | `graph.py` (docstring), `pipeline.py` | 60 min |
| 02 | [The data model and SQLite storage](lessons/02-data-model-and-sqlite.md) | `models.py`, `db.py` | 75 min |
| 03 | [Bank profiles and regex parsing](lessons/03-bank-profiles-and-regex.md) | `profiles.py`, `bank_profiles/meezan.yaml`, `categorize.py` | 90 min |
| 04 | [Talking to a local LLM](lessons/04-talking-to-a-local-llm.md) | `llm.py`, `config.py`, `graph.py` (`llm_extract`) | 120 min |
| 05 | [Building the LangGraph StateGraph](lessons/05-building-the-stategraph.md) | `graph.py` | 120 min |
| 06 | [Human-in-the-loop and persistence](lessons/06-human-in-the-loop-and-persistence.md) | `graph.py`, `pipeline.py`, `db.py`, `email_client.py` (retries) | 90 min |
| 07 | [More agent patterns](lessons/07-more-agent-patterns.md) | `assistant.py`, `profile_builder.py`, `pipeline.py` (profile suggestions) | 120 min |
| 08 | [Dashboard, CLI, testing and running it daily](lessons/08-dashboard-cli-testing-ops.md) | `cli.py`, `dashboard/`, `tests/`, `email_client.py` | 90 min |

Total: about 13 hours of guided work, plus exercises.

Larger, open-ended projects are collected in [exercises/README.md](exercises/README.md).

## How to use each lesson

Every lesson has the same shape:

1. **Read** - learning objectives, the concept, then a code walkthrough. Code excerpts are short
   and always carry a `file:line` reference. Open the file in your editor and read the full
   function around each excerpt.
2. **Run** - exact commands to see the code working. Run them; do not just read them.
3. **Exercise** - 2-4 exercises from easy to hard. Work on a git branch so you can compare and reset.
4. **Quiz** - a few questions; the answers are hidden in a collapsible block at the bottom.

Tips:

- Keep `pytest` green. After each change, run `pytest -q`. If you change behaviour on purpose,
  update or add a test in the same commit.
- Use the `trace` that every pipeline run returns. `expense-agg parse <file>` prints it. It tells
  you which nodes ran and why.
- Never commit real bank emails. Use the masked fixtures in `tests/fixtures/` (account
  `xxx1234`, reference `TID:000001`, phone `03001234567`) or write your own fake ones.

## Terminology used throughout

| Term | Meaning in this project |
|------|-------------------------|
| **Bank profile** | A YAML file (e.g. `bank_profiles/meezan.yaml`) describing how to recognise and regex-parse one bank's alerts. |
| **Pipeline graph** | The LangGraph `StateGraph` built in `graph.py:build_graph`. One run turns one email/SMS/manual entry into one stored transaction. |
| **Grounding check** | A test that a value returned by the LLM actually appears in the source text. |
| **Review queue** | Transactions paused at the `human_review` node, waiting for the user to pick a category. |
| **Merchant memory** | The `merchant_memory` table: merchant -> category mappings learned from the user's answers. |
| **Profile suggestion** | A bank profile the agent drafted from saved LLM reads (`llm_samples`), waiting in `profile_suggestions` for you to accept or reject. |
| **Fingerprint** | A hash of the transaction's key fields, used as its primary key to detect duplicates. |

## Grading and project ideas

Suggested grading for a taught version of the course:

| Component | Weight | What is assessed |
|-----------|--------|------------------|
| Lesson exercises (best 6 of 8 lessons) | 30% | Working code, a test for each change, `pytest` green |
| Quizzes | 10% | Short answers, in class or online |
| Mid-course mini project (after Lesson 4) | 20% | A bank profile for a new bank + fixtures + tests, or an extraction evaluation set |
| Final project | 40% | One larger exercise from [exercises/README.md](exercises/README.md), with a short write-up |

Final project rubric (out of 40):

- **Correctness (12)** - it works on the provided fixtures and on at least 3 new masked samples.
- **Design (10)** - fits the existing architecture: deterministic first, LLM only where needed,
  grounded LLM output, new graph nodes return partial state updates.
- **Tests (8)** - uses the `FakeLLM` pattern; no test needs Ollama.
- **Write-up (6)** - one page: what you built, a Mermaid diagram, one thing that went wrong and how you fixed it.
- **Privacy (4)** - no real personal data anywhere in code, fixtures, screenshots or the write-up.

Project ideas (details in [exercises/README.md](exercises/README.md)): a profile for another
Pakistani bank, a recurring-payments detector node, an LLM monthly-summary node,
Telegram/SMS ingestion, multi-currency conversion, an extraction evaluation dataset with an
accuracy metric.
