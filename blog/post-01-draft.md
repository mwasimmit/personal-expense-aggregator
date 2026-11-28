---
title: "My Bank Emails, My Laptop, My LLM: Building a Private Expense Tracker with LangGraph"
subtitle: "Part 1 - The problem, and why the most important LLM decision was when not to call it"
tags: [langgraph, ollama, python, local-llm, agentic-ai]
status: DRAFT - author to edit
---

# My Bank Emails, My Laptop, My LLM: Building a Private Expense Tracker with LangGraph

*Part 1 of a series on building a local-first, agentic expense tracker. Code:
[github.com/mwasimmit/personal-expense-aggregator](https://github.com/mwasimmit/personal-expense-aggregator)*

<!-- HERO IMAGE: docs/images/dashboard-overview.jpg (sandbox data only) -->

Every time I pay for something, my bank sends me an email. It looks like this:

```text
PKR 1,650.00 is Debited from your account xxx1234 with the following details:

Mode : for card used

Merchant Name : LEOPARDS ABPARA

Transaction Date : 26-Nov-2026

Transaction Time : 17:15
```

*(All examples in this series are masked test fixtures - no real account data.)*

Hundreds of these arrive every month. Together they are a complete record of where my money goes:
amount, date, time, merchant, how I paid. And yet they just sit in my inbox. If I want to know how
much I spent on groceries in November, I either scroll and add things up, or I give up.

So I built a tool that reads those alerts, turns each one into a clean, categorized row in a
database, asks me when it is unsure, and shows me a dashboard. It is free, open source, and runs
entirely on my laptop - including the language model.

This series explains how it works, with all the code, and - more usefully - what broke along the
way and how I fixed it. This first post covers the problem and the architecture.

## The obvious idea, and why I didn't do it

The obvious 2026 solution is: "Forward every bank email to an LLM and ask it for JSON."

It would work, mostly. But I had four problems with it.

**1. Privacy.** A cloud LLM would see every transaction I make: where I shop, when, how much I
earn. That is exactly the data I least want to send anywhere. So the model had to be local.

**2. Speed.** A local model on my laptop is not fast. I use `qwen2.5:3b` through
[Ollama](https://ollama.com) on a CPU-only, 16 GB laptop. It generates roughly **17 tokens per
second**. Extracting one transaction from an unknown bank's SMS took **14 to 24 seconds**. Fine
once; painful for hundreds of emails.

**3. Accuracy.** A 3-billion-parameter model makes small, confident mistakes. In my testing it
read "Rs. 3,450.50" and decided the currency was Indian rupees. For a budget, "mostly right" is
not good enough - one invented amount ruins a month's totals.

**4. Testability.** I wanted to change the code without fear. LLM output is hard to unit-test.
Deterministic code is easy.

The conclusion surprised me: **the most important LLM design decision in this project was deciding
when *not* to call the LLM.**

## The ladder: regex first, LLM second, human last

My bank's alerts always have the same format. For a format you know, a few regular expressions
beat any language model: they are instant, exact, and they fail loudly instead of guessing. So the
app works like a ladder - the cheapest reliable method first, a more expensive one only when the
cheaper one cannot answer:

<!-- DIAGRAM: render this Mermaid to PNG for Medium/LinkedIn -->

```mermaid
flowchart LR
    A[Bank alert] --> B{Known bank?}
    B -- yes --> C[Regex parse - instant]
    B -- no --> D[Local LLM extract - checked]
    C -- failed --> D
    C --> E{Category}
    D --> E
    E -- memory or keyword rule --> F[Save]
    E -- LLM confident --> F
    E -- unsure --> G[Ask me]
    G --> F
```

**Step 1: bank profiles.** For each bank, a small YAML file describes how to recognise its alerts
and where each field is: which regex finds the amount, which words mean "debit", which
`Key : Value` line holds the merchant. Meezan Bank, the first supported bank, is parsed this way.
Result: Meezan emails are processed **instantly, with zero LLM calls**. The test suite even
asserts that the model is never touched for them.

**Step 2: the LLM fallback.** If no profile matches - a different bank, an SMS someone pasted in,
or a template change that breaks the regex - the text goes to the local model, which must answer
in a strict JSON schema. And then the app *checks* the answer: every value the model returns must
actually appear in the original text. If the currency is not in the text, it is replaced with my
home currency. If the amount is not in the text, the transaction is held for me to confirm. That
is how the "INR" mistake gets caught (post 2 is all about this).

And the fallback does not stay a fallback forever. Every good LLM read from an unknown bank is
saved; after three of them, the app works out a regex profile for that bank from those reads and
asks me to approve it. On my laptop, three HBL alerts took about 11-14 seconds each through the
LLM; the profile was learned in a fraction of a second, and the next HBL alert was parsed by regex
in 0.03 seconds with no LLM call. The app gets faster the longer it runs (post 5).

**Step 3: categories, same ladder.** First, *merchant memory*: have I filed this merchant before?
Then keyword rules: "chase up" means Groceries, "leopards" means Services & Courier. Only if both
fail does the LLM suggest a category, with a confidence score.

**Step 4: the human.** If the model is not confident - or failed a check - the transaction is not
saved silently. It goes to a **review queue**, and the app asks me. My answer is remembered, so the
next transaction from that merchant is categorized from memory, with no LLM call and no question.
The review queue shrinks over time; I am teaching it without writing rules.

## Local-first, concretely

"Privacy-first" is easy to write on a landing page. Here is what it means in this codebase:

- **The model runs locally** via Ollama. The default `qwen2.5:3b` is about 1.9 GB.
- **Transactions live in one SQLite file** in the user's data folder. Excel and CSV are produced
  from it on demand.
- **The email password lives in the operating system's keyring** (Windows Credential Manager,
  macOS Keychain), never in a config file.
- **The mailbox is read-only.** The folder is opened read-only and messages are fetched without
  being marked as read. And the app refuses to run without a list of bank sender addresses:

```python
# src/expense_agg/email_client.py
if not cfg.senders:
    raise RuntimeError("No bank sender addresses configured (email.senders). Refusing to scan the whole inbox.")
```

It never scans your whole inbox - only mail from your bank.

## Why LangGraph?

I could have written all of this as one long function with a lot of `if` statements. Instead, the
core is a [LangGraph](https://github.com/langchain-ai/langgraph) `StateGraph`: nine small nodes
connected by edges, some of them conditional. The module's docstring is the best summary of the
whole app:

```text
START --manual entry--------------------------------------------> validate
START --email/text--> match_profile --known bank--> regex_parse --ok--> validate
                                    --unknown-----> llm_extract --ok--> validate
                      regex_parse --failed--> llm_extract
validate --> dedupe --new--> categorize --confident--> store --> learn --> END
                                        --unsure-----> human_review (interrupt) --> store
```

Three things made the graph worth it:

1. **I can see the flow.** LangGraph can render the graph as a diagram, so the architecture
   documentation is generated from the code itself.
2. **Pause and resume.** The `human_review` step uses LangGraph's `interrupt()`. The run stops, its
   state is saved to SQLite, and it can be resumed hours later from the dashboard - in a different
   process. With a plain function call stack, that is very hard. (Post 4.)
3. **Every step leaves a trace.** Each node appends one line to a shared `trace` list, so every
   transaction comes with a readable log of what happened: which profile matched, whether the LLM
   was used, why a category was chosen.

The same graph also handles manual entries ("I paid 850 in cash for coffee") and CSV imports:
they skip the parsing nodes and join at `validate`, so every transaction is validated,
de-duplicated and categorized the same way.

## What you get

At the end of the pipeline there is a Streamlit dashboard: monthly spending vs income, spending by
category, top merchants, budgets, the review queue, a page to add cash expenses or paste an SMS,
and an "Ask" page where a small tool-calling agent answers questions such as "How much did I spend
on food this month?" using exact numbers from the database. (On my laptop it answered that kind of
question correctly in about 23 seconds.)

<!-- IMAGE: docs/images/dashboard-charts.jpg -->
<!-- IMAGE: docs/images/review-queue.jpg -->

There is also a CLI. Two commands are enough to see the core idea:

```powershell
pip install -e ".[dev]"
expense-agg parse tests\fixtures\meezan_debit_card.txt
```

The second command parses a masked sample email with the regex profile. No model needed; the
answer is instant. Run the test suite with `pytest` - all 34 tests pass
without Ollama running, because the tests use a fake LLM. (Post 6 explains that trick.)

## What's next

In this series I will go through the project piece by piece:

1. **This post** - the problem and the architecture.
2. **Teaching a 3B model to read bank alerts** - structured output, JSON schemas, grounding
   checks, and the bugs: optional fields, "INR", free-text payment modes, a generation that never ended.
3. **Your first real LangGraph** - state, reducers, nodes and conditional edges, line by line.
4. **Pause, ask, remember** - human-in-the-loop with interrupts and a SQLite checkpointer.
5. **Agents that check their own work** - a tool-calling Q&A agent and an agent that writes bank
   parsers, tests them and fixes its own mistakes - and learns new banks from the LLM's own reads.
6. **Shipping it** - testing without an LLM, the dashboard, and running it every day.

If you want to try it, the code is on GitHub:
**[github.com/mwasimmit/personal-expense-aggregator](https://github.com/mwasimmit/personal-expense-aggregator)**.
It currently supports Meezan Bank (Pakistan) out of the box, and any other bank through the LLM
fallback. If your bank sends alert emails, a bank profile for it is a great first contribution -
there is even an agent that drafts one for you, from the emails the LLM has already read.

A star on the repo helps others find it. And if you have built something similar - or decided
*not* to use an LLM for part of your app - I would like to hear about it in the comments.

<!--
AUTHOR NOTES (delete before publishing)
- Word count target 1,200-1,800. Current draft is in range; trim "What you get" if needed.
- Add a one-line personal note in the intro: why you started (e.g. a month you could not explain).
- Replace image placeholders; screenshots must use sandbox/fake data only.
- Render the Mermaid diagram to PNG for Medium and LinkedIn.
- Link "post 2" etc. once published; set canonical URL when cross-posting.
-->
