# Project exercises

Larger, open-ended projects for after the lessons (or as the final project, see the grading
section in [../README.md](../README.md)). Each one is sized for roughly 4-12 hours.

**Rules for every project**

- Follow the house style: deterministic code first, the LLM only where it adds value, a grounding
  check on anything the LLM returns, a human for what is left.
- New graph nodes are plain functions that return **partial** state updates; routing goes in
  `route_*` functions with explicit destination lists.
- Every change has tests that run **without Ollama** (use `FakeLLM` from `tests/conftest.py`).
  `pytest` stays green.
- **No real personal data.** Use masked values only (`xxx1234`, `TID:000001`, `03001234567`,
  made-up merchants). Never commit real emails, statements or screenshots of real accounts.
- Hand in: code, tests, and a one-page write-up with a Mermaid diagram of what you changed.

| # | Project | Main skills | Difficulty |
|---|---------|-------------|------------|
| 1 | Profile for another Pakistani bank | Bank profiles, regex, generate-test-refine | Medium |
| 2 | Recurring payments detector node | Graph nodes, pandas, state design | Medium |
| 3 | LLM monthly summary node | Structured output, grounding of numbers | Medium |
| 4 | Telegram / SMS ingestion | New source, reuse of the pipeline graph | Medium-Hard |
| 5 | Multi-currency conversion | Data model change, migration, analytics | Hard |
| 6 | Extraction evaluation dataset and accuracy metric | Evaluation, model comparison | Medium-Hard |
| 7 | Smarter review queue (batch answers) | Interrupts, UX | Medium |

---

## 1. A bank profile for another Pakistani bank

**Goal:** make alerts from a second bank (e.g. HBL, UBL, Bank Alfalah, MCB, Allied, a digital bank
or a wallet) parse with **zero LLM calls**.

Steps:

1. Write 3-5 **masked** sample alerts that follow the real format of that bank (replace every
   number, name and ID with fake values). Save them as `tests/fixtures/<bank>_*.txt`.
2. Run the profile-builder agent:

   ```powershell
   expense-agg profile draft tests\fixtures\<bank>_1.txt tests\fixtures\<bank>_2.txt tests\fixtures\<bank>_3.txt
   ```

   (Alternative: process the samples with the bank's sender address; after 3 LLM reads the app
   infers a profile itself - `expense-agg profile suggest`, then `expense-agg profile suggestions`.
   See Lesson 07.)
3. Review the generated YAML by hand. Add `mode_labels` and an OTP/promotion `ignore_regex`.
4. Copy it into `src/expense_agg/bank_profiles/<bank>.yaml` and write tests like
   `tests/test_profiles.py`.
5. Add an end-to-end test like `test_known_bank_never_calls_llm`.

**Done when:** every fixture parses with `expense-agg profile test`, `FakeLLM.calls == []`, and your
write-up reports how many refine attempts the agent needed and what you fixed by hand.

**Extension:** keep one sample out of the agent's input and check that the profile still parses it
(does the profile generalise?).

## 2. Recurring payments detector

**Goal:** flag transactions that look like subscriptions or regular bills (same merchant, similar
amount, roughly monthly).

- Add a function in `analytics.py`, e.g. `recurring_candidates(df, min_occurrences=3, amount_tolerance=0.1)`,
  using `merchant_key` from `models.py` to group merchants. Pure pandas, no LLM.
- Add a graph node `detect_recurring` after `store` (before `learn`, or in parallel - justify it) that
  appends a trace line such as `recurring: looks like a monthly payment to 'jazz prepaid'`.
- Show a "Recurring payments" table on the dashboard.

**Done when:** tests cover monthly, weekly and "not recurring" cases, plus one near-miss (same
merchant, very different amounts).

## 3. LLM monthly summary node

**Goal:** a short, friendly monthly summary ("You spent 12% more on Food & Dining than last month...").

- Compute every number with `analytics.py` first (`kpis`, `by_category`, `monthly_totals`).
- Ask the LLM only to **write** the text, from a JSON of facts, with structured output such as
  `{"headline": str, "bullets": list[str]}`.
- **Grounding check:** every number in the generated text must appear in the facts JSON (after
  formatting). If one does not, retry once with the error as feedback, then fall back to a
  template-based summary.
- Build it as a small graph: `compute_facts -> write_summary -> check_numbers -> (retry | END)`.

**Done when:** a `FakeLLM` that invents a number is caught by a test, and the dashboard or
`expense-agg summary --month 2026-11` shows the result.

## 4. Telegram / SMS ingestion

**Goal:** accept bank alerts that arrive as SMS, forwarded to the app through a Telegram bot (or an
SMS-forwarder app that posts to a local endpoint).

- Write `telegram_client.py` that polls the bot for new messages (Bot API `getUpdates`) and calls
  `pipeline.process_text(text, sender=..., source_id=f"tg:{update_id}", origin="manual")`.
- Only accept messages from **your own** chat ID (configurable); ignore everything else.
- Store the bot token with `credentials.py` (keyring), never in `config.yaml`.
- Add a CLI command `expense-agg telegram --watch`.

**Done when:** tests use a fake Telegram client (no network), the same message is never processed
twice, and the write-up explains the privacy trade-off of routing SMS through Telegram's servers.

## 5. Multi-currency conversion

**Goal:** support transactions in USD/EUR/AED etc. and report totals in the home currency.

- Add `amount_home` (and the rate used) to the data model and schema. Write a **migration** for
  existing databases (`ALTER TABLE ... ADD COLUMN`) that runs on `Store` start-up.
- Rates come from a local, user-editable table (`fx_rates(date, currency, rate)`) with a CSV import;
  optionally fetch from a free API, but the app must work offline.
- Decide and document: does the currency belong in the fingerprint? (See the Lesson 02 exercise.)
- Update `analytics.py` so every total uses `amount_home`.

**Done when:** tests cover a missing rate (the transaction goes to the review queue, it is not
silently converted at 1.0), and the dashboard KPIs are in the home currency.

## 6. Extraction evaluation dataset and accuracy metric

**Goal:** measure how good the LLM fallback really is, and compare models.

- Create `eval/extraction.jsonl` with **30+ masked** alert texts from several banks and formats,
  each with the expected fields (`amount`, `currency`, `direction`, `date`, `merchant`, `mode`, or
  `is_transaction: false`).
- Write `eval/run_extraction_eval.py` that calls `LLMBackend.extract` (plus the same grounding
  logic as `llm_extract`) on every case and reports:
  - per-field accuracy (exact match; merchant with case-insensitive match),
  - whole-record accuracy,
  - `is_transaction` precision/recall,
  - mean and p95 latency.
- Compare at least two models from `RECOMMENDED_MODELS` (`llm.py:194-199`), e.g. `qwen2.5:3b` and
  `llama3.2:3b`, and one prompt change.
- Re-create one historical bug: make every field optional again and measure the difference.

**Done when:** the script prints a table and saves a CSV; the write-up states which model you
would choose for a 16 GB CPU-only laptop and why. Keep this script out of the normal `pytest` run
(it needs Ollama).

## 7. Smarter review queue

**Goal:** fewer clicks when many reviews pile up.

- Group pending reviews by `merchant_key`; answering one group resumes **every** thread in it with
  the same `Command(resume=...)`.
- Add "always use this category for this merchant" (writes merchant memory directly) vs "just this once".
- Show the LLM's reason and the grounding notes from the trace next to each item.

**Done when:** a test creates three paused threads for the same merchant and resolves them with one
call; `pending_reviews()` is empty afterwards and merchant memory has `times_confirmed == 3`.
