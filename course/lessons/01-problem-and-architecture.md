# Lesson 01 - The problem and the architecture

**Time:** ~60 minutes
**Files:** `src/expense_agg/graph.py` (module docstring), `src/expense_agg/pipeline.py`, `src/expense_agg/email_client.py`

## Learning objectives

After this lesson you can:

- Explain the problem the app solves and why "just send everything to an LLM" is the wrong design.
- Describe the **regex-first, LLM-fallback, human-last** strategy and when each layer runs.
- Explain what "local-first" means for privacy, cost and speed, using real numbers from this project.
- Name the main modules and trace one email from the mailbox to the dashboard.

---

## 1. The problem

Many banks send an email or SMS for every transaction. A Meezan Bank alert looks like this
(masked fixture `tests/fixtures/meezan_debit_card.txt`):

```text
PKR 1,650.00 is Debited from your account xxx1234 with the following details:

Mode : for card used

Merchant Name : LEOPARDS ABPARA

Transaction Date : 26-Nov-2026

Transaction Time : 17:15
```

Hundreds of these arrive every month. They contain everything you need for a budget, but they
sit in your inbox as text. The goal: **turn each alert into one clean, categorized row in a
database**, without typing anything, and without sending your financial data to a cloud service.

## 2. Why not "send every email to an LLM"?

That is the first idea most people have. It has four problems:

| Problem | What it means here |
|---------|--------------------|
| **Speed** | On the author's CPU-only laptop `qwen2.5:3b` generates ~17 tokens/s. LLM extraction of one unknown-bank SMS took **14-24 seconds**. A regex parses a Meezan email **instantly**, with **zero LLM calls**. |
| **Accuracy** | A 3B model makes small mistakes: wrong currency, merchant in the wrong field, a made-up amount. A regex written for a known format is either right or fails loudly. |
| **Cost / privacy** | A cloud LLM would see every transaction you make. A local model does not, but it is slow. |
| **Testability** | Deterministic code gives the same answer every time; you can unit-test it. |

So the app uses a ladder: the cheapest reliable method first, the LLM only when that fails,
and a human only when the LLM is not confident.

```mermaid
flowchart LR
    A[Bank alert text] --> B{Known bank?<br/>bank profile matches}
    B -- yes --> C[Regex parse<br/>instant, exact]
    B -- no --> D[LLM extract<br/>14-24 s, checked]
    C -- parse failed --> D
    C --> E{Category}
    D --> E
    E -- merchant memory / keyword rule --> F[Store]
    E -- LLM confident --> F
    E -- LLM unsure or failed a check --> G[Ask the human<br/>review queue]
    G --> F
```

The same ladder applies twice: once for **extraction** (regex -> LLM) and once for
**categorization** (merchant memory -> keyword rules -> LLM -> human).

The ladder also **climbs itself**: the system gets faster over time. Mail from an unknown bank
goes to the LLM (~11-14 s per HBL alert on the author's laptop); after three good LLM reads the
app infers a regex profile from them and, once you approve it, the next alert from that bank is
parsed by regex in 0.03 s with no LLM call. Your answers in the review queue do the same for
categories (merchant memory). Lessons 06 and 07 show how.

## 3. Local-first

"Local-first" here means:

- **Data stays on your machine.** Transactions live in a single SQLite file in your user data
  folder (`config.py`, `db_path()`). Passwords live in the OS keyring (`credentials.py`), never in
  `config.yaml`.
- **The model runs locally** through Ollama. The default `qwen2.5:3b` is ~1.9 GB and runs on a CPU.
- **The mailbox is read-only.** `email_client.py` opens the folder with `readonly=True`
  (`email_client.py:129`) and fetches bodies with `BODY.PEEK[]` (`email_client.py:136`), so nothing
  is marked as read, moved or deleted. It also refuses to run without a list of bank sender
  addresses:

```python
# src/expense_agg/email_client.py:123-124
if not cfg.senders:
    raise RuntimeError("No bank sender addresses configured (email.senders). Refusing to scan the whole inbox.")
```

Design takeaway: **privacy is a set of concrete code decisions**, not a slogan.

## 4. The architecture in one picture

```mermaid
flowchart TB
    subgraph Sources
        IMAP[Bank alert emails<br/>email_client.py]
        MAN[Manual entry / pasted SMS<br/>cli.py, dashboard]
        CSV[CSV / Excel import<br/>importers.py]
    end
    subgraph Core
        PIPE[Pipeline<br/>pipeline.py]
        GRAPH[Pipeline graph<br/>graph.py - LangGraph]
        PROF[Bank profiles<br/>profiles.py + YAML]
        CAT[Categorizer<br/>categorize.py]
        LLM[LLM backend<br/>llm.py -> Ollama]
    end
    subgraph Storage
        DB[(expenses.db<br/>db.py Store)]
        CK[(checkpoints.db<br/>SqliteSaver)]
    end
    subgraph Outputs
        DASH[Streamlit dashboard<br/>dashboard/app.py]
        ASK[Q&A agent<br/>assistant.py]
        XLS[Excel export<br/>export.py]
    end
    IMAP --> PIPE
    MAN --> PIPE
    CSV --> PIPE
    PIPE --> GRAPH
    GRAPH --> PROF
    GRAPH --> CAT
    GRAPH --> LLM
    GRAPH --> DB
    PIPE --> CK
    DB --> DASH
    DB --> ASK
    DB --> XLS
```

Every source ends up as the same `Transaction` model (Lesson 02) and goes through the same
**pipeline graph** (Lesson 05). The graph's own docstring is the best one-screen summary of the
whole app:

```text
# src/expense_agg/graph.py:3-9
START --manual entry--------------------------------------------> validate
START --email/text--> match_profile --known bank--> regex_parse --ok--> validate
                                    --unknown-----> llm_extract --ok--> validate
                      regex_parse --failed--> llm_extract
validate --> dedupe --new--> categorize --confident--> store --> learn --> END
                                        --unsure-----> human_review (interrupt) --> store
(not a transaction / invalid / duplicate / discarded all end the run early)
```

(The docstring predates one more early exit: if the model cannot be reached, `llm_extract` ends
the run with `llm_error`, and the email is retried on the next fetch - Lesson 06.)

## 5. Tracing one email

1. `fetch_and_process` (`email_client.py:155-198`) checks that the LLM is reachable, fetches new
   messages from the configured senders and calls `pipeline.process_text(...)` for each one.
2. `Pipeline.process_text` (`pipeline.py:46-61`) skips messages it has seen before, then runs
   the graph with a `thread_id` derived from the message ID:

```python
# src/expense_agg/pipeline.py:50-58
if self.store.is_processed(source_id):
    return {"status": "already_processed"}
thread_id = f"msg:{source_id}"
# A retry after an LLM error must start from a clean state, not the old checkpoint.
self.checkpointer.delete_thread(thread_id)
result = self._run(
    {"origin": origin, "source_id": source_id, "sender": sender, "subject": subject, "text": text},
    thread_id=thread_id,
)
```

3. The graph matches a bank profile, parses, validates, deduplicates, categorizes and stores.
4. If the graph paused for a human, `_run` records the question in the review queue
   (`pipeline.py:40-43`).
5. The dashboard reads the database and draws charts.
6. After the fetch, `pipeline.suggest_profiles()` checks whether any unknown sender now has enough
   LLM-read emails to propose a regex profile for your approval (Lesson 07).

Two different "seen before?" checks exist: `processed_messages` (same **email**) and the
transaction **fingerprint** (same **transaction**, even if it arrives in a different email).
Lesson 02 covers both.

---

## Run it

Make sure your sandbox data folder is set (see the course README):

```powershell
$env:EXPENSE_AGG_HOME = "C:\src\pea-sandbox"
```

**1. A known bank - no LLM.**

```powershell
expense-agg parse tests\fixtures\meezan_debit_card.txt
```

You should see a `stored:` line for PKR 1,650.00 at LEOPARDS ABPARA, followed by the trace
(`match_profile: Meezan Bank`, `regex_parse: ok`, ..., `categorize: Services & Courier via rule (0.90)`).
It is instant, and Ollama does not need to be running.

Run the same command again. The result is `already_processed`: the file path is used as the
`source_id`, and that source was already recorded.

**2. An unknown bank - the LLM fallback.** (Ollama must be running.)

```powershell
Set-Content -Path hbl_sms.txt -Encoding utf8 -Value "Your HBL card was used for Rs. 3,450.50 at CHASE UP F-10 on 27/11/2026"
Measure-Command { expense-agg parse hbl_sms.txt | Out-Host }
```

No bank profile matches, so the trace shows `match_profile: no profile` and then `llm_extract`.
Compare the time with step 1. On a CPU-only laptop expect tens of seconds.

**3. Look at the database.**

```powershell
expense-agg export C:\src\pea-sandbox\out.xlsx
```

Open the Excel file and find your two transactions.

---

## Exercises

1. **(Easy)** Run `expense-agg parse` on all four Meezan fixtures (`meezan_credit_salary.txt`,
   `meezan_debit_atm.txt`, `meezan_debit_card.txt`, `meezan_debit_topup.txt`). For each one, write
   down the category and which method chose it (`rule`, `memory`, `llm`...). Which ones would have
   needed the LLM if the keyword lists in `default_categories.yaml` were empty?
2. **(Easy)** Run `expense-agg parse tests\fixtures\meezan_otp.txt`. Then copy the file to
   `otp2.txt` (a new path, so it is not `already_processed`) and run
   `expense-agg parse otp2.txt --sender alerts@meezanbank.com`. Explain from the two traces why
   the paths through the graph differ, and which one called the LLM.
   (Hint: `meezan.yaml` matches by sender *or* body; `test_not_a_transaction` in `tests/test_pipeline.py:48`.)
3. **(Medium)** Draw your own architecture diagram (paper or Mermaid) for a variant of the app that
   reads **WhatsApp** bank messages instead of email. Which boxes change and which stay the same?
4. **(Stretch)** Estimate: if you receive 300 alerts a month and 10% are from banks without a
   profile, how much model time per month does the regex-first design save compared to "LLM for
   everything", using the 14-24 s measurement? Write two sentences on what that means for a
   `watch` loop running every 15 minutes.

---

## Quiz

1. Name the three layers of the extraction/categorization ladder, in order.
2. Why does the app refuse to fetch email when `email.senders` is empty?
3. What is the difference between `already_processed` and `duplicate`?
4. Where are the IMAP password and the transactions stored?
5. Give two reasons a regex beats a 3B LLM for a known bank format.

<details>
<summary>Answers</summary>

1. Deterministic code first (bank profile regex for extraction; merchant memory and keyword rules
   for categories), then the LLM, then the human (review queue).
2. Privacy: it must never scan the whole inbox, only the bank's alert emails
   (`email_client.py:123-124`).
3. `already_processed` means this exact **source** (email Message-ID / file / text hash) was handled
   before (`pipeline.py:50-51`). `duplicate` means a **different** source produced a transaction with
   the same fingerprint, e.g. a forwarded copy (`graph.py:133-136`).
4. The password is in the OS keyring via `keyring` (`credentials.py`); transactions are in a local
   SQLite file `expenses.db` in the app data folder (`config.py`, `db_path()`).
5. Any two of: instant vs 14-24 s; exact and repeatable; fails loudly instead of guessing;
   unit-testable; no hallucinated currency or amount.

</details>
