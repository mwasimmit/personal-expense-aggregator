# Architecture

This document explains how the Personal Expense Aggregator works, from an email
arriving in your inbox to a bar on the dashboard. All diagrams are Mermaid and
render directly on GitHub.

- [1. Big picture](#1-big-picture)
- [2. Design principles](#2-design-principles)
- [3. The pipeline graph (LangGraph)](#3-the-pipeline-graph-langgraph)
- [4. Human-in-the-loop review](#4-human-in-the-loop-review)
- [5. Categorization](#5-categorization)
- [6. Talking to the LLM](#6-talking-to-the-llm)
- [7. Email fetching](#7-email-fetching)
- [8. Data model](#8-data-model)
- [9. The two helper agents](#9-the-two-helper-agents)
- [10. Dashboard](#10-dashboard)
- [11. Code map](#11-code-map)

---

## 1. Big picture

```mermaid
flowchart LR
    subgraph Sources
        M[(Mailbox<br/>IMAP, read-only)]
        F[Manual form<br/>or pasted SMS]
        C[CSV / Excel<br/>statement]
    end
    subgraph App["expense-agg (your laptop)"]
        P["Pipeline graph<br/>(LangGraph)"]
        L["Local LLM<br/>(Ollama)"]
        DB[("SQLite<br/>expenses.db")]
        CK[("SQLite<br/>checkpoints.db")]
        A["Q&A agent"]
    end
    subgraph Outputs
        D[Streamlit dashboard]
        X[Excel / CSV export]
    end
    M --> P
    F --> P
    C --> P
    P <-->|only when needed| L
    P --> DB
    P <--> CK
    DB --> D
    DB --> X
    DB --> A
    A <--> L
    D -->|you answer review questions| P
```

Everything runs locally. Nothing is sent to any cloud service: the LLM is
served by Ollama on `localhost`, the data lives in two SQLite files in your user
data folder, and the email password sits in the operating system's keyring.

## 2. Design principles

| Principle | What it means in the code |
|---|---|
| **Deterministic first, LLM second** | Known banks are parsed by regex *bank profiles* (`profiles.py`). Categories come from your past choices and keyword rules (`categorize.py`). The LLM is the fallback, not the default. On a CPU-only laptop this is the difference between instant and ~20 seconds per email. |
| **Never trust LLM output blindly** | Structured output with a JSON schema; Pydantic validation; *grounding checks* (the amount and currency must appear in the original text); an enum of allowed categories and payment modes. |
| **Ask when unsure** | Low confidence sends the transaction to a *review queue*. The graph pauses (`interrupt`) and resumes when you answer. |
| **Learn from corrections** | Every answer is stored in *merchant memory* and used first next time. The same merchant is never asked about twice. |
| **One shape for all sources** | Email, manual entry and CSV import all become the same `Transaction` and go through the same graph. |
| **Idempotent** | Processed emails are remembered by Message-ID and transactions are deduplicated by a fingerprint, so running `fetch` twice is safe. |
| **Failures are retried** | If the LLM is down, the email is kept for the next run instead of being lost. |
| **Gets faster over time** | Good LLM reads from an unknown bank become a regex profile (after your approval), so later emails skip the LLM. |
| **Swappable model** | `get_chat_model()` returns any LangChain chat model: native Ollama by default, or any OpenAI-compatible server. |

## 3. The pipeline graph (LangGraph)

One graph run turns one raw item (an email, an SMS, a form, a CSV row) into at
most one stored transaction. The graph is defined in
[`src/expense_agg/graph.py`](../src/expense_agg/graph.py).

```mermaid
flowchart TD
    S([START]) -->|manual / CSV row| V
    S -->|email or SMS text| MP[match_profile]
    MP -->|known bank| RP[regex_parse]
    MP -->|unknown sender/format| LE[llm_extract]
    RP -->|parsed| V[validate]
    RP -->|regex failed| LE
    RP -->|OTP / promo| E1([END: not_transaction])
    LE -->|is a transaction| V
    LE -->|not a transaction / LLM error| E2([END])
    V -->|valid| DD[dedupe]
    V -->|invalid| E3([END: invalid])
    DD -->|new| CAT[categorize]
    DD -->|seen before| E4([END: duplicate])
    CAT -->|confident| ST[store]
    CAT -->|unsure, or grounding check failed| HR[["human_review<br/>(interrupt - graph pauses)"]]
    HR -->|you chose a category| ST
    HR -->|you discarded it| E5([END: discarded])
    ST --> LR[learn]
    LR --> E6([END: stored])

    classDef llm fill:#fde7dc,stroke:#eb6834;
    classDef human fill:#dcebfb,stroke:#2a78d6;
    class LE llm;
    class HR human;
```

*Orange = may call the LLM. Blue = waits for a human. `categorize` also calls the
LLM, but only when memory and rules both fail.*

You can print the exact graph LangGraph compiled with `expense-agg graph`.

### State

The state is a `TypedDict` (`PipelineState`). Each node returns only the keys it
changes. Two keys use a **reducer** (`Annotated[list[str], operator.add]`), so
every node *appends* to them instead of overwriting them:

* `trace`: a readable log of what each node decided. It is shown in the
  dashboard under "What the agent did".
* `errors`: problems, e.g. `regex_parse: transaction date not found`.

### Nodes

| Node | Job | LLM? |
|---|---|---|
| `match_profile` | Find a bank profile whose sender domain or body regex matches. | no |
| `regex_parse` | Extract fields using the profile. Skips OTP/promo mails by the profile's `ignore_regex`. | no |
| `llm_extract` | Read an unknown format into `ExtractedTransaction` (JSON schema), then run **grounding checks**. Saves good reads as samples for profile learning; on LLM failure returns `llm_error` (retried later). | yes |
| `validate` | Build the Pydantic `Transaction`; reject bad dates, negative amounts, etc. | no |
| `dedupe` | Stop if the fingerprint already exists in the database. | no |
| `categorize` | User choice, then merchant memory, then keyword rules, then LLM (see §5). | sometimes |
| `human_review` | `interrupt()`: pause and wait for your answer. | no |
| `store` | Insert into SQLite. | no |
| `learn` | If a human chose the category, remember merchant → category. | no |

### Routing

Every branch is a small `route_*` function used with
`add_conditional_edges`. For example:

```python
def route_after_categorize(state):
    confident = state["transaction"]["category_confidence"] >= cfg.review_threshold
    return "store" if confident and not state.get("force_review") else "human_review"
```

## 4. Human-in-the-loop review

```mermaid
sequenceDiagram
    autonumber
    participant F as fetch / form
    participant P as Pipeline
    participant G as Graph
    participant CK as checkpoints.db
    participant DB as expenses.db
    participant U as You (dashboard or CLI)

    F->>P: process_text(email)
    P->>G: invoke(state, thread_id="msg:<Message-ID>")
    G->>G: ... categorize -> confidence 0.45
    G->>CK: save state (checkpoint)
    G-->>P: result with __interrupt__ {transaction, suggestion, choices}
    P->>DB: pending_reviews += thread_id
    Note over G,CK: The graph is paused. The process may even exit.
    U->>P: resolve_review(thread_id, "Groceries")
    P->>G: invoke(Command(resume={"category": "Groceries"}), thread_id)
    G->>CK: load state
    G->>G: human_review returns -> store -> learn
    G->>DB: insert transaction, remember merchant
    P->>DB: remove pending review
```

Key ideas:

* **`interrupt(value)`** inside `human_review` stops the run and hands `value`
  (the transaction, the suggested category and the allowed choices) to the
  caller.
* **The checkpointer** (`SqliteSaver` on `checkpoints.db`) saves the state, so
  the answer can come minutes or days later, from another process (the
  dashboard), even after a reboot.
* **`thread_id`** identifies the paused run: `msg:<Message-ID>` for emails and
  `manual:<uuid>` for form entries.
* **`Command(resume=...)`** continues the run. The value becomes the return
  value of `interrupt()`.

## 5. Categorization

```mermaid
flowchart TD
    T[Transaction] --> U{Category chosen<br/>in the form?}
    U -->|yes| R1[source = user<br/>confidence 1.0]
    U -->|no| M{Merchant memory<br/>has this merchant?}
    M -->|yes| R2[source = memory<br/>0.90 - 0.99]
    M -->|no| K{Keyword in merchant /<br/>description?}
    K -->|yes| R3[source = rule<br/>0.90]
    K -->|no| K2{Keyword in<br/>payment mode?}
    K2 -->|yes| R3
    K2 -->|no| L[LLM picks from allowed<br/>categories - enum]
    L --> R4[source = llm<br/>model's confidence]
    L -. LLM down .-> R5[Other, confidence 0<br/>-> review]
```

* **Allowed categories depend on direction.** A debit can only be `expense` or
  `transfer` categories; a credit only `income` or `transfer`.
* **Whole-word keyword matching**, longest keyword wins: `atm` does not match
  "treatment".
* **The merchant beats the mode.** A salary paid by "Funds Transfer" is still
  Salary (`AGPRPKKA` matches before `funds transfer` is considered).
* **Merchant key normalization** (`models.merchant_key`): `"JAZZ PREPAID 0300…"`
  and `"Jazz Prepaid 0333…"` both become `jazz prepaid`.
* Transfers are excluded from spending and income totals.

## 6. Talking to the LLM

```mermaid
flowchart LR
    G[graph nodes] --> B[LLMBackend<br/>extract / categorize]
    B --> F["get_chat_model(cfg)"]
    F -->|provider: ollama| O["ChatOllama<br/>native /api/chat<br/>num_ctx, keep_alive, think=false"]
    F -->|provider: openai_compatible| OA["ChatOpenAI<br/>LM Studio, llama.cpp, vLLM..."]
    T[tests] --> FK[FakeLLM]
    FK -. same interface .-> B
```

* **Native Ollama API by default.** It lets us set the context window per
  request (Ollama's default silently truncates long prompts), control
  `keep_alive` to free RAM, disable "thinking" on reasoning models, and list or
  pull models for `doctor` and `init`.
* **Structured output** via `with_structured_output(schema, method="json_schema")`.
  Ollama constrains generation to the JSON schema, so the reply always parses.
* **Lessons learned with small (3B) models:**
  * Make every field *required but nullable*. With optional fields the model
    skipped keys and put the merchant into `reference`.
  * Use enums (`Literal`) for anything that feeds a chart (payment mode,
    category). Free text gives you "HBL Debit Card", "payment", ...
  * Cap output tokens (`max_output_tokens`), so a looping generation can never
    hang the app.
  * **Grounding checks**: the currency must appear in the text, or the home
    currency is used (the model guessed "INR" for "Rs."). The amount must
    appear in the text, or the transaction is forced into review.
* **Dependency injection.** The graph receives an object with `extract()` and
  `categorize()`. Tests pass a `FakeLLM`, so the whole suite runs in seconds
  without Ollama.

## 7. Email fetching

```mermaid
sequenceDiagram
    participant CLI as expense-agg fetch / watch
    participant IMAP as Mail server
    participant P as Pipeline
    CLI->>P: check_llm(): Ollama up? model pulled? (no generation)
    Note over CLI,P: If down: warn and continue. Known banks still work via regex.
    CLI->>IMAP: LOGIN (app password from OS keyring)
    CLI->>IMAP: SELECT INBOX (read-only)
    loop each configured bank sender
        CLI->>IMAP: UID SEARCH SINCE <last run - 1 day> FROM "meezanbank.com"
    end
    loop each new UID
        CLI->>IMAP: UID FETCH BODY.PEEK[] (does not mark as read)
        CLI->>CLI: skip if Message-ID already processed
        CLI->>CLI: HTML -> text (table rows kept on one line)
        CLI->>P: process_text(text, sender, Message-ID)
    end
    CLI->>CLI: save last_fetch_date (kept back if any email failed)
    CLI->>P: suggest_profiles() for senders with 3+ LLM samples
```

Safety: the mailbox is opened read-only, only the configured senders are
searched, and nothing is moved, deleted or marked as read.

**Failures are not final.** If the LLM is down or errors, `llm_extract` returns
`llm_error`, not `invalid`:

* The email is **not** marked done. `processed_messages.attempts` counts tries,
  and the email is retried on the next runs, up to 3 times.
* The search date is held back (`retry_since_date`), so the mail server
  returns that email again.
* Before a retry, the old LangGraph checkpoint for that thread is deleted, so
  the run starts from a clean state.
* Other failures are handled too. Duplicates and OTP/promo emails are final.
  If categorization fails while the LLM is down, the transaction goes to the
  review queue instead of crashing.

## 8. Data model

```mermaid
erDiagram
    TRANSACTIONS {
        text id PK "fingerprint (sha256, 16 chars)"
        text txn_date
        text txn_time
        real amount "always positive"
        text currency
        text direction "debit | credit"
        text account "masked, e.g. xxx1234"
        text mode "Card Purchase, ATM Withdrawal..."
        text merchant
        text category FK
        text category_source "user | memory | rule | llm | default"
        real category_confidence
        text origin "email | manual | import"
        text source_id "Message-ID / import row"
    }
    CATEGORIES {
        text name PK
        text kind "expense | income | transfer"
        text description "used in the LLM prompt"
        text keywords "JSON list"
        real monthly_budget
    }
    MERCHANT_MEMORY {
        text merchant_key PK
        text category FK
        int times_confirmed
    }
    PROCESSED_MESSAGES {
        text message_id PK
        text status "stored | duplicate | not_transaction | invalid | pending_review | llm_error"
        int attempts "llm_error is retried up to 3 times"
    }
    LLM_SAMPLES {
        text sender_key "sender domain, e.g. hbl.com"
        text text "email body"
        text fields "what the LLM extracted (JSON)"
    }
    PROFILE_SUGGESTIONS {
        text sender_key PK
        text profile_yaml
        text status "pending | failed | accepted | rejected"
    }
    PENDING_REVIEWS {
        text thread_id PK "LangGraph thread"
        text payload "interrupt value (JSON)"
    }
    CATEGORIES ||--o{ TRANSACTIONS : "classifies"
    CATEGORIES ||--o{ MERCHANT_MEMORY : "remembered as"
```

**Deduplication.** `Transaction.fingerprint()` hashes bank + date + time +
amount + direction + account + (reference or merchant or mode). The same alert
arriving twice (or a forwarded copy) produces the same ID. Manual entries add
their unique `source_id`, so two identical coffees on one day are both kept.

## 9. The two helper agents

### Q&A agent ("Ask" page, `expense-agg ask`)

```mermaid
flowchart LR
    S([START]) --> A[agent<br/>LLM with tools bound]
    A -->|tool calls| T[ToolNode<br/>spending_by_category<br/>monthly_summary<br/>top_merchants<br/>find_transactions<br/>budget_status<br/>list_categories]
    T --> A
    A -->|final answer| E([END])
```

The model never writes SQL and never does the arithmetic itself. It can only
call read-only tools that return exact numbers from `analytics.py`.

### Profile builder: the pipeline gets faster over time

Every email from an unknown bank costs an LLM call (about 10–20 s on a CPU).
So the system learns:

```mermaid
flowchart LR
    U[Unknown bank email] --> L[llm_extract<br/>passes grounding checks]
    L -->|saved to llm_samples| N{3 samples<br/>from this sender?}
    N -->|after the next fetch| PB[Profile builder agent]
    PB --> Q[[Suggestion waits for<br/>your approval]]
    Q -->|Accept| P[YAML profile saved]
    P --> R[Next emails: regex,<br/>~0.03 s, no LLM]
```

The profile builder is a small LangGraph graph with two strategies:

```mermaid
flowchart LR
    S([START]) -->|known fields from<br/>earlier LLM reads| I[infer<br/>no LLM]
    S -->|raw samples only<br/>profile draft cmd| D[draft<br/>LLM answers simple questions]
    I -->|draft found| B[build_and_test<br/>Python builds regexes,<br/>parses every sample,<br/>cross-checks with LLM reads]
    I -->|not enough evidence| D
    D --> B
    B -->|all OK, or 3 attempts| E([END: YAML profile])
    B -->|problems found| D
```

* **infer (learning from examples).** The fields of each sample are already
  known from the earlier LLM reads, so Python only has to find *where* they
  are: the word before the amount is the currency token, the phrase shared by
  all samples is the signature, the date format is the one that reproduces the
  known date, and so on.
* **draft (generate → test → refine).** When there is nothing to learn from
  (`expense-agg profile draft a.txt b.txt`) or inference fails, the LLM
  answers checkable questions and Python builds the regex. Test failures go
  back to the LLM as feedback.
* **Two independent methods must agree.** `check_profile` parses every sample
  with the new regex and compares the amount, direction and date with the
  LLM's earlier reading. A wrong profile, e.g. with debit and credit words
  swapped, is rejected.
* **A human approves.** Passing drafts become *suggestions*. Nothing changes
  until you accept one (dashboard Settings → Bank profiles, or
  `expense-agg profile suggestions`).

*Lesson learned:* with only the `draft` step, `qwen2.5:3b` produced an unusable
profile (signature phrase `null`, currency tokens `00`); the tests rejected it.
Inference from examples made it work: 3 HBL alerts read by the LLM in about
12 s each, profile inferred instantly, and the next alert parsed by regex in
0.03 s.

## 10. Dashboard

Streamlit, in [`src/expense_agg/dashboard/app.py`](../src/expense_agg/dashboard/app.py):

| Page | What it does |
|---|---|
| Overview | KPIs (spent, received, net, per day, change vs last month), category breakdown, 12-month received vs spent, 6-month category trend, top merchants, payment methods, day-of-week pattern, budgets, unusual transactions |
| Transactions | Filter, edit category/merchant/notes (edits are remembered), delete, download CSV/Excel |
| Review | The review queue: answer the graph's questions |
| Add | Manual form, or paste an SMS/email for the agent to read |
| Import | CSV/Excel with column mapping |
| Ask | Chat with the Q&A agent |
| Settings | Email, model, categories (keywords, budgets), bank profiles tester, data folder |

Chart color rules: categorical hues in a fixed order (never cycled); at most 7
categories get their own hue and the rest are gray "Other"; a category keeps its
color across months (color follows the entity); one y-axis per chart.

![Overview](images/dashboard-overview.jpg)

## 11. Code map

```
src/expense_agg/
├── models.py          Transaction model, fingerprint, merchant_key, MODES
├── config.py          AppConfig (YAML), data folder location
├── credentials.py     OS keyring for passwords
├── db.py              Store: all SQL (transactions, categories, memory, reviews)
├── profiles.py        BankProfile: regex parsing of known banks
├── bank_profiles/     Built-in bank profiles (meezan.yaml)
├── categorize.py      Memory and keyword-rule categorization
├── llm.py             Provider adapter + LLM extraction/categorization
├── graph.py           ★ The LangGraph pipeline
├── pipeline.py        Runs the graph: checkpointer, review queue
├── email_client.py    IMAP fetch, HTML -> text
├── importers.py       CSV / Excel import
├── analytics.py       Reports (pandas) for dashboard, export and Q&A tools
├── export.py          Excel / CSV export
├── assistant.py       Q&A tool-calling agent
├── profile_builder.py Generate-test-refine agent for new banks
├── doctor.py          Environment checks
├── cli.py             `expense-agg` command
└── dashboard/         Streamlit app + Plotly charts
```
