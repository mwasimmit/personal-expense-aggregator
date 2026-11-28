# Lesson 08 - Dashboard, CLI, testing with fakes, and running it daily

**Time:** ~90 minutes
**Files:** `src/expense_agg/cli.py`, `src/expense_agg/dashboard/app.py`, `src/expense_agg/dashboard/charts.py`, `tests/conftest.py`, `tests/test_pipeline.py`, `tests/test_resilience.py`, `pyproject.toml`, `src/expense_agg/email_client.py`

## Learning objectives

After this lesson you can:

- Put two thin user interfaces (CLI and Streamlit) on top of one core `Pipeline` API.
- Test an LLM application **without an LLM** using a fake backend and isolated data folders.
- Package a Python app with a console script and bundled data files.
- Run the app unattended every day (`expense-agg watch` or Windows Task Scheduler) and diagnose it with `doctor`.

---

## 1. Thin interfaces over one core

```mermaid
flowchart LR
    CLI[cli.py<br/>typer] --> P[Pipeline<br/>pipeline.py]
    DASH[dashboard/app.py<br/>Streamlit] --> P
    P --> G[Pipeline graph]
    P --> S[(Store)]
    DASH --> AN[analytics.py] --> S
    CLI --> AN
```

Neither interface contains business logic. The dashboard's docstring makes it a rule:

> All numbers come from expense_agg.analytics; all writes go through the LangGraph pipeline or the
> Store, never raw SQL here. (`dashboard/app.py:4-5`)

### The CLI

`cli.py` uses Typer: each function is a command, its parameters are options.

| Command | What it does | Lines |
|---------|--------------|-------|
| `init` | Interactive setup: currency, model (offers `ollama pull`), mailbox, app password -> keyring | 31-81 |
| `doctor` | Checks Python, config, DB, profiles, Ollama, model, a test extraction, email | 84-97 |
| `fetch` | Fetch new bank emails once and process them; warns about emails to retry (`llm_error`) | 101-116 |
| `watch` | Loop: `fetch` every N minutes | 119-130 |
| `parse` | Process one saved email/SMS text file, print the trace | 133-145 |
| `add` | Add a cash/manual transaction | 148-160 |
| `review` | Answer the review queue in the terminal | 163-186 |
| `import` / `export` | CSV/Excel in, Excel/CSV out | 189-215 |
| `ask` | One question to the Q&A agent | 218-226 |
| `dashboard` | Start Streamlit | 229-234 |
| `graph` | Print the pipeline graph as Mermaid | 237-244 |
| `profile list/draft/test` | Bank profiles | 248-277, 310-324 |
| `profile suggest` / `profile suggestions` | Draft profiles for unknown senders the LLM has read 3+ times; accept or reject them (Lesson 07) | 280-307 |

Heavy imports (LangGraph, pandas, the dashboard) happen *inside* each command, so
`expense-agg --help` starts fast.

### The dashboard

Streamlit re-runs the whole script on every click. Building the `Pipeline` (database connections,
compiled graph) on every rerun would be wasteful, so it is cached for the process:

```python
# src/expense_agg/dashboard/app.py:27-29
@st.cache_resource
def get_pipeline() -> Pipeline:
    return Pipeline()
```

Pages are declared with `st.Page` and `st.navigation` (`dashboard/app.py:522-537`): Overview,
Transactions, Review, Add, Import, Ask, Settings. The sidebar shows the model name and how many
items wait in the review queue. When the profile builder has drafted a bank profile, Overview shows
a banner linking to **Settings -> Bank profiles**, where you accept or reject it
(`dashboard/app.py:72-75`, `dashboard/app.py:485-496`).

![Dashboard overview](../../docs/images/dashboard-overview.jpg)

![Review queue](../../docs/images/review-queue.jpg)

Chart builders live in `charts.py` as pure functions that take DataFrames and return Plotly figures.
One design rule worth copying: **a category keeps its colour** across filters and pages
(`charts.py:3-7`, `category_colors` at `charts.py:22-26`). The top 7 categories get fixed hues; the
rest fold into a grey "Other".

![Dashboard charts](../../docs/images/dashboard-charts.jpg)

The "Add" page has a *Paste an SMS or email* tab (`dashboard/app.py:295-301`). It calls
`P.process_text(text, origin="manual")` - the same pipeline graph, including the LLM fallback - for
banks that only send SMS.

## 2. Testing LLM code without an LLM

The test suite has **34 tests** (`tests/test_resilience.py` adds the retry and profile-learning
tests) and runs in seconds without Ollama (about 10 s for the first 26 on the author's laptop).
Three pieces make that possible.

**1. A fake backend with the same interface as `LLMBackend`:**

```python
# tests/conftest.py:25-45 (abridged)
class FakeLLM:
    """Stands in for LLMBackend. Records calls so tests can assert the LLM was (not) used."""

    def __init__(self, extraction_result: ExtractedTransaction | None = None, category: str = "Other",
                 confidence: float = 0.3):
        ...
        self.calls: list[str] = []

    def extract(self, text: str, default_currency: str = "PKR") -> ExtractedTransaction:
        self.calls.append("extract")
        if callable(self.extraction):  # a function text -> ExtractedTransaction
            return self.extraction(text)
        return self.extraction
```

This works because the graph receives its LLM as a parameter (`build_graph(..., llm, ...)`) and
`Pipeline(llm=...)` passes it through (`pipeline.py:26-30`). Dependency injection is what makes
the code testable.

**2. Recording calls** lets tests assert *behaviour*, not just output - for example that a known
bank never touches the model:

```python
# tests/test_pipeline.py:8-14
def test_known_bank_never_calls_llm(make_pipeline):
    llm = FakeLLM()
    p = make_pipeline(llm)
    for name in ["meezan_credit_salary.txt", "meezan_debit_atm.txt", "meezan_debit_card.txt", "meezan_debit_topup.txt"]:
        assert p.process_text(fixture_text(name))["status"] == "stored"
    assert llm.calls == []
    assert len(p.store.transactions_df()) == 4
```

**3. Isolation.** An autouse fixture gives every test its own empty data folder through the
`EXPENSE_AGG_HOME` variable (`tests/conftest.py:48-52`), so tests use real SQLite and a real
`SqliteSaver`, but never your real data.

The fake can also play a **bad** model on purpose: returning `INR`, or an amount not in the text
(`tests/test_pipeline.py:26-45`). Every lesson-learned bug in this course has a test like that.
`tests/test_resilience.py` goes further: a fake that *raises* proves an LLM outage is retried and
given up after 3 attempts, and a `NoCallChat` that fails if it is ever called proves a learned
profile reads the next email with zero LLM calls.
What the fakes do *not* test is the real model's accuracy - that needs an evaluation dataset (see
the project exercises).

## 3. Packaging

```toml
# pyproject.toml
[project.scripts]
expense-agg = "expense_agg.cli:app"

[project.optional-dependencies]
dev = ["pytest>=8.0"]
```

- `pip install -e ".[dev]"` installs the package in editable mode plus pytest, and creates the
  `expense-agg` command in the venv's `Scripts` folder.
- Bank profiles and default categories are YAML files *inside* the package and are read with
  `importlib.resources` (`profiles.py:171`, `db.py:123`), so they work from an installed wheel too.
- User data never goes in the package: `config.py`'s `app_home()` uses `platformdirs` to find the
  per-user data folder, overridable by `EXPENSE_AGG_HOME`.

> **Lesson learned: Windows long paths.** During development the virtual environment sat inside a
> very deep folder. Importing a compiled dependency failed with a DLL load error because the full
> path was too long for Windows. Moving the project to a short path (for example `C:\src\pea`) fixed
> it. If you see a DLL error on a fresh Windows install, check the path length first.

## 4. Running it every day

Fetching is safe to repeat: `fetch_and_process` re-reads from one day *before* the last fetch date
and relies on de-duplication to skip what it has seen. If some emails failed with `llm_error` last
time, it keeps searching from the older `retry_since_date` until they succeed (Lesson 06):

```python
# src/expense_agg/email_client.py:170-173
if since is None and (retry_from := store.get_setting("retry_since_date")):
    since = date.fromisoformat(retry_from)
elif since is None and (last := store.get_setting("last_fetch_date")):
    since = date.fromisoformat(last) - timedelta(days=1)  # overlap a day; dedupe handles repeats
```

Before the loop it runs `pipeline.check_llm()` (a quick "is Ollama up and the model pulled?" with no
generation), and after it `pipeline.suggest_profiles()` (Lesson 07) (`email_client.py:155-198`).

**Option A - keep a terminal open:**

```powershell
expense-agg watch --every 15
```

`watch` (`cli.py:119-130`) catches errors per round, so one network failure does not stop the loop.

**Option B - Windows Task Scheduler** (runs even when no terminal is open). Use the full path to
the venv's executable:

```powershell
schtasks /Create /TN "Expense Aggregator fetch" /SC MINUTE /MO 30 /TR "C:\src\pea\.venv\Scripts\expense-agg.exe fetch"
schtasks /Run /TN "Expense Aggregator fetch"
schtasks /Query /TN "Expense Aggregator fetch" /V /FO LIST
```

The task runs as your user, so it can read the IMAP password from your keyring. Paused reviews wait
in `checkpoints.db` until you open the dashboard (Lesson 06). On macOS/Linux, use `cron` or a
`systemd` timer with the same `expense-agg fetch` command.

When something breaks, start with:

```powershell
expense-agg doctor --email
```

Each failed check comes with a "How to fix" column (`doctor.py`).

---

## Run it

```powershell
$env:EXPENSE_AGG_HOME = "C:\src\pea-sandbox"
Measure-Command { pytest -q | Out-Host }
expense-agg --help
expense-agg add 850 "Corner Cafe" --category "Food & Dining"
expense-agg add 1200 "Shell petrol pump"
expense-agg dashboard
```

The second `add` has no category: watch it get `Transport & Fuel` from the keyword `shell`.
Explore every dashboard page, then stop it with Ctrl+C.

---

## Exercises

1. **(Easy)** Add a CLI command `expense-agg stats` that prints this month's spending, income and top
   category using `analytics.kpis` (`analytics.py:48`). No SQL in `cli.py`.
2. **(Medium)** Write a test proving that when the LLM **raises** during categorization (e.g. Ollama
   is down), the transaction goes to the review queue with category `Other` and reason
   `LLM unavailable (...)` (`graph.py:150-152`). Hint: a `FakeLLM` subclass whose `categorize` raises.
3. **(Medium)** Add a dashboard tile on the Overview page showing how many transactions this month
   were categorized by `rule`, `memory`, `llm` and `user`. Put the counting in `analytics.py` with a test.
4. **(Stretch)** Set up the scheduled task on your machine against your sandbox data folder (hint:
   wrap the command in a small `.cmd` file that sets `EXPENSE_AGG_HOME`). Leave it running for a day
   and inspect `store.processing_log()` (`db.py:323-326`).

---

## Quiz

1. Why does the dashboard cache the `Pipeline` with `st.cache_resource`?
2. What two features of the code make `FakeLLM` possible?
3. How do the tests avoid touching your real database?
4. Why does fetching re-read one day of email that it has already processed?
5. What caused the Windows DLL error during development, and what fixed it?

<details>
<summary>Answers</summary>

1. Streamlit re-runs the script on every interaction; caching keeps one pipeline (DB connections,
   compiled graph) per process.
2. Dependency injection (`build_graph` and `Pipeline` take an `llm` parameter) and a small, duck-typed
   interface (`extract`, `categorize`).
3. The autouse `isolated_home` fixture sets `EXPENSE_AGG_HOME` to a fresh temporary folder per test.
4. To avoid gaps at the boundary (time zones, late emails). Repeats are harmless: `processed_messages`
   and the fingerprint skip them.
5. The venv lived in a very long folder path that exceeded Windows' path limit; keeping the
   project and venv in a short path fixed it.

</details>
