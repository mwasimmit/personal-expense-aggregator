# Personal Expense Aggregator

**Turn your bank's transaction alert emails into a private, categorized expense
dashboard, using an agentic LangGraph workflow and a local LLM that runs on an
ordinary laptop with no GPU.**

![Dashboard overview](docs/images/dashboard-overview.jpg)

- **Automatic:** reads bank alert emails from your mailbox (IMAP, read-only).
- **Accurate:** known banks are parsed by exact regex *bank profiles*; unknown
  formats fall back to a local LLM with structured output and grounding checks.
- **Categorizes by itself:** your past choices, then keyword rules, then the
  LLM. When it is unsure, it **asks you** and remembers your answer.
- **Gets faster over time:** after 3 emails from an unknown bank, it learns a
  regex profile from the LLM's own readings (you approve it), so later emails
  skip the LLM: about 0.03 s instead of about 12 s.
- **Robust:** checks Ollama before fetching. If the LLM is down, emails are
  retried on the next run, not lost. OTPs and duplicates are skipped.
- **Dashboard:** monthly KPIs, category breakdown, trends, top merchants,
  payment methods, budgets, unusual spending, and an Excel export.
- **Anything else:** add cash and other-bank transactions by form, pasted SMS,
  CSV/Excel import, or a whole **SMS export** (each message read by the agent).
- **Ask in plain English:** a tool-calling agent answers *"Which merchants cost
  me the most this year?"* from exact figures, and shows the figures it used.
- **100% local, free and open source:** Ollama + SQLite. No cloud and no
  telemetry. Passwords stay in your OS keyring.

> Built-in support: **Meezan Bank (Pakistan)**. Other banks work through the
> LLM fallback, and you can add a profile in minutes, or let the agent draft
> one for you (see [bank profiles](docs/bank-profiles.md)).

## How it works

```mermaid
flowchart LR
    E[Bank alert email] --> MP{Known bank?}
    MP -->|yes| R[Regex profile<br/>instant, exact]
    MP -->|no| L[Local LLM<br/>structured output]
    R --> V[Validate + dedupe]
    L --> V
    V --> C{Category<br/>confident?}
    C -->|yes| S[(SQLite)]
    C -->|no| H[Ask you<br/>human-in-the-loop]
    H --> S
    S --> D[Dashboard / Excel / Q&A agent]
```

Read the full [architecture](docs/architecture.md), which covers the LangGraph
pipeline, interrupt/resume review, categorization, the data model and the
diagrams.

## Quick start (Windows)

**Prerequisites:** [Python 3.10+](https://www.python.org/downloads/),
[Ollama](https://ollama.com/download) and Git. A GPU is not needed; 8–16 GB of RAM is enough.

```powershell
ollama pull qwen2.5:3b
```

```powershell
cd C:\code
git clone https://github.com/mwasimmit/personal-expense-aggregator.git
cd personal-expense-aggregator
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

The script creates a virtual environment, installs the app, checks Ollama and
starts the setup wizard. Afterwards:

```powershell
.\.venv\Scripts\Activate.ps1
expense-agg doctor --email
expense-agg fetch
expense-agg dashboard
```

macOS / Linux:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
expense-agg init
```

Step-by-step instructions, including how to get an email **app password**:
[docs/user-guide.md](docs/user-guide.md).

## Commands

| Command | |
|---|---|
| `expense-agg init` | Setup wizard (model, currency, email) |
| `expense-agg doctor --email` | Check Python, Ollama, model, database, mailbox |
| `expense-agg fetch` / `watch --every 15` | Read new bank alerts once / continuously |
| `expense-agg dashboard` | Open the Streamlit dashboard |
| `expense-agg review` | Answer the review queue in the terminal |
| `expense-agg add 850 "Corner Cafe" --category "Food & Dining"` | Add a transaction by hand |
| `expense-agg import statement.csv` | Import a CSV/Excel statement, or an SMS export (DateTime, Contact, Content) |
| `expense-agg export report.xlsx` | Excel workbook with report sheets |
| `expense-agg ask "Where did my money go this month?"` | Q&A agent |
| `expense-agg profile suggestions` | Approve bank profiles the agent learned |
| `expense-agg profile draft a.txt b.txt` | Let the agent write a profile from sample files |
| `expense-agg graph` | Print the LangGraph pipeline as a Mermaid diagram |

## Screenshots

| Review queue (human-in-the-loop) | Transactions |
|---|---|
| ![Review](docs/images/review-queue.jpg) | ![Transactions](docs/images/transactions.jpg) |

![Charts](docs/images/dashboard-charts.jpg)

*(Screenshots use generated demo data.)*

## Tech stack

| Layer | Tool |
|---|---|
| Agent workflow | [LangGraph](https://github.com/langchain-ai/langgraph): StateGraph, conditional edges, `interrupt`, SQLite checkpointer, ToolNode |
| LLM | [Ollama](https://ollama.com) native API via `langchain-ollama` (default `qwen2.5:3b`), or any OpenAI-compatible server |
| Validation | Pydantic v2 |
| Storage | SQLite |
| Dashboard | Streamlit + Plotly |
| CLI | Typer + Rich |
| Email | Python `imaplib` (standard library) |

## Documentation

- [User guide](docs/user-guide.md): install, email setup, daily use, scheduling, backup
- [Architecture](docs/architecture.md): how it works, with diagrams
- [Bank profiles](docs/bank-profiles.md): add support for your bank
- [Configuration](docs/configuration.md): every setting
- [Troubleshooting](docs/troubleshooting.md)
- [Contributing](CONTRIBUTING.md)

**Learning LangGraph?** The [`course` branch](https://github.com/mwasimmit/personal-expense-aggregator/tree/course)
contains a step-by-step course built on this project (lessons, exercises,
quizzes) and blog material.

## Development

```powershell
pip install -e ".[dev]"
pytest
```

The tests use a fake LLM, so they run in seconds without Ollama.

## Privacy

Your financial data never leaves your computer. The mailbox is opened
read-only, only the bank senders you configure are read, and the LLM runs
locally. Never commit real bank emails: test fixtures must be masked.

## License

[MIT](LICENSE)
