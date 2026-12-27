"""Command line interface: `expense-agg --help`."""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import click
import typer
from rich.console import Console
from rich.table import Table

from .config import EMAIL_PRESETS, MAX_LOOKBACK_DAYS, app_home, config_path, load_config, save_config, user_profiles_dir

app = typer.Typer(help="Personal Expense Aggregator - local, private, LLM-assisted expense tracking.",
                  no_args_is_help=True, add_completion=False)
profile_app = typer.Typer(help="Bank profiles (how emails from each bank are parsed).", no_args_is_help=True)
app.add_typer(profile_app, name="profile")
console = Console()


def _pipeline():
    from .pipeline import Pipeline
    return Pipeline()


# ------------------------------------------------------------------- setup
@app.command()
def init():
    """Interactive first-time setup: model, currency, email account."""
    from .credentials import IMAP_PASSWORD, set_secret
    from .llm import RECOMMENDED_MODELS, ollama_has_model, ollama_installed_models, ollama_pull

    cfg = load_config()
    console.rule("[bold]Personal Expense Aggregator setup")
    console.print(f"Data folder: [cyan]{app_home()}[/]\n")

    cfg.currency = typer.prompt("Your main currency (ISO code)", default=cfg.currency).upper()

    console.print("\n[bold]Language model[/] (runs locally with Ollama)")
    for name, size, note in RECOMMENDED_MODELS:
        console.print(f"  - [cyan]{name}[/] ({size}): {note}")
    cfg.llm.model = typer.prompt("Model", default=cfg.llm.model)
    try:
        installed = ollama_installed_models(cfg.llm.base_url)
        console.print(f"[green]Ollama is running.[/] Installed: {', '.join(installed) or 'none'}")
        if not ollama_has_model(cfg.llm.base_url, cfg.llm.model):
            if typer.confirm(f"{cfg.llm.model} is not downloaded. Download it now?", default=True):
                ollama_pull(cfg.llm.base_url, cfg.llm.model, progress=lambda s: console.print(f"  {s}"))
    except Exception:
        console.print("[yellow]Ollama is not reachable.[/] Install it from https://ollama.com, start it, "
                      f"then run: ollama pull {cfg.llm.model}")

    console.print("\n[bold]Bank alert emails[/] (read-only IMAP access)")
    if typer.confirm("Fetch bank alerts from your mailbox?", default=True):
        provider = typer.prompt("Provider (gmail / outlook / yahoo / icloud / other)", default="gmail").lower()
        if provider in EMAIL_PRESETS:
            cfg.email.imap_host, cfg.email.imap_port = EMAIL_PRESETS[provider]
        else:
            cfg.email.imap_host = typer.prompt("IMAP server", default=cfg.email.imap_host)
            cfg.email.imap_port = int(typer.prompt("IMAP port", default=str(cfg.email.imap_port)))
        cfg.email.username = typer.prompt("Email address", default=cfg.email.username or "")
        console.print("Use an [bold]app password[/], not your normal password. See docs/user-guide.md.")
        password = typer.prompt("App password", hide_input=True)
        set_secret(IMAP_PASSWORD, password.replace(" ", ""))
        senders = typer.prompt("Bank alert sender address(es) or domain(s), comma separated",
                               default=",".join(cfg.email.senders) or "meezanbank.com")
        cfg.email.senders = [s.strip() for s in senders.split(",") if s.strip()]
        cfg.email.initial_lookback_days = typer.prompt(
            f"On first run, read emails from the last N days (1-{MAX_LOOKBACK_DAYS})",
            default=min(max(cfg.email.initial_lookback_days, 1), MAX_LOOKBACK_DAYS),
            type=click.IntRange(1, MAX_LOOKBACK_DAYS))
        cfg.email.enabled = True
        from .email_client import test_connection
        try:
            console.print(f"[green]{test_connection(cfg.email)}[/]")
        except Exception as exc:
            console.print(f"[red]Could not log in:[/] {exc}\nYou can fix this later in the dashboard Settings.")
    save_config(cfg)
    console.print(f"\n[green]Saved[/] {config_path()}\nNext: [bold]expense-agg doctor[/], then [bold]expense-agg dashboard[/]")


@app.command()
def doctor(skip_llm: bool = typer.Option(False, help="Do not send a test prompt to the model."),
           email: bool = typer.Option(False, "--email", help="Also try logging in to the mailbox.")):
    """Check Python, Ollama, the model, the database and email settings."""
    from .doctor import run_checks

    table = Table("Check", "Status", "Details", "How to fix")
    checks = run_checks(load_config(), test_llm=not skip_llm, test_email=email)
    for c in checks:
        status = "[green]OK[/]" if c.ok else ("[dim]skip[/]" if c.ok is None else "[red]FAIL[/]")
        table.add_row(c.name, status, c.detail, "" if c.ok else c.fix)
    console.print(table)
    if any(c.ok is False for c in checks):
        raise typer.Exit(1)


# ---------------------------------------------------------------- running
@app.command()
def fetch(since: Optional[str] = typer.Option(None, help="Read emails since YYYY-MM-DD (default: since last run)."),
          reimport: bool = typer.Option(False, "--reimport",
                                        help="Delete transactions imported from email and read all bank emails again, "
                                             "of any date (after an app update fixes parsing). Manual entries and "
                                             "your category choices are kept."),
          all_batches: bool = typer.Option(True, "--all/--one-batch",
                                           help="Keep going until no emails are waiting (default) or stop after "
                                                "one batch of email.max_per_run.")):
    """Fetch new bank alert emails and process them."""
    from .email_client import ALL_DATES, fetch_all, fetch_and_process

    p = _pipeline()
    if not p.cfg.email.enabled:
        console.print("[yellow]Email fetching is not set up.[/] Run: expense-agg init")
        raise typer.Exit(1)
    if reimport:
        if not typer.confirm("Delete all transactions imported from email and read the emails again?", default=False):
            raise typer.Exit(0)
        console.print(f"Deleted {p.store.forget_email_imports()} email transactions. Reading emails again...")
    start = date.fromisoformat(since) if since else (ALL_DATES if reimport else None)
    if all_batches:
        _fetch_summary(p, fetch_all(p, progress=console.print, since=start))
        return
    counts = fetch_and_process(p, start, progress=console.print)
    _fetch_summary(p, counts)


def _fetch_summary(p, counts: dict[str, int]) -> None:
    console.print(f"[bold]Done:[/] {counts or 'no new emails'}")
    if pending := len(p.pending_reviews()):
        console.print(f"[yellow]{pending} transaction(s) need your review:[/] expense-agg review")
    if counts.get("llm_error"):
        console.print(f"[yellow]{counts['llm_error']} email(s) could not be read by the LLM and will be retried "
                      "next run.[/] Check: expense-agg doctor")


@app.command()
def watch(every: int = typer.Option(15, help="Minutes between fetches.")):
    """Keep running and fetch new emails every N minutes (Ctrl+C to stop)."""
    while True:
        console.rule(datetime.now().strftime("%Y-%m-%d %H:%M"))
        try:
            fetch(since=None, reimport=False, all_batches=True)
        except typer.Exit:
            pass
        except Exception as exc:
            console.print(f"[red]Fetch failed:[/] {exc}")
        time.sleep(every * 60)


@app.command()
def parse(file: Path = typer.Argument(..., exists=True, help="Text file containing one bank email/SMS."),
          sender: Optional[str] = None):
    """Process one saved email/SMS text file (useful for testing)."""
    from .graph import summarize_result

    result = _pipeline().process_text(file.read_text(encoding="utf-8-sig"), sender=sender,
                                      source_id=f"file:{file.resolve()}")
    console.print(summarize_result(result))
    for line in result.get("trace") or []:
        console.print(f"  [dim]{line}[/]")
    for err in result.get("errors") or []:
        console.print(f"  [red]{err}[/]")


@app.command()
def add(amount: float = typer.Argument(...), merchant: str = typer.Argument(...),
        on: str = typer.Option(date.today().isoformat(), "--date", help="YYYY-MM-DD"),
        time_: Optional[str] = typer.Option(None, "--time", help="HH:MM"),
        credit: bool = typer.Option(False, "--credit", help="Money received instead of spent."),
        category: Optional[str] = None, mode: str = "Cash", notes: Optional[str] = None):
    """Add a transaction that did not come by email (cash, another bank...)."""
    from .graph import summarize_result

    fields = {"txn_date": on, "txn_time": time_, "amount": amount, "merchant": merchant, "mode": mode,
              "direction": "credit" if credit else "debit", "category": category, "notes": notes}
    result = _pipeline().add_manual({k: v for k, v in fields.items() if v is not None})
    console.print(summarize_result(result))


@app.command()
def review(retry: bool = typer.Option(False, "--retry",
                                      help="First let the LLM categorize every waiting item again (e.g. Ollama was "
                                           "off when they came in). Sure answers are stored; the rest stay.")):
    """Answer pending 'which category is this?' questions in the terminal."""
    from .categorize import allowed_categories

    p = _pipeline()
    if retry:
        counts = p.retry_reviews(progress=console.print)
        console.print("Asked the LLM again: " + (", ".join(f"{n} {k.replace('_', ' ')}" for k, n in counts.items())
                                                 or "nothing waiting"))
    items = p.pending_reviews()
    if not items:
        console.print("[green]Nothing to review.[/]")
        return
    for item in items:
        t = item["transaction"]
        console.rule(f"{t['txn_date']}  {t['currency']} {t['amount']:,.2f}  {t['direction']}")
        console.print(f"Merchant: [bold]{t.get('merchant') or '-'}[/]  Mode: {t.get('mode') or '-'}")
        console.print(f"Suggested: [cyan]{item['suggested_category']}[/] ({item.get('reason') or ''})")
        direction, choices, suggested = t["direction"], item["choices"], item["suggested_category"]
        if item.get("direction_unsure"):
            console.print("[yellow]The message doesn't say whether money came in or went out.[/]")
            direction = typer.prompt("Type (debit = money out, credit = money in)", default=direction,
                                     type=click.Choice(["debit", "credit"]))
            if direction != t["direction"]:
                choices = [c["name"] for c in allowed_categories(p.store.list_categories(), direction)]
                suggested = suggested if suggested in choices else choices[-1]
                console.print(f"Suggested: [cyan]{suggested}[/]")
        for i, c in enumerate(choices, 1):
            console.print(f"  {i:2}. {c}")
        answer = typer.prompt("Number, Enter = accept suggestion, d = discard, s = skip", default="")
        if answer.lower() == "s":
            continue
        if answer.lower() == "d":
            p.resolve_review(item["thread_id"], discard=True)
            continue
        chosen = choices[int(answer) - 1] if answer.isdigit() else suggested
        result = p.resolve_review(item["thread_id"], category=chosen, direction=direction)
        console.print(f"[green]{result.get('status')}[/] as {chosen}")


@app.command("import")
def import_file(file: Path = typer.Argument(..., exists=True),
                monthfirst: bool = typer.Option(False, help="Dates are MM/DD/YYYY instead of DD/MM/YYYY."),
                contact: Optional[list[str]] = typer.Option(
                    None, "--contact", "-c",
                    help="SMS exports: read only messages from this sender (repeat for several). "
                         "Default: senders that look like banks.")):
    """Import a CSV/Excel file: a statement/sheet with amount columns, or an SMS export
    (DateTime, Contact, Content) whose messages are read by the agent like emails."""
    import pandas as pd
    from .importers import detect_message_columns, guess_mapping, import_frame

    df = pd.read_excel(file) if file.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(file)
    if cols := detect_message_columns(list(df.columns)):
        _import_sms(df, cols, contact, dayfirst=not monthfirst)
        return
    mapping = guess_mapping(list(df.columns))
    console.print(f"Column mapping: {mapping}")
    if "txn_date" not in mapping or not ({"amount", "debit_amount", "credit_amount"} & set(mapping)):
        console.print("[red]Need at least a date column and an amount (or debit/credit) column.[/]")
        raise typer.Exit(1)
    counts = import_frame(_pipeline(), df, mapping, dayfirst=not monthfirst)
    console.print(f"[bold]Done:[/] {counts}")


def _import_sms(df, cols: dict, contacts: Optional[list[str]], dayfirst: bool) -> None:
    from .importers import SKIP_LABELS, import_messages, message_senders, skip_summary

    p = _pipeline()
    senders = message_senders(df, cols, p.cfg.currency)
    table = Table("Contact", "Messages", "With an amount", "Look like transactions", "Import?")
    chosen = set(contacts) if contacts else set(senders.loc[senders["suggested"], "contact"])
    for r in senders.head(25).itertuples():
        table.add_row(r.contact, str(r.messages), str(r.with_amount), str(r.to_read),
                      "yes" if r.contact in chosen else "")
    console.print(f"SMS export detected: text={cols['text']!r}, sender={cols['sender']!r}, "
                  f"date={cols['datetime']!r}")
    console.print(table)
    if not chosen:
        console.print("[yellow]No bank-like sender found.[/] Pick one with --contact NAME (see the table).")
        raise typer.Exit(1)
    summary = skip_summary(df, cols, chosen, p.cfg.currency)
    to_read = summary.pop("to_read", 0)
    if summary:
        console.print("Skipped before the agent: " + ", ".join(f"{n} {SKIP_LABELS.get(k, k)}"
                                                                for k, n in summary.items()))
    if not typer.confirm(f"Read {to_read} transaction message(s) from: {', '.join(sorted(chosen))}?",
                         default=True):
        raise typer.Exit(0)
    llm_ok, llm_msg = p.check_llm()
    if not llm_ok:
        console.print(f"[yellow]{llm_msg}[/] Messages in an unknown format will fail until Ollama runs.")

    def on_suggestion(made: list[dict]) -> bool:
        for m in made:
            [sugg] = [x for x in p.store.list_suggestions(None) if x["sender_key"] == m["sender_key"]]
            console.print(f"\n[bold]The agent learned a regex profile for {m['sender_key']}[/] from its LLM reads:")
            console.print(sugg["profile_yaml"])
            if typer.confirm("Use it for the remaining messages (much faster, no LLM)?", default=True):
                console.print(f"Saved {p.accept_suggestion(m['sender_key'])}")
            else:
                p.reject_suggestion(m["sender_key"])
        return True

    def progress(i: int, n: int, status: str) -> None:
        if i == 0:
            console.print(f"  Reading {n} messages (the first can take a minute while the model loads)...")
        elif status.startswith("reading message"):
            return
        elif i == 1 or i == n or i % 10 == 0:
            console.print(f"  {i}/{n} messages read (last: {status})")

    counts = import_messages(p, df, cols, chosen, dayfirst, progress=progress, on_suggestion=on_suggestion)
    console.print(f"[bold]Done:[/] {counts}")
    if pending := len(p.pending_reviews()):
        console.print(f"[yellow]{pending} transaction(s) need your review:[/] expense-agg review")


@app.command()
def dedupe(yes: bool = typer.Option(False, "--yes", "-y", help="Remove without asking.")):
    """Find SMS transactions that repeat one stored from email, and remove the SMS copies."""
    from .db import Store

    store = Store()
    dups = store.cross_channel_duplicates()
    if not dups:
        console.print("[green]No duplicates[/] between email and SMS.")
        return
    table = Table("Date", "Time", "Amount", "SMS read as", "SMS merchant", "Email says", "Email merchant")
    for d in dups:
        table.add_row(d["txn_date"], d["txn_time"] or "", f"{d['amount']:,.2f}", d["direction"],
                      d["merchant"] or "", d["email_direction"], d["email_merchant"] or "")
    console.print(table)
    if yes or typer.confirm(f"Remove these {len(dups)} SMS copies (the email ones are kept)?", default=False):
        console.print(f"Removed {store.delete_transactions([d['id'] for d in dups])} SMS transaction(s).")


@app.command("own-accounts")
def own_accounts(names: Optional[list[str]] = typer.Argument(None, help="Replace the list with these names."),
                 yes: bool = typer.Option(False, "--yes", "-y", help="Re-file stored transactions without asking.")):
    """Show or set the names of your own accounts. Transfers between them are not spending."""
    from .categorize import recheck_transfers
    from .db import Store

    cfg = load_config()
    if names:
        cfg.own_accounts = [n.strip() for n in names if n.strip()]
        save_config(cfg)
    console.print("Your own accounts: " + (", ".join(cfg.own_accounts) or "[dim](none - every transfer is "
                                                                         "left out of spending)[/]"))
    store = Store()
    changes = recheck_transfers(store, cfg.own_accounts)
    if not changes:
        console.print("[green]Stored transactions already follow this list.[/]")
        return
    table = Table("Date", "Type", "Amount", "Merchant", "Now", "Will be", "Why")
    for c in changes:
        table.add_row(c["date"].strftime("%Y-%m-%d"), c["direction"], f"{c['amount']:,.2f}", c["merchant"] or "",
                      c["from"] or "", c["to"], c["why"])
    console.print(table)
    if yes or typer.confirm(f"Re-file these {len(changes)} transaction(s)?", default=False):
        console.print(f"Re-filed {len(recheck_transfers(store, cfg.own_accounts, apply=True))} transaction(s).")


@app.command()
def export(path: Path = typer.Argument(Path("expenses.xlsx")),
           month: Optional[str] = typer.Option(None, help="Month for monthly sheets, YYYY-MM.")):
    """Export to Excel (.xlsx, several report sheets) or CSV (.csv)."""
    from .db import Store
    from .export import export_csv, export_excel

    store = Store()
    out = export_csv(store, path) if path.suffix.lower() == ".csv" else export_excel(store, path, month)
    console.print(f"[green]Written[/] {out.resolve()}")


@app.command()
def ask(question: str):
    """Ask a question about your spending, e.g. "How much did I spend on food this month?"."""
    from .assistant import ask as ask_agent
    from .db import Store

    with console.status("Thinking (local model, may take a minute on CPU)..."):
        answer, _, steps = ask_agent(load_config(), Store(), question)
    console.print(answer)
    for step in steps:
        args = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
        console.print(f"[dim]used {step['tool']}({args})[/]")


@app.command("ask-eval")
def ask_eval():
    """Check how well your local model picks the right tool for typical questions."""
    from .assistant import run_eval
    from .db import Store

    console.print("Asking the local model the questions in ask_eval.yaml (about 30-60 s each on CPU)...")

    def show(row):
        mark = "[green]ok[/]" if row["ok"] else "[red]wrong[/]"
        got = row["got"] and f"{row['got']['tool']}({row['got']['args']})"
        console.print(f"{mark}  {row['question']}\n      expected {row['tool']}({row.get('args') or {}})"
                      f"\n      got      {got or row['answer'][:120]}")

    rows = run_eval(load_config(), Store(), on_case=show)
    good = sum(r["ok"] for r in rows)
    console.print(f"\n[bold]{good} of {len(rows)}[/] questions got the right tool and period.")


@app.command()
def dashboard(port: int = 8501):
    """Open the Streamlit dashboard in your browser."""
    app_file = Path(__file__).parent / "dashboard" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_file), "--server.port", str(port),
                    "--browser.gatherUsageStats", "false"], check=False)


@app.command()
def graph():
    """Print the pipeline graph as a Mermaid diagram (paste into mermaid.live or a GitHub .md file)."""
    from .db import Store
    from .graph import build_graph
    from .profiles import load_profiles

    print(build_graph(load_config(), Store(), None, load_profiles()).get_graph().draw_mermaid())


# ---------------------------------------------------------------- profiles
@profile_app.command("list")
def profile_list():
    """Show built-in and user bank profiles."""
    from .profiles import load_profiles
    for p in load_profiles():
        console.print(f"[cyan]{p.id}[/]  {p.name}  ({p.currency})")
    console.print(f"User profiles folder: {user_profiles_dir()}")


@profile_app.command("draft")
def profile_draft(samples: list[Path] = typer.Argument(..., exists=True, help="2-5 sample email text files.")):
    """Let the LLM agent draft a profile for a new bank, test it, and save it."""
    from .llm import get_chat_model
    from .profile_builder import build_profile_agent

    texts = [s.read_text(encoding="utf-8-sig") for s in samples]
    agent = build_profile_agent(get_chat_model(load_config().llm))
    with console.status("Drafting and testing a profile..."):
        result = agent.invoke({"samples": texts, "attempts": 0})
    for line in result.get("log", []):
        console.print(f"  [dim]{line}[/]")
    console.print(result.get("profile_yaml") or "(no profile)")
    if result.get("problems"):
        console.print("[yellow]Problems:[/]\n- " + "\n- ".join(result["problems"]))
    if result.get("profile_yaml") and typer.confirm("Save this profile?", default=bool(result.get("passed"))):
        import yaml
        pid = yaml.safe_load(result["profile_yaml"])["id"]
        out = user_profiles_dir() / f"{pid}.yaml"
        out.write_text(result["profile_yaml"], encoding="utf-8")
        console.print(f"[green]Saved[/] {out} - edit it by hand if needed, then test with: expense-agg profile test")


@profile_app.command("suggest")
def profile_suggest(min_samples: int = typer.Option(3, help="LLM-read emails needed per sender.")):
    """Draft profiles now for unknown senders the LLM has read often (also runs after every fetch)."""
    p = _pipeline()
    ok, msg = p.check_llm()
    if not ok:
        console.print(f"[red]{msg}[/]")
        raise typer.Exit(1)
    if not p.suggest_profiles(min_samples=min_samples, progress=console.print):
        console.print(f"No sender has {min_samples}+ new LLM-read emails yet.")


@profile_app.command("suggestions")
def profile_suggestions():
    """Review drafted profiles: accept (future emails skip the LLM) or reject."""
    p = _pipeline()
    items = p.store.list_suggestions("pending")
    if not items:
        console.print("No profile suggestions waiting.")
        return
    for s in items:
        console.rule(f"Suggested profile for {s['sender_key']} (tested on {s['sample_count']} emails)")
        console.print(s["profile_yaml"])
        answer = typer.prompt("a = accept, r = reject, s = skip", default="s").lower()
        if answer == "a":
            console.print(f"[green]Saved[/] {p.accept_suggestion(s['sender_key'])}")
        elif answer == "r":
            p.reject_suggestion(s["sender_key"])


@profile_app.command("test")
def profile_test(file: Path = typer.Argument(..., exists=True), sender: Optional[str] = None):
    """Show what the regex profiles extract from a sample email (no LLM, nothing saved)."""
    from .profiles import ParseError, find_profile, load_profiles

    text = file.read_text(encoding="utf-8-sig")
    prof = find_profile(load_profiles(), sender, text)
    if not prof:
        console.print("[yellow]No profile matches this email[/] - the LLM fallback would be used.")
        raise typer.Exit(1)
    try:
        console.print(f"[green]{prof.name}[/]: {prof.parse(text)}")
    except ParseError as exc:
        console.print(f"[red]{prof.name} matched but parsing failed:[/] {exc}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
