# Troubleshooting

Start with:

```powershell
expense-agg doctor --email
```

| Problem | Fix |
|---|---|
| `expense-agg` is not recognized | Activate the virtual environment: `.\.venv\Scripts\Activate.ps1`. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |
| `ImportError: DLL load failed ... The filename or extension is too long` | The project or venv path is too long for Windows. Move the project to a short folder such as `C:\code`. |
| Ollama server: FAIL | Start the Ollama app (tray icon). Check <http://localhost:11434> in a browser: it should say "Ollama is running". |
| Model not downloaded | `ollama pull qwen2.5:3b` |
| Model not downloaded, but you did download it | Ollama looks for models in the `OLLAMA_MODELS` folder when that variable is set. If you set it (e.g. to `D:\ollama\models`) after downloading, move the contents of `%USERPROFILE%\.ollama\models` there, or remove the variable, then restart Ollama. Check with `ollama list`. |
| SMS import: every message ends as `llm_error` | Ollama is not running or has no model: run `expense-agg doctor`. Re-run the import afterwards; finished messages are skipped. |
| The same transaction shows twice, once from email and once from SMS | Settings -> Data -> *Duplicates between email and SMS* lists SMS rows that repeat an email one (same day, amount and minute) and removes them; the email copy is kept. In the terminal: `expense-agg dedupe`. Imports since the fix skip these automatically; this cleans up older ones. |
| SMS import: a real transaction is counted under `skipped_...` | The quick check before the agent (`skip_reason` in `importers.py`) did not recognise the wording. Add the bank's word to `_TXN_WORDS`, or loosen the `_NOISE` pattern that matched, and import again. |
| An import or fetch seems to stop when I open another page | It runs in the background. The sidebar shows its progress; return to the Import page (or Settings -> Email) to see the result. |
| LLM error mentioning "thinking" / "think" | Set `llm.disable_thinking: null` in config.yaml. |
| LLM is very slow | First call loads the model (10–30 s). Use a 3B model, close heavy apps, keep `keep_alive: 5m` so it stays loaded between emails. Known banks need no LLM at all: add a bank profile. |
| IMAP login failed | Use an **app password**, not your normal password; check 2-Step Verification is on; check the IMAP server. Outlook.com personal accounts may not allow app passwords (see user guide). |
| Fetch finds 0 emails | Settings → Email → **Test connection** shows how many bank emails it can see. Check `email.senders` matches the **From** address of a real alert exactly (e.g. `no-reply@` vs `noreply@`). Keep `email.folder: auto`: Gmail filters often archive alerts so they are not in INBOX. Then `expense-agg fetch --since 2024-01-01`. |
| The connection test shows thousands of messages | Older versions reported the whole folder. Update the app; it now counts only emails from your bank senders. |
| Only some old emails were read | Each batch reads at most `max_per_run` (200) emails, oldest first. `expense-agg fetch` and the dashboard button keep going until nothing is waiting; a first import of years of alerts takes a while because new merchants are categorized by the LLM (about 6 s each). |
| Payments shown as income, or wrong merchants, after an update | Re-read all emails with the fixed parser: `expense-agg fetch --reimport`, or Settings → Email → **Re-import all bank emails**. Manual entries and your category choices are kept. It reads emails of every date, whatever the "first run" days setting says. |
| Older emails were never read (e.g. only the last month) | The first fetch goes back only "First run: read emails from the last N days" (saved with **Save**). Read the rest once with `expense-agg fetch --since 2021-01-01` (keeps going until all are read), or use **Re-import all bank emails**. |
| `fetch` says "will be retried next run" | The LLM was unavailable. Fix Ollama (see `doctor`); the next `fetch` picks those emails up again (up to 3 tries). |
| No profile suggestion for my bank | It needs 3 LLM-read emails from the same sender domain. Check with `expense-agg profile suggest`. If the drafted profile failed its tests, it tries again after 3 more emails, or use `profile draft`. |
| Emails processed but "invalid" | Look at Settings → Data (processing log) for the error. Save the email text to a file and run `expense-agg parse email.txt` to see each step. |
| Wrong category | Change it in Transactions or Review: it is remembered. Or add a keyword in Settings → Categories. |
| Spending on the Overview chart is lower than the sum of my debits | Debits filed as *Transfers* are not counted as spending. List your own accounts in Settings -> Categories -> **Your own accounts** (or `expense-agg own-accounts`) and re-file: then only money moved between your own accounts is left out. |
| A transaction is stuck in Review | Answer it on the Review page or with `expense-agg review` (Discard removes it). |
| Dashboard shows old code after an update | Stop Streamlit (Ctrl+C) and start `expense-agg dashboard` again. |
| Start completely fresh | Delete the data folder shown by `doctor` (this deletes all transactions). |
