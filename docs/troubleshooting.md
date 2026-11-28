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
| LLM error mentioning "thinking" / "think" | Set `llm.disable_thinking: null` in config.yaml. |
| LLM is very slow | First call loads the model (10–30 s). Use a 3B model, close heavy apps, keep `keep_alive: 5m` so it stays loaded between emails. Known banks need no LLM at all: add a bank profile. |
| IMAP login failed | Use an **app password**, not your normal password; check 2-Step Verification is on; check the IMAP server. Outlook.com personal accounts may not allow app passwords (see user guide). |
| Fetch finds 0 emails | Check `email.senders` matches the **From** address of an alert; check `email.folder` (Gmail labels are folders, e.g. `"Bank Alerts"`); use `expense-agg fetch --since 2026-01-01`. |
| `fetch` says "will be retried next run" | The LLM was unavailable. Fix Ollama (see `doctor`); the next `fetch` picks those emails up again (up to 3 tries). |
| No profile suggestion for my bank | It needs 3 LLM-read emails from the same sender domain. Check with `expense-agg profile suggest`. If the drafted profile failed its tests, it tries again after 3 more emails, or use `profile draft`. |
| Emails processed but "invalid" | Look at Settings → Data (processing log) for the error. Save the email text to a file and run `expense-agg parse email.txt` to see each step. |
| Wrong category | Change it in Transactions or Review: it is remembered. Or add a keyword in Settings → Categories. |
| A transaction is stuck in Review | Answer it on the Review page or with `expense-agg review` (Discard removes it). |
| Dashboard shows old code after an update | Stop Streamlit (Ctrl+C) and start `expense-agg dashboard` again. |
| Start completely fresh | Delete the data folder shown by `doctor` (this deletes all transactions). |
