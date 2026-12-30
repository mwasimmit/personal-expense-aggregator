# User guide

Step-by-step installation and daily use. Written for Windows first; macOS and
Linux commands are the same apart from the virtual-environment activation line.

1. [What you need](#1-what-you-need)
2. [Install](#2-install)
3. [Get an app password for your email](#3-get-an-app-password-for-your-email)
4. [First-time setup](#4-first-time-setup)
5. [Daily use](#5-daily-use)
6. [Fetch automatically](#6-fetch-automatically)
7. [Adding transactions that are not in email](#7-adding-transactions-that-are-not-in-email)
8. [Categories, budgets and teaching the app](#8-categories-budgets-and-teaching-the-app)
9. [Exporting to Excel](#9-exporting-to-excel)
10. [Your data, backup and privacy](#10-your-data-backup-and-privacy)

## 1. What you need

| | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB |
| CPU | any 64-bit, 4 cores | Core i5/i7 or Ryzen 5/7 |
| GPU | not needed | not needed |
| Disk | 4 GB free (model ~2 GB) | |
| Software | Python 3.10+, Ollama, Git | |

A GPU is **not** required. With a CPU only, known banks (regex profiles) are
processed instantly. Unknown formats take about 15–25 seconds each with
`qwen2.5:3b`.

## 2. Install

### 2.1 Python
Download Python 3.10 or newer from <https://www.python.org/downloads/>. During
installation tick **"Add python.exe to PATH"**.

### 2.2 Ollama and a model
1. Install Ollama from <https://ollama.com/download> and start it (it runs in the tray).
2. Download the default model (about 1.9 GB):

```powershell
ollama pull qwen2.5:3b
```

Other good choices on a CPU-only laptop: `llama3.2:3b` (similar) and `qwen3:4b`
(slightly smarter, slower).

### 2.3 The app
Put the project in a **short path** such as `C:\code`. Very long folder paths
cause "filename too long" errors on Windows.

```powershell
cd C:\code
git clone https://github.com/mwasimmit/personal-expense-aggregator.git
cd personal-expense-aggregator
```

Then either run the setup script, which does the steps below for you:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

...or do it by hand:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

(macOS/Linux: `source .venv/bin/activate`.)

## 3. Get an app password for your email

The app logs in to your mailbox with **IMAP** and an **app password**: a
separate password that only works for mail apps and can be revoked any time.
Never use your normal password.

**Gmail**
1. Turn on 2-Step Verification: Google Account → Security.
2. Open <https://myaccount.google.com/apppasswords>, create one named
   `expense-agg` and copy the 16-character password.
3. IMAP is on by default for Gmail.

**Yahoo Mail**: Account security → Generate app password.

**iCloud**: <https://account.apple.com> → Sign-In and Security → App-Specific Passwords.

**Outlook.com / Hotmail**: Microsoft has been switching personal accounts to
OAuth-only IMAP, so app passwords may not work. If login fails, forward your
bank alerts to a Gmail address, or use the "Paste an SMS or email" page.

**Find your bank's sender address.** Open one alert email and look at the
**From** address, e.g. `something@meezanbank.com`. You will enter this address
(or just the domain `meezanbank.com`) during setup. The app reads only mail
from these senders.

## 4. First-time setup

```powershell
expense-agg init
```

The wizard asks for:

1. **Currency**: e.g. `PKR`.
2. **Model**: offers to download it if it is missing.
3. **Email**: provider, address, app password (saved to Windows Credential
   Manager), bank sender address(es), and how many days back to read on the
   first run.

Then check that everything works:

```powershell
expense-agg doctor --email
```

Every row should say OK. The table tells you how to fix anything that fails.
See also [troubleshooting.md](troubleshooting.md).

## 5. Daily use

```powershell
expense-agg dashboard
```

Your browser opens the dashboard. Its pages:

* **Overview**: KPIs and charts for the selected month.
* **Transactions**: search and filter; change a category in the table and press
  *Save changes*. The app remembers it for that merchant. Rows with **Delete**
  ticked are listed first and only deleted after you confirm; a message then
  says what was changed and deleted. To count a transaction in another month
  (e.g. a salary received on 30 December that is for January), pick it under
  **Count in month**: monthly totals, charts, budgets, the Excel report and
  *Ask* use that month, while the date itself stays as in the message. Clear
  the cell to undo.
* **Review**: transactions the agent was unsure about. Pick a category and
  press Save.
* **Add**: a manual form, or paste an SMS/email.
* **Import**: CSV/Excel bank statements.
* **Ask**: questions in plain English, e.g. *"Which merchants cost me the most
  this year?"* or *"Did I spend more this month than last month?"*. The local
  model only picks a ready-made tool and a period word (this_year,
  last_month, 2026-11, last_3_months...); Python works out the dates and all
  the totals, so figures are exact. Open **Figures behind this answer** to see
  the tool it used, the dates it covered and the table it read. Shops whose
  name is spelled in different ways are added together. To see how well your
  model picks tools, run `expense-agg ask-eval` (15 typical questions).
* **Settings**: email, model, categories and budgets, bank profiles, and the
  data folder.

To fetch new alerts, press **Settings → Email → Fetch new emails now**, or
use the terminal:

```powershell
expense-agg fetch
```

If something needs your review, `fetch` tells you. You can answer in the
terminal with `expense-agg review`.

**Was the LLM off when the messages came in?** Everything it could not
categorize lands in Review. Start Ollama, open the **Review** page and click
**Ask the LLM again** (all items, or only those the LLM could not reach), or
**Ask LLM** on a single item. Items the LLM is now sure about are stored; the
rest stay with its new suggestion. Your rules and remembered merchants are used
first. In the terminal: `expense-agg review --retry`. This also helps after
switching to a better model.

**What `fetch` does for you:**

* **Checks Ollama first.** If Ollama is not running, known-bank emails are
  still processed (regex); the others are kept and **retried on the next
  run**, up to 3 times. Nothing is lost.
* **Skips non-transactions** (OTPs, promotions) and **duplicates** (the same
  alert twice, forwarded copies).
* **Learns new banks.** After 3 emails from an unknown bank, it suggests a
  bank profile. Accept it in Settings → Bank profiles and that bank's emails
  no longer need the LLM.

### Adding another bank or a wallet (JazzCash, EasyPaisa...)

Settings → Bank profiles → **Parser workshop**. A parser (bank profile) reads
one bank's or wallet's alerts in a fraction of a second, without the local model.

1. **Start from** *New bank or wallet*. Give it a name (e.g. *JazzCash*) and
   choose whether its alerts come by **Email** or **SMS**. For both, make two
   parsers: one for each.
2. **Sender**: for email, the From address of its alerts (it is added to
   the senders the app reads); for SMS, the sender exactly as it appears in
   your SMS export (e.g. `8558`).
3. Paste 2-10 real alerts, with a line containing `---` between them. Include
   each kind you get: money out, money in, bill, top-up, fee, and one that
   shows the balance if your alerts do. Each should contain the amount.
4. Click **Draft parser**. The local model reads each sample once, then the
   app works out the format. Then check it in four tabs:
   - **What it read**: amount, money in/out, date, merchant and **balance after**
     for every sample, and the problem when one can't be read.
   - **How it reads**: each field in plain words, with the pattern (regular
     expression) or the `Label :` it uses.
   - **Edit**: change the samples or the parser's YAML, then **Test again**.
   - **Test on real messages**: SMS: upload your SMS export and pick the
     sender. Email: read that sender's mail from the last N days (read-only).
     You see how many were read, failed, skipped (OTPs, no amount) or not
     recognised, the time per message, and each failed message. Nothing is saved.
5. **Save parser**.

To check or change a parser you already have, choose *A saved parser* and
**Open**. Saving a built-in parser (Meezan) keeps your own copy, which is used
instead of the built-in one.

After an import or fetch, the result says how many messages a parser read and
how many went to the local model.

From then on those alerts are read instantly without the LLM: fetch email as
usual, or import the wallet's SMS on the Import page. A profile you no longer
want can be removed under *Profiles in use*. Make sure **Your own accounts**
(Settings → Categories) lists the names your bank and wallet use for you, so
money moved between them is a transfer, not spending or income.

### Your accounts and wallets

Settings → **Accounts** lists the accounts you have, e.g. *Meezan* (bank),
*JazzCash* and *Easypaisa* (wallets). For each one:

- **Comes from**: the bank or wallet name its transactions carry, which is
  the parser's name (the info box lists the names found in your transactions).
  Choose several if, for example, a wallet has one parser for email and one for SMS.
- **Last digits** (optional): only when you have two accounts with the same
  bank. Transactions whose account or card number ends with them go to that account.
- **Starting balance** and **On**: what the account held on that day, before
  that day's transactions. It's used for account balances.

After you save, a preview lists the stored transactions that would be linked,
and **Link** links them. New transactions are linked as they arrive. Manual
entries and cash stay unlinked unless you pick an account.

On the Transactions page, the **Account** column shows each transaction's
account, and you can change it there. The rules never undo a change you make.
The Add form has an Account choice too. Removing an account
keeps its transactions; they are just unlinked.

All commands: `expense-agg --help`.

| Command | What it does |
|---|---|
| `init` | Setup wizard |
| `doctor [--email] [--skip-llm]` | Check everything |
| `fetch [--since YYYY-MM-DD] [--reimport]` | Read new bank emails (`--since`: also older ones from that date; `--reimport`: read all again, any date, after an update) |
| `watch --every 15` | Fetch every 15 minutes until stopped |
| `review [--retry]` | Answer the review queue in the terminal (`--retry`: let the LLM try them again first) |
| `add 850 "Corner Cafe" --category "Food & Dining"` | Add a transaction |
| `parse alert.txt` | Process one saved email/SMS text file |
| `import statement.csv` | Import a CSV/Excel file |
| `export report.xlsx` | Excel workbook with report sheets (or `.csv`) |
| `ask "question"` | Ask the Q&A agent |
| `ask-eval` | Check how well your model answers typical questions |
| `dashboard` | Open the dashboard |
| `profile list / test / draft` | Manage bank profiles |
| `profile suggestions` | Accept/reject profiles the agent learned |
| `profile suggest` | Draft profiles now for senders with 3+ LLM-read emails |
| `graph` | Print the pipeline graph (Mermaid) |

## 6. Fetch automatically

**Option A: keep a window open**

```powershell
expense-agg watch --every 15
```

**Option B: Windows Task Scheduler** (runs even when no window is open)

1. Find the full path of the command:

```powershell
(Get-Command expense-agg).Source
```

2. Create a task that runs every 30 minutes:

```powershell
schtasks /Create /TN "ExpenseAggFetch" /SC MINUTE /MO 30 /TR "\"C:\code\personal-expense-aggregator\.venv\Scripts\expense-agg.exe\" fetch"
```

(Replace the path with the one from step 1. Remove the task with
`schtasks /Delete /TN ExpenseAggFetch`.)

**macOS/Linux:** add a cron line such as
`*/30 * * * * /path/to/.venv/bin/expense-agg fetch`.

## 7. Adding transactions that are not in email

* **Cash and other banks**: dashboard → **Add** → *Fill a form*. Leave the
  category on *(auto-detect)* to let the agent choose.
* **SMS-only banks**: dashboard → **Add** → *Paste an SMS or email*.
* **An SMS export** (columns like `DateTime`, `Contact`, `Content`, from any
  phone SMS-backup app): dashboard → **Import**, or `expense-agg import sms.csv`.
  No conversion needed. The app recognizes the file, lists the senders and ticks
  the ones that look like banks (short codes or names, not phone numbers).
  Check each sender's **Bank / wallet** name (filled from the file's `Name`
  column, e.g. *JazzCash* for `8558`). It is stored with the sender's
  transactions, so the Transactions page can show and filter them, and
  Settings → Accounts can link them.
  A quick regex check first skips messages that are not transactions, so the
  LLM's time goes only to the ones that matter. It skips messages with no
  amount (PKR, Rs, Rs.), OTP/PIN codes, failed or declined payments,
  promotions, due reminders, and anything without transaction wording such as
  debited, credited, sent, received, paid, withdrawn or transferred. The page
  shows how many it skipped for each reason before you start. Each remaining
  message is read by the agent exactly like an email:
  regex for known formats, the local LLM for others. Messages without a date
  use the time they arrived. A date from the local LLM is kept only if it is
  written in the message; otherwise the message's own date is used (a date
  like 12/09/2026 is matched to when the SMS arrived). To fix rows imported
  before this check, use Settings → Data → *Dates that don't match their
  message*. It also finds dates with day and month swapped, by comparing them
  with the day the SMS arrived; for rows imported before that day was stored,
  import the same SMS file again first. Whether money came in or went out is read from the wording
  (sent, paid, received, "transaction of PKR 500 with SHOP"...). If a message
  doesn't say, it waits in **Review**, where you pick the type. To correct a
  stored one, change **Type** (and the category) on the Transactions page and
  click *Save changes*. After 5 LLM reads from the same sender, the agent
  tries to learn a regex profile (named as you named the sender); approve it
  and the rest import instantly. Senders such as wallets write many kinds of
  message: a parser that reads most kinds without mistakes is suggested, and
  the kinds it can't read go to the local model. If the agent can't learn one,
  Settings → Bank profiles → *Parsers the app couldn't learn* opens its
  messages in the Parser workshop so you can finish it. Importing a file again
  names transactions you imported earlier without a name. A
  transaction you got both by email and by SMS is stored once. To clean up older duplicates, use Settings → Data →
  *Duplicates between email and SMS* (or `expense-agg dedupe`). Importing the
  same file again adds nothing. In the terminal, choose senders with
  `--contact 8079 --contact MEEZANBANK`.
* **Many at once**: dashboard → **Import**, or `expense-agg import file.csv`.
  Download the template from the Import page. Bank statements with separate
  *Debit* and *Credit* columns are supported, and columns are matched by name.
  Importing the same file twice adds nothing.

### Cash: spent when withdrawn, or a pocket wallet

Settings → Data → **Cash** chooses how ATM withdrawals count:

* **Spent when withdrawn** (default): a withdrawal is spending the day you take
  it out. Don't also record what you buy with that cash, or it counts twice.
* **Pocket wallet: spent when I record purchases**: from a start date you pick,
  a withdrawal only moves money from the bank to your pocket. Record cash
  purchases on **Add** with *Paid with: Cash*; those are the spending. Cash
  someone gives you is added with *Received* and *Paid with: Cash*. Withdrawals
  before the start date stay as they were, so past months keep their totals.
  The page shows each month's spending now and after, before you save.

With the pocket wallet, Overview shows **Cash in pocket**:
opening amount + withdrawals + cash received − cash purchases. Nobody records
every rickshaw fare, so now and then press **Count my cash** and type what is
really in your pocket. The difference is recorded today as *Cash not recorded*
spending, or, if you have more than expected, as cash received (not income).

## 8. Categories, budgets and teaching the app

**Settings → Categories** lets you:

* **Add or rename categories.** Pick a *kind*: `expense` (money out), `income`
  (money in) or `transfer` (moving your own money; excluded from totals).
* **Edit keywords**, e.g. add `savour` to *Food & Dining*. Keywords are matched
  as whole words in the merchant name and description, then in the payment
  mode.
* **Set a monthly budget.** Budget bars appear on the Overview page.
* **Write a good description.** It is what the LLM reads when it has to guess.
* **Add your own rules** under *Your rules*, when one merchant means different
  things. Example: school fees and electricity are both paid through
  *1BILL INVOICES*. A rule "alert contains `1BILL, 10045` → Education" (where
  10045 is the start of the school's consumer number) files only those
  payments as Education; other 1BILL payments keep their category. All the
  comma-separated words must appear; capitals don't matter. You can limit a
  rule to money out or in, or use a regular expression. Rules come before
  everything the app learned. After adding one, the page lists stored
  transactions it would change: untick any to keep, then **Apply**.
  Email transactions imported before rules existed kept only the merchant;
  run *Re-import all bank emails* once so rules can see the full alert.
* **List your own accounts** under *Your own accounts*: the names your bank
  shows when you send money to your own wallet or another account of yours,
  e.g. `M.ALI` (one per line; dots and spaces don't matter). Money sent to
  or received from them is a *Transfer* and is left out of spending and income.
  Every other IBFT/RAAST/Funds Transfer to a person then counts as spending.
  After saving, the page lists stored transactions that would be re-filed;
  click **Re-file** to apply. Only automatic choices change, never yours.
  In the terminal: `expense-agg own-accounts "M.ALI" "ALEE"`.

  Without this list every transfer is left out of the totals, including
  payments to other people such as rent. The LLM never picks *Transfers*; only
  this list, keyword rules or your own choices do.

Every time you pick a category in the Review page or change one in the
Transactions table, the app remembers the merchant. Next time it is
categorized instantly, without asking and without the LLM.

## 9. Exporting to Excel

```powershell
expense-agg export expenses.xlsx --month 2026-11
```

The workbook has these sheets: *Transactions*, *Monthly Summary*, *By
Category (all time)*, *By Category <month>*, *Top Merchants* and *Budget
<month>*. It opens in Excel, LibreOffice Calc or Google Sheets (File →
Import). The **Transactions** page also has download buttons.

## 10. Your data, backup and privacy

* **Where:** `%LOCALAPPDATA%\expense-agg\` on Windows (shown in Settings → Data
  and by `doctor`). On macOS it is `~/Library/Application Support/expense-agg`
  and on Linux `~/.local/share/expense-agg`.
  * `config.yaml`: settings (no passwords)
  * `expenses.db`: your transactions
  * `checkpoints.db`: paused review conversations
  * `profiles/`: your own bank profiles
* **Backup:** copy that folder.
* **Start over:** delete that folder.
* **Separate books** (e.g. personal and business): set
  `EXPENSE_AGG_HOME` to another folder before running a command.
* **Privacy:** no telemetry and no cloud calls. The LLM runs in Ollama on your
  machine. Your email password is stored in Windows Credential Manager (macOS
  Keychain / Linux Secret Service), never in a file. The mailbox is opened
  read-only.
