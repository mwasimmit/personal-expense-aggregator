# Bank profiles

A **bank profile** is a small YAML file that teaches the app to read one
bank's alert emails with regular expressions: no LLM, instant and exact.
Emails that match no profile are still processed, but by the slower LLM
fallback. Adding a profile for your bank is the best contribution you can make.

* Built-in profiles: `src/expense_agg/bank_profiles/*.yaml` (shipped with the app).
* Your own profiles: `<data folder>/profiles/*.yaml` (see `expense-agg profile list`).
  A user profile with the same `id` replaces the built-in one.

## Four ways to get a profile

### 0. Automatically (default)

Just use the app. Each email from an unknown bank is read by the LLM, and good
reads are kept as samples. After **3 emails from the same sender domain**, the
next `fetch` drafts a profile from them, tests it, and checks the regex results
against the LLM's results. A passing profile appears as a suggestion:

* Dashboard: a banner on Overview, then Settings → Bank profiles → **Accept** / **Reject**
* Terminal: `expense-agg profile suggestions`

After you accept it, that bank's emails are parsed by regex: instant, with no
LLM. To run the drafting step right away: `expense-agg profile suggest`.

### 1. Let the agent draft it from files

Save 2–5 alert emails as text files, with your account numbers masked, then:

```powershell
expense-agg profile draft alert1.txt alert2.txt alert3.txt
```

The profile builder agent asks the LLM simple questions about the samples,
builds the regexes in Python, tests them on every sample, and retries with
feedback up to 3 times. It shows the YAML and the remaining problems, then
offers to save it.

### 2. Copy and edit the Meezan profile

Start from [`meezan.yaml`](../src/expense_agg/bank_profiles/meezan.yaml).
The keys are described below.

### 3. Test as you go

```powershell
expense-agg profile test alert1.txt
```

This prints exactly what the profile extracts. In the dashboard, the
**Parser workshop** (Settings → Bank profiles) opens any profile, shows how
each field is found, lets you edit the YAML and test it again, and runs it on
your real SMS export or mailbox before you save.

## Reference

```yaml
id: meezan                  # unique, lower-case
name: Meezan Bank           # shown in the app, stored with each transaction
country: PK
currency: PKR               # used when the text says "Rs." or has no currency

match:                      # the profile is used if ANY of these match
  senders: [meezanbank.com] # substring of the From address
  body_regex:               # or a regex found in the body
    - '(?i)debited from your account \S+ with the following details'

ignore_regex:               # bank emails that are not transactions -> skipped
  - '(?i)\bOTP\b'

amount_regex: '(?P<currency>PKR|Rs\.?)\s*(?P<amount>[\d,]+(?:\.\d{1,2})?)'
account_regex: '(?i)your\s+(?:a/c|account)\s+(?P<account>[xX*]*\d{3,})'   # optional

direction_words:            # searched in the amount's sentence first, then the
                            # whole email; the earliest word found decides
  debit: [debited, deducted, withdrawn]
  credit: [received, credited, deposited]

fields:                     # "Key : Value" lines; first key present wins
  date: [Transaction Date]
  time: [Transaction Time]
  merchant: [Merchant Name, Terminal Name, Beneficiary Account]
  mode: [Mode]
  reference: [Transaction ID]
  description: [Narration]

# For one-line / SMS-style alerts without "Key : Value" lines (all optional):
date_regex: '\d{1,2}/\d{1,2}/\d{4}'   # group 0 = date text
time_regex: '\b\d{1,2}:\d{2}\b'       # group 0 = time text
merchant_regex: '(?i)\bat\s+(?P<merchant>[A-Z0-9][A-Za-z0-9&.\- ]{2,40}?)(?=\s+on\b|[.,]|$)'

# Balance after the transaction, if the alert shows it (optional). Or use a
# "Key : Value" line instead: fields: {balance: [Available Balance]}
balance_regex: '(?i)\bavl\.?\s*bal(?:ance)?[\s:]*(?:Rs\.?|PKR)?\s*(?P<balance>\d[\d,]*(?:\.\d{1,2})?)'

date_formats: ['%d-%b-%Y', '%d/%m/%Y']  # Python strptime formats, tried in order
date_from_arrival: false    # true for SMS alerts without a date: use when the SMS arrived
time_formats: ['%H:%M', '%I:%M %p']

mode_labels:                # raw "Mode" text -> standard payment method
  - pattern: '(?i)\bATM\b'
    label: ATM Withdrawal
  - pattern: '(?i)prepaid'
    label: Mobile Top-up
    use_as_merchant: true   # no merchant line? use the mode text (numbers removed)

sentence_modes:             # no "Mode" line? label from the amount sentence
  - pattern: '(?i)\bsent (?:from|to)\b'
    label: Funds Transfer
```

Standard payment methods (use these labels so the dashboard groups them):
`Card Purchase`, `ATM Withdrawal`, `Funds Transfer`, `Mobile Top-up`,
`Bill Payment`, `Online Payment`, `Cash`, `Account Credit`, `Other`.

## Contributing a profile

1. Add `src/expense_agg/bank_profiles/<bank>.yaml`.
2. Add **masked** sample emails to `tests/fixtures/<bank>_*.txt`. Replace
   account numbers, phone numbers, names and transaction IDs with fake values.
3. Add a test like the ones in `tests/test_profiles.py`.
4. Run `pytest` and open a pull request.
