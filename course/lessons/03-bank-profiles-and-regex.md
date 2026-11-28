# Lesson 03 - Bank profiles and regex parsing

**Time:** ~90 minutes
**Files:** `src/expense_agg/profiles.py`, `src/expense_agg/bank_profiles/meezan.yaml`, `src/expense_agg/categorize.py`, `src/expense_agg/default_categories.yaml`

## Learning objectives

After this lesson you can:

- Explain what a **bank profile** is and why it is data (YAML) rather than code.
- Read `meezan.yaml` and say which line handles which part of an alert.
- Follow `BankProfile.parse` step by step, including how it fails (`ParseError`) and what the pipeline graph does then.
- Explain the deterministic categorizer: **merchant memory** first, then keyword rules, and why the
  merchant is searched before the payment mode.

---

## 1. Why profiles?

For a bank whose format you know, a few regular expressions beat any LLM: instant, exact,
testable. Writing those regexes *in Python* for every bank would turn the codebase into a pile of
`if bank == ...` branches. Instead, each bank is described by a small YAML file validated by a
Pydantic model:

```python
# src/expense_agg/profiles.py:40-57 (abridged)
class BankProfile(BaseModel):
    id: str
    name: str
    currency: str = "PKR"
    match: MatchRules = Field(default_factory=MatchRules)
    ignore_regex: list[str] = Field(default_factory=list)
    amount_regex: str
    account_regex: str | None = None
    direction_words: dict[str, list[str]]
    fields: dict[str, list[str]] = Field(default_factory=dict)
    ...
    mode_labels: list[ModeLabel] = Field(default_factory=list)
```

Profiles ship inside the package (`bank_profiles/`) and users can add their own in
`<app home>/profiles/`; a user profile with the same `id` wins (`profiles.py:168-180`). Adding a
bank needs **no code change** - which is also what makes the profile-builder agent in Lesson 07
possible. The app even suggests profiles on its own: after the LLM has read 3 alerts from an
unknown sender, it drafts a profile for you to accept (`expense-agg profile suggestions`), and
from then on that bank is parsed here, by regex, with no LLM call.

## 2. Reading `meezan.yaml`

```yaml
# src/expense_agg/bank_profiles/meezan.yaml:17-29
match:
  # The profile is used when the sender OR the body matches.
  senders: [meezanbank.com]
  body_regex:
    - '(?i)(?:received to|debited from|credited to) your account \S+ with the following details'

# Emails from the bank that are not transactions (skipped without calling the LLM).
ignore_regex:
  - '(?i)\bOTP\b'
  - '(?i)one[- ]time password'

amount_regex: '(?P<currency>PKR|Rs\.?)\s*(?P<amount>[\d,]+(?:\.\d{1,2})?)'
account_regex: '(?i)your\s+(?:a/c|account)\s+(?P<account>[xX*]*\d{3,})'
```

| Key | Purpose |
|-----|---------|
| `match` | Is this email from this bank? Sender domain **or** a signature phrase in the body. Body matching lets pasted text (no sender) still use the profile. |
| `ignore_regex` | Known non-transactions (OTPs). The pipeline ends with `not_transaction` **without an LLM call**. |
| `amount_regex` | Named groups `currency` and `amount`. |
| `direction_words` | Words that mean debit vs credit (`meezan.yaml:31-33`). |
| `fields` | For `Key : Value` lines: which keys feed which field; first key found wins (`meezan.yaml:36-42`). |
| `mode_labels` | Turn raw mode text ("VISA ATM CW") into a standard label ("ATM Withdrawal") (`meezan.yaml:50-62`). |

## 3. `parse()` step by step

```mermaid
flowchart TD
    A[text] --> B[amount_regex]
    B -- no match --> X[ParseError: amount not found]
    B --> C[currency: 'Rs' -> profile currency]
    C --> D[_direction: earliest debit/credit word]
    D -- none --> Y[ParseError]
    D --> E[_key_values: all 'Key : Value' lines]
    E --> F[fields mapping, first key wins]
    F --> G[date/time via formats]
    G -- no date --> Z[ParseError: date not found]
    G --> H[mode_labels -> standard mode]
    H --> I[strip_long_numbers on merchant]
    I --> J[dict of Transaction fields]
```

The amount and currency:

```python
# src/expense_agg/profiles.py:72-79
amount_m = re.search(self.amount_regex, text)
if not amount_m:
    raise ParseError("amount not found")
amount = float(amount_m.group("amount").replace(",", ""))
currency = self.currency
if "currency" in amount_m.groupdict() and amount_m.group("currency"):
    raw = amount_m.group("currency").upper().rstrip(".")
    currency = self.currency if raw in ("RS", "") else raw
```

"Rs." is ambiguous worldwide (Pakistan, India, Sri Lanka...), so it maps to the **profile's**
currency. Remember this - in Lesson 04 the LLM gets this exact case wrong.

Direction picks the word that appears **earliest** in the text (`profiles.py:128-136`), using
whole-word matching. The `Key : Value` lines are collected by one regex:

```python
# src/expense_agg/profiles.py:22
KEY_VALUE_LINE = re.compile(r"^\s*(?P<key>[A-Za-z][A-Za-z #/.()-]{1,40}?)\s*:\s*(?P<value>.*?)\s*$", re.MULTILINE)
```

and values that are only punctuation ("`Narration : .`") are treated as empty
(`profiles.py:144-145`). That is why the salary fixture has no `description`
(`tests/test_profiles.py:22`).

Mode labels can also supply a merchant. A mobile top-up has no "Merchant Name" line, only
`Mode : JAZZ PREPAID 03001234567`:

```python
# src/expense_agg/profiles.py:116-125
raw_mode = out.get("mode")
if raw_mode:
    for rule in self.mode_labels:
        if re.search(rule.pattern, raw_mode):
            out["mode"] = rule.label
            if rule.use_as_merchant and not out.get("merchant"):
                out["merchant"] = strip_long_numbers(raw_mode)
            break
if "merchant" in out:
    out["merchant"] = strip_long_numbers(out["merchant"])
```

Result: mode `Mobile Top-up`, merchant `JAZZ PREPAID`, and the phone number is gone - better for
privacy and for grouping (`tests/test_profiles.py:36-39`).

### What happens on failure?

`ParseError` is caught by the `regex_parse` node, which records the error and lets the router send
the text to the LLM instead:

```python
# src/expense_agg/graph.py:71-75
try:
    fields = prof.parse(text)
except ParseError as exc:
    return {"errors": [f"regex_parse: {exc}"], "trace": ["regex_parse: failed -> LLM fallback"]}
return {"extracted": fields, "parse_method": "regex", "trace": ["regex_parse: ok"]}
```

A bank changing its email template therefore degrades to "slower" rather than "broken".

## 4. Deterministic categorization

`categorize.py` runs before any LLM. First **merchant memory** (what the user taught):

```python
# src/expense_agg/categorize.py:29-36
def from_memory(txn: dict, recall) -> Guess | None:
    """`recall` is Store.recall - a function merchant_key -> memory row."""
    key = merchant_key(txn.get("merchant"), txn.get("mode"))
    row = recall(key)
    if not row:
        return None
    confidence = min(0.99, 0.85 + 0.05 * row["times_confirmed"])
    return Guess(row["category"], confidence, "memory", f"you filed '{key}' as {row['category']} before")
```

Then **keyword rules** from the `categories` table. Two details matter:

- Whole-word matching with lookarounds, so `atm` does not match inside `treatment`
  (`categorize.py:53`, `tests/test_categorize.py:14-15`).
- Categories are filtered by direction: `expense`/`transfer` kinds for debits, `income`/`transfer`
  for credits (`categorize.py:24-26`).

### Lesson learned: the salary that became a "transfer"

During development a salary credit arrived with mode `Funds Transfer`. The `Transfers` category has
the keyword `funds transfer`; the `Salary & Income` category had a keyword matching the payer. The
first version searched merchant, mode and description as one string and picked the longest
keyword, so the **mode** won and the salary was filed as `Transfers` - the income chart was wrong.

The fix: search **what the money was for** (merchant, description) first, and **how it moved**
(mode) only if that finds nothing:

```python
# src/expense_agg/categorize.py:45-57
texts = [
    " ".join(str(txn.get(k) or "") for k in ("merchant", "description")).lower(),
    str(txn.get("mode") or "").lower(),
]
for haystack in texts:
    best: tuple[int, str, str] | None = None
    for cat in allowed:
        for kw in cat["keywords"]:
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", haystack):
                if best is None or len(kw) > best[0]:
                    best = (len(kw), cat["name"], kw)
    if best:
        return Guess(best[1], 0.9, "rule", f"keyword '{best[2]}'")
```

The regression test `test_merchant_keywords_beat_mode_keywords` (`tests/test_categorize.py:25-30`)
keeps it fixed, and also checks that an unknown merchant paid by transfer still lands in `Transfers`.

---

## Run it

```powershell
$env:EXPENSE_AGG_HOME = "C:\src\pea-sandbox"
expense-agg profile list
expense-agg profile test tests\fixtures\meezan_debit_atm.txt
expense-agg profile test tests\fixtures\meezan_debit_topup.txt
pytest tests\test_profiles.py tests\test_categorize.py -q
```

`profile test` shows the parsed dict without the LLM and without saving anything
(`cli.py:310-324`). Now break it on purpose: copy `meezan_debit_card.txt` to `broken.txt`, delete
the `Transaction Date` line, and run `expense-agg profile test broken.txt`. You should see
`matched but parsing failed: transaction date not found`.

---

## Exercises

1. **(Easy)** Write a masked fixture for a Meezan **IBFT credit** (e.g. `Mode : IBFT`,
   `Sender Name : ALI KHAN`). Add a test asserting `mode == "Funds Transfer"`, `direction == "credit"`
   and `merchant == "ALI KHAN"`. Which YAML lines make it work?
2. **(Easy)** Add a keyword to a category in `default_categories.yaml` and a test proving it is used.
   Why do you need a fresh sandbox (`EXPENSE_AGG_HOME`) to see the change in the CLI? (Hint: `db.py:139-141`.)
3. **(Medium)** Some banks write amounts as `PKR1,650` (no space) or `1,650.00 PKR` (currency after).
   Extend `amount_regex` in a copy of the profile to handle both, keeping the named groups, and add
   tests for each format.
4. **(Stretch)** Write a profile YAML by hand for an SMS-style bank using `date_regex`,
   `time_regex` and `merchant_regex` (see `profiles.py:51-54`) for the alert
   `Your HBL card was used for Rs. 3,450.50 at CHASE UP F-10 on 27/11/2026`. Put it in
   `C:\src\pea-sandbox\profiles\` and confirm with `expense-agg profile test`.

---

## Quiz

1. Why are bank profiles YAML files instead of Python functions?
2. A Meezan OTP email arrives from `alerts@meezanbank.com`. Which node ends the run, and is the LLM called?
3. What does `parse()` do with the currency token `Rs.`?
4. What happens in the pipeline graph when a known bank's email is missing the date?
5. Why is the merchant searched before the mode in `from_rules`?

<details>
<summary>Answers</summary>

1. Adding a bank becomes a data change, not a code change; profiles are validated by Pydantic,
   can be user-supplied, and can be drafted automatically by an agent - even suggested from the
   LLM's own earlier reads (Lesson 07).
2. `regex_parse` - `should_ignore` matches the OTP pattern and returns `status="not_transaction"`;
   the router sends the run to `END`. No LLM call (`graph.py:69-70`, `tests/test_pipeline.py:52-55`).
3. Maps it to the profile's own currency (PKR for Meezan), because "Rs." is ambiguous (`profiles.py:77-79`).
4. `parse` raises `ParseError("transaction date not found")`; `regex_parse` records the error and the
   router sends the text to `llm_extract` (`graph.py:195-198`).
5. The merchant says *what* the money was for; the mode only says *how* it moved. Otherwise a salary
   paid by "Funds Transfer" was categorized as `Transfers`.

</details>
