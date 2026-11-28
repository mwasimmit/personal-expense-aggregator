# Lesson 02 - The data model and SQLite storage

**Time:** ~75 minutes
**Files:** `src/expense_agg/models.py`, `src/expense_agg/db.py`, `src/expense_agg/default_categories.yaml`

## Learning objectives

After this lesson you can:

- Explain why every source (email, manual form, CSV) is converted into **one** Pydantic model.
- Use Pydantic validators to normalise data at the boundary.
- Explain the **fingerprint** used for duplicate detection, including the manual-entry exception.
- Read the SQLite schema and the `Store` repository class, and explain each table's job.
- Explain `merchant_key` and why it matters for **merchant memory**.

---

## 1. One shape for every transaction

The module docstring states the rule:

> Every source (email, manual form, CSV import) ends up as this one shape, so the rest of the
> system never needs to know where a transaction came from. (`models.py:3-4`)

```python
# src/expense_agg/models.py:28-35
class Transaction(BaseModel):
    txn_date: date
    txn_time: time | None = None
    amount: float = Field(gt=0, description="Always positive; see `direction`.")
    currency: str = "PKR"
    direction: Direction = "debit"
    account: str | None = Field(None, description="Masked account/card, e.g. xxx1234")
    mode: str | None = Field(None, description="How money moved: Card Purchase, ATM, Mobile Top-up...")
```

Design choices worth noticing:

- **`amount` is always positive** (`gt=0`) and the sign lives in `direction` (`"debit"` or
  `"credit"`). This avoids the classic "is -500 a refund or a purchase?" confusion.
- **`category_source`** (`models.py:41`) records *who* chose the category: `user`, `memory`, `rule`,
  `llm` or `default` (`models.py:25`). This is gold for debugging and for the dashboard.
- **`origin`** and **`source_id`** (`models.py:44-45`) record where the row came from (email
  Message-ID, import row hash...).

Validators normalise data so the rest of the code can trust it:

```python
# src/expense_agg/models.py:48-56
@field_validator("currency")
@classmethod
def _upper(cls, value: str) -> str:
    return (value or "PKR").strip().upper()

@field_validator("amount")
@classmethod
def _round(cls, value: float) -> float:
    return round(float(value), 2)
```

In the pipeline graph, the `validate` node (`graph.py:118-131`) calls
`Transaction.model_validate(fields)`. A `ValidationError` becomes `status="invalid"` and a readable
error, instead of a crash. (A failed *model call* is different: `llm_extract` returns
`status="llm_error"`, which is retried on a later run - see Lesson 06.)

### The payment-method list

```python
# src/expense_agg/models.py:20-23
MODES = ["Card Purchase", "ATM Withdrawal", "Funds Transfer", "Mobile Top-up", "Bill Payment",
         "Online Payment", "Cash", "Account Credit", "Other"]
Mode = Literal["Card Purchase", "ATM Withdrawal", "Funds Transfer", "Mobile Top-up", "Bill Payment",
               "Online Payment", "Cash", "Account Credit", "Other"]
```

`MODES` (a list) feeds the dashboard dropdown; `Mode` (a `Literal`) is used in the LLM's
extraction schema so the model *must* pick one of these values. Lesson 04 tells the story of why
this enum was added.

## 2. The fingerprint: duplicates by content

Banks resend alerts, you forward emails, you import a statement that overlaps with emails you
already fetched. The app needs a stable ID that is the same for the same real-world transaction:

```python
# src/expense_agg/models.py:58-72
def fingerprint(self) -> str:
    """Stable ID used to detect duplicates (same alert fetched twice, etc.)."""
    parts = [
        (self.bank or "").lower(),
        self.txn_date.isoformat(),
        self.txn_time.strftime("%H:%M") if self.txn_time else "",
        f"{self.amount:.2f}",
        self.direction,
        (self.account or "").lower(),
        (self.reference or self.merchant or self.mode or "").lower().strip(),
    ]
    # Two identical manual entries are allowed (two coffees on one day).
    if self.origin == "manual" and self.source_id:
        parts.append(self.source_id)
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
```

- It uses the bank reference if present, else the merchant, else the mode.
- **Manual entries are special.** Buying two identical coffees on the same day is real, so a
  manual entry adds its unique `source_id` (a random UUID from `pipeline.py:65`) and never
  collides. Imports do **not** get this exception, so importing the same file twice adds nothing
  (`tests/test_misc.py:45-46`).

## 3. `merchant_key`: normalising for memory

```python
# src/expense_agg/models.py:79-88
def merchant_key(merchant: str | None, mode: str | None = None) -> str | None:
    """Normalize a merchant name so 'JAZZ PREPAID 0300...' and 'Jazz Prepaid 0333...'
    are remembered as the same thing ('jazz prepaid')."""
    base = merchant or mode
    if not base:
        return None
    key = _DIGITS.sub(" ", base.lower())
    key = re.sub(r"[^a-z0-9&@.\- ]", " ", key)
    key = _SPACES.sub(" ", key).strip()
    return key or None
```

Runs of 3+ digits are removed (`_DIGITS = re.compile(r"\d{3,}")`, `models.py:75`), so phone numbers
and terminal IDs do not split one merchant into many. The test
`test_merchant_key_normalizes_numbers` (`tests/test_categorize.py:44`) pins this down.

## 4. SQLite: the single source of truth

`db.py` explains the choice in its docstring: one local file, no server, primary keys for
duplicates, SQL for queries; Excel/CSV are produced from it on demand (`db.py:3-5`).

```mermaid
erDiagram
    transactions {
        TEXT id PK "fingerprint"
        TEXT txn_date
        REAL amount
        TEXT direction
        TEXT merchant
        TEXT category
        TEXT category_source
    }
    categories {
        TEXT name PK
        TEXT kind "expense / income / transfer"
        TEXT keywords "JSON list"
        REAL monthly_budget
    }
    merchant_memory {
        TEXT merchant_key PK
        TEXT category
        INTEGER times_confirmed
    }
    processed_messages {
        TEXT message_id PK
        TEXT status
        INTEGER attempts
    }
    llm_samples {
        INTEGER id PK
        TEXT sender_key "sender domain"
        TEXT text
        TEXT fields "JSON LLM read"
    }
    profile_suggestions {
        TEXT sender_key PK
        TEXT profile_yaml
        TEXT status "pending / failed / accepted / rejected"
    }
    pending_reviews {
        TEXT thread_id PK
        TEXT payload "JSON interrupt request"
    }
    settings {
        TEXT key PK
        TEXT value
    }
```

| Table | Job | Defined at |
|-------|-----|-----------|
| `transactions` | One row per transaction; `id` is the fingerprint | `db.py:24-46` |
| `categories` | Names, kind, keywords for rules, optional budget | `db.py:49-55` |
| `merchant_memory` | What the user taught: merchant -> category | `db.py:57-63` |
| `processed_messages` | Every email looked at, so it is never processed twice; `attempts` lets `llm_error` rows be retried | `db.py:65-73` |
| `llm_samples` | Good LLM reads from unknown senders, used to learn a bank profile | `db.py:75-83` |
| `profile_suggestions` | Drafted bank profiles waiting for your approval | `db.py:85-93` |
| `pending_reviews` | LangGraph threads paused at `human_review` | `db.py:95-100` |
| `settings` | Small key/value store, e.g. `last_fetch_date` | `db.py:102-105` |

`processed_messages` is not quite "never twice" any more: `is_processed()` returns `False` for an
`llm_error` row whose `attempts` is below `MAX_LLM_ATTEMPTS` (3), and `mark_processed()` adds 1 to
`attempts` on every run (`db.py:258-274`). Lessons 06 and 07 cover the retry and learning tables.

### The `Store` class

All SQL lives in one repository class (`db.py:127-128`). The constructor makes startup idempotent:

```python
# src/expense_agg/db.py:130-141
def __init__(self, path: str | Path | None = None):
    self.path = Path(path) if path else db_path()
    self.conn = sqlite3.connect(self.path, check_same_thread=False)
    self.conn.row_factory = sqlite3.Row
    self.conn.executescript(SCHEMA)
    try:  # databases created by v0.1.0 lack this column
        self.conn.execute("ALTER TABLE processed_messages ADD COLUMN attempts INTEGER NOT NULL DEFAULT 1")
    except sqlite3.OperationalError:
        pass
    if not self.conn.execute("SELECT 1 FROM categories LIMIT 1").fetchone():
        for cat in load_default_categories():
            self.upsert_category(**cat)
```

- `CREATE TABLE IF NOT EXISTS` makes the schema safe to run every time. It does not add new
  columns to an old table, so the `ALTER TABLE` in a `try` is a tiny migration for older databases.
- Default categories are copied from `default_categories.yaml` only on first run; after that the
  user owns them.
- `check_same_thread=False` lets Streamlit (which uses threads) share the connection.

Inserting is duplicate-safe at the database level too:

```python
# src/expense_agg/db.py:150-160
def insert_transaction(self, txn: Transaction) -> str:
    txn_id = txn.fingerprint()
    row = txn.model_dump(mode="json")
    row.update(id=txn_id, created_at=_now(), updated_at=None)
    cols = [c for c in TXN_COLUMNS if c in row]
    self.conn.execute(
        f"INSERT OR IGNORE INTO transactions ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
        ...
```

The graph checks `store.exists(txn_id)` in its `dedupe` node first (`graph.py:133-136`), but
`INSERT OR IGNORE` is a second safety net. Column names come from the fixed `TXN_COLUMNS` list,
and values are always passed as `?` parameters.

Merchant memory grows confidence with repetition:

```python
# src/expense_agg/db.py:238-248
existing = self.recall(key)
if existing and existing["category"] == category:
    self.conn.execute(
        "UPDATE merchant_memory SET times_confirmed=times_confirmed+1, updated_at=? WHERE merchant_key=?",
        (_now(), key),
    )
else:  # new merchant, or the user changed their mind
    self.conn.execute(
        "INSERT OR REPLACE INTO merchant_memory(merchant_key, category, times_confirmed, updated_at) VALUES (?,?,1,?)",
```

---

## Run it

Create `scratch_02.py` in the project root (do not commit it):

```python
from datetime import date
from expense_agg.models import Transaction, merchant_key
from expense_agg.db import Store

a = Transaction(txn_date=date(2026, 11, 26), amount="1,650".replace(",", ""), currency=" pkr ",
                merchant="LEOPARDS ABPARA", account="xxx1234", bank="Meezan Bank")
print(a.currency, a.amount, a.fingerprint())

b = a.model_copy(update={"source_id": "<forwarded@mail>"})
print("same fingerprint for a forwarded copy:", a.fingerprint() == b.fingerprint())

m1 = Transaction(txn_date=date(2026, 11, 27), amount=850, merchant="Corner Cafe", origin="manual", source_id="manual:1")
m2 = m1.model_copy(update={"source_id": "manual:2"})
print("two coffees are different:", m1.fingerprint() != m2.fingerprint())

print(merchant_key("JAZZ PREPAID 03001234567"))

store = Store()
print(store.insert_transaction(a), store.exists(a.fingerprint()))
print([c["name"] for c in store.list_categories()][:5])
```

```powershell
$env:EXPENSE_AGG_HOME = "C:\src\pea-sandbox"
python scratch_02.py
pytest tests\test_categorize.py -q
```

Then try `Transaction(txn_date="2026-11-26", amount=-5)` in a Python shell and read the
`ValidationError`.

---

## Exercises

1. **(Easy)** Add a test to `tests/test_categorize.py` (or a new `tests/test_models.py`) proving
   that `Transaction(..., currency=" usd ")` is stored as `"USD"` and that `amount=10.005` is rounded.
2. **(Easy)** Write a SQL query (run it through `store.conn.execute`) that returns total spending per
   `category_source`. What share of your sandbox rows needed the LLM?
3. **(Medium)** The fingerprint ignores `currency`. Construct two transactions that are clearly
   different but get the same fingerprint. Should `currency` be added? What would happen to
   existing databases if you changed the fingerprint formula? Write a short answer and, if you
   change it, a migration plan.
4. **(Stretch)** Add a `tags` feature: a new table `transaction_tags(txn_id, tag)` plus
   `Store.add_tag` / `Store.tags_for`. Keep all SQL inside `Store`, use parameters, and add a test.

---

## Quiz

1. Why is `amount` always positive?
2. Which fields make up the fingerprint, and what extra part is added for manual entries?
3. Why does importing the same CSV twice add nothing, while adding the same manual coffee twice adds two rows?
4. What does `merchant_key("Jazz Prepaid 03339876543")` return?
5. Which two mechanisms prevent a duplicate transaction row?

<details>
<summary>Answers</summary>

1. The sign is carried by `direction` (`debit`/`credit`), so there is one unambiguous representation
   (`models.py:31-33`).
2. Bank, date, time (HH:MM), amount, direction, account, and reference-or-merchant-or-mode. Manual
   entries also append their `source_id` (`models.py:69-71`).
3. Imports have `origin="import"`, so the `source_id` is not part of the fingerprint and identical
   rows collide. Manual entries get a random UUID `source_id` that is included.
4. `"jazz prepaid"` - the long digit run is removed and the text lower-cased.
5. The graph's `dedupe` node (`store.exists`) and `INSERT OR IGNORE` on the `id` primary key.
   (A third check, `processed_messages`, stops the same *email* being processed again.)

</details>
