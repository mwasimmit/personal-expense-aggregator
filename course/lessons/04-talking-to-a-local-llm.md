# Lesson 04 - Talking to a local LLM

**Time:** ~120 minutes
**Files:** `src/expense_agg/llm.py`, `src/expense_agg/config.py`, `src/expense_agg/graph.py` (`llm_extract`)

## Learning objectives

After this lesson you can:

- Write a **provider adapter** so the app works with native Ollama or any OpenAI-compatible server.
- Get **structured output** from a small model using a Pydantic model or a raw JSON schema.
- Explain why every extraction field is **required but nullable**, and why `mode` is an enum.
- Implement **grounding checks** that reject LLM values not present in the source text.
- Choose safe generation settings: temperature, context size, an output-token cap, thinking off.

---

## 1. The provider adapter

The rest of the app never imports `ChatOllama` or `ChatOpenAI`. It calls one function:

```python
# src/expense_agg/llm.py:29-45
def get_chat_model(cfg: LLMConfig) -> BaseChatModel:
    """Return a LangChain chat model for the configured provider."""
    if cfg.provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = dict(
            model=cfg.model,
            base_url=cfg.base_url,
            temperature=cfg.temperature,
            num_ctx=cfg.num_ctx,
            num_predict=cfg.max_output_tokens,
            keep_alive=cfg.keep_alive,
            client_kwargs={"timeout": cfg.timeout_seconds},
        )
        if cfg.disable_thinking is not None:
            kwargs["reasoning"] = not cfg.disable_thinking
        return ChatOllama(**kwargs)
```

The fallback branch (`llm.py:47-56`) returns `ChatOpenAI` pointed at any OpenAI-compatible
`base_url` (LM Studio, llama.cpp server, vLLM...), with the API key read from the OS keyring.

Why prefer **native Ollama** by default? The native API exposes options the OpenAI-compatible
endpoint does not, notably `num_ctx` (context window) - see the comment at `config.py:39-41`:
Ollama's default context is small and *silently truncates* long prompts.

The settings, all in one Pydantic model:

| Setting | Default | Why (`config.py`) |
|---------|---------|-------------------|
| `model` | `qwen2.5:3b` | Reliable JSON on CPU (line 37) |
| `temperature` | `0.0` | Extraction should be repeatable (line 42) |
| `num_ctx` | `8192` | Avoid silent truncation (line 41) |
| `max_output_tokens` | `600` | Hard cap so a looping model cannot hang the app (lines 43-44) |
| `disable_thinking` | `True` | Turn off "thinking" for reasoning models such as qwen3 (lines 47-49) |
| `timeout_seconds` | `180` | Fail instead of waiting forever (line 50) |

> **Lesson learned: the runaway generation.** Early on, one extraction call never returned: the
> model kept generating. The fix was the `max_output_tokens` cap, passed as `num_predict` for
> Ollama (`llm.py:39`) and `max_tokens` for OpenAI-compatible servers (`llm.py:54`). A structured
> answer here is well under 600 tokens, so the cap costs nothing in normal use.

`LLMBackend` creates the model lazily (`llm.py:105-109`), so the app starts - and the regex path
works - even when Ollama is not running. Before an email fetch, `check_llm()` (`llm.py:164-178`)
does a fast pre-flight check *without generating anything*: is the server up, and is the model
pulled? If the model call still fails mid-run (timeout, bad JSON), `llm_extract` returns status
`llm_error` (`graph.py:78-83`) and the email is retried on the next fetch (Lesson 06).

## 2. Structured output with a Pydantic schema

Free text is useless to a pipeline. We ask for JSON that matches a schema:

```python
# src/expense_agg/llm.py:60-78 (abridged)
class ExtractedTransaction(BaseModel):
    """...Every field is REQUIRED (but may be null). With optional fields, small
    models tend to skip keys or put values in the wrong one; making them answer
    each key in a fixed order is noticeably more accurate."""

    is_transaction: bool = Field(description="False for OTPs, promotions, statements, login alerts etc.")
    amount: float | None = Field(description="Transaction amount as a positive number, no commas")
    currency: str | None = Field(description="ISO currency code, e.g. PKR, USD ('Rs.' in Pakistan = PKR)")
    direction: Literal["debit", "credit"] | None = Field(description="debit = money left the account")
    ...
    merchant: str | None = Field(description="Shop, company or person paid (or paying you), e.g. 'CHASE UP F-10'")
    mode: Mode | None = Field(description="How the money moved (pick the closest)")
```

and call it with:

```python
# src/expense_agg/llm.py:111-119
def extract(self, text: str, default_currency: str = "PKR") -> ExtractedTransaction:
    structured = self.model.with_structured_output(ExtractedTransaction, method="json_schema")
    messages = [
        SystemMessage(EXTRACT_SYSTEM),
        HumanMessage(f"Today is {date.today().isoformat()}. The user's home currency is {default_currency}; "
                     f"amounts written as 'Rs.' or without a currency are {default_currency}.\n\n"
                     f"Bank message:\n\"\"\"\n{text[:6000]}\n\"\"\""),
    ]
    return structured.invoke(messages)
```

`method="json_schema"` sends the JSON schema to the server, which **constrains decoding** so the
output must parse. The field `description`s become part of the schema the model sees - they are
prompt text, so write them carefully.

### Lesson learned: required-but-nullable

The first version declared fields as `amount: float | None = None` (optional). In JSON schema terms
those keys were **not required**. `qwen2.5:3b` then often skipped keys and - worse - put the
merchant name into `reference`. Removing the defaults made every key *required* while still
allowing `null`. Now the model has to answer every key, in order, and the merchant goes where it
belongs. Note the absence of `= None` on each field: that is the whole fix.

### Lesson learned: an enum for the payment mode

When `mode` was a free string, the model produced values like `"HBL Debit Card"` or `"payment"`.
Each new spelling became a new slice in the dashboard's payment-method chart. Typing the field as
`Mode` - a `Literal` of nine allowed values (`models.py:22-23`) - turns it into a JSON-schema `enum`,
so the model can only pick from the list.

### A schema built at runtime

Categories are user-editable, so the categorization schema is built per call, with the allowed
names as an `enum`:

```python
# src/expense_agg/llm.py:123-133
names = [c["name"] for c in categories]
schema = {
    "title": "CategoryGuess",
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": names},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "reason": {"type": "string"},
    },
    "required": ["category", "confidence", "reason"],
}
```

And still, "belt and braces": the result is re-checked in Python and the confidence clamped
(`llm.py:144-146`). Never assume a constraint was enforced.

## 3. Grounding checks: trust, but verify

A schema guarantees the **shape** of an answer, not its **truth**. The `llm_extract` node checks the
values against the source text:

```python
# src/expense_agg/graph.py:92-105
# Grounding checks: never trust LLM output that is not in the source text.
text = state.get("text") or ""
notes, force_review = [], False
cur = (fields.get("currency") or "").upper()
if not cur or cur not in text.upper():
    fields["currency"] = prof.currency if prof else cfg.currency
    if cur:
        notes.append(f"currency {cur} not in text -> {fields['currency']}")
if fields.get("amount") is not None:
    plain = text.replace(",", "")
    amt = float(fields["amount"])
    if not any(s in plain for s in {f"{amt:.2f}", f"{amt:.1f}", f"{amt:g}", str(int(amt))}):
        force_review = True
        notes.append(f"amount {amt} not found in text -> needs review")
```

Two different policies:

- **Currency not in text** -> *repair* it with the configured currency. Low risk, easy default.
- **Amount not in text** -> *escalate*: set `force_review=True` so the transaction goes to the
  review queue even if the category is confident (`graph.py:209-211`). The amount is too important
  to guess.

### Lesson learned: "Rs." is not INR

For the SMS `Your HBL card was used for Rs. 3,450.50 at CHASE UP F-10 ...` the model answered
`currency: "INR"`. "Rs." is used in India too, and the model's training data has more Indian
examples. Two fixes, in layers:

1. **Prompt:** the human message now states the user's home currency and that "Rs." means that
   currency (`llm.py:115-116`).
2. **Grounding check:** `INR` does not appear in the text, so it is replaced with `PKR`.

The test pins both behaviours with a fake model that deliberately returns `INR`:

```python
# tests/test_pipeline.py:35-36
# Grounding: "INR" is not in the text, so the configured currency is used
assert result["transaction"]["currency"] == "PKR"
```

and `test_hallucinated_amount_forces_review` (`tests/test_pipeline.py:40-45`) does the same for an
invented amount.

```mermaid
flowchart LR
    T[source text] --> L[LLM structured output]
    L --> S{schema valid?}
    S -- "no / call failed" --> E[status llm_error: retried next fetch]
    S -- yes --> G1{currency in text?}
    G1 -- no --> R1[replace with home currency]
    G1 -- yes --> G2
    R1 --> G2{amount in text?}
    G2 -- no --> R2[force_review = true]
    G2 -- yes --> V[validate node]
    R2 --> V
```

---

## Run it

Ollama must be running with `qwen2.5:3b` pulled.

```powershell
$env:EXPENSE_AGG_HOME = "C:\src\pea-sandbox"
expense-agg doctor
```

The `LLM structured output` row times one extraction of a Meezan sample (`doctor.py:61-74`).

Now look at the schema the model receives, then call the backend directly. Create `scratch_04.py`:

```python
import json, time
from expense_agg.config import load_config
from expense_agg.llm import ExtractedTransaction, LLMBackend

print(json.dumps(ExtractedTransaction.model_json_schema(), indent=2)[:1500])

sms = "Your HBL card was used for Rs. 3,450.50 at CHASE UP F-10 on 27/11/2026"
backend = LLMBackend(load_config().llm)
t0 = time.time()
print(backend.extract(sms, "PKR"))
print(f"{time.time() - t0:.1f}s")
```

```powershell
python scratch_04.py
```

Check: is `"required"` listing every field? Is `mode` an `enum`? On the author's CPU-only laptop
one call took 14-24 s at ~17 tokens/s; note your own number.

---

## Exercises

1. **(Easy)** Run `scratch_04.py` three times with `temperature` 0.0 and then three times with 0.8
   (`LLMConfig(temperature=0.8)`). Record differences. Why is 0.0 the default for extraction?
2. **(Medium)** Reproduce the "optional fields" bug: make a copy of `ExtractedTransaction` where
   every field has `= None`, compare the two JSON schemas, and run both on 5 different fake SMS
   texts. Count how often `merchant` ends up in the wrong field.
3. **(Medium)** Add a **date grounding check** to `llm_extract`: the day number of the extracted date
   must appear in the text; otherwise set `force_review`. Add a test in `tests/test_pipeline.py` using
   `FakeLLM(extraction(...))` with a wrong date.
4. **(Stretch)** Point the app at an OpenAI-compatible server (e.g. LM Studio) by setting
   `llm.provider: openai_compatible` and `llm.base_url` in your sandbox `config.yaml`. Which settings in
   `LLMConfig` stop having an effect, and why?

---

## Quiz

1. Why does the app call `get_chat_model()` instead of constructing `ChatOllama` directly everywhere?
2. What is the difference between `amount: float | None = None` and `amount: float | None = Field(description=...)` in the generated JSON schema, and why did it matter?
3. Why is `mode` typed as `Mode` in `ExtractedTransaction`?
4. The LLM returns `currency="PKR"` for a text that only says "Rs.". What does the grounding check do?
5. Why does a missing amount *force review* while a wrong currency is silently repaired?

<details>
<summary>Answers</summary>

1. It is the single provider adapter: one place to switch between native Ollama and
   OpenAI-compatible servers and to apply shared settings (temperature, token cap, timeout).
   Callers only see a LangChain `BaseChatModel`.
2. With a default, the field is not in `required`, so the model may skip it. Without a default it is
   required but nullable. The 3B model skipped keys and misplaced the merchant into `reference` when
   fields were optional.
3. So the schema has an `enum` and the model must choose one of nine standard modes; free-text modes
   polluted the payment-method chart.
4. "PKR" is not in the text, so the value is replaced - with the same `PKR` from the profile or
   config - and a note is added to the trace. The check is purely textual.
5. Amount errors change your totals and cannot be safely guessed, so a human must look. The currency
   has a safe default (the home currency) and the prompt already tells the model about it.

</details>
