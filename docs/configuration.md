# Configuration

Settings live in `config.yaml` in your data folder. `expense-agg init` and the
dashboard's Settings page write it for you, but you can also edit it by hand.
[`config.example.yaml`](../config.example.yaml) has every option.

```yaml
currency: PKR            # home currency
review_threshold: 0.7    # below this category confidence, ask the user

llm:
  provider: ollama       # ollama | openai_compatible
  model: qwen2.5:3b
  base_url: http://localhost:11434
  num_ctx: 8192          # context window (native Ollama only)
  temperature: 0.0
  max_output_tokens: 600 # hard cap so a looping model cannot hang the app
  keep_alive: 5m         # how long Ollama keeps the model in RAM ("0" = free at once)
  disable_thinking: true # for reasoning models (qwen3...). Use null if your model rejects it
  timeout_seconds: 180

email:
  enabled: true
  imap_host: imap.gmail.com
  imap_port: 993
  username: you@gmail.com
  folder: auto           # "auto" = All Mail on Gmail, else INBOX; or a label/folder name
  senders: [meezanbank.com]
  initial_lookback_days: 30
  max_per_run: 200
```

## Secrets

Passwords are **not** in `config.yaml`. They are stored in the OS keyring
under the service name `expense-agg`:

| Secret | Keyring name | Environment variable override |
|---|---|---|
| IMAP app password | `imap_password` | `EXPENSE_AGG_IMAP_PASSWORD` |
| API key for an OpenAI-compatible server | `llm_api_key` | `EXPENSE_AGG_LLM_API_KEY` |

## Environment variables

| Variable | Effect |
|---|---|
| `EXPENSE_AGG_HOME` | Use another data folder (separate "books", tests) |
| `EXPENSE_AGG_IMAP_PASSWORD` | IMAP password (instead of the keyring) |
| `EXPENSE_AGG_LLM_API_KEY` | API key for `openai_compatible` |

## Using another model server

Any OpenAI-compatible server works, for example LM Studio
(`http://localhost:1234/v1`), llama.cpp server (`http://localhost:8080/v1`) or
vLLM:

```yaml
llm:
  provider: openai_compatible
  base_url: http://localhost:1234/v1
  model: qwen2.5-3b-instruct
```

The model must support JSON-schema structured output and, for the Ask page,
tool calling.
