# Contributing

Thanks for helping! The most valuable contributions are:

1. **Bank profiles** for more banks (see [docs/bank-profiles.md](docs/bank-profiles.md)).
2. Bug reports with a masked sample email and the output of `expense-agg parse sample.txt`.
3. Dashboard reports, importers for common bank statement formats, and docs.

## Development setup

```powershell
git clone https://github.com/mwasimmit/personal-expense-aggregator.git
cd personal-expense-aggregator
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Tests use a `FakeLLM` (`tests/conftest.py`) and a temporary data folder, so
they need neither Ollama nor your real data.

## Rules

* **Never commit real bank data.** Mask account numbers, card numbers, phone
  numbers, names and transaction IDs in fixtures (use `xxx1234`,
  `03001234567`, `TID:000001`).
* Keep the LLM optional. Anything a regex or a rule can do reliably should not
  need the model.
* Validate every LLM output: a schema, enums for anything shown in charts, and
  grounding checks against the source text.
* Add or update tests for behavior changes; `pytest` must pass.
* Keep the `main` branch a clean product. Teaching material lives on the
  `course` branch.

## Pull requests

1. Fork and create a branch: `git checkout -b add-hbl-profile`.
2. Make your change with tests.
3. `pytest`
4. Open a pull request describing what changed and how you tested it.
