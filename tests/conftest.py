"""Shared test fixtures. No test needs Ollama: the LLM is replaced by a fake."""

from __future__ import annotations

from pathlib import Path

import pytest

from expense_agg.llm import ExtractedTransaction

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8-sig")


def extraction(**fields) -> ExtractedTransaction:
    """An LLM extraction result; unspecified fields are null."""
    base = dict.fromkeys(ExtractedTransaction.model_fields, None)
    base["is_transaction"] = True
    return ExtractedTransaction.model_validate({**base, **fields})


class FakeLLM:
    """Stands in for LLMBackend. Records calls so tests can assert the LLM was (not) used."""

    def __init__(self, extraction_result: ExtractedTransaction | None = None, category: str = "Other",
                 confidence: float = 0.3):
        self.extraction = extraction_result or globals()["extraction"](is_transaction=False)
        self.category = category
        self.confidence = confidence
        self.calls: list[str] = []

    def extract(self, text: str, default_currency: str = "PKR") -> ExtractedTransaction:
        self.calls.append("extract")
        if callable(self.extraction):  # a function text -> ExtractedTransaction
            return self.extraction(text)
        return self.extraction

    def categorize(self, txn, categories, examples) -> dict:
        self.calls.append("categorize")
        names = [c["name"] for c in categories]
        cat = self.category if self.category in names else names[-1]
        return {"category": cat, "confidence": self.confidence, "reason": "fake"}


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Every test gets its own empty data folder."""
    monkeypatch.setenv("EXPENSE_AGG_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def make_pipeline():
    from expense_agg.pipeline import Pipeline

    created = []

    def _make(llm=None):
        p = Pipeline(llm=llm or FakeLLM())
        created.append(p)
        return p

    yield _make
    for p in created:
        p.close()
