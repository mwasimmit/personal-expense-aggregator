"""Everything that talks to a language model.

* :func:`get_chat_model` - the provider "adapter": native Ollama by default,
  any OpenAI-compatible server (LM Studio, llama.cpp, vLLM...) as an option.
  The rest of the app only sees a LangChain chat model.
* :class:`LLMBackend` - the two LLM jobs in the pipeline (extract fields from
  an email, pick a category). The pipeline receives a backend object, so tests
  can swap in a fake one and run without any model.
* Ollama helpers used by ``doctor`` and the setup wizard.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .config import LLMConfig
from .credentials import LLM_API_KEY, get_secret
from .models import Mode


# ----------------------------------------------------------------- providers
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

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=cfg.model,
        base_url=cfg.base_url,
        api_key=get_secret(LLM_API_KEY) or "not-needed",
        temperature=cfg.temperature,
        max_tokens=cfg.max_output_tokens,
        timeout=cfg.timeout_seconds,
    )


# ------------------------------------------------------- structured outputs
class ExtractedTransaction(BaseModel):
    """What the LLM must return when reading an unknown bank email.

    Every field is REQUIRED (but may be null). With optional fields, small
    models tend to skip keys or put values in the wrong one; making them answer
    each key in a fixed order is noticeably more accurate.
    """

    is_transaction: bool = Field(description="False for OTPs, promotions, statements, login alerts etc.")
    amount: float | None = Field(description="Transaction amount as a positive number, no commas")
    currency: str | None = Field(description="ISO currency code, e.g. PKR, USD ('Rs.' in Pakistan = PKR)")
    direction: Literal["debit", "credit"] | None = Field(description="debit = money left the account")
    date: str | None = Field(description="Transaction date as YYYY-MM-DD")
    time: str | None = Field(description="Transaction time as HH:MM (24 hour)")
    merchant: str | None = Field(description="Shop, company or person paid (or paying you), e.g. 'CHASE UP F-10'")
    mode: Mode | None = Field(description="How the money moved (pick the closest)")
    account: str | None = Field(description="Masked account or card number only, e.g. xxx1234 or 4321")
    reference: str | None = Field(description="Transaction/reference ID if present, else null")
    description: str | None = Field(description="Narration or remarks if present, else null")


EXTRACT_SYSTEM = """You extract bank transaction details from bank alert emails or SMS.
Rules:
- Only use information present in the text. Never invent values; use null when missing.
- amount is a plain positive number (135496.00, not "135,496.00").
- direction is "debit" when money left the account (debited, paid, withdrawn, purchase)
  and "credit" when money came in (received, credited, deposited). "Your transaction
  of X with/at SHOP was successful" is a payment to that shop: "debit".
- date must be YYYY-MM-DD and time HH:MM in 24-hour format.
- If the text is not a completed money movement (OTP, promotion, failed attempt,
  balance or login alert), set is_transaction to false."""


CATEGORIZE_SYSTEM = """You categorize personal bank transactions.
Pick exactly one category from the allowed list. Use the category descriptions and
the user's past choices. Give a confidence between 0 and 1: use below 0.6 when the
merchant name is ambiguous or unknown. Keep the reason under 20 words."""


class LLMBackend:
    """The LLM-powered steps of the pipeline."""

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self._model: BaseChatModel | None = None

    @property
    def model(self) -> BaseChatModel:
        if self._model is None:
            self._model = get_chat_model(self.cfg)
        return self._model

    def extract(self, text: str, default_currency: str = "PKR") -> ExtractedTransaction:
        structured = self.model.with_structured_output(ExtractedTransaction, method="json_schema")
        messages = [
            SystemMessage(EXTRACT_SYSTEM),
            HumanMessage(f"Today is {date.today().isoformat()}. The user's home currency is {default_currency}; "
                         f"amounts written as 'Rs.' or without a currency are {default_currency}.\n\n"
                         f"Bank message:\n\"\"\"\n{text[:6000]}\n\"\"\""),
        ]
        return structured.invoke(messages)

    def categorize(self, txn: dict, categories: list[dict], examples: list[dict]) -> dict:
        """Return {"category", "confidence", "reason"}; category is always one of `categories`."""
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
        cat_lines = "\n".join(f"- {c['name']}: {c.get('description') or ''}" for c in categories)
        ex_lines = "\n".join(f"- \"{e['merchant_key']}\" -> {e['category']}" for e in examples) or "- (none yet)"
        facts = {k: txn.get(k) for k in ("direction", "amount", "currency", "merchant", "mode", "description")}
        prompt = (
            f"Allowed categories:\n{cat_lines}\n\n"
            f"The user's past choices:\n{ex_lines}\n\n"
            f"Transaction:\n{json.dumps(facts, ensure_ascii=False)}"
        )
        structured = self.model.with_structured_output(schema, method="json_schema")
        result = structured.invoke([SystemMessage(CATEGORIZE_SYSTEM), HumanMessage(prompt)])
        if result.get("category") not in names:  # belt and braces
            return {"category": names[-1], "confidence": 0.0, "reason": "model returned an unknown category"}
        result["confidence"] = max(0.0, min(1.0, float(result.get("confidence", 0))))
        return result


# ------------------------------------------------------------ ollama helpers
def ollama_installed_models(base_url: str) -> list[str]:
    """Names of models pulled in Ollama. Raises if Ollama is not reachable."""
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=5) as resp:
        data = json.load(resp)
    return [m["name"] for m in data.get("models", [])]


def ollama_has_model(base_url: str, model: str) -> bool:
    names = ollama_installed_models(base_url)
    wanted = model if ":" in model else f"{model}:latest"
    return wanted in names or model in names


def check_llm(cfg: LLMConfig) -> tuple[bool, str]:
    """Fast pre-flight check (no generation): is the server up and the model there?"""
    if cfg.provider == "ollama":
        try:
            ollama_installed_models(cfg.base_url)
        except Exception:
            return False, f"Ollama is not running at {cfg.base_url}. Start the Ollama app."
        if not ollama_has_model(cfg.base_url, cfg.model):
            return False, f"Model {cfg.model} is not downloaded. Run: ollama pull {cfg.model}"
        return True, f"{cfg.model} ready"
    try:
        with urllib.request.urlopen(f"{cfg.base_url.rstrip('/')}/models", timeout=5):
            return True, f"{cfg.model} ready"
    except Exception as exc:
        return False, f"LLM server not reachable at {cfg.base_url} ({type(exc).__name__})"


def ollama_pull(base_url: str, model: str, progress=print) -> None:
    """Download a model through the Ollama API, reporting progress lines."""
    import ollama

    client = ollama.Client(host=base_url)
    last = None
    for part in client.pull(model, stream=True):
        status = part.get("status") if isinstance(part, dict) else getattr(part, "status", "")
        if status and status != last:
            progress(status)
            last = status


RECOMMENDED_MODELS = [
    ("qwen2.5:3b", "1.9 GB", "Default. Reliable JSON output, fast on CPU-only laptops."),
    ("llama3.2:3b", "2.0 GB", "Similar size; good alternative on 8 GB RAM machines."),
    ("qwen3:4b", "2.5 GB", "Slightly smarter; keep disable_thinking: true for speed."),
    ("qwen3:8b", "5.2 GB", "Most accurate; needs 16 GB RAM and patience on CPU."),
]
