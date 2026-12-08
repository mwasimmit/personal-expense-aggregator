"""Application configuration.

Everything a user can change lives in one YAML file inside the app's data
folder (see :func:`app_home`). Secrets (email password, API keys) are NOT
stored here - see :mod:`expense_agg.credentials`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from platformdirs import user_data_dir
from pydantic import BaseModel, Field

APP_NAME = "expense-agg"
# Upper limit for "read emails from the last N days" (10 years), shared by the
# setup wizard and the dashboard so both accept the same values.
MAX_LOOKBACK_DAYS = 3650


def app_home() -> Path:
    """Folder that holds config.yaml, the databases and user bank profiles.

    Override with the ``EXPENSE_AGG_HOME`` environment variable (handy for
    tests, or for keeping several separate "books").
    """
    override = os.environ.get("EXPENSE_AGG_HOME")
    home = Path(override) if override else Path(user_data_dir(APP_NAME, appauthor=False))
    home.mkdir(parents=True, exist_ok=True)
    return home


class LLMConfig(BaseModel):
    """Which language model to use and how to talk to it."""

    provider: Literal["ollama", "openai_compatible"] = "ollama"
    model: str = "qwen2.5:3b"
    base_url: str = "http://localhost:11434"
    # Context window. Ollama's default is small and silently truncates long
    # prompts, so we always set it explicitly (native Ollama API only).
    num_ctx: int = 8192
    temperature: float = 0.0
    # Hard cap on generated tokens, so a looping model can never hang the app.
    max_output_tokens: int = 600
    # How long Ollama keeps the model in RAM after a call ("0" frees it at once).
    keep_alive: str = "5m"
    # Turn off "thinking" for reasoning models such as qwen3: faster on CPU and
    # not needed for extraction. Set to null for models that reject the flag.
    disable_thinking: bool | None = True
    timeout_seconds: int = 180


class EmailConfig(BaseModel):
    """IMAP mailbox settings. The password is kept in the OS keyring."""

    enabled: bool = False
    imap_host: str = "imap.gmail.com"
    imap_port: int = 993
    username: str = ""
    # "auto" = the server's All Mail folder if it has one (Gmail), else INBOX.
    # Or name a folder/label, e.g. "INBOX" or "Bank Alerts".
    folder: str = "auto"
    # Only mail FROM these addresses or domains is read. Never scan the whole inbox.
    senders: list[str] = Field(default_factory=list)
    initial_lookback_days: int = 30  # 1..MAX_LOOKBACK_DAYS
    max_per_run: int = 200


class AppConfig(BaseModel):
    currency: str = "PKR"
    # Transactions whose category confidence is below this go to the review queue.
    review_threshold: float = 0.7
    # Names (or account fragments) of YOUR OWN accounts and wallets, e.g.
    # "M.ALI". Money sent to or received from them is a transfer, not
    # spending or income. When this list is set, other IBFT/RAAST payments to
    # people count as spending.
    own_accounts: list[str] = Field(default_factory=list)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    email: EmailConfig = Field(default_factory=EmailConfig)


EMAIL_PRESETS: dict[str, tuple[str, int]] = {
    "gmail": ("imap.gmail.com", 993),
    "outlook": ("outlook.office365.com", 993),
    "yahoo": ("imap.mail.yahoo.com", 993),
    "icloud": ("imap.mail.me.com", 993),
}


def config_path() -> Path:
    return app_home() / "config.yaml"


def db_path() -> Path:
    return app_home() / "expenses.db"


def checkpoint_db_path() -> Path:
    return app_home() / "checkpoints.db"


def user_profiles_dir() -> Path:
    path = app_home() / "profiles"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config() -> AppConfig:
    path = config_path()
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return AppConfig.model_validate(data)
    return AppConfig()


def save_config(cfg: AppConfig) -> Path:
    path = config_path()
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    return path
