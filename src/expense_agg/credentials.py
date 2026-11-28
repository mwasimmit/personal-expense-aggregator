"""Secret storage.

Passwords never go into config.yaml. They are kept in the operating system's
credential store (Windows Credential Manager, macOS Keychain, Secret Service on
Linux) through the ``keyring`` library.

For servers/CI an environment variable wins: ``EXPENSE_AGG_IMAP_PASSWORD``,
``EXPENSE_AGG_LLM_API_KEY``.
"""

from __future__ import annotations

import os

import keyring

SERVICE = "expense-agg"

IMAP_PASSWORD = "imap_password"
LLM_API_KEY = "llm_api_key"


def get_secret(name: str) -> str | None:
    env_value = os.environ.get(f"EXPENSE_AGG_{name.upper()}")
    if env_value:
        return env_value
    try:
        return keyring.get_password(SERVICE, name)
    except Exception:  # no keyring backend available
        return None


def set_secret(name: str, value: str) -> None:
    keyring.set_password(SERVICE, name, value)


def delete_secret(name: str) -> None:
    try:
        keyring.delete_password(SERVICE, name)
    except Exception:
        pass
