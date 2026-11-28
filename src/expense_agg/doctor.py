"""`expense-agg doctor`: check every moving part and say how to fix what is broken."""

from __future__ import annotations

import sys
from dataclasses import dataclass

from .config import AppConfig, app_home, config_path
from .credentials import IMAP_PASSWORD, get_secret


@dataclass
class Check:
    name: str
    ok: bool | None  # None = skipped / not applicable
    detail: str
    fix: str = ""


def run_checks(cfg: AppConfig, test_llm: bool = True, test_email: bool = False) -> list[Check]:
    checks: list[Check] = []

    v = sys.version_info
    checks.append(Check("Python >= 3.10", v >= (3, 10), f"{v.major}.{v.minor}.{v.micro}",
                        "Install Python 3.10+ from python.org"))

    checks.append(Check("Config file", config_path().exists(), str(config_path()),
                        "Run: expense-agg init"))

    try:
        from .db import Store
        s = Store()
        n = s.conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        s.close()
        checks.append(Check("Database", True, f"{app_home() / 'expenses.db'} ({n} transactions)"))
    except Exception as exc:
        checks.append(Check("Database", False, str(exc), "Check folder permissions of " + str(app_home())))

    from .profiles import load_profiles
    try:
        profs = load_profiles()
        checks.append(Check("Bank profiles", True, ", ".join(p.name for p in profs)))
    except Exception as exc:
        checks.append(Check("Bank profiles", False, str(exc), "Fix or remove the broken YAML file"))

    if cfg.llm.provider == "ollama":
        from .llm import ollama_has_model, ollama_installed_models
        try:
            ollama_installed_models(cfg.llm.base_url)
            checks.append(Check("Ollama server", True, cfg.llm.base_url))
            has = ollama_has_model(cfg.llm.base_url, cfg.llm.model)
            checks.append(Check(f"Model {cfg.llm.model}", has, "installed" if has else "not downloaded",
                                f"Run: ollama pull {cfg.llm.model}"))
        except Exception as exc:
            checks.append(Check("Ollama server", False, f"not reachable at {cfg.llm.base_url} ({exc.__class__.__name__})",
                                "Install from https://ollama.com and start the Ollama app"))
            test_llm = False
    else:
        checks.append(Check("LLM provider", True, f"OpenAI-compatible at {cfg.llm.base_url}"))

    if test_llm:
        import time
        from .llm import LLMBackend
        sample = ("PKR 1,650.00 is Debited from your account xxx1234 with the following details:\n"
                  "Merchant Name : LEOPARDS ABPARA\nTransaction Date : 26-Nov-2026\nTransaction Time : 17:15")
        try:
            t0 = time.time()
            r = LLMBackend(cfg.llm).extract(sample)
            ok = bool(r.is_transaction and r.amount and abs(r.amount - 1650) < 0.01)
            checks.append(Check("LLM structured output", ok, f"{time.time() - t0:.1f}s, amount={r.amount}",
                                "Try another model (qwen2.5:3b recommended)"))
        except Exception as exc:
            checks.append(Check("LLM structured output", False, str(exc)[:200],
                                "If the error mentions 'thinking', set llm.disable_thinking: null in config.yaml"))

    if cfg.email.enabled:
        has_pw = bool(get_secret(IMAP_PASSWORD))
        checks.append(Check("Email password", has_pw, "stored in OS keyring" if has_pw else "missing",
                            "Run: expense-agg init"))
        checks.append(Check("Bank sender addresses", bool(cfg.email.senders), ", ".join(cfg.email.senders) or "none",
                            "Add your bank's alert address in Settings or config.yaml (email.senders)"))
        if test_email and has_pw:
            from .email_client import test_connection
            try:
                checks.append(Check("IMAP login", True, test_connection(cfg.email)))
            except Exception as exc:
                checks.append(Check("IMAP login", False, str(exc)[:200],
                                    "Use an app password (not your normal password) and enable IMAP"))
    else:
        checks.append(Check("Email fetching", None, "disabled", "Enable with: expense-agg init"))
    return checks
