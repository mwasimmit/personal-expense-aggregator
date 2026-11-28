"""Personal Expense Aggregator.

A local-first expense tracker that reads bank alert emails, extracts
transactions (regex bank profiles first, local LLM as fallback), categorizes
them (your corrections -> keyword rules -> LLM), asks you when it is unsure
(LangGraph human-in-the-loop), and stores everything in SQLite.
"""

__version__ = "0.1.0"
