"""
Application state.

The ledger and its context features are computed once at startup and held in
memory. Classification and planning are cheap enough to run per request;
building fleet-level context features is not, because it rolls a time window
over every bank in the ledger.

Benchmark figures are read from a precomputed file rather than evaluated live.
Scoring strategies against the oracle takes minutes, which is fine for a
nightly script and unacceptable for a cold start on a free host.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd

from recoveriq.classifier import Context, build_context_features, context_from_row
from recoveriq.taxonomy import FailureCause, Rail

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
LEDGER_PATH = DATA_DIR / "transactions.csv"
TRUTH_PATH = DATA_DIR / "latent.csv"
STATS_PATH = DATA_DIR / "stats.json"


@dataclass
class Ledger:
    """The in-memory ledger, prepared with context features."""

    frame: pd.DataFrame
    failures: pd.DataFrame
    truth: dict[str, str]

    def row(self, txn_id: str) -> pd.Series | None:
        match = self.failures[self.failures["txn_id"] == txn_id]
        return None if match.empty else match.iloc[0]

    def context(self, txn_id: str) -> Context | None:
        row = self.row(txn_id)
        return None if row is None else context_from_row(row)


@lru_cache(maxsize=1)
def ledger() -> Ledger:
    """
    Load and prepare the ledger. Cached, so the cost is paid once per process.

    If the shipped CSV is missing the app generates one, which keeps a fresh
    clone runnable without a build step.
    """
    if not LEDGER_PATH.exists():
        from recoveriq.generate import generate

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        generate(n=8000, days=60, seed=7, out_dir=DATA_DIR)

    frame = pd.read_csv(LEDGER_PATH, keep_default_na=False)
    prepared = build_context_features(frame)
    failures = prepared[prepared["status"] == "FAILED"].reset_index(drop=True)

    truth: dict[str, str] = {}
    if TRUTH_PATH.exists():
        latent = pd.read_csv(TRUTH_PATH)
        truth = dict(zip(latent["txn_id"], latent["failure_cause"]))

    return Ledger(frame=prepared, failures=failures, truth=truth)


@lru_cache(maxsize=1)
def benchmark() -> dict:
    """
    Precomputed strategy comparison, written by scripts/build_app_stats.py.

    Returns an empty structure if the file is absent so the app still serves.
    """
    if not STATS_PATH.exists():
        return {"available": False}
    return json.loads(STATS_PATH.read_text(encoding="utf-8"))


def context_from_row_safe(row: pd.Series) -> Context | None:
    """
    Build a Context from a ledger row, returning None rather than raising.

    A single malformed row should drop out of a queue listing, not take the
    whole response down with it.
    """
    try:
        return context_from_row(row)
    except (ValueError, KeyError, TypeError):
        return None


def synthetic_context(
    rail: Rail,
    amount_inr: float,
    issuer_bank: str,
    bank_health_multiple: float,
    days_to_salary: float,
    customer_segment: str,
    prior_failures_30d: int,
    is_recurring: bool,
    attempted_at: datetime | None = None,
) -> Context:
    """
    Build a Context from simulator inputs rather than from a ledger row.

    `bank_health_multiple` is how far above its own baseline the bank is
    currently failing — the fleet-level signal the classifier leans on most.
    A value of 1.0 means the bank is behaving normally.
    """
    baseline = 0.14
    return Context(
        rail=rail,
        amount_inr=amount_inr,
        issuer_bank=issuer_bank,
        attempted_at=attempted_at or datetime(2026, 1, 22, 15, 0),
        bank_failure_rate=baseline * bank_health_multiple,
        bank_baseline_rate=baseline,
        days_to_salary=days_to_salary,
        customer_segment=customer_segment,
        prior_failures_30d=prior_failures_30d,
        is_recurring=is_recurring,
    )


def known_banks() -> list[str]:
    from recoveriq.generate import ISSUER_BANKS

    return list(ISSUER_BANKS)


def known_segments() -> list[str]:
    from recoveriq.generate import CUSTOMER_SEGMENTS

    return list(CUSTOMER_SEGMENTS)


def causes() -> list[str]:
    return [c.value for c in FailureCause]


def rails() -> list[str]:
    return [r.value for r in Rail]
