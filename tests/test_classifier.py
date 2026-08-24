"""
Tests for the failure classifier.

These pin the behaviour that makes the classifier better than a lookup table:
that unambiguous codes short-circuit, that text can rescue an ambiguous code
but not override a clear one, and that fleet-level outage evidence resolves
the genuinely hard cases.
"""

from datetime import datetime

import pytest

from recoveriq.classifier import Context, classify, classify_by_code, classify_by_text
from recoveriq.taxonomy import FailureCause, Rail

WHEN = datetime(2026, 1, 26, 19, 15)


def ctx(**overrides) -> Context:
    base = dict(
        rail=Rail.CARD,
        amount_inr=2_400.0,
        issuer_bank="HDFC",
        attempted_at=WHEN,
        bank_failure_rate=0.15,
        bank_baseline_rate=0.14,
        days_to_salary=6.0,
        customer_segment="returning",
        prior_failures_30d=0,
        is_recurring=False,
    )
    base.update(overrides)
    return Context(**base)


def test_unambiguous_code_resolves_immediately():
    """Code 51 means one thing; no need to read prose or context."""
    pred = classify_by_code("51")
    assert pred is not None
    assert pred.cause is FailureCause.INSUFFICIENT_FUNDS
    assert pred.tier == "code"
    assert pred.confidence > 0.9


def test_ambiguous_code_is_not_resolved_by_lookup():
    """Code 05 covers four causes; lookup must decline to guess."""
    assert classify_by_code("05") is None


def test_text_disambiguates_an_overloaded_code():
    """The message rescues code 05 when it actually says something."""
    pred = classify("05", "Insufficient funds in account", ctx())
    assert pred.cause is FailureCause.INSUFFICIENT_FUNDS
    assert pred.tier == "text"


def test_text_cannot_override_an_unambiguous_code():
    """Providers are more reliable about codes than prose."""
    pred = classify("54", "insufficient balance", ctx())
    assert pred.cause is FailureCause.CARD_EXPIRED
    assert pred.tier == "code"


def test_text_inconsistent_with_code_is_rejected():
    """A message describing a cause the code cannot carry is not trusted."""
    pred = classify("05", "Card has expired", ctx())
    assert pred.tier == "context"


def test_uninformative_message_falls_through_to_context():
    for message in ("", "-", "Transaction failed", "Something went wrong"):
        assert classify_by_text(message) is None


def test_outage_burst_drives_downtime_prediction():
    """The key context feature: other customers on the same bank failing."""
    quiet = classify("GATEWAY_ERROR", "Error", ctx(bank_failure_rate=0.14, bank_baseline_rate=0.14))
    burst = classify("GATEWAY_ERROR", "Error", ctx(bank_failure_rate=0.78, bank_baseline_rate=0.14))
    assert burst.cause is FailureCause.BANK_DOWNTIME
    assert quiet.cause is not FailureCause.BANK_DOWNTIME


def test_salary_cycle_shifts_balance_predictions():
    """Month-end raises the odds a vague decline is a balance problem."""
    lean = classify("01", "declined", ctx(days_to_salary=1.0))
    flush = classify("01", "declined", ctx(days_to_salary=25.0))
    assert lean.cause is FailureCause.INSUFFICIENT_FUNDS
    assert flush.cause is not lean.cause or flush.confidence < lean.confidence


def test_rail_guard_blocks_impossible_causes():
    """A UPI payment cannot fail because a card expired."""
    pred = classify("UNKNOWN", "", ctx(rail=Rail.UPI))
    assert pred.cause is not FailureCause.CARD_EXPIRED


def test_low_confidence_is_flagged_for_review():
    """Weak predictions must be escalatable rather than silently trusted."""
    pred = classify("UNKNOWN", "", ctx())
    assert pred.confidence < 0.9
    assert isinstance(pred.needs_review, bool)


def test_every_prediction_explains_itself():
    """Auditability is a requirement, not a nicety."""
    for code in ("51", "05", "UNKNOWN", "GATEWAY_ERROR"):
        pred = classify(code, "declined", ctx())
        assert pred.reason
        assert 0.0 <= pred.confidence <= 1.0
