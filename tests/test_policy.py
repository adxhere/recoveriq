"""
Tests for the retry policy agent.

These pin the decisions that distinguish the agent from a fixed schedule:
that timing varies by cause across three orders of magnitude, that dead
instruments trigger a rail switch rather than repeat attempts, that customers
are only messaged when they can act, and that uneconomic recoveries are
declined outright.
"""

from datetime import datetime

import pytest

from recoveriq.classifier import Context, Prediction
from recoveriq.policy import (
    believed_profile,
    choose_rail,
    optimal_delay,
    plan_recovery,
    should_nudge,
)
from recoveriq.taxonomy import FailureCause, Rail

WHEN = datetime(2026, 1, 22, 15, 0)


def ctx(**overrides) -> Context:
    base = dict(
        rail=Rail.CARD,
        amount_inr=3_500.0,
        issuer_bank="HDFC",
        attempted_at=WHEN,
        bank_failure_rate=0.15,
        bank_baseline_rate=0.14,
        days_to_salary=9.0,
        customer_segment="returning",
        prior_failures_30d=0,
        is_recurring=False,
    )
    base.update(overrides)
    return Context(**base)


def pred(cause, confidence=0.95) -> Prediction:
    return Prediction(cause, confidence, "code", "test")


def test_timing_spans_orders_of_magnitude_by_cause():
    """The core claim: no single schedule can serve these."""
    abandonment, _ = optimal_delay(FailureCause.UPI_COLLECT_EXPIRED, ctx(rail=Rail.UPI))
    outage, _ = optimal_delay(FailureCause.BANK_DOWNTIME, ctx())
    funds, _ = optimal_delay(FailureCause.INSUFFICIENT_FUNDS, ctx())

    assert abandonment < 10          # minutes
    assert 30 < outage < 60 * 12     # hours
    assert funds > 60 * 24           # days
    assert funds / abandonment > 100


def test_outage_severity_extends_the_wait():
    """A bigger incident implies a longer one."""
    mild, _ = optimal_delay(FailureCause.BANK_DOWNTIME, ctx(bank_failure_rate=0.20, bank_baseline_rate=0.14))
    severe, _ = optimal_delay(FailureCause.BANK_DOWNTIME, ctx(bank_failure_rate=0.90, bank_baseline_rate=0.14))
    assert severe > mild


def test_dead_instrument_forces_a_rail_switch():
    """Retrying an expired card is guaranteed waste."""
    rail, why = choose_rail(FailureCause.CARD_EXPIRED, ctx(rail=Rail.CARD))
    assert rail is not Rail.CARD
    assert "->" in why


def test_abandonment_routes_to_lower_friction():
    """Do not send someone who just dropped out of 3DS into another 3DS flow."""
    from recoveriq.taxonomy import RAIL_PROFILES

    rail, _ = choose_rail(FailureCause.OTP_DROPOFF, ctx(rail=Rail.CARD))
    assert RAIL_PROFILES[rail].friction < RAIL_PROFILES[Rail.CARD].friction


def test_no_rail_switch_when_it_would_not_help():
    """Switching has a cost; do not do it reflexively."""
    rail, _ = choose_rail(FailureCause.UPI_COLLECT_EXPIRED, ctx(rail=Rail.UPI))
    assert rail is Rail.UPI


def test_nudge_only_when_the_customer_can_act():
    actionable, _ = should_nudge(FailureCause.INSUFFICIENT_FUNDS, ctx())
    passive, why = should_nudge(FailureCause.BANK_DOWNTIME, ctx())
    assert actionable is True
    assert passive is False
    assert "cannot act" in why


def test_tiny_tickets_do_not_get_messaged():
    """Send cost has to be worth it."""
    send, _ = should_nudge(FailureCause.INSUFFICIENT_FUNDS, ctx(amount_inr=40.0))
    assert send is False


def test_uneconomic_recovery_is_suppressed():
    """Declining to retry is a valid output, not a failure."""
    plan = plan_recovery("t1", pred(FailureCause.ISSUER_RISK_DECLINE), ctx(amount_inr=5.0))
    assert plan.is_suppressed
    assert plan.total_cost_inr == 0.0


def test_dead_instrument_gets_exactly_one_attempt():
    """Repeat attempts on a dead card add cost and nothing else."""
    plan = plan_recovery("t2", pred(FailureCause.CARD_EXPIRED), ctx(rail=Rail.CARD))
    assert len(plan.attempts) == 1


def test_low_confidence_caps_the_first_wait():
    """When unsure, buy information cheaply instead of waiting days."""
    confident = plan_recovery("t3", pred(FailureCause.INSUFFICIENT_FUNDS, 0.95), ctx())
    unsure = plan_recovery("t4", pred(FailureCause.INSUFFICIENT_FUNDS, 0.40), ctx())
    assert unsure.attempts[0].delay_min < confident.attempts[0].delay_min
    assert "hedging" in unsure.reasoning


def test_plans_never_exceed_the_attempt_budget():
    for cause in FailureCause:
        plan = plan_recovery("t5", pred(cause), ctx(amount_inr=90_000.0))
        assert len(plan.attempts) <= 3


def test_belief_noise_perturbs_parameters_but_not_structure():
    """The agent may be wrong about magnitudes, not about which shape applies."""
    true = believed_profile(FailureCause.BANK_DOWNTIME, 0.0)
    noisy = believed_profile(FailureCause.BANK_DOWNTIME, 0.5)
    assert noisy.shape is true.shape
    assert noisy.ceiling != true.ceiling
    assert 0.0 <= noisy.ceiling <= 1.0


def test_belief_noise_is_deterministic():
    """Robustness runs must be reproducible."""
    a = believed_profile(FailureCause.OTP_DROPOFF, 0.3)
    b = believed_profile(FailureCause.OTP_DROPOFF, 0.3)
    assert a.ceiling == pytest.approx(b.ceiling)


def test_risk_declines_are_explained_as_risk_not_dead_instruments():
    """Both share a recovery shape but need different operational reasoning."""
    risk = plan_recovery("t6", pred(FailureCause.ISSUER_RISK_DECLINE), ctx(amount_inr=9_000.0))
    dead = plan_recovery("t7", pred(FailureCause.CARD_EXPIRED), ctx(amount_inr=9_000.0))
    assert "issuer block" in risk.reasoning
    assert "unusable" in dead.reasoning
