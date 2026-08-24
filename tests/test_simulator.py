"""
Tests for the recovery oracle.

These lock in the behavioural claims the whole project rests on. If a change
to the taxonomy breaks one of these, the eval numbers downstream become
meaningless, so they are worth keeping green.
"""

from datetime import datetime

import pytest

from recoveriq.simulator import LatentState, resolve_retry, success_probability
from recoveriq.taxonomy import FailureCause, Rail, profile_for

FAILED_AT = datetime(2026, 1, 18, 14, 30)


def latent(**overrides) -> LatentState:
    base = dict(
        seed=12345,
        outage_duration_min=45.0,
        funding_delay_min=60.0 * 24 * 5,
        customer_responsiveness=0.6,
        intent_strength=0.5,
        instrument_dead=False,
    )
    base.update(overrides)
    return LatentState(**base)


def p(cause, elapsed, rail=Rail.UPI, original=Rail.UPI, nudge=False, ls=None, attempt=1):
    return success_probability(
        cause=cause,
        latent=ls or latent(),
        failed_at=FAILED_AT,
        original_rail=original,
        retry_rail=rail,
        elapsed_min=elapsed,
        nudge_sent=nudge,
        attempt_index=attempt,
    )


def test_resolution_is_deterministic():
    """Same retry, same answer - otherwise strategy comparison is noise."""
    args = (FailureCause.GATEWAY_TIMEOUT, latent(), FAILED_AT, Rail.UPI, Rail.UPI, 12.0, False)
    assert resolve_retry(*args) == resolve_retry(*args)


def test_abandonment_decays_so_speed_matters():
    """A customer who walked away is worth less every minute."""
    assert p(FailureCause.UPI_COLLECT_EXPIRED, 0) > p(FailureCause.UPI_COLLECT_EXPIRED, 60)
    assert p(FailureCause.UPI_COLLECT_EXPIRED, 60) > p(FailureCause.UPI_COLLECT_EXPIRED, 360)


def test_transient_faults_reward_waiting_briefly():
    """A gateway timeout is worth almost nothing instantly and a lot after minutes."""
    assert p(FailureCause.GATEWAY_TIMEOUT, 0) < p(FailureCause.GATEWAY_TIMEOUT, 30)


def test_outage_blocks_retries_until_it_clears():
    """Retrying into a live outage is wasted spend."""
    ls = latent(outage_duration_min=90.0)
    during = p(FailureCause.BANK_DOWNTIME, 30, ls=ls)
    after = p(FailureCause.BANK_DOWNTIME, 150, ls=ls)
    assert during < 0.1
    assert after > 0.5


def test_insufficient_funds_waits_for_funding():
    """Balance failures recover on the salary cycle, not on a fixed schedule."""
    ls = latent(funding_delay_min=60.0 * 24 * 3)
    before = p(FailureCause.INSUFFICIENT_FUNDS, 60, ls=ls)
    after = p(FailureCause.INSUFFICIENT_FUNDS, 60.0 * 24 * 3 + 120, ls=ls)
    assert after > before * 3


def test_dead_instrument_is_only_saved_by_switching_rails():
    """The core argument against fixed-schedule retries."""
    ls = latent(instrument_dead=True)
    same = p(FailureCause.CARD_EXPIRED, 60, rail=Rail.CARD, original=Rail.CARD, ls=ls)
    switched = p(FailureCause.CARD_EXPIRED, 60, rail=Rail.UPI, original=Rail.CARD, ls=ls)
    assert same < 0.05
    assert switched > same * 5


def test_nudges_only_help_where_the_customer_can_act():
    """No point messaging someone about an outage they cannot fix."""
    actionable = FailureCause.OTP_DROPOFF
    assert p(actionable, 20, nudge=True) > p(actionable, 20, nudge=False)

    passive = FailureCause.GATEWAY_TIMEOUT
    assert not profile_for(passive).customer_actionable
    assert p(passive, 20, nudge=True) == pytest.approx(p(passive, 20, nudge=False))


def test_repeated_attempts_yield_less():
    """Hammering an issuer has diminishing returns."""
    first = p(FailureCause.INSUFFICIENT_FUNDS, 60.0 * 24 * 6, attempt=1)
    third = p(FailureCause.INSUFFICIENT_FUNDS, 60.0 * 24 * 6, attempt=3)
    assert third < first


def test_probability_stays_in_range():
    """Route-switch gains are large; they must never push past a valid bound."""
    for cause in FailureCause:
        for elapsed in (0, 30, 60 * 24, 60 * 24 * 10):
            value = p(cause, elapsed, rail=Rail.UPI, original=Rail.CARD, nudge=True)
            assert 0.0 <= value <= 0.98
