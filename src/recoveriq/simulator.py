"""
The recovery oracle.

This is the piece that makes honest evaluation possible. Real recovery data
only ever tells you what happened for the retry you actually made. To compare
two retry strategies you need to answer counterfactuals: would this payment
have succeeded if we had retried at 9am tomorrow on UPI instead?

Each failed transaction is assigned a hidden latent state at generation time.
The oracle resolves any (time, rail, nudge) retry against that state, so two
different strategies are scored against the same underlying world. Resolution
is deterministic given the transaction seed, which means a rerun of the eval
produces identical numbers.

Nothing outside this module and the generator may read the latent state. The
classifier and policy agent see only the observable failure record.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from .taxonomy import (
    FailureCause,
    Rail,
    RECOVERY_PROFILES,
    RecoveryShape,
    profile_for,
)

# Days of the month when salaries typically land in India.
SALARY_DAYS = (1, 2, 3, 7, 30, 31)


@dataclass(frozen=True)
class LatentState:
    """
    Hidden ground truth for one failed transaction.

    Attributes:
        seed: Per-transaction seed making retry resolution deterministic.
        outage_duration_min: For BANK_DOWNTIME, how long the outage lasts.
        funding_delay_min: For INSUFFICIENT_FUNDS, minutes until the account
            is topped up. Correlated with the salary cycle.
        customer_responsiveness: 0-1. How likely the customer is to act on a
            nudge. Scales nudge effectiveness.
        intent_strength: 0-1. How badly the customer wants this purchase.
            Governs how fast abandonment decays.
        instrument_dead: Whether the original instrument can never succeed.
    """

    seed: int
    outage_duration_min: float
    funding_delay_min: float
    customer_responsiveness: float
    intent_strength: float
    instrument_dead: bool


def _unit_hash(seed: int, *parts: object) -> float:
    """
    Deterministic pseudo-random float in [0, 1) from a seed and some context.

    Used instead of a PRNG so that resolving the same retry twice always gives
    the same answer regardless of call order across strategies.
    """
    payload = "|".join(str(p) for p in (seed, *parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _minutes_to_next_salary(failed_at: datetime, elapsed_min: float) -> float:
    """Minutes from the retry moment until the next likely salary credit."""
    moment = failed_at + timedelta(minutes=elapsed_min)
    for offset in range(0, 40):
        candidate = moment + timedelta(days=offset)
        if candidate.day in SALARY_DAYS:
            landing = candidate.replace(hour=11, minute=0, second=0, microsecond=0)
            if landing >= moment:
                return (landing - moment).total_seconds() / 60.0
    return 60.0 * 24 * 30


def _time_factor(
    cause: FailureCause,
    latent: LatentState,
    failed_at: datetime,
    elapsed_min: float,
) -> float:
    """
    Fraction of the recovery ceiling available after `elapsed_min` minutes.

    Returns a value in [0, 1]. This is where each RecoveryShape earns its keep.
    """
    profile = profile_for(cause)
    shape = profile.shape

    if elapsed_min < 0:
        raise ValueError("elapsed_min cannot be negative")

    if shape is RecoveryShape.FAST_DECAY:
        # Customer is walking away. Intent slows the bleed slightly.
        half_life = profile.half_life_min * (0.6 + 0.8 * latent.intent_strength)
        return 0.5 ** (elapsed_min / half_life)

    if shape is RecoveryShape.FAST_RECOVER:
        # Transient fault clearing. Saturating curve.
        return 1.0 - 0.5 ** (elapsed_min / profile.half_life_min)

    if shape is RecoveryShape.OUTAGE_BOUND:
        # Near zero during the outage, then near full once it clears.
        if elapsed_min < latent.outage_duration_min:
            return 0.04
        past_end = elapsed_min - latent.outage_duration_min
        return min(1.0, 0.55 + 0.45 * (1.0 - 0.5 ** (past_end / 15.0)))

    if shape is RecoveryShape.SALARY_CYCLE:
        # Rises once the account is funded, then slowly erodes as the customer
        # spends the money on something else.
        if elapsed_min < latent.funding_delay_min:
            ramp = elapsed_min / max(latent.funding_delay_min, 1.0)
            return 0.05 + 0.15 * ramp
        since_funded = elapsed_min - latent.funding_delay_min
        erosion = 0.5 ** (since_funded / (60.0 * 24 * 6))
        return min(1.0, 0.95 * erosion + 0.05)

    if shape is RecoveryShape.DAILY_RESET:
        # Blocked until the next midnight, then good for a while.
        moment = failed_at + timedelta(minutes=elapsed_min)
        crossed_midnight = moment.date() > failed_at.date()
        if not crossed_midnight:
            return 0.08
        days_since = (moment.date() - failed_at.date()).days
        return max(0.35, 1.0 - 0.12 * (days_since - 1))

    if shape is RecoveryShape.CYCLE_BOUND:
        # Mandates present on a fixed cycle; retries off-cycle are wasted.
        cycle_min = 60.0 * 24 * 3
        phase = (elapsed_min % cycle_min) / cycle_min
        on_cycle = math.exp(-((phase - 0.0) ** 2) / 0.02) + math.exp(
            -((phase - 1.0) ** 2) / 0.02
        )
        decay = 0.5 ** (elapsed_min / (60.0 * 24 * 21))
        return min(1.0, max(0.05, on_cycle * decay))

    if shape is RecoveryShape.FLAT_LOW:
        # Time does not heal a dead instrument.
        return 0.85

    raise ValueError(f"unhandled recovery shape: {shape}")


def success_probability(
    cause: FailureCause,
    latent: LatentState,
    failed_at: datetime,
    original_rail: Rail,
    retry_rail: Rail,
    elapsed_min: float,
    nudge_sent: bool,
    attempt_index: int = 1,
) -> float:
    """
    Probability that a specific retry attempt succeeds.

    Args:
        cause: Ground-truth failure cause.
        latent: Hidden state for this transaction.
        failed_at: When the original attempt failed.
        original_rail: Rail of the failed attempt.
        retry_rail: Rail chosen for this retry.
        elapsed_min: Minutes between the failure and this retry.
        nudge_sent: Whether a customer-facing message preceded this retry.
        attempt_index: 1 for the first retry, 2 for the second, and so on.

    Returns:
        Probability in [0, 1].
    """
    profile = profile_for(cause)
    switched = retry_rail is not original_rail

    p = profile.ceiling * _time_factor(cause, latent, failed_at, elapsed_min)

    if switched:
        p *= profile.route_switch_gain
    elif latent.instrument_dead:
        # The instrument itself is unusable; only a different rail can save it.
        p *= 0.05

    if nudge_sent and profile.customer_actionable:
        gain = 1.0 + (profile.nudge_gain - 1.0) * latent.customer_responsiveness
        p *= gain

    # Each additional attempt on the same rail is worth less, and issuers get
    # progressively less friendly about being retried.
    if attempt_index > 1:
        p *= 0.82 ** (attempt_index - 1)

    return float(min(max(p, 0.0), 0.98))


def resolve_retry(
    cause: FailureCause,
    latent: LatentState,
    failed_at: datetime,
    original_rail: Rail,
    retry_rail: Rail,
    elapsed_min: float,
    nudge_sent: bool,
    attempt_index: int = 1,
) -> bool:
    """
    Deterministically resolve whether a retry succeeds.

    The same arguments always produce the same outcome, so two strategies that
    happen to make an identical attempt are scored identically.
    """
    p = success_probability(
        cause=cause,
        latent=latent,
        failed_at=failed_at,
        original_rail=original_rail,
        retry_rail=retry_rail,
        elapsed_min=elapsed_min,
        nudge_sent=nudge_sent,
        attempt_index=attempt_index,
    )
    # Quantise elapsed time so that trivially different retry times (12.0 vs
    # 12.0001 minutes) do not produce different draws.
    bucket = round(elapsed_min, 1)
    draw = _unit_hash(latent.seed, retry_rail.value, bucket, nudge_sent, attempt_index)
    return draw < p


def best_possible_recovery(
    cause: FailureCause,
    latent: LatentState,
    failed_at: datetime,
    original_rail: Rail,
    horizon_min: float = 60.0 * 24 * 7,
    step_min: float = 30.0,
) -> tuple[float, float, Rail]:
    """
    Oracle upper bound: the best single retry available within the horizon.

    Returns:
        (probability, elapsed_min, rail) of the best attempt found.

    This is not a strategy anyone can run in production. It exists so the eval
    harness can report how much of the theoretical maximum each strategy
    captured, which is far more informative than raw recovery rate.
    """
    from .taxonomy import FALLBACK_PREFERENCE

    candidates = {original_rail, *FALLBACK_PREFERENCE}
    best = (0.0, 0.0, original_rail)

    steps = int(horizon_min / step_min)
    for i in range(steps + 1):
        elapsed = i * step_min
        for rail in candidates:
            p = success_probability(
                cause=cause,
                latent=latent,
                failed_at=failed_at,
                original_rail=original_rail,
                retry_rail=rail,
                elapsed_min=elapsed,
                nudge_sent=True,
                attempt_index=1,
            )
            if p > best[0]:
                best = (p, elapsed, rail)

    return best


def best_possible_recovery_multi(
    cause: FailureCause,
    latent: LatentState,
    failed_at: datetime,
    original_rail: Rail,
    max_attempts: int = 3,
    horizon_min: float = 60.0 * 24 * 7,
    step_min: float = 60.0,
    min_spacing_min: float = 60.0,
) -> tuple[float, list[tuple[float, Rail, float]]]:
    """
    Oracle upper bound for a strategy allowed several attempts.

    The single-attempt bound is not a ceiling for a three-attempt policy, so
    comparing a multi-attempt strategy against it produces capture rates above
    100%. This computes the honest bound: greedily pick the best attempts that
    are spaced far enough apart to be operationally distinct, apply the same
    diminishing return each retry incurs, and combine.

    Args:
        max_attempts: Attempt budget the bound is allowed.
        min_spacing_min: Minimum gap between chosen attempts, so the bound
            cannot cheat by stacking retries in the same minute.

    Returns:
        (probability at least one attempt succeeds, chosen attempts as
        (elapsed_min, rail, probability) triples)
    """
    from .taxonomy import FALLBACK_PREFERENCE

    candidates = {original_rail, *FALLBACK_PREFERENCE}
    grid: list[tuple[float, Rail, float]] = []

    steps = int(horizon_min / step_min)
    for i in range(steps + 1):
        elapsed = i * step_min
        for rail in candidates:
            p = success_probability(
                cause=cause,
                latent=latent,
                failed_at=failed_at,
                original_rail=original_rail,
                retry_rail=rail,
                elapsed_min=elapsed,
                nudge_sent=True,
                attempt_index=1,
            )
            grid.append((elapsed, rail, p))

    grid.sort(key=lambda g: -g[2])

    chosen: list[tuple[float, Rail, float]] = []
    for elapsed, rail, p in grid:
        if len(chosen) >= max_attempts:
            break
        if any(abs(elapsed - c[0]) < min_spacing_min for c in chosen):
            continue
        decayed = p * (0.82 ** len(chosen))
        chosen.append((elapsed, rail, decayed))

    miss = 1.0
    for _, _, p in chosen:
        miss *= 1.0 - p

    return 1.0 - miss, chosen
