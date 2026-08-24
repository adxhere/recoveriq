"""
Retry policy agent.

Turns a predicted failure cause into a concrete plan: when to retry, on which
rail, and whether to message the customer first. This is the component that
replaces a fixed retry schedule.

The agent reasons about three things a fixed schedule ignores:

    Timing  - each recovery shape has a different optimal delay, spanning
              minutes (abandonment) to days (salary cycle).
    Routing - some failures can only be recovered by changing rails. Retrying
              a dead instrument is guaranteed waste.
    Economics - every attempt costs a gateway fee. On a small ticket with a
              low recovery probability, the correct number of retries is zero.

That last point matters more than it sounds. Recovery systems are usually
judged on recovery rate alone, which rewards spraying retries at everything.
The agent here will decline to retry when the expected recovery does not cover
the attempt cost, and the harness reports that as a win rather than a miss.

Classifier uncertainty feeds in directly: when the predicted cause is low
confidence, the agent hedges toward plans that work acceptably across several
plausible causes instead of committing hard to one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import hashlib

from .classifier import Context, Prediction
from .taxonomy import (
    FALLBACK_PREFERENCE,
    FailureCause,
    RAIL_PROFILES,
    Rail,
    RecoveryShape,
    profile_for,
)

# Unit economics, in rupees. Rough industry order of magnitude.
ATTEMPT_COST_INR = 2.50
NUDGE_COST_INR = 0.18
MAX_ATTEMPTS = 3

# Salary dates drive the single longest wait the agent will ever recommend.
SALARY_DAYS = (1, 2, 3, 7, 30, 31)


@dataclass(frozen=True)
class RetryAttempt:
    """One planned attempt."""

    delay_min: float
    rail: Rail
    send_nudge: bool
    rationale: str

    @property
    def cost_inr(self) -> float:
        return ATTEMPT_COST_INR + (NUDGE_COST_INR if self.send_nudge else 0.0)


@dataclass(frozen=True)
class RetryPlan:
    """
    A full recovery plan for one failed payment.

    An empty attempt list is a legitimate output: it means the agent judged
    recovery not worth attempting.
    """

    txn_id: str
    predicted_cause: FailureCause
    confidence: float
    attempts: list[RetryAttempt] = field(default_factory=list)
    reasoning: str = ""

    @property
    def total_cost_inr(self) -> float:
        return sum(a.cost_inr for a in self.attempts)

    @property
    def is_suppressed(self) -> bool:
        return not self.attempts



def believed_profile(cause: FailureCause, noise: float = 0.0):
    """
    The agent's belief about a cause's recovery profile.

    With noise at zero this returns the true profile, which means the agent
    knows the exact shape of the world it is planning in. That is unrealistic:
    a deployed system would have to learn these parameters from data and would
    get them somewhat wrong.

    Passing a positive noise level perturbs the ceiling, half-life, and gain
    parameters deterministically per cause, letting the harness measure how
    much recovery survives when the agent's model of the world is mistaken.
    Structure (which shape applies to which cause) is preserved; only the
    parameters degrade.

    Args:
        noise: Relative error magnitude. 0.3 means parameters land within
            roughly plus or minus 30% of truth.
    """
    true = profile_for(cause)
    if noise <= 0:
        return true

    def jitter(value: float, salt: str) -> float:
        digest = hashlib.sha256(f"{cause.value}|{salt}".encode()).digest()
        unit = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return value * (1.0 + noise * (2.0 * unit - 1.0))

    from dataclasses import replace

    return replace(
        true,
        ceiling=min(1.0, max(0.01, jitter(true.ceiling, "ceiling"))),
        half_life_min=max(1.0, jitter(true.half_life_min, "halflife")),
        route_switch_gain=max(0.1, jitter(true.route_switch_gain, "switch")),
        nudge_gain=max(1.0, jitter(true.nudge_gain, "nudge")),
    )


def _minutes_to_next_salary(moment: datetime) -> float:
    """Minutes until the next likely salary credit, from an observable clock."""
    for offset in range(0, 40):
        candidate = moment + timedelta(days=offset)
        if candidate.day in SALARY_DAYS:
            landing = candidate.replace(hour=11, minute=0, second=0, microsecond=0)
            if landing >= moment:
                return (landing - moment).total_seconds() / 60.0
    return 60.0 * 24 * 30


def _minutes_to_morning(moment: datetime, hour: int = 10) -> float:
    """Minutes until the next occurrence of a given hour. Used for limit resets."""
    target = moment.replace(hour=hour, minute=0, second=0, microsecond=0)
    if target <= moment:
        target += timedelta(days=1)
    return (target - moment).total_seconds() / 60.0


def optimal_delay(
    cause: FailureCause, ctx: Context, attempt_index: int = 1, noise: float = 0.0
) -> tuple[float, str]:
    """
    Best delay before an attempt, given what is observable.

    The agent cannot see how long an outage will last or exactly when an
    account will be funded. It estimates from the recovery shape and from
    context features like the salary cycle and the fleet-level outage signal.

    Returns:
        (delay in minutes, one-line justification)
    """
    profile = believed_profile(cause, noise)
    shape = profile.shape
    spacing = 1.0 + 1.2 * (attempt_index - 1)

    if shape is RecoveryShape.FAST_DECAY:
        # The customer is leaving. Anything but immediate is worse.
        delay = 2.0 + 25.0 * (attempt_index - 1)
        return delay, "customer still in session; abandonment decays within the hour"

    if shape is RecoveryShape.FAST_RECOVER:
        # Wait for a transient fault to clear, but not long.
        delay = profile.half_life_min * 3.0 * spacing
        return delay, "transient fault; brief wait clears it"

    if shape is RecoveryShape.OUTAGE_BOUND:
        # Outage length is unobservable. A hotter fleet signal implies a
        # bigger, and typically longer, incident.
        severity = min(ctx.outage_signal, 6.0)
        delay = (35.0 + 18.0 * severity) * spacing
        return delay, f"waiting out {ctx.issuer_bank} outage (signal {ctx.outage_signal:.1f}x)"

    if shape is RecoveryShape.SALARY_CYCLE:
        # Retry a few hours after money is expected to land.
        to_salary = _minutes_to_next_salary(ctx.attempted_at)
        delay = to_salary + 240.0 + (60.0 * 24 * (attempt_index - 1))
        days = delay / 1440.0
        return delay, f"waiting {days:.1f}d for expected account funding"

    if shape is RecoveryShape.DAILY_RESET:
        delay = _minutes_to_morning(ctx.attempted_at) + (60.0 * 24 * (attempt_index - 1))
        return delay, "limit resets at midnight; retrying next morning"

    if shape is RecoveryShape.CYCLE_BOUND:
        delay = 60.0 * 24 * 3 * attempt_index
        return delay, "aligning with the mandate presentation cycle"

    if shape is RecoveryShape.FLAT_LOW:
        # Time does not help. Only a different path does. The two causes that
        # land here need different explanations: one is a dead instrument, the
        # other an issuer that has decided against you.
        if cause is FailureCause.ISSUER_RISK_DECLINE:
            return 5.0, "issuer has declined on risk; repeat attempts invite a block"
        return 5.0, "instrument unusable; time will not help, only a new rail"

    raise ValueError(f"unhandled shape {shape}")


def choose_rail(
    cause: FailureCause, ctx: Context, attempt_index: int = 1, noise: float = 0.0
) -> tuple[Rail, str]:
    """
    Pick the rail for an attempt.

    Switches when the cause's route-switch gain makes it worthwhile, choosing
    the lowest-friction available fallback. Friction matters most for causes
    where the customer abandoned: sending someone who just dropped out of a
    3DS flow back into another 3DS flow is how you lose them twice.
    """
    profile = believed_profile(cause, noise)

    if profile.route_switch_gain < 1.25 and attempt_index == 1:
        return ctx.rail, "same rail; switching offers no meaningful gain"

    candidates = [r for r in FALLBACK_PREFERENCE if r is not ctx.rail]
    if not candidates:
        return ctx.rail, "no alternative rail available"

    # Prefer low friction when the customer abandoned; otherwise prefer the
    # rail with the best raw success rate.
    if cause in (FailureCause.OTP_DROPOFF, FailureCause.UPI_COLLECT_EXPIRED):
        candidates.sort(key=lambda r: RAIL_PROFILES[r].friction)
        why = "lowest-friction rail after an abandonment"
    else:
        candidates.sort(key=lambda r: -RAIL_PROFILES[r].base_success_rate)
        why = "highest-converting alternative rail"

    # A bank outage affects that bank, not the whole rail, but routing away
    # from the failing path is still the faster recovery.
    chosen = candidates[0]
    return chosen, f"{why} ({ctx.rail.value} -> {chosen.value})"


def should_nudge(cause: FailureCause, ctx: Context) -> tuple[bool, str]:
    """
    Whether to message the customer before retrying.

    Only when the customer can actually do something, and only when the ticket
    justifies the send. Messaging someone about a bank outage they cannot fix
    is noise that trains them to ignore you.
    """
    profile = profile_for(cause)
    if not profile.customer_actionable:
        return False, "customer cannot act on this failure"
    if ctx.amount_inr < 150:
        return False, "ticket too small to justify a send"
    return True, "customer action required; nudge improves conversion"


def estimate_success(
    cause: FailureCause, ctx: Context, attempt: RetryAttempt, index: int, noise: float = 0.0
) -> float:
    """
    The agent's own estimate of an attempt's success probability.

    Deliberately separate from the oracle. The agent has to plan using beliefs
    derived from the taxonomy, not from ground truth, or the evaluation would
    be meaningless.
    """
    profile = believed_profile(cause, noise)
    p = profile.ceiling

    # The agent assumes it timed the delay reasonably well.
    if profile.shape is RecoveryShape.FLAT_LOW:
        p *= 0.85 if attempt.rail is not ctx.rail else 0.10
    else:
        p *= 0.80

    if attempt.rail is not ctx.rail:
        p *= profile.route_switch_gain
    if attempt.send_nudge and profile.customer_actionable:
        p *= profile.nudge_gain

    p *= 0.82 ** (index - 1)
    return float(min(max(p, 0.0), 0.95))


def plan_recovery(
    txn_id: str, prediction: Prediction, ctx: Context, belief_noise: float = 0.0
) -> RetryPlan:
    """
    Build a full retry plan for one failed payment.

    Attempts are added while each one's expected recovery exceeds its cost.
    A plan with no attempts means recovery was judged uneconomic, which is a
    valid and often correct answer.
    """
    cause = prediction.cause
    profile = believed_profile(cause, belief_noise)
    attempts: list[RetryAttempt] = []
    notes: list[str] = []

    # Low classifier confidence: hedge toward switching rails and nudging,
    # since those help across most causes, rather than committing to a long
    # cause-specific wait that is wrong if the prediction is wrong.
    hedging = prediction.confidence < 0.65
    if hedging:
        notes.append(f"low confidence ({prediction.confidence:.2f}); hedging toward a robust plan")

    for index in range(1, MAX_ATTEMPTS + 1):
        delay, delay_why = optimal_delay(cause, ctx, index, belief_noise)
        rail, rail_why = choose_rail(cause, ctx, index, belief_noise)
        nudge, nudge_why = should_nudge(cause, ctx)

        if hedging and index == 1:
            # Cap the wait when unsure: a fast, cheap attempt buys information.
            delay = min(delay, 90.0)
            delay_why = "capped wait due to classifier uncertainty"

        attempt = RetryAttempt(
            delay_min=delay,
            rail=rail,
            send_nudge=nudge,
            rationale=f"{delay_why}; {rail_why}; {nudge_why}",
        )

        p = estimate_success(cause, ctx, attempt, index, belief_noise)
        expected_value = p * ctx.amount_inr

        if expected_value < attempt.cost_inr:
            notes.append(
                f"stopped at attempt {index}: expected Rs {expected_value:.2f} "
                f"below cost Rs {attempt.cost_inr:.2f}"
            )
            break

        attempts.append(attempt)

        # Dead instruments get exactly one shot, on a different rail. Repeat
        # attempts add cost and nothing else.
        if profile.shape is RecoveryShape.FLAT_LOW:
            if cause is FailureCause.ISSUER_RISK_DECLINE:
                notes.append("single attempt only; repeat retries risk an issuer block")
            else:
                notes.append("single attempt only; instrument is unusable")
            break

    if not attempts:
        notes.append("no economically justified attempt; suppressed")

    return RetryPlan(
        txn_id=txn_id,
        predicted_cause=cause,
        confidence=prediction.confidence,
        attempts=attempts,
        reasoning="; ".join(notes) if notes else "standard plan",
    )
