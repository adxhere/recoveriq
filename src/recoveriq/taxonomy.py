"""
Failure taxonomy for Indian payment traffic.

Every downstream component keys off this module. The classifier predicts a
FailureCause, the retry policy agent reads the recovery profile attached to
that cause, and the evaluation harness uses the same profiles to resolve
counterfactual retries.

Recovery profiles encode domain knowledge, not fitted parameters. They are
deliberately kept in one place so they can be audited, argued with, and
swapped for values learned from real data later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Rail(str, Enum):
    """Payment rail (instrument) used for an attempt."""

    UPI = "UPI"
    CARD = "CARD"
    NETBANKING = "NETBANKING"
    WALLET = "WALLET"
    EMANDATE = "EMANDATE"


class FailureCause(str, Enum):
    """Root cause of a declined or failed payment attempt."""

    INSUFFICIENT_FUNDS = "INSUFFICIENT_FUNDS"
    BANK_DOWNTIME = "BANK_DOWNTIME"
    UPI_COLLECT_EXPIRED = "UPI_COLLECT_EXPIRED"
    OTP_DROPOFF = "OTP_DROPOFF"
    CARD_EXPIRED = "CARD_EXPIRED"
    INVALID_INSTRUMENT = "INVALID_INSTRUMENT"
    GATEWAY_TIMEOUT = "GATEWAY_TIMEOUT"
    ISSUER_RISK_DECLINE = "ISSUER_RISK_DECLINE"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    MANDATE_FAILURE = "MANDATE_FAILURE"


class RecoveryShape(str, Enum):
    """
    How the probability of a successful retry evolves after the failure.

    FAST_DECAY    - the customer is still at checkout; every minute costs you.
    FAST_RECOVER  - a transient fault clears on its own within minutes.
    OUTAGE_BOUND  - blocked until a specific outage window ends.
    SALARY_CYCLE  - gated by the customer's balance refilling.
    DAILY_RESET   - gated by a limit that resets at midnight.
    CYCLE_BOUND   - gated by a fixed mandate presentation cycle.
    FLAT_LOW      - retrying the same instrument will not help; change something.
    """

    FAST_DECAY = "FAST_DECAY"
    FAST_RECOVER = "FAST_RECOVER"
    OUTAGE_BOUND = "OUTAGE_BOUND"
    SALARY_CYCLE = "SALARY_CYCLE"
    DAILY_RESET = "DAILY_RESET"
    CYCLE_BOUND = "CYCLE_BOUND"
    FLAT_LOW = "FLAT_LOW"


@dataclass(frozen=True)
class RecoveryProfile:
    """
    Describes how recoverable a failure cause is.

    Attributes:
        ceiling: Best achievable success probability on a retry, assuming
            perfect timing and no change of instrument.
        shape: How probability moves with elapsed time.
        half_life_min: For decaying shapes, minutes until probability halves.
            For recovering shapes, minutes until it reaches roughly half of
            its ceiling.
        route_switch_gain: Multiplier applied to the ceiling when the retry is
            attempted on a different rail. Above 1.0 means switching rails is
            the main lever; below 1.0 means switching hurts.
        nudge_gain: Multiplier applied when a customer-facing recovery message
            is sent. Only meaningful where the customer must act.
        customer_actionable: Whether the customer can do anything about it.
            Drives whether the dunning agent should speak at all.
        description: Human-readable note used in reports and the dashboard.
    """

    ceiling: float
    shape: RecoveryShape
    half_life_min: float
    route_switch_gain: float
    nudge_gain: float
    customer_actionable: bool
    description: str

    def __post_init__(self) -> None:
        if not 0.0 <= self.ceiling <= 1.0:
            raise ValueError(f"ceiling must be in [0, 1], got {self.ceiling}")
        if self.half_life_min <= 0:
            raise ValueError("half_life_min must be positive")


# Domain knowledge lives here. Tune with care; the eval harness reads the same
# numbers, so changing them changes both the world and the agent's beliefs.
RECOVERY_PROFILES: dict[FailureCause, RecoveryProfile] = {
    FailureCause.INSUFFICIENT_FUNDS: RecoveryProfile(
        ceiling=0.72,
        shape=RecoveryShape.SALARY_CYCLE,
        half_life_min=60 * 24 * 3,
        route_switch_gain=1.05,
        nudge_gain=1.15,
        customer_actionable=True,
        description="Account balance too low. Recovers when the account is funded.",
    ),
    FailureCause.BANK_DOWNTIME: RecoveryProfile(
        ceiling=0.94,
        shape=RecoveryShape.OUTAGE_BOUND,
        half_life_min=20.0,
        route_switch_gain=1.35,
        nudge_gain=1.0,
        customer_actionable=False,
        description="Issuer or PSP unavailable. Highly recoverable once the outage clears.",
    ),
    FailureCause.UPI_COLLECT_EXPIRED: RecoveryProfile(
        ceiling=0.55,
        shape=RecoveryShape.FAST_DECAY,
        half_life_min=18.0,
        route_switch_gain=0.9,
        nudge_gain=1.4,
        customer_actionable=True,
        description="Collect request timed out unapproved. Only worth retrying immediately.",
    ),
    FailureCause.OTP_DROPOFF: RecoveryProfile(
        ceiling=0.48,
        shape=RecoveryShape.FAST_DECAY,
        half_life_min=25.0,
        route_switch_gain=1.45,
        nudge_gain=1.35,
        customer_actionable=True,
        description="Customer abandoned 3DS or OTP. A lower-friction rail converts better.",
    ),
    FailureCause.CARD_EXPIRED: RecoveryProfile(
        ceiling=0.06,
        shape=RecoveryShape.FLAT_LOW,
        half_life_min=60 * 24,
        route_switch_gain=8.0,
        nudge_gain=1.6,
        customer_actionable=True,
        description="Instrument is dead. Retrying it is wasted spend; ask for a new one.",
    ),
    FailureCause.INVALID_INSTRUMENT: RecoveryProfile(
        ceiling=0.05,
        shape=RecoveryShape.FLAT_LOW,
        half_life_min=60 * 24,
        route_switch_gain=7.0,
        nudge_gain=1.5,
        customer_actionable=True,
        description="Bad card or VPA details. Requires a corrected instrument.",
    ),
    FailureCause.GATEWAY_TIMEOUT: RecoveryProfile(
        ceiling=0.88,
        shape=RecoveryShape.FAST_RECOVER,
        half_life_min=6.0,
        route_switch_gain=1.1,
        nudge_gain=1.0,
        customer_actionable=False,
        description="Transient network or gateway fault. Clears within minutes.",
    ),
    FailureCause.ISSUER_RISK_DECLINE: RecoveryProfile(
        ceiling=0.15,
        shape=RecoveryShape.FLAT_LOW,
        half_life_min=60 * 12,
        route_switch_gain=2.6,
        nudge_gain=1.1,
        customer_actionable=False,
        description="Issuer blocked on risk grounds. Hammering the same rail invites a block.",
    ),
    FailureCause.LIMIT_EXCEEDED: RecoveryProfile(
        ceiling=0.62,
        shape=RecoveryShape.DAILY_RESET,
        half_life_min=60 * 8,
        route_switch_gain=1.5,
        nudge_gain=1.1,
        customer_actionable=True,
        description="Per-day transaction limit hit. Resets at midnight or on another rail.",
    ),
    FailureCause.MANDATE_FAILURE: RecoveryProfile(
        ceiling=0.50,
        shape=RecoveryShape.CYCLE_BOUND,
        half_life_min=60 * 24 * 2,
        route_switch_gain=1.2,
        nudge_gain=1.25,
        customer_actionable=True,
        description="Recurring debit failed. Bound to the next presentation cycle.",
    ),
}


@dataclass(frozen=True)
class RailProfile:
    """Base characteristics of a payment rail."""

    base_success_rate: float
    friction: float  # 0 = frictionless, 1 = maximum customer effort
    supports_recurring: bool
    cause_weights: dict[FailureCause, float] = field(default_factory=dict)


RAIL_PROFILES: dict[Rail, RailProfile] = {
    Rail.UPI: RailProfile(
        base_success_rate=0.96,
        friction=0.25,
        supports_recurring=False,
        cause_weights={
            FailureCause.INSUFFICIENT_FUNDS: 0.28,
            FailureCause.UPI_COLLECT_EXPIRED: 0.24,
            FailureCause.BANK_DOWNTIME: 0.20,
            FailureCause.GATEWAY_TIMEOUT: 0.12,
            FailureCause.LIMIT_EXCEEDED: 0.07,
            FailureCause.INVALID_INSTRUMENT: 0.05,
            FailureCause.ISSUER_RISK_DECLINE: 0.04,
        },
    ),
    Rail.CARD: RailProfile(
        base_success_rate=0.93,
        friction=0.55,
        supports_recurring=True,
        cause_weights={
            FailureCause.OTP_DROPOFF: 0.30,
            FailureCause.INSUFFICIENT_FUNDS: 0.18,
            FailureCause.ISSUER_RISK_DECLINE: 0.14,
            FailureCause.CARD_EXPIRED: 0.11,
            FailureCause.BANK_DOWNTIME: 0.10,
            FailureCause.GATEWAY_TIMEOUT: 0.08,
            FailureCause.INVALID_INSTRUMENT: 0.05,
            FailureCause.LIMIT_EXCEEDED: 0.04,
        },
    ),
    Rail.NETBANKING: RailProfile(
        base_success_rate=0.90,
        friction=0.75,
        supports_recurring=False,
        cause_weights={
            FailureCause.BANK_DOWNTIME: 0.34,
            FailureCause.OTP_DROPOFF: 0.22,
            FailureCause.INSUFFICIENT_FUNDS: 0.18,
            FailureCause.GATEWAY_TIMEOUT: 0.14,
            FailureCause.LIMIT_EXCEEDED: 0.07,
            FailureCause.INVALID_INSTRUMENT: 0.05,
        },
    ),
    Rail.WALLET: RailProfile(
        base_success_rate=0.97,
        friction=0.20,
        supports_recurring=False,
        cause_weights={
            FailureCause.INSUFFICIENT_FUNDS: 0.46,
            FailureCause.GATEWAY_TIMEOUT: 0.20,
            FailureCause.LIMIT_EXCEEDED: 0.16,
            FailureCause.BANK_DOWNTIME: 0.10,
            FailureCause.INVALID_INSTRUMENT: 0.08,
        },
    ),
    Rail.EMANDATE: RailProfile(
        base_success_rate=0.88,
        friction=0.05,
        supports_recurring=True,
        cause_weights={
            FailureCause.MANDATE_FAILURE: 0.40,
            FailureCause.INSUFFICIENT_FUNDS: 0.34,
            FailureCause.BANK_DOWNTIME: 0.12,
            FailureCause.GATEWAY_TIMEOUT: 0.08,
            FailureCause.INVALID_INSTRUMENT: 0.06,
        },
    ),
}

# Rails a retry may be routed to, in rough order of Indian conversion quality.
FALLBACK_PREFERENCE: list[Rail] = [Rail.UPI, Rail.WALLET, Rail.CARD, Rail.NETBANKING]


def profile_for(cause: FailureCause) -> RecoveryProfile:
    """Look up the recovery profile for a failure cause."""
    return RECOVERY_PROFILES[cause]


def is_worth_same_rail_retry(cause: FailureCause, threshold: float = 0.20) -> bool:
    """
    Whether retrying the same instrument has any real chance of working.

    Used as a guardrail so the policy agent cannot waste attempts on dead
    instruments, which is the single most common failure of fixed-schedule
    retry systems.
    """
    return profile_for(cause).ceiling >= threshold
