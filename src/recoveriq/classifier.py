"""
Failure classifier.

Maps a raw provider response to a canonical FailureCause. Three tiers, applied
in order of trustworthiness:

    1. Code lookup    - unambiguous provider codes resolve immediately.
    2. Text signals   - free-text keywords disambiguate overloaded codes.
    3. Context priors - transaction and fleet context break remaining ties.

Tier 3 is where most of the interesting work happens. The strongest signal for
distinguishing a bank outage from a balance decline is not in the response at
all: it is whether *other customers on the same bank* are failing right now.
That feature is computable from observable data, so the classifier is allowed
to use it. The latent ground truth is never read here.

Every prediction carries a confidence and a human-readable reason. Downstream,
low-confidence predictions are what get escalated to the LLM policy layer, and
the reasons are what make the dashboard auditable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .error_codes import CODE_INDEX
from .taxonomy import FailureCause, Rail

# Keyword patterns per cause. Ordered by specificity: earlier patterns are
# checked first, so "insufficient balance" beats a bare "declined".
TEXT_SIGNALS: tuple[tuple[FailureCause, str, float], ...] = (
    (FailureCause.INSUFFICIENT_FUNDS, r"insufficient|nsf|low balance|bal low|enough balance|not sufficient", 0.94),
    (FailureCause.CARD_EXPIRED, r"expired card|card has expired|expired_card|validity date", 0.96),
    (FailureCause.UPI_COLLECT_EXPIRED, r"collect req|collect request|did not approve|request expired", 0.93),
    (FailureCause.OTP_DROPOFF, r"otp|3ds|authentication|auth session|mpin|did not complete|cancelled at", 0.91),
    (FailureCause.BANK_DOWNTIME, r"unavailable|bank server|host not responding|unreachable|offline|host timeout|issuer unavail", 0.92),
    (FailureCause.MANDATE_FAILURE, r"mandate|nach|presentation failed", 0.90),
    (FailureCause.LIMIT_EXCEEDED, r"limit exceeded|limit reached|limit breached|withdrawal amount limit|kyc limit", 0.93),
    (FailureCause.INVALID_INSTRUMENT, r"invalid card|invalid vpa|invalid benefic|details incorrect|does not exist|bad instrument", 0.92),
    (FailureCause.ISSUER_RISK_DECLINE, r"do not honour|fraud|risk|not permitted|restricted", 0.85),
    (FailureCause.GATEWAY_TIMEOUT, r"timed out|timeout|did not respond|connection reset|processing error", 0.88),
)

UNINFORMATIVE_PATTERN = re.compile(
    r"^\s*(transaction failed|payment could not be processed|error|declined|-|please try again|something went wrong)?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Prediction:
    """A classified failure with its justification."""

    cause: FailureCause
    confidence: float
    tier: str  # "code", "text", or "context"
    reason: str

    @property
    def needs_review(self) -> bool:
        """Whether this should be escalated to the LLM policy layer."""
        return self.confidence < 0.65


@dataclass(frozen=True)
class Context:
    """
    Observable context around a failed attempt.

    Every field here is computable from the transaction ledger alone. Nothing
    is sourced from the latent state.

    Attributes:
        rail: Rail of the failed attempt.
        amount_inr: Ticket size.
        issuer_bank: Bank involved.
        attempted_at: When it failed.
        bank_failure_rate: Failure rate for that bank in a short window around
            the attempt. Elevated values mean an outage is in progress.
        bank_baseline_rate: That bank's normal failure rate, for comparison.
        days_to_salary: Days until the next likely salary credit. Small values
            mean the back half of the month, when balances run dry.
        customer_segment: Behavioural segment.
        prior_failures_30d: How many times this customer has failed recently.
        is_recurring: Whether this was a recurring debit.
    """

    rail: Rail
    amount_inr: float
    issuer_bank: str
    attempted_at: datetime
    bank_failure_rate: float
    bank_baseline_rate: float
    days_to_salary: float
    customer_segment: str
    prior_failures_30d: int
    is_recurring: bool

    @property
    def outage_signal(self) -> float:
        """
        How far above baseline this bank is failing. Above ~2.5 is a strong
        indication of a live outage rather than isolated declines.
        """
        if self.bank_baseline_rate <= 0:
            return 1.0
        return self.bank_failure_rate / self.bank_baseline_rate


def classify_by_code(code: str) -> Prediction | None:
    """Tier 1. Resolve unambiguous provider codes."""
    entry = CODE_INDEX.get(code)
    if entry is None or entry.is_ambiguous:
        return None
    cause = next(iter(entry.causes))
    return Prediction(
        cause=cause,
        confidence=0.97,
        tier="code",
        reason=f"provider code {code} maps uniquely to {cause.value}",
    )


def classify_by_text(message: str) -> Prediction | None:
    """Tier 2. Pull a cause out of the free-text message."""
    if not message or UNINFORMATIVE_PATTERN.match(message):
        return None
    lowered = message.lower()
    for cause, pattern, confidence in TEXT_SIGNALS:
        if re.search(pattern, lowered):
            return Prediction(
                cause=cause,
                confidence=confidence,
                tier="text",
                reason=f"message text matched {cause.value} keywords",
            )
    return None


def classify_by_context(code: str, ctx: Context) -> Prediction:
    """
    Tier 3. Break ties using transaction and fleet context.

    Starts from the code's prior distribution where one exists, then reweights
    on evidence. This is the only tier that can be wrong in interesting ways,
    so it always explains itself.
    """
    entry = CODE_INDEX.get(code)
    scores: dict[FailureCause, float] = (
        dict(entry.causes) if entry else {c: 0.1 for c in FailureCause}
    )
    reasons: list[str] = []

    # Fleet-level outage evidence. The single most valuable context feature.
    signal = ctx.outage_signal
    if signal >= 2.5 and FailureCause.BANK_DOWNTIME in scores:
        scores[FailureCause.BANK_DOWNTIME] *= 1.0 + min(signal, 8.0)
        reasons.append(f"{ctx.issuer_bank} failing {signal:.1f}x baseline")
    elif signal < 1.2 and FailureCause.BANK_DOWNTIME in scores:
        scores[FailureCause.BANK_DOWNTIME] *= 0.25
        reasons.append(f"{ctx.issuer_bank} healthy, outage unlikely")

    # Salary cycle. Balance declines cluster before payday.
    if FailureCause.INSUFFICIENT_FUNDS in scores:
        if ctx.days_to_salary <= 2:
            scores[FailureCause.INSUFFICIENT_FUNDS] *= 1.8
            reasons.append("near month-end, balances typically low")
        elif ctx.days_to_salary >= 20:
            scores[FailureCause.INSUFFICIENT_FUNDS] *= 0.6
            reasons.append("just after payday, balances typically healthy")

    # Ticket size. Large amounts trip limits and risk rules; small ones rarely do.
    if FailureCause.LIMIT_EXCEEDED in scores:
        if ctx.amount_inr > 50_000:
            scores[FailureCause.LIMIT_EXCEEDED] *= 2.4
            reasons.append(f"high ticket (Rs {ctx.amount_inr:,.0f}) consistent with limit breach")
        elif ctx.amount_inr < 2_000:
            scores[FailureCause.LIMIT_EXCEEDED] *= 0.35

    if FailureCause.ISSUER_RISK_DECLINE in scores:
        if ctx.amount_inr > 40_000 or ctx.customer_segment == "high_value":
            scores[FailureCause.ISSUER_RISK_DECLINE] *= 1.7
            reasons.append("high-value profile attracts issuer risk rules")
        if ctx.prior_failures_30d >= 3:
            scores[FailureCause.ISSUER_RISK_DECLINE] *= 1.5
            reasons.append(f"{ctx.prior_failures_30d} prior failures may have tripped a block")

    # A first-ever attempt failing on bad details is far likelier than a
    # customer who has transacted successfully before.
    if FailureCause.INVALID_INSTRUMENT in scores:
        if ctx.customer_segment == "new":
            scores[FailureCause.INVALID_INSTRUMENT] *= 1.6
            reasons.append("new customer, mistyped details plausible")
        else:
            scores[FailureCause.INVALID_INSTRUMENT] *= 0.5

    # Recurring debits fail for mandate reasons that one-off payments cannot.
    if FailureCause.MANDATE_FAILURE in scores:
        if ctx.is_recurring:
            scores[FailureCause.MANDATE_FAILURE] *= 1.5
        else:
            scores[FailureCause.MANDATE_FAILURE] *= 0.1

    # Rail plausibility guard: never predict a cause that cannot occur here.
    if ctx.rail is not Rail.UPI:
        scores.pop(FailureCause.UPI_COLLECT_EXPIRED, None)
    if ctx.rail is not Rail.EMANDATE:
        scores[FailureCause.MANDATE_FAILURE] = scores.get(FailureCause.MANDATE_FAILURE, 0.0) * 0.05
    if ctx.rail is not Rail.CARD:
        scores[FailureCause.CARD_EXPIRED] = scores.get(FailureCause.CARD_EXPIRED, 0.0) * 0.05

    scores = {k: v for k, v in scores.items() if v > 0}
    if not scores:
        return Prediction(
            cause=FailureCause.GATEWAY_TIMEOUT,
            confidence=0.20,
            tier="context",
            reason="no usable signal; defaulted to transient fault",
        )

    total = sum(scores.values())
    cause, score = max(scores.items(), key=lambda kv: kv[1])
    confidence = float(min(0.90, score / total))

    explanation = "; ".join(reasons) if reasons else f"prior distribution for code {code or 'none'}"
    return Prediction(cause=cause, confidence=confidence, tier="context", reason=explanation)


def classify(code: str, message: str, ctx: Context) -> Prediction:
    """
    Classify one failure. Tries each tier in order of trustworthiness.

    Text is allowed to override an ambiguous code, but never an unambiguous
    one, because providers are more reliable about codes than about prose.
    """
    by_code = classify_by_code(code)
    if by_code is not None:
        return by_code

    by_text = classify_by_text(message)
    if by_text is not None:
        entry = CODE_INDEX.get(code)
        # Only trust text if it is consistent with what the code allows.
        if entry is None or by_text.cause in entry.causes:
            return by_text

    return classify_by_context(code, ctx)


def build_context_features(df: pd.DataFrame, window_min: int = 20) -> pd.DataFrame:
    """
    Attach fleet-level context to every row of a transaction ledger.

    Computes a rolling per-bank failure rate so the classifier can see outage
    bursts, plus each bank's own baseline for comparison. Uses only observable
    columns.

    Args:
        df: Transaction ledger with attempted_at, issuer_bank, and status.
        window_min: Half-width of the rolling window, in minutes.

    Returns:
        The ledger with bank_failure_rate, bank_baseline_rate, and
        days_to_salary columns added.
    """
    from .simulator import SALARY_DAYS

    out = df.copy()
    out["attempted_at"] = pd.to_datetime(out["attempted_at"])
    out = out.sort_values("attempted_at").reset_index(drop=True)
    out["_failed"] = (out["status"] == "FAILED").astype(float)

    baseline = out.groupby("issuer_bank")["_failed"].mean()
    out["bank_baseline_rate"] = out["issuer_bank"].map(baseline)

    rates = np.full(len(out), np.nan)
    for bank, group in out.groupby("issuer_bank"):
        g = group.set_index("attempted_at")["_failed"].sort_index()
        rolled = g.rolling(f"{window_min * 2}min", center=False).mean()
        rates[group.index.to_numpy()] = rolled.to_numpy()
    out["bank_failure_rate"] = np.where(
        np.isnan(rates), out["bank_baseline_rate"], rates
    )

    def days_to_salary(ts: pd.Timestamp) -> float:
        for offset in range(0, 40):
            candidate = ts + timedelta(days=offset)
            if candidate.day in SALARY_DAYS:
                return offset
        return 30.0

    unique_days = out["attempted_at"].dt.normalize().drop_duplicates()
    lookup = {d: days_to_salary(d) for d in unique_days}
    out["days_to_salary"] = out["attempted_at"].dt.normalize().map(lookup)

    return out.drop(columns=["_failed"])


def context_from_row(row: pd.Series) -> Context:
    """Build a Context from a prepared ledger row."""
    return Context(
        rail=Rail(row["rail"]),
        amount_inr=float(row["amount_inr"]),
        issuer_bank=str(row["issuer_bank"]),
        attempted_at=row["attempted_at"].to_pydatetime()
        if hasattr(row["attempted_at"], "to_pydatetime")
        else row["attempted_at"],
        bank_failure_rate=float(row["bank_failure_rate"]),
        bank_baseline_rate=float(row["bank_baseline_rate"]),
        days_to_salary=float(row["days_to_salary"]),
        customer_segment=str(row["customer_segment"]),
        prior_failures_30d=int(row["prior_failures_30d"]),
        is_recurring=bool(row["is_recurring"]),
    )


def classify_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify every failed row in a ledger.

    Returns:
        DataFrame with txn_id, predicted_cause, confidence, tier, and reason.
    """
    prepared = build_context_features(df)
    failures = prepared[prepared["status"] == "FAILED"]

    records = []
    for _, row in failures.iterrows():
        ctx = context_from_row(row)
        pred = classify(str(row["error_code"]), str(row["error_message"]), ctx)
        records.append(
            {
                "txn_id": row["txn_id"],
                "predicted_cause": pred.cause.value,
                "confidence": round(pred.confidence, 4),
                "tier": pred.tier,
                "reason": pred.reason,
                "needs_review": pred.needs_review,
            }
        )

    return pd.DataFrame.from_records(records)
