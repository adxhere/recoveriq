"""
Serialization.

Turns engine objects into plain dictionaries for the API. Kept apart from the
route handlers so the shape of the JSON is visible in one place, and so the
engine stays free of any knowledge that a web app exists.
"""

from __future__ import annotations

from recoveriq.classifier import Context, Prediction
from recoveriq.error_codes import CODE_INDEX, ERROR_CODES, MESSAGE_TEMPLATES
from recoveriq.policy import ATTEMPT_COST_INR, NUDGE_COST_INR, RetryPlan
from recoveriq.taxonomy import FailureCause, Rail, profile_for

CAUSE_LABELS = {
    FailureCause.UPI_COLLECT_EXPIRED: "Collect request expired",
    FailureCause.OTP_DROPOFF: "Authentication abandoned",
    FailureCause.CARD_EXPIRED: "Card expired",
    FailureCause.INVALID_INSTRUMENT: "Invalid instrument",
    FailureCause.ISSUER_RISK_DECLINE: "Issuer risk decline",
    FailureCause.GATEWAY_TIMEOUT: "Gateway timeout",
    FailureCause.BANK_DOWNTIME: "Bank downtime",
    FailureCause.LIMIT_EXCEEDED: "Daily limit exceeded",
    FailureCause.MANDATE_FAILURE: "Mandate failure",
    FailureCause.INSUFFICIENT_FUNDS: "Insufficient funds",
}

SHAPE_LABELS = {
    "FAST_DECAY": "Decays fast — the customer is leaving",
    "FAST_RECOVER": "Clears on its own within minutes",
    "OUTAGE_BOUND": "Blocked until the outage ends",
    "SALARY_CYCLE": "Waits for the account to be funded",
    "DAILY_RESET": "Waits for the limit to reset",
    "CYCLE_BOUND": "Tied to the mandate presentation cycle",
    "FLAT_LOW": "Time will not help — only a different path",
}


def fmt_delay(minutes: float) -> str:
    """Human-readable delay."""
    if minutes < 1:
        return "immediately"
    if minutes < 60:
        return f"{minutes:.0f} min"
    if minutes < 1440:
        hours = minutes / 60
        return f"{hours:.0f} h" if hours >= 10 else f"{hours:.1f} h"
    return f"{minutes / 1440:.1f} d"


def cause_label(cause: FailureCause) -> str:
    return CAUSE_LABELS.get(cause, cause.value.replace("_", " ").title())


def serialize_prediction(pred: Prediction) -> dict:
    """The classifier's diagnosis, with the recovery profile behind it."""
    profile = profile_for(pred.cause)
    return {
        "cause": pred.cause.value,
        "cause_label": cause_label(pred.cause),
        "confidence": round(pred.confidence, 3),
        "tier": pred.tier,
        "reason": pred.reason,
        "needs_review": pred.needs_review,
        "profile": {
            "shape": profile.shape.value,
            "shape_label": SHAPE_LABELS.get(profile.shape.value, profile.shape.value),
            "ceiling": round(profile.ceiling, 3),
            "route_switch_gain": profile.route_switch_gain,
            "customer_actionable": profile.customer_actionable,
            "description": profile.description,
        },
    }


def serialize_plan(plan: RetryPlan, original_rail: Rail) -> dict:
    """
    A retry plan, with each attempt's reasoning preserved.

    Repeat attempts usually carry the same rationale as the first — the cause
    has not changed, only the spacing has. Printing it three times reads as a
    rendering fault, so a repeat is flagged and the interface says what
    actually differs instead.
    """
    attempts = []
    previous = None
    for i, a in enumerate(plan.attempts, start=1):
        attempts.append(
            {
                "index": i,
                "delay_min": round(a.delay_min, 1),
                "delay_label": fmt_delay(a.delay_min),
                "rail": a.rail.value,
                "switched_rail": a.rail is not original_rail,
                "send_nudge": a.send_nudge,
                "rationale": a.rationale,
                "repeats_previous": a.rationale == previous,
                "cost_inr": round(a.cost_inr, 2),
            }
        )
        previous = a.rationale

    return {
        "suppressed": plan.is_suppressed,
        "reasoning": plan.reasoning,
        "total_cost_inr": round(plan.total_cost_inr, 2),
        "attempts": attempts,
    }


def serialize_context(ctx: Context) -> dict:
    """The observable context a decision was made from."""
    return {
        "rail": ctx.rail.value,
        "amount_inr": round(ctx.amount_inr, 2),
        "issuer_bank": ctx.issuer_bank,
        "attempted_at": ctx.attempted_at.isoformat(),
        "bank_failure_rate": round(ctx.bank_failure_rate, 4),
        "bank_baseline_rate": round(ctx.bank_baseline_rate, 4),
        "outage_signal": round(ctx.outage_signal, 2),
        "days_to_salary": ctx.days_to_salary,
        "customer_segment": ctx.customer_segment,
        "prior_failures_30d": ctx.prior_failures_30d,
        "is_recurring": ctx.is_recurring,
    }


def reference_data() -> dict:
    """
    Everything the simulator's dropdowns need.

    Error codes carry their candidate causes so the interface can show which
    ones are ambiguous — that ambiguity is the whole reason the classifier
    has more than one tier.
    """
    codes = []
    for ec in ERROR_CODES:
        codes.append(
            {
                "code": ec.code,
                "provider": ec.provider,
                "rails": [r.value for r in ec.rails],
                "ambiguous": ec.is_ambiguous,
                "causes": [
                    {"cause": c.value, "label": cause_label(c), "weight": round(w, 2)}
                    for c, w in sorted(ec.causes.items(), key=lambda kv: -kv[1])
                ],
            }
        )

    return {
        "codes": codes,
        "messages": {
            cause.value: list(templates)
            for cause, templates in MESSAGE_TEMPLATES.items()
        },
        "causes": [
            {"cause": c.value, "label": cause_label(c)} for c in FailureCause
        ],
        "rails": [r.value for r in Rail],
        "costs": {"attempt_inr": ATTEMPT_COST_INR, "nudge_inr": NUDGE_COST_INR},
    }


def codes_for_rail(rail: Rail) -> list[str]:
    """Provider codes that can occur on a given rail."""
    return [ec.code for ec in ERROR_CODES if rail in ec.rails]


def code_exists(code: str) -> bool:
    return code in CODE_INDEX
