"""
RecoverIQ Console — HTTP API.

A thin layer over the recovery engine. Every route does the same three things:
build a Context, ask the classifier what went wrong, ask the policy agent what
to do about it. Nothing about recovery logic lives here.

The ledger is prepared once at startup (see state.py). Per-request work is
classification and planning, both of which are microseconds.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from recoveriq.classifier import classify
from recoveriq.harness import fixed_schedule_plan
from recoveriq.policy import plan_recovery
from recoveriq.taxonomy import FailureCause, Rail

from . import state, views

APP_DIR = Path(__file__).parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="RecoverIQ Console",
    description="Diagnoses failed payments and plans their recovery.",
    version="1.0.0",
)


class SimulationRequest(BaseModel):
    """A failure to diagnose, assembled by hand rather than drawn from the ledger."""

    rail: str = Field(default="UPI", description="Payment rail of the failed attempt")
    error_code: str = Field(default="05", description="Raw provider response code")
    error_message: str = Field(default="", description="Raw provider free text")
    amount_inr: float = Field(default=3500.0, gt=0, le=10_000_000)
    issuer_bank: str = Field(default="HDFC")
    bank_health_multiple: float = Field(
        default=1.0, ge=0.1, le=8.0,
        description="How far above its baseline this bank is currently failing",
    )
    days_to_salary: float = Field(default=9.0, ge=0, le=31)
    customer_segment: str = Field(default="returning")
    prior_failures_30d: int = Field(default=0, ge=0, le=20)
    is_recurring: bool = Field(default=False)
    belief_noise: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Corrupts the agent's recovery parameters, to test robustness",
    )


@app.get("/api/health")
def health() -> dict:
    """Liveness probe, and a cheap way to confirm the ledger loaded."""
    led = state.ledger()
    return {
        "status": "ok",
        "failures_loaded": len(led.failures),
        "transactions_loaded": len(led.frame),
    }


@app.get("/api/reference")
def reference() -> dict:
    """Dropdown data for the simulator: codes, messages, causes, rails, costs."""
    data = views.reference_data()
    data["banks"] = state.known_banks()
    data["segments"] = state.known_segments()
    return data


@app.get("/api/stats")
def stats() -> dict:
    """Precomputed strategy benchmark."""
    return state.benchmark()


@app.get("/api/queue")
def queue(
    limit: int = Query(default=40, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    cause: str | None = Query(default=None, description="Filter by predicted cause"),
    rail: str | None = Query(default=None),
    flagged_only: bool = Query(default=False, description="Only low-confidence diagnoses"),
) -> dict:
    """
    The failed-payment queue, each row carrying its diagnosis and planned action.

    This is what a recovery operator would look at: not raw declines, but
    declines that have already been read and have a decision attached.
    """
    led = state.ledger()
    rows = led.failures

    if rail:
        rows = rows[rows["rail"] == rail.upper()]

    items = []
    scanned = 0
    for _, row in rows.iterrows():
        ctx = state.context_from_row_safe(row)
        if ctx is None:
            continue
        pred = classify(str(row["error_code"]), str(row["error_message"]), ctx)

        if cause and pred.cause.value != cause.upper():
            continue
        if flagged_only and not pred.needs_review:
            continue

        scanned += 1
        if scanned <= offset:
            continue
        if len(items) >= limit:
            break

        plan = plan_recovery(str(row["txn_id"]), pred, ctx)
        first = plan.attempts[0] if plan.attempts else None

        items.append(
            {
                "txn_id": row["txn_id"],
                "amount_inr": round(float(row["amount_inr"]), 2),
                "rail": row["rail"],
                "issuer_bank": row["issuer_bank"],
                "attempted_at": str(row["attempted_at"]),
                "error_code": row["error_code"],
                "error_message": row["error_message"],
                "customer_segment": row["customer_segment"],
                "cause": pred.cause.value,
                "cause_label": views.cause_label(pred.cause),
                "confidence": round(pred.confidence, 3),
                "tier": pred.tier,
                "needs_review": pred.needs_review,
                "action": (
                    "suppressed"
                    if plan.is_suppressed
                    else f"retry {views.fmt_delay(first.delay_min)} on {first.rail.value}"
                ),
                "switches_rail": bool(first and first.rail.value != row["rail"]),
                "sends_nudge": bool(first and first.send_nudge),
                "attempts_planned": len(plan.attempts),
            }
        )

    return {"items": items, "returned": len(items), "total_failures": len(led.failures)}


@app.get("/api/payment/{txn_id}")
def payment(txn_id: str) -> dict:
    """
    One failed payment in full: context, diagnosis, plan, and what a fixed
    schedule would have done with the same failure.

    The side-by-side is the point. A diagnosis on its own is a label; the
    comparison is the argument.
    """
    led = state.ledger()
    row = led.row(txn_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No failed payment {txn_id}")

    ctx = state.context_from_row_safe(row)
    if ctx is None:
        raise HTTPException(status_code=422, detail="Could not build context for that payment")

    pred = classify(str(row["error_code"]), str(row["error_message"]), ctx)
    plan = plan_recovery(txn_id, pred, ctx)
    baseline = fixed_schedule_plan(txn_id, ctx)

    actual = led.truth.get(txn_id)
    return {
        "txn_id": txn_id,
        "raw": {
            "error_code": row["error_code"],
            "error_message": row["error_message"],
            "status": row["status"],
            "gateway_response_ms": int(row["gateway_response_ms"]),
        },
        "context": views.serialize_context(ctx),
        "diagnosis": views.serialize_prediction(pred),
        "plan": views.serialize_plan(plan, ctx.rail),
        "baseline_plan": views.serialize_plan(baseline, ctx.rail),
        "ground_truth": (
            {
                "cause": actual,
                "label": views.cause_label(FailureCause(actual)),
                "correct": actual == pred.cause.value,
            }
            if actual
            else None
        ),
    }


@app.post("/api/simulate")
def simulate(req: SimulationRequest) -> dict:
    """
    Diagnose and plan a failure the caller invents.

    This is the part of the console that teaches: change the bank's health or
    the day of the month and watch the same error code resolve to a different
    cause and a different plan.
    """
    try:
        rail = Rail(req.rail.upper())
    except ValueError:
        raise HTTPException(status_code=422, detail=f"Unknown rail {req.rail}")

    ctx = state.synthetic_context(
        rail=rail,
        amount_inr=req.amount_inr,
        issuer_bank=req.issuer_bank,
        bank_health_multiple=req.bank_health_multiple,
        days_to_salary=req.days_to_salary,
        customer_segment=req.customer_segment,
        prior_failures_30d=req.prior_failures_30d,
        is_recurring=req.is_recurring,
    )

    pred = classify(req.error_code, req.error_message, ctx)
    plan = plan_recovery("simulated", pred, ctx, belief_noise=req.belief_noise)
    baseline = fixed_schedule_plan("simulated", ctx)

    return {
        "context": views.serialize_context(ctx),
        "diagnosis": views.serialize_prediction(pred),
        "plan": views.serialize_plan(plan, ctx.rail),
        "baseline_plan": views.serialize_plan(baseline, ctx.rail),
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
