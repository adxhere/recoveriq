"""
Evaluation harness.

Replays competing retry strategies against the same underlying world and
reports what each recovered, what it spent, and how much of the theoretical
maximum it captured.

Four strategies are compared:

    no_retry      - the floor. Recovers nothing, spends nothing.
    fixed_1_24_72 - the industry default: same rail, fixed schedule, no
                    messaging. This is the number that matters.
    aggressive    - retry immediately and every six hours, three times. Shows
                    that spending more does not equal recovering more.
    recoveriq     - the agent, planning from classifier predictions.

Plus an oracle upper bound: the best single attempt available within the
horizon, which no deployable strategy could reach but which puts the others
on a meaningful scale.

Because the oracle resolves retries deterministically, every strategy faces
identical latent conditions. Differences in outcome are differences in policy,
not noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from .classifier import Context, Prediction, build_context_features, classify, context_from_row
from .policy import ATTEMPT_COST_INR, NUDGE_COST_INR, RetryAttempt, RetryPlan, plan_recovery
from .simulator import LatentState, best_possible_recovery_multi, resolve_retry
from .taxonomy import FALLBACK_PREFERENCE, FailureCause, Rail


@dataclass
class StrategyResult:
    """Aggregate outcome for one strategy across the whole failure set."""

    name: str
    recovered_count: int = 0
    recovered_value_inr: float = 0.0
    attempts_made: int = 0
    nudges_sent: int = 0
    wasted_attempts: int = 0
    cost_inr: float = 0.0
    suppressed_count: int = 0
    total_failures: int = 0
    total_failed_value_inr: float = 0.0
    oracle_value_inr: float = 0.0

    @property
    def recovery_rate(self) -> float:
        return self.recovered_count / self.total_failures if self.total_failures else 0.0

    @property
    def value_recovery_rate(self) -> float:
        return (
            self.recovered_value_inr / self.total_failed_value_inr
            if self.total_failed_value_inr
            else 0.0
        )

    @property
    def net_value_inr(self) -> float:
        return self.recovered_value_inr - self.cost_inr

    @property
    def oracle_capture(self) -> float:
        return self.recovered_value_inr / self.oracle_value_inr if self.oracle_value_inr else 0.0

    @property
    def waste_rate(self) -> float:
        return self.wasted_attempts / self.attempts_made if self.attempts_made else 0.0

    @property
    def value_per_attempt(self) -> float:
        return self.recovered_value_inr / self.attempts_made if self.attempts_made else 0.0


def fixed_schedule_plan(txn_id: str, ctx: Context) -> RetryPlan:
    """
    The industry default: retry at 1h, 24h, and 72h on the same rail.

    Knows nothing about why the payment failed. This is the baseline every
    recovery product is implicitly competing with.
    """
    attempts = [
        RetryAttempt(delay_min=60.0, rail=ctx.rail, send_nudge=False, rationale="fixed +1h"),
        RetryAttempt(delay_min=1440.0, rail=ctx.rail, send_nudge=False, rationale="fixed +24h"),
        RetryAttempt(delay_min=4320.0, rail=ctx.rail, send_nudge=False, rationale="fixed +72h"),
    ]
    return RetryPlan(
        txn_id=txn_id,
        predicted_cause=FailureCause.GATEWAY_TIMEOUT,
        confidence=0.0,
        attempts=attempts,
        reasoning="fixed schedule, cause-blind",
    )


def aggressive_plan(txn_id: str, ctx: Context) -> RetryPlan:
    """Retry hard and often. Included to show that spend is not strategy."""
    attempts = [
        RetryAttempt(delay_min=d, rail=ctx.rail, send_nudge=True, rationale=f"aggressive +{d:.0f}m")
        for d in (5.0, 360.0, 720.0)
    ]
    return RetryPlan(
        txn_id=txn_id,
        predicted_cause=FailureCause.GATEWAY_TIMEOUT,
        confidence=0.0,
        attempts=attempts,
        reasoning="maximum attempts, cause-blind",
    )


def execute_plan(
    plan: RetryPlan,
    latent: LatentState,
    true_cause: FailureCause,
    failed_at: datetime,
    original_rail: Rail,
    amount_inr: float,
    result: StrategyResult,
) -> None:
    """
    Run a plan against the oracle and fold the outcome into a result.

    Attempts stop at the first success, as they would in production. An
    attempt whose true probability is under 2% is counted as wasted: it cost
    a gateway fee and was never going to work.
    """
    from .simulator import success_probability

    if plan.is_suppressed:
        result.suppressed_count += 1
        return

    for index, attempt in enumerate(plan.attempts, start=1):
        result.attempts_made += 1
        result.cost_inr += ATTEMPT_COST_INR
        if attempt.send_nudge:
            result.nudges_sent += 1
            result.cost_inr += NUDGE_COST_INR

        p = success_probability(
            cause=true_cause,
            latent=latent,
            failed_at=failed_at,
            original_rail=original_rail,
            retry_rail=attempt.rail,
            elapsed_min=attempt.delay_min,
            nudge_sent=attempt.send_nudge,
            attempt_index=index,
        )
        if p < 0.02:
            result.wasted_attempts += 1

        succeeded = resolve_retry(
            cause=true_cause,
            latent=latent,
            failed_at=failed_at,
            original_rail=original_rail,
            retry_rail=attempt.rail,
            elapsed_min=attempt.delay_min,
            nudge_sent=attempt.send_nudge,
            attempt_index=index,
        )
        if succeeded:
            result.recovered_count += 1
            result.recovered_value_inr += amount_inr
            return


def run_evaluation(
    df: pd.DataFrame,
    latent_df: pd.DataFrame,
    use_true_cause: bool = False,
    belief_noise: float = 0.0,
) -> dict[str, StrategyResult]:
    """
    Score every strategy over the failure set.

    Args:
        df: Transaction ledger.
        latent_df: Hidden ground truth, used only to resolve outcomes.
        use_true_cause: If True, the agent is handed the correct cause instead
            of the classifier's prediction. Running both ways isolates how much
            recovery the classifier's errors cost.

    Returns:
        Strategy name to result.
    """
    prepared = build_context_features(df)
    failures = prepared[prepared["status"] == "FAILED"].copy()
    truth = latent_df.set_index("txn_id")

    names = ["no_retry", "fixed_1_24_72", "aggressive", "recoveriq"]
    results = {n: StrategyResult(name=n) for n in names}

    for _, row in failures.iterrows():
        txn_id = row["txn_id"]
        if txn_id not in truth.index:
            continue

        t = truth.loc[txn_id]
        true_cause = FailureCause(t["failure_cause"])
        latent = LatentState(
            seed=int(t["seed"]),
            outage_duration_min=float(t["outage_duration_min"]),
            funding_delay_min=float(t["funding_delay_min"]),
            customer_responsiveness=float(t["customer_responsiveness"]),
            intent_strength=float(t["intent_strength"]),
            instrument_dead=bool(t["instrument_dead"]),
        )

        ctx = context_from_row(row)
        amount = float(row["amount_inr"])
        failed_at = ctx.attempted_at

        oracle_p, _ = best_possible_recovery_multi(true_cause, latent, failed_at, ctx.rail)

        for result in results.values():
            result.total_failures += 1
            result.total_failed_value_inr += amount
            result.oracle_value_inr += oracle_p * amount

        if use_true_cause:
            prediction = Prediction(true_cause, 1.0, "oracle", "ground truth supplied")
        else:
            prediction = classify(str(row["error_code"]), str(row["error_message"]), ctx)

        plans = {
            "fixed_1_24_72": fixed_schedule_plan(txn_id, ctx),
            "aggressive": aggressive_plan(txn_id, ctx),
            "recoveriq": plan_recovery(txn_id, prediction, ctx, belief_noise),
        }
        results["no_retry"].suppressed_count += 1

        for name, plan in plans.items():
            execute_plan(
                plan=plan,
                latent=latent,
                true_cause=true_cause,
                failed_at=failed_at,
                original_rail=ctx.rail,
                amount_inr=amount,
                result=results[name],
            )

    return results


def format_results(results: dict[str, StrategyResult]) -> str:
    """Render a comparison table."""
    lines = []
    header = (
        f"{'strategy':<16}{'recov%':>8}{'value%':>8}{'attempts':>10}"
        f"{'waste%':>8}{'cost':>12}{'net value':>15}{'oracle%':>9}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for r in results.values():
        lines.append(
            f"{r.name:<16}"
            f"{r.recovery_rate * 100:>7.1f}%"
            f"{r.value_recovery_rate * 100:>7.1f}%"
            f"{r.attempts_made:>10,}"
            f"{r.waste_rate * 100:>7.1f}%"
            f"{r.cost_inr:>12,.0f}"
            f"{r.net_value_inr:>15,.0f}"
            f"{r.oracle_capture * 100:>8.1f}%"
        )
    return "\n".join(lines)
