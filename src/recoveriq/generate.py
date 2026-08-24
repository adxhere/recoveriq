"""
Synthetic transaction generator.

Produces a payment ledger with realistic Indian traffic characteristics:
diurnal volume, salary-cycle balance effects, correlated bank outage bursts,
rail-specific failure mixes, and a long tail of transaction values.

Two files are written:
    transactions.csv - every attempt, successful or not (observable)
    latent.csv       - hidden ground truth for failures (eval only)

The latent file must never be read by the classifier or the policy agent.
Keeping it in a separate file rather than extra columns makes that boundary
hard to cross by accident.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .error_codes import MESSAGE_TEMPLATES, UNINFORMATIVE_MESSAGES, codes_for
from .simulator import SALARY_DAYS, LatentState
from .taxonomy import RAIL_PROFILES, FailureCause, Rail

# Rail mix roughly reflecting Indian online payment volumes.
RAIL_MIX: dict[Rail, float] = {
    Rail.UPI: 0.58,
    Rail.CARD: 0.21,
    Rail.NETBANKING: 0.09,
    Rail.WALLET: 0.08,
    Rail.EMANDATE: 0.04,
}

CUSTOMER_SEGMENTS: dict[str, float] = {
    "new": 0.34,
    "returning": 0.47,
    "high_value": 0.13,
    "subscriber": 0.06,
}

MERCHANT_CATEGORIES: dict[str, float] = {
    "ecommerce": 0.38,
    "food_delivery": 0.19,
    "travel": 0.12,
    "edtech": 0.11,
    "saas_subscription": 0.10,
    "gaming": 0.10,
}

# Relative transaction volume by hour of day.
HOURLY_WEIGHTS = np.array(
    [
        0.25, 0.14, 0.09, 0.07, 0.08, 0.15, 0.35, 0.62,
        0.88, 1.05, 1.18, 1.22, 1.30, 1.15, 1.02, 1.08,
        1.20, 1.35, 1.52, 1.68, 1.60, 1.25, 0.82, 0.45,
    ]
)


@dataclass
class Transaction:
    """One observable payment attempt."""

    txn_id: str
    customer_id: str
    merchant_category: str
    customer_segment: str
    amount_inr: float
    rail: str
    issuer_bank: str
    attempted_at: str
    status: str  # SUCCESS or FAILED
    error_code: str  # raw provider code, empty for successes
    error_message: str  # raw provider free text, empty for successes
    gateway_response_ms: int
    is_recurring: bool
    prior_failures_30d: int


ISSUER_BANKS = [
    "HDFC", "ICICI", "SBI", "AXIS", "KOTAK",
    "PNB", "BOB", "YES", "IDFC", "INDUSIND",
]
# Larger banks carry more traffic and, in absolute terms, more outages.
BANK_WEIGHTS = np.array([0.19, 0.16, 0.21, 0.11, 0.07, 0.08, 0.06, 0.04, 0.05, 0.03])


def _emit_gateway_response(
    rng: np.random.Generator, cause: FailureCause, rail: Rail
) -> tuple[str, str]:
    """
    Produce the raw code and free text a provider would actually return.

    Codes are sampled in proportion to how strongly they indicate the cause,
    so unambiguous codes dominate but overloaded ones like `05` show up often
    enough to matter. Messages are noisy: some are informative, some are
    truncated, and roughly one in eight carries no signal at all.
    """
    candidates = codes_for(cause, rail)
    if not candidates:
        code = "UNKNOWN"
    else:
        weights = np.array([w for _, w in candidates], dtype=float)
        weights = weights / weights.sum()
        code = candidates[int(rng.choice(len(candidates), p=weights))][0].code

    if rng.random() < 0.13:
        message = UNINFORMATIVE_MESSAGES[int(rng.integers(0, len(UNINFORMATIVE_MESSAGES)))]
    else:
        # Providers mislabel. Roughly one message in nine describes a
        # different cause the same code could plausibly carry, so free text
        # cannot be trusted as ground truth even when it looks specific.
        source = cause
        if rng.random() < 0.11 and candidates:
            siblings = [c for ec, _ in candidates for c in ec.causes if c is not cause]
            if siblings:
                source = siblings[int(rng.integers(0, len(siblings)))]
        options = MESSAGE_TEMPLATES[source]
        message = options[int(rng.integers(0, len(options)))]
        # Providers truncate. Occasionally the useful half is the half lost.
        if rng.random() < 0.07 and len(message) > 14:
            message = message[: int(rng.integers(8, len(message)))].rstrip()

    return code, message


def _sample_amount(rng: np.random.Generator, category: str, segment: str) -> float:
    """Log-normal transaction value, shifted by category and customer segment."""
    base_mu = {
        "ecommerce": 6.6,
        "food_delivery": 5.9,
        "travel": 8.3,
        "edtech": 8.0,
        "saas_subscription": 7.1,
        "gaming": 5.4,
    }[category]
    segment_shift = {
        "new": -0.15,
        "returning": 0.0,
        "high_value": 0.85,
        "subscriber": 0.05,
    }[segment]
    amount = rng.lognormal(mean=base_mu + segment_shift, sigma=0.75)
    return float(round(min(max(amount, 20.0), 450_000.0), 2))


def _build_outage_windows(
    rng: np.random.Generator, start: datetime, days: int
) -> list[tuple[str, datetime, datetime]]:
    """
    Generate correlated bank outage windows.

    Outages are bursty and bank-specific. This is what makes BANK_DOWNTIME
    failures cluster instead of scattering uniformly, which is the signal the
    policy agent has to learn to wait out.
    """
    windows: list[tuple[str, datetime, datetime]] = []
    for bank, weight in zip(ISSUER_BANKS, BANK_WEIGHTS):
        expected = days * 1.4 * float(weight) * 5
        count = rng.poisson(max(expected, 0.5))
        for _ in range(int(count)):
            offset_min = rng.uniform(0, days * 24 * 60)
            duration = float(rng.gamma(shape=2.0, scale=28.0)) + 8.0
            begin = start + timedelta(minutes=float(offset_min))
            windows.append((bank, begin, begin + timedelta(minutes=duration)))
    return windows


def _in_outage(
    windows: list[tuple[str, datetime, datetime]], bank: str, moment: datetime
) -> float:
    """Remaining outage minutes for a bank at a moment, or 0.0 if healthy."""
    for outage_bank, begin, end in windows:
        if outage_bank == bank and begin <= moment < end:
            return (end - moment).total_seconds() / 60.0
    return 0.0


def _balance_health(moment: datetime) -> float:
    """
    How flush the average customer is, 0-1, as a function of the salary cycle.

    Peaks just after payday, troughs in the last week of the month. This is the
    single most important seasonality in Indian payment failures.
    """
    day = moment.day
    distances = []
    for salary_day in SALARY_DAYS:
        distances.append(min(abs(day - salary_day), abs(day - salary_day + 31)))
    nearest = min(distances)
    return float(0.35 + 0.65 * math.exp(-((nearest / 9.0) ** 2)))


def _pick_failure_cause(
    rng: np.random.Generator,
    rail: Rail,
    in_outage: bool,
    balance: float,
    segment: str,
) -> FailureCause:
    """Choose a failure cause given the rail and the current world state."""
    weights = dict(RAIL_PROFILES[rail].cause_weights)

    if in_outage:
        weights[FailureCause.BANK_DOWNTIME] = weights.get(FailureCause.BANK_DOWNTIME, 0.1) * 12.0
    else:
        weights[FailureCause.BANK_DOWNTIME] = weights.get(FailureCause.BANK_DOWNTIME, 0.1) * 0.25

    # Low balance periods push insufficient-funds declines hard.
    if FailureCause.INSUFFICIENT_FUNDS in weights:
        weights[FailureCause.INSUFFICIENT_FUNDS] *= 2.4 - 1.8 * balance

    if segment == "high_value" and FailureCause.ISSUER_RISK_DECLINE in weights:
        weights[FailureCause.ISSUER_RISK_DECLINE] *= 1.9

    causes = list(weights.keys())
    probs = np.array([weights[c] for c in causes], dtype=float)
    probs = probs / probs.sum()
    return causes[int(rng.choice(len(causes), p=probs))]


def _make_latent(
    rng: np.random.Generator,
    seed: int,
    cause: FailureCause,
    moment: datetime,
    remaining_outage_min: float,
    segment: str,
) -> LatentState:
    """Assign hidden ground truth to a failed transaction."""
    if cause is FailureCause.BANK_DOWNTIME:
        outage = remaining_outage_min if remaining_outage_min > 0 else float(
            rng.gamma(2.0, 22.0) + 5.0
        )
    else:
        outage = 0.0

    if cause is FailureCause.INSUFFICIENT_FUNDS:
        # Funding arrives around the next salary date, with noise for people
        # who top up from elsewhere.
        minutes_to_salary = 0.0
        for offset in range(0, 40):
            candidate = moment + timedelta(days=offset)
            if candidate.day in SALARY_DAYS:
                landing = candidate.replace(hour=11, minute=0, second=0, microsecond=0)
                if landing >= moment:
                    minutes_to_salary = (landing - moment).total_seconds() / 60.0
                    break
        jitter = float(rng.normal(0, 60 * 8))
        early_topup = rng.random() < 0.3
        funding_delay = minutes_to_salary * (0.25 if early_topup else 1.0) + jitter
        funding_delay = float(max(funding_delay, 20.0))
    else:
        funding_delay = 0.0

    responsiveness = float(
        np.clip(
            rng.beta(2.5, 2.0) + (0.15 if segment in ("returning", "subscriber") else 0.0),
            0.0,
            1.0,
        )
    )
    intent = float(np.clip(rng.beta(2.2, 2.2) + (0.2 if segment == "high_value" else 0.0), 0.0, 1.0))
    dead = cause in (FailureCause.CARD_EXPIRED, FailureCause.INVALID_INSTRUMENT)

    return LatentState(
        seed=seed,
        outage_duration_min=round(outage, 2),
        funding_delay_min=round(funding_delay, 2),
        customer_responsiveness=round(responsiveness, 4),
        intent_strength=round(intent, 4),
        instrument_dead=dead,
    )


def generate(
    n: int = 50_000,
    days: int = 60,
    seed: int = 7,
    out_dir: Path = Path("data"),
) -> tuple[Path, Path]:
    """
    Generate a synthetic ledger and its hidden ground truth.

    Args:
        n: Number of payment attempts.
        days: Length of the observation window.
        seed: Master RNG seed.
        out_dir: Directory for the two CSV outputs.

    Returns:
        Paths to (transactions.csv, latent.csv).
    """
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = datetime(2026, 1, 1, 0, 0, 0)
    outages = _build_outage_windows(rng, start, days)

    rails = list(RAIL_MIX.keys())
    rail_probs = np.array(list(RAIL_MIX.values()))
    segments = list(CUSTOMER_SEGMENTS.keys())
    segment_probs = np.array(list(CUSTOMER_SEGMENTS.values()))
    categories = list(MERCHANT_CATEGORIES.keys())
    category_probs = np.array(list(MERCHANT_CATEGORIES.values()))
    hour_probs = HOURLY_WEIGHTS / HOURLY_WEIGHTS.sum()
    bank_probs = BANK_WEIGHTS / BANK_WEIGHTS.sum()

    n_customers = max(int(n * 0.42), 100)
    customer_failure_counts: dict[str, int] = {}

    txn_rows: list[Transaction] = []
    latent_rows: list[dict] = []

    for i in range(n):
        day_offset = int(rng.integers(0, days))
        hour = int(rng.choice(24, p=hour_probs))
        minute = int(rng.integers(0, 60))
        moment = start + timedelta(days=day_offset, hours=hour, minutes=minute)

        rail = rails[int(rng.choice(len(rails), p=rail_probs))]
        segment = segments[int(rng.choice(len(segments), p=segment_probs))]
        category = categories[int(rng.choice(len(categories), p=category_probs))]
        bank = ISSUER_BANKS[int(rng.choice(len(ISSUER_BANKS), p=bank_probs))]
        customer_id = f"cust_{int(rng.integers(0, n_customers)):06d}"

        amount = _sample_amount(rng, category, segment)
        balance = _balance_health(moment)
        remaining_outage = _in_outage(outages, bank, moment)
        is_outage = remaining_outage > 0

        # Success probability moves with rail quality, outages, balance health,
        # and ticket size. Big-ticket payments fail more often.
        p_success = RAIL_PROFILES[rail].base_success_rate
        if is_outage:
            p_success *= 0.18
        p_success *= 0.82 + 0.22 * balance
        p_success *= 1.0 - min(0.11, math.log10(max(amount, 10.0)) / 60.0)
        if segment == "new":
            p_success *= 0.95

        failed = rng.random() > p_success
        is_recurring = rail is Rail.EMANDATE or (
            segment == "subscriber" and category == "saas_subscription"
        )

        txn_id = f"txn_{i:08d}"
        prior_failures = customer_failure_counts.get(customer_id, 0)

        if failed:
            cause = _pick_failure_cause(rng, rail, is_outage, balance, segment)
            customer_failure_counts[customer_id] = prior_failures + 1
            latent = _make_latent(
                rng, seed=int(rng.integers(0, 2**31)), cause=cause,
                moment=moment, remaining_outage_min=remaining_outage, segment=segment,
            )
            latent_rows.append({"txn_id": txn_id, "failure_cause": cause.value, **asdict(latent)})
            error_code, error_message = _emit_gateway_response(rng, cause, rail)
        else:
            error_code, error_message = "", ""

        txn_rows.append(
            Transaction(
                txn_id=txn_id,
                customer_id=customer_id,
                merchant_category=category,
                customer_segment=segment,
                amount_inr=amount,
                rail=rail.value,
                issuer_bank=bank,
                attempted_at=moment.isoformat(),
                status="FAILED" if failed else "SUCCESS",
                error_code=error_code,
                error_message=error_message,
                gateway_response_ms=int(
                    rng.gamma(2.0, 320.0) * (3.2 if failed and is_outage else 1.0)
                ),
                is_recurring=is_recurring,
                prior_failures_30d=prior_failures,
            )
        )

    txn_rows.sort(key=lambda t: t.attempted_at)

    txn_path = out_dir / "transactions.csv"
    with txn_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(txn_rows[0]).keys()))
        writer.writeheader()
        for row in txn_rows:
            writer.writerow(asdict(row))

    latent_path = out_dir / "latent.csv"
    with latent_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(latent_rows[0].keys()))
        writer.writeheader()
        writer.writerows(latent_rows)

    return txn_path, latent_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic payment traffic.")
    parser.add_argument("-n", "--count", type=int, default=50_000, help="number of attempts")
    parser.add_argument("-d", "--days", type=int, default=60, help="observation window in days")
    parser.add_argument("-s", "--seed", type=int, default=7, help="master RNG seed")
    parser.add_argument("-o", "--out", type=Path, default=Path("data"), help="output directory")
    args = parser.parse_args()

    txn_path, latent_path = generate(
        n=args.count, days=args.days, seed=args.seed, out_dir=args.out
    )
    print(f"wrote {txn_path}")
    print(f"wrote {latent_path}")


if __name__ == "__main__":
    main()
