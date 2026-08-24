"""
Recovery strategy evaluation.

Compares RecoverIQ against the industry-standard fixed retry schedule and an
aggressive baseline, all scored against the same latent world.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from recoveriq.harness import format_results, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate recovery strategies.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int, default=0, help="cap failures for a quick run")
    parser.add_argument("--sweep", action="store_true", help="test robustness to wrong beliefs")
    args = parser.parse_args()

    df = pd.read_csv(args.data / "transactions.csv", keep_default_na=False)
    latent = pd.read_csv(args.data / "latent.csv")

    if args.limit:
        keep = set(latent["txn_id"].head(args.limit))
        df = df[(df["status"] == "SUCCESS") | (df["txn_id"].isin(keep))]
        latent = latent[latent["txn_id"].isin(keep)]

    results = run_evaluation(df, latent)
    print("scored against classifier predictions (the honest pipeline)\n")
    print(format_results(results))

    base = results["fixed_1_24_72"]
    riq = results["recoveriq"]

    print(f"\nvs fixed schedule")
    print(f"  recovery rate      {base.recovery_rate:.1%} -> {riq.recovery_rate:.1%}"
          f"  ({(riq.recovery_rate / base.recovery_rate - 1) * 100:+.1f}% relative)")
    print(f"  value recovered    Rs {base.recovered_value_inr:,.0f} -> Rs {riq.recovered_value_inr:,.0f}")
    print(f"  attempts used      {base.attempts_made:,} -> {riq.attempts_made:,}"
          f"  ({(riq.attempts_made / base.attempts_made - 1) * 100:+.1f}%)")
    print(f"  wasted attempts    {base.waste_rate:.1%} -> {riq.waste_rate:.1%}")
    print(f"  value per attempt  Rs {base.value_per_attempt:,.0f} -> Rs {riq.value_per_attempt:,.0f}")
    print(f"  suppressed         {riq.suppressed_count:,} payments judged uneconomic to chase")

    if args.sweep:
        print("\nrobustness to a mistaken world model")
        print("  the agent plans from believed recovery parameters, not true ones.")
        print("  noise is relative error in those parameters.\n")
        print(f"  {'noise':<10}{'recov%':>9}{'value%':>9}{'attempts':>11}{'oracle%':>10}")
        print("  " + "-" * 47)
        for noise in (0.0, 0.2, 0.4, 0.6):
            r = run_evaluation(df, latent, belief_noise=noise)["recoveriq"]
            print(f"  {noise:<10.1f}{r.recovery_rate * 100:>8.1f}%"
                  f"{r.value_recovery_rate * 100:>8.1f}%{r.attempts_made:>11,}"
                  f"{r.oracle_capture * 100:>9.1f}%")
        return

    perfect = run_evaluation(df, latent, use_true_cause=True)["recoveriq"]
    gap = perfect.recovered_value_inr - riq.recovered_value_inr
    print(f"\ncost of classifier error")
    print(f"  with perfect classification  Rs {perfect.recovered_value_inr:,.0f}"
          f"  ({perfect.recovery_rate:.1%})")
    print(f"  headroom from a better classifier  Rs {gap:,.0f}"
          f"  ({gap / riq.recovered_value_inr * 100:+.1f}%)")


if __name__ == "__main__":
    main()
