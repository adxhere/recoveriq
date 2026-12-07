"""
Precompute the console's benchmark figures.

Scoring strategies against the oracle takes minutes, because the upper bound
searches a week-long grid of retry times and rails for every failure. That is
fine for a script run now and then, and far too slow to do while someone waits
for a page. So it runs here and the result is committed as JSON.

Rerun this whenever the engine's behaviour changes:

    python scripts/build_app_stats.py --limit 1200
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from recoveriq.classifier import classify_frame
from recoveriq.error_codes import CODE_INDEX
from recoveriq.harness import run_evaluation

LABELS = {
    "no_retry": "No retry at all",
    "fixed_1_24_72": "Fixed 1h / 24h / 72h",
    "aggressive": "Aggressive retry",
    "recoveriq": "RecoverIQ",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the console's benchmark file.")
    parser.add_argument("--data", type=Path, default=Path("app/data"))
    parser.add_argument("--out", type=Path, default=Path("app/data/stats.json"))
    parser.add_argument("--limit", type=int, default=1200, help="failures to score")
    args = parser.parse_args()

    df = pd.read_csv(args.data / "transactions.csv", keep_default_na=False)
    latent = pd.read_csv(args.data / "latent.csv")

    if args.limit:
        keep = set(latent["txn_id"].head(args.limit))
        df = df[(df["status"] == "SUCCESS") | (df["txn_id"].isin(keep))]
        latent = latent[latent["txn_id"].isin(keep)]

    print(f"scoring classifier on {len(latent):,} failures...")
    preds = classify_frame(df).merge(latent[["txn_id", "failure_cause"]], on="txn_id")
    correct = preds["predicted_cause"] == preds["failure_cause"]
    accuracy = float(correct.mean() * 100)

    def code_baseline(code: str) -> str:
        entry = CODE_INDEX.get(code)
        return "GATEWAY_TIMEOUT" if entry is None else max(
            entry.causes.items(), key=lambda kv: kv[1]
        )[0].value

    failures = df[df["status"] == "FAILED"].merge(
        latent[["txn_id", "failure_cause"]], on="txn_id"
    )
    baseline_acc = float(
        (failures["error_code"].map(code_baseline) == failures["failure_cause"]).mean() * 100
    )

    print("scoring strategies...")
    results = run_evaluation(df, latent)

    print("running robustness sweep...")
    robustness = []
    for noise in (0.0, 0.2, 0.4, 0.6):
        r = run_evaluation(df, latent, belief_noise=noise)["recoveriq"]
        robustness.append({"noise": noise, "recovery_rate": round(r.recovery_rate, 4)})
        print(f"  noise {noise:.1f} -> {r.recovery_rate:.1%}")

    riq = results["recoveriq"]
    fixed = results["fixed_1_24_72"]

    payload = {
        "available": True,
        "meta": {
            "failures": riq.total_failures,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "strategies": [
            {
                "key": key,
                "label": LABELS[key],
                "recovery_rate": round(r.recovery_rate, 4),
                "value_recovery_rate": round(r.value_recovery_rate, 4),
                "attempts": r.attempts_made,
                "waste_rate": round(r.waste_rate, 4),
                "cost_inr": round(r.cost_inr, 2),
                "net_value_inr": round(r.net_value_inr, 2),
                "value_per_attempt": round(r.value_per_attempt, 2),
                "oracle_capture": round(r.oracle_capture, 4),
            }
            for key, r in results.items()
            if key != "no_retry"
        ],
        "headline": {
            "relative_gain_pct": round((riq.recovery_rate / fixed.recovery_rate - 1) * 100, 1),
            "fewer_attempts_pct": round((1 - riq.attempts_made / fixed.attempts_made) * 100, 1),
            "waste_before": round(fixed.waste_rate, 4),
            "waste_after": round(riq.waste_rate, 4),
            "classifier_accuracy": round(accuracy, 1),
            "classifier_baseline": round(baseline_acc, 1),
        },
        "robustness": robustness,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    print(f"  classifier {accuracy:.1f}% (baseline {baseline_acc:.1f}%)")
    print(f"  recoveriq {riq.recovery_rate:.1%} vs fixed {fixed.recovery_rate:.1%}")


if __name__ == "__main__":
    main()
