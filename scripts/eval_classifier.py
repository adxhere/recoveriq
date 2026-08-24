"""
Classifier evaluation.

Reports overall accuracy against two baselines, per-cause breakdown, accuracy
by tier, and the largest confusions. The code-only baseline is the number that
matters: it is what a reasonable engineer would build in an afternoon, and the
classifier has to beat it to justify existing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from recoveriq.classifier import classify_frame
from recoveriq.error_codes import CODE_INDEX


def code_only_baseline(failures: pd.DataFrame) -> pd.Series:
    """Predict each code's single most likely cause. No text, no context."""
    def best(code: str) -> str:
        entry = CODE_INDEX.get(code)
        if entry is None:
            return "GATEWAY_TIMEOUT"
        return max(entry.causes.items(), key=lambda kv: kv[1])[0].value

    return failures["error_code"].map(best)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the failure classifier.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()

    df = pd.read_csv(args.data / "transactions.csv", keep_default_na=False)
    truth = pd.read_csv(args.data / "latent.csv")[["txn_id", "failure_cause"]]

    preds = classify_frame(df)
    merged = preds.merge(truth, on="txn_id")

    failures = df[df["status"] == "FAILED"].merge(truth, on="txn_id")
    baseline_acc = (code_only_baseline(failures) == failures["failure_cause"]).mean()

    correct = merged["predicted_cause"] == merged["failure_cause"]
    accuracy = correct.mean()

    print(f"failures evaluated      {len(merged):,}")
    print(f"code-only baseline      {baseline_acc:.1%}")
    print(f"RecoverIQ classifier    {accuracy:.1%}")
    print(f"absolute gain           {accuracy - baseline_acc:+.1%}")
    print(f"errors removed          {(1 - (1 - accuracy) / (1 - baseline_acc)):.1%} of baseline errors")

    print("\naccuracy by tier")
    tier = merged.assign(correct=correct).groupby("tier").agg(
        n=("correct", "size"), accuracy=("correct", "mean")
    )
    tier["share"] = tier["n"] / tier["n"].sum()
    print(tier.assign(
        accuracy=lambda t: (t.accuracy * 100).round(1),
        share=lambda t: (t.share * 100).round(1),
    ).to_string())

    print("\nper-cause recall")
    per = merged.assign(correct=correct).groupby("failure_cause").agg(
        n=("correct", "size"), recall=("correct", "mean")
    ).sort_values("n", ascending=False)
    print(per.assign(recall=lambda p: (p.recall * 100).round(1)).to_string())

    print("\ntop confusions")
    wrong = merged[~correct]
    if len(wrong):
        conf = wrong.groupby(["failure_cause", "predicted_cause"]).size()
        conf = conf.sort_values(ascending=False).head(8)
        for (actual, predicted), n in conf.items():
            print(f"  {actual:<22} -> {predicted:<22} {n:>5}")

    flagged = merged["needs_review"]
    if flagged.any():
        print(f"\nlow-confidence share    {flagged.mean():.1%}")
        print(f"accuracy when flagged   {correct[flagged].mean():.1%}")
        print(f"accuracy when confident {correct[~flagged].mean():.1%}")


if __name__ == "__main__":
    main()
