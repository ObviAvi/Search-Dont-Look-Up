"""Re-score every released CodeScout eval setup on Verified and Pro.

Writes results/per_instance_scores.parquet (one row per setup x benchmark instance; instances
with no rollout are scored 0) and results/overall.csv, then checks against the published numbers.

python -m src.rescore
"""

import pandas as pd

from .data import ROOT, load_benchmark, load_rollouts, rollout_setups
from .scoring import ZERO, score_prediction

RESULTS = ROOT / "results"

# CodeScout paper Tables 3 (Verified) and 4 (Pro), OpenHands-Bash rows.
PAPER_METRICS = [f"{lvl}_{m}" for lvl in ("file", "module", "function") for m in ("f1", "p", "r")]
PAPER = {
    "verified": {
        "qwen3_1_7b":                         [2.40, 2.09, 3.60, 0.37, 0.32, 0.60, 0.34, 0.32, 0.50],
        "qwen3_4b_instruct":                  [49.73, 49.69, 53.34, 19.32, 19.86, 20.15, 13.27, 14.17, 13.74],
        "qwen3_14b":                          [43.13, 36.49, 71.20, 22.86, 20.40, 33.04, 16.08, 14.51, 23.58],
        "qwen3_32b":                          [62.91, 59.87, 73.63, 34.69, 33.85, 39.46, 23.99, 24.22, 26.86],
        "codescout_1_7b_rft":                 [46.60, 48.60, 45.82, 29.79, 31.60, 29.13, 23.04, 25.30, 22.32],
        "codescout_1_7b":                     [55.46, 58.40, 54.27, 36.45, 39.37, 35.46, 28.22, 31.77, 27.18],
        "codescout_4b":                       [68.52, 71.53, 67.74, 45.97, 49.70, 44.97, 36.78, 40.71, 35.72],
        "codescout_14b":                      [68.57, 71.00, 68.69, 50.88, 53.71, 50.88, 40.32, 43.74, 40.27],
        "gpt_5_without_reminder":             [3.20, 3.20, 3.20, 2.60, 2.60, 2.60, 2.60, 2.60, 2.60],
        "claude_sonnet_4_5_without_reminder": [0.80, 0.80, 0.80, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40],
        "gpt_5_with_reminder":                [78.18, 79.25, 80.80, 61.17, 62.23, 63.35, 54.79, 56.80, 56.53],
        "claude_sonnet_4_5_with_reminder":    [82.01, 84.50, 82.86, 67.19, 70.11, 67.47, 61.78, 65.42, 61.99],
    },
    "pro": {
        "qwen3_1_7b":                         [0.73, 0.72, 1.13, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        "qwen3_4b_instruct":                  [36.96, 44.42, 35.59, 11.78, 17.46, 10.19, 8.12, 12.16, 7.01],
        "qwen3_14b":                          [30.08, 28.48, 48.22, 11.87, 13.82, 14.21, 8.20, 9.97, 9.92],
        "qwen3_32b":                          [46.85, 49.65, 54.55, 21.94, 27.18, 22.62, 12.31, 17.82, 11.93],
        "codescout_1_7b_rft":                 [34.54, 47.74, 30.22, 22.43, 36.53, 18.59, 16.07, 29.04, 13.02],
        "codescout_1_7b":                     [40.96, 56.52, 35.91, 25.27, 40.66, 20.83, 18.24, 32.08, 14.72],
        "codescout_4b":                       [51.77, 68.98, 46.16, 36.97, 56.05, 31.13, 29.03, 48.65, 23.73],
        "codescout_14b":                      [53.63, 68.81, 48.81, 37.13, 53.80, 32.02, 28.74, 46.09, 23.76],
        "gpt_5_without_reminder":             [0.00] * 9,
        "claude_sonnet_4_5_without_reminder": [0.00] * 9,
        "gpt_5_with_reminder":                [61.18, 69.10, 62.06, 42.20, 52.86, 39.63, 35.86, 48.91, 32.65],
        "claude_sonnet_4_5_with_reminder":    [64.75, 75.39, 64.49, 48.54, 61.75, 45.39, 42.26, 58.14, 38.06],
    },
}


def score_setup(setup: str, benchmark: str, bench: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Returns per-instance scores over the benchmark plus the number of rollout ids not in the benchmark."""
    rollouts = load_rollouts(setup, benchmark).drop_duplicates("instance_id").set_index("instance_id")
    rows = []
    for iid, gold in bench.gold.items():
        missing = iid not in rollouts.index
        scores = ZERO if missing else score_prediction(rollouts.at[iid, "prediction"], gold)
        rows.append({"setup": setup, "benchmark": benchmark, "instance_id": iid, "missing": missing, **scores})
    extra = len(set(rollouts.index) - set(bench.index))
    return pd.DataFrame(rows), extra


def main():
    RESULTS.mkdir(exist_ok=True)
    per_instance, overall = [], []
    for benchmark in ("verified", "pro"):
        bench = load_benchmark(benchmark)
        for setup in rollout_setups():
            df, extra = score_setup(setup, benchmark, bench)
            per_instance.append(df)
            metrics = df.filter(regex="_(p|r|f1)$")
            row = {"setup": setup, "benchmark": benchmark, "n": len(df), "missing": int(df.missing.sum()), "extra": extra}
            row.update((100 * metrics.mean()).round(2).to_dict())
            # CodeScout's denominator also counts the rollout ids absent from the HF benchmark (scored 0)
            row.update({f"paper_{k}": v for k, v in (100 * metrics.sum() / (len(df) + extra)).round(2).items()})
            overall.append(row)

    pd.concat(per_instance).to_parquet(RESULTS / "per_instance_scores.parquet", index=False)
    overall = pd.DataFrame(overall)
    overall.to_csv(RESULTS / "overall.csv", index=False)

    cols = ["setup", "benchmark", "n", "missing", "extra", "file_f1", "module_f1", "function_p", "function_r", "function_f1"]
    print(overall[cols].to_string(index=False))

    indexed = overall.set_index(["setup", "benchmark"])
    checked, bad = 0, []
    for benchmark, setups in PAPER.items():
        for setup, values in setups.items():
            for metric, want in zip(PAPER_METRICS, values):
                got = indexed.at[(setup, benchmark), f"paper_{metric}"]
                checked += 1
                if abs(got - want) > 0.01:
                    bad.append(f"  {setup} {benchmark} {metric}: paper={want:.2f} ours={got:.2f}")
    print(f"\nCheck vs CodeScout Tables 3-4 (paper-compatible denominator): {checked - len(bad)}/{checked} match within 0.01")
    if bad:
        print("\n".join(bad))
        raise SystemExit("re-scored numbers do not match the paper")


if __name__ == "__main__":
    main()
