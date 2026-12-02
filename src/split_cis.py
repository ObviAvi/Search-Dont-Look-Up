"""Bootstrap CIs for the Part A split gaps: leaky minus non-leaky, count buckets, and RL's effect on the gap.

  leak_gap     F1(leaky) - F1(non-leaky), one setup
  f1_vs_f2-3   F1(1 gold function) - F1(2-3); f1_vs_f4+ likewise
  rl_leak_gap  difference in differences: the RL model's per-issue gain over its base model
               (CodeScout-X minus Qwen3-X, paired by issue), leaky minus non-leaky. > 0 means RL gained
               more on leaky issues.

Gaps between groups use a stratified bootstrap: issues are resampled within each group, 2,000 times,
percentile 95% intervals. Two variants (Open decision 1): `all` keeps every benchmark issue, so it matches
the paper; `has_gold` drops issues with no gold function, which always score 0 and sit in the non-leaky
split. Pooled = Verified and Pro concatenated by issue.

Needs src.rescore and src.labels outputs. Writes results/split_cis.csv.

python -m src.split_cis
"""

import numpy as np
import pandas as pd

from .data import ROOT
from .labels import SPLITS

RESULTS = ROOT / "results"
B = 2000
SETUPS = ("qwen3_4b_instruct", "qwen3_14b", "codescout_1_7b", "codescout_4b", "codescout_14b",
          "gpt_5_with_reminder", "claude_sonnet_4_5_with_reminder")
RL_PAIRS = {"codescout_4b": "qwen3_4b_instruct", "codescout_14b": "qwen3_14b", "codescout_1_7b": "qwen3_1_7b"}


def gap_ci(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float]:
    """mean(a) - mean(b) with a stratified percentile bootstrap, x100."""
    ma = a[rng.integers(0, len(a), (B, len(a)))].mean(1)
    mb = b[rng.integers(0, len(b), (B, len(b)))].mean(1)
    lo, hi = np.percentile(ma - mb, [2.5, 97.5])
    return 100 * (a.mean() - b.mean()), 100 * lo, 100 * hi


def load() -> pd.DataFrame:
    scores = pd.read_parquet(RESULTS / "per_instance_scores.parquet")
    labels = pd.concat(pd.read_json(SPLITS / f"labels_{b}.jsonl", lines=True).assign(benchmark=b)
                       for b in ("verified", "pro"))
    wide = scores.pivot_table(index=["benchmark", "instance_id"], columns="setup", values="function_f1")
    return wide.reset_index().merge(labels, on=["benchmark", "instance_id"], validate="one_to_one")


def comparisons(df: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series, pd.Series]]:
    """name -> (values per issue by setup, mask a, mask b); the gap is mean over a minus mean over b."""
    out = {}
    for setup in SETUPS:
        out[(setup, "leak_gap")] = (df[setup], df.leaky, ~df.leaky)
        out[(setup, "f1_vs_f2-3")] = (df[setup], df.count_bucket == "1", df.count_bucket == "2-3")
        out[(setup, "f1_vs_f4+")] = (df[setup], df.count_bucket == "1", df.count_bucket == "4+")
    for rl, base in RL_PAIRS.items():
        out[(f"{rl} - {base}", "rl_leak_gap")] = (df[rl] - df[base], df.leaky, ~df.leaky)
    return out


def main():
    rng = np.random.default_rng(0)
    data = load()
    rows = []
    for bench in ("verified", "pro", "pooled"):
        d0 = data if bench == "pooled" else data[data.benchmark == bench]
        for variant, d in (("all", d0), ("has_gold", d0[d0.n_gold_functions > 0])):
            for (setup, comp), (vals, ma, mb) in comparisons(d).items():
                a, b = vals[ma].to_numpy(), vals[mb].to_numpy()
                gap, lo, hi = gap_ci(a, b, rng)
                rows.append({"benchmark": bench, "variant": variant, "setup": setup, "comparison": comp,
                             "n_a": len(a), "n_b": len(b), "f1_a": 100 * a.mean(), "f1_b": 100 * b.mean(),
                             "gap": gap, "ci_lo": lo, "ci_hi": hi, "excludes_0": lo > 0 or hi < 0})
    out = pd.DataFrame(rows)
    out.round(2).to_csv(RESULTS / "split_cis.csv", index=False)

    fmt = lambda r: f"{r.gap:+5.1f} [{r.ci_lo:+5.1f}, {r.ci_hi:+5.1f}]"  # noqa: E731
    out["cell"] = out.apply(fmt, axis=1)
    for comp in ("leak_gap", "rl_leak_gap", "f1_vs_f2-3", "f1_vs_f4+"):
        c = out[out.comparison == comp]
        print(f"\n== {comp}: gap x100 [95% CI]")
        print(c.pivot_table(index="setup", columns=["benchmark", "variant"], values="cell", aggfunc="first")
              [["verified", "pro", "pooled"]].to_string())


if __name__ == "__main__":
    main()
