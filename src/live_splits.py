"""Live results by split: do the tooling gains hold on non-leaky issues, and at what precision?

Reads the per-instance tables written by `src.vote_tuning --families` (results/round2_<bench>.parquet for
CodeScout-4B, results/qwen4b_<bench>.parquet for base Qwen3-4B) and joins them with splits/labels_<bench>.jsonl.
Each configuration is (model, arm, runs N, checker); its per-instance value is already averaged over every
N-subset of the arm's samples (union vote), so no further averaging over samples happens here.

Splits: all (matches the overall tables), leaky, non-leaky, and non-leaky with gold (Open decision 1: drops the
issues with no gold function, which always score 0), plus the count buckets 1 / 2-3 / 4+.

Per config and split: function P / R / F1, the paired change vs the same model's 1-run raw baseline (bootstrap
CI by issue), and the leak gap (leaky minus non-leaky-with-gold, stratified bootstrap).

python -m src.live_splits      # -> results/live_splits.csv, results/live_splits.md
"""

import numpy as np
import pandas as pd

from .data import ROOT
from .labels import SPLITS
from .selection_replay import bootstrap_ci
from .split_cis import gap_ci

RESULTS = ROOT / "results"
BENCHES = ("verified", "pro")

# (label, model file prefix, arm, runs, checker)
CONFIGS = [
    ("CS-4B 1 run, raw", "round2", "baseline", 1, False),
    ("CS-4B 1 run + checker", "round2", "baseline", 1, True),
    ("CS-4B annotate, 1 run + checker", "round2", "annotate", 1, True),
    ("CS-4B best-of-3 union + checker", "round2", "baseline", 3, True),
    ("CS-4B annotate, best-of-3 + checker", "round2", "annotate", 3, True),
    ("CS-4B recall+annotate, best-of-3 + checker", "round2", "recall+annotate", 3, True),
    ("Qwen3-4B 1 run, raw", "qwen4b", "baseline", 1, False),
    ("Qwen3-4B 1 run + checker", "qwen4b", "baseline", 1, True),
    ("Qwen3-4B best-of-3 union + checker", "qwen4b", "baseline", 3, True),
]
REF = {"round2": "CS-4B 1 run, raw", "qwen4b": "Qwen3-4B 1 run, raw"}


def labels(bench: str) -> pd.DataFrame:
    lab = pd.read_json(SPLITS / f"labels_{bench}.jsonl", lines=True)
    return lab[["instance_id", "leaky", "count_bucket", "n_gold_functions"]]


def split_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    has = df.n_gold_functions > 0
    return {"all": pd.Series(True, index=df.index), "leaky": df.leaky, "non-leaky": ~df.leaky,
            "non-leaky (has gold)": ~df.leaky & has,
            "1 fn": df.count_bucket == "1", "2-3 fn": df.count_bucket == "2-3", "4+ fn": df.count_bucket == "4+"}


def wide(bench: str) -> pd.DataFrame:
    """One row per instance; columns (config label, metric)."""
    lab = labels(bench).set_index("instance_id")
    cols = {}
    for label, prefix, arm, n, checker in CONFIGS:
        t = pd.read_parquet(RESULTS / f"{prefix}_{bench}.parquet")
        t = t[(t.arm == arm) & (t.n == n) & (t.checker == checker)].set_index("instance_id")
        assert len(t) == len(lab), (label, bench, len(t))
        for m in ("function_p", "function_r", "function_f1"):
            cols[(label, m)] = t[m].reindex(lab.index)
    out = pd.DataFrame(cols)
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out, lab


def table(bench: str) -> pd.DataFrame:
    w, lab = wide(bench)
    masks = split_masks(lab)
    rng = np.random.default_rng(0)
    rows = []
    for label, prefix, *_ in CONFIGS:
        ref = REF[prefix]
        for split, m in masks.items():
            f1 = w[(label, "function_f1")][m]
            d = (f1 - w[(ref, "function_f1")][m]).to_numpy()
            lo, hi = bootstrap_ci(d) if label != ref else (np.nan, np.nan)
            rows.append({"bench": bench, "config": label, "split": split, "n": int(m.sum()),
                         "fn_p": 100 * w[(label, "function_p")][m].mean(),
                         "fn_r": 100 * w[(label, "function_r")][m].mean(),
                         "fn_f1": 100 * f1.mean(), "vs_raw": 100 * d.mean(), "lo": 100 * lo, "hi": 100 * hi})
        leaky = w[(label, "function_f1")][masks["leaky"]].to_numpy()
        non = w[(label, "function_f1")][masks["non-leaky (has gold)"]].to_numpy()
        g, glo, ghi = gap_ci(leaky, non, rng)
        rows.append({"bench": bench, "config": label, "split": "leak gap (leaky - non-leaky has gold)",
                     "n": len(leaky) + len(non), "fn_f1": g, "lo": glo, "hi": ghi})
    return pd.DataFrame(rows)


def pooled() -> pd.DataFrame:
    """Gain over the 1-run raw baseline, leaky vs non-leaky (has gold), Verified + Pro pooled by issue, and
    the difference of the two gains (stratified bootstrap)."""
    rng = np.random.default_rng(1)
    parts = [wide(b) for b in BENCHES]
    w = pd.concat([p[0] for p in parts])
    lab = pd.concat([p[1] for p in parts])
    masks = split_masks(lab)
    rows = []
    for label, prefix, *_ in CONFIGS:
        if label == REF[prefix]:
            continue
        d = w[(label, "function_f1")] - w[(REF[prefix], "function_f1")]
        a, b = d[masks["leaky"]].to_numpy(), d[masks["non-leaky (has gold)"]].to_numpy()
        g, lo, hi = gap_ci(a, b, rng)
        rows.append({"config": label, "gain_leaky": 100 * a.mean(), "gain_nonleaky": 100 * b.mean(),
                     "leaky_minus_nonleaky": g, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    t = pd.concat([table(b) for b in BENCHES])
    p = pooled()
    t.to_csv(RESULTS / "live_splits.csv", index=False)
    p.to_csv(RESULTS / "live_splits_pooled.csv", index=False)
    for b in BENCHES:
        print(f"\n===== {b}")
        print(t[t.bench == b].drop(columns="bench").round(2).to_string(index=False))
    print("\n===== pooled gain over 1-run raw: leaky vs non-leaky (has gold)")
    print(p.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
