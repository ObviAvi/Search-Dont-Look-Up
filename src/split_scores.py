"""Score every released CodeScout setup on each label split, for Verified, Pro, and both pooled.

Needs results/per_instance_scores.parquet (src.rescore) and splits/labels_*.jsonl (src.labels).
Writes results/split_scores.csv in long format: benchmark, split, setup, n, then P/R/F1 x 100.

python -m src.split_scores
"""

import pandas as pd

from .data import ROOT
from .labels import SPLIT_FILTERS, SPLITS

RESULTS = ROOT / "results"
METRICS = [f"{lvl}_{m}" for lvl in ("file", "module", "function") for m in ("p", "r", "f1")]
BUCKETS = ("1", "2-3", "4+")


def load_scored() -> pd.DataFrame:
    scores = pd.read_parquet(RESULTS / "per_instance_scores.parquet")
    labels = pd.concat(
        pd.read_json(SPLITS / f"labels_{b}.jsonl", lines=True).assign(benchmark=b) for b in ("verified", "pro")
    )
    return scores.merge(labels, on=["benchmark", "instance_id"], validate="many_to_one")


def splits_of(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {"all": df, **{name: df[keep(df)] for name, keep in SPLIT_FILTERS.items()}}
    # leakage x location count, for the single-function leaky-minus-non-leaky gap
    for leaky in (True, False):
        for bucket in BUCKETS:
            out[f"{'leaky' if leaky else 'nonleaky'}_f{bucket}"] = df[(df.leaky == leaky) & (df.count_bucket == bucket)]
    return out


def score_splits(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for benchmark, df in pd.concat([scored, scored.assign(benchmark="pooled")]).groupby("benchmark", sort=False):
        for split, s in splits_of(df).items():
            agg = (100 * s.groupby("setup")[METRICS].mean()).round(2)
            agg.insert(0, "n", s.groupby("setup").size())
            rows.append(agg.reset_index().assign(benchmark=benchmark, split=split))
    return pd.concat(rows)[["benchmark", "split", "setup", "n", *METRICS]]


def main():
    out = score_splits(load_scored())
    out.to_csv(RESULTS / "split_scores.csv", index=False)

    show = ["all", "leaky", "nonleaky", "f1", "f2-3", "f4plus"]
    for benchmark in ("verified", "pro", "pooled"):
        b = out[out.benchmark == benchmark]
        n = b.groupby("split").n.first()
        print(f"\n== {benchmark}: function F1  (n: " + ", ".join(f"{s}={n[s]}" for s in show) + ")")
        table = b.pivot(index="setup", columns="split", values="function_f1")[show]
        table["leak_gap"] = table.leaky - table.nonleaky
        print(table.sort_values("all").round(1).to_string())


if __name__ == "__main__":
    main()
