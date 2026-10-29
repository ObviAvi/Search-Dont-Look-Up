"""Leak and location-count labels.

An issue is leaky if any unqualified gold function name longer than 3 chars appears as a whole
word in the issue text. Location count is the number of gold functions (edited_entities).

python -m src.labels   # writes splits/ and prints the proposal sanity checks
"""

import json
import re

import pandas as pd

from .data import ROOT, TRAIN_ROLLOUTS, load_benchmark

SPLITS = ROOT / "splits"
MIN_NAME_LEN = 4


def unqualified(entity: str) -> str:
    """'pkg/mod.py:Class.method' -> 'method'"""
    return entity.split(":", 1)[-1].rsplit(".", 1)[-1]


def leaked_names(text: str, entities) -> list[str]:
    names = sorted({unqualified(e) for e in entities if len(unqualified(e)) >= MIN_NAME_LEN})
    return [n for n in names if re.search(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])", text)]


def count_bucket(n: int) -> str:
    if n == 0:
        return "0"
    if n == 1:
        return "1"
    return "2-3" if n <= 3 else "4+"


def label(bench: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for iid, text, gold in zip(bench.instance_id, bench.problem_statement, bench.gold):
        leaked = leaked_names(text, gold.entities)
        rows.append({
            "instance_id": iid,
            "leaky": bool(leaked),
            "leaked_names": leaked,
            "n_gold_files": len(gold.files),
            "n_gold_modules": len(gold.modules),
            "n_gold_functions": len(gold.entities),
            "count_bucket": count_bucket(len(gold.entities)),
        })
    return pd.DataFrame(rows)


SPLIT_FILTERS = {
    "leaky": lambda df: df.leaky,
    "nonleaky": lambda df: ~df.leaky,
    "f1": lambda df: df.count_bucket == "1",
    "f2-3": lambda df: df.count_bucket == "2-3",
    "f4plus": lambda df: df.count_bucket == "4+",
    "multi": lambda df: df.n_gold_functions >= 2,
}


def write_labels(df: pd.DataFrame, name: str):
    with open(SPLITS / f"labels_{name}.jsonl", "w", encoding="utf-8") as f:
        for rec in df.to_dict("records"):
            f.write(json.dumps(rec) + "\n")


def summarize(name: str, df: pd.DataFrame):
    n = len(df)
    print(f"\n{name}: n={n}  leaky={df.leaky.sum()} ({100 * df.leaky.mean():.1f}%)  nonleaky={(~df.leaky).sum()}"
          f"  multi(>=2 fn)={(df.n_gold_functions >= 2).sum()} ({100 * (df.n_gold_functions >= 2).mean():.1f}%)")
    print("  count buckets:", df.count_bucket.value_counts().reindex(["0", "1", "2-3", "4+"], fill_value=0).to_dict())
    dunder_only = df.leaked_names.map(lambda ns: bool(ns) and all(n.startswith("__") for n in ns))
    print(f"  leaky only via dunder names: {dunder_only.sum()}")


def context(text: str, name: str, width: int = 100) -> str:
    m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
    return text[max(0, m.start() - width): m.end() + width]


def write_audit_sample(benches: dict[str, tuple[pd.DataFrame, pd.DataFrame]], per_side: int = 25, seed: int = 0):
    """25 leaky + 25 non-leaky per benchmark, for hand-checking the leak rule."""
    lines = ["# Leak-label audit sample", "", "Mark each item: [x] label correct, or write the reason it is wrong.", ""]
    for name, (bench, df) in benches.items():
        for leaky in (True, False):
            sample = df[(df.leaky == leaky) & (df.n_gold_functions > 0)].sample(per_side, random_state=seed)
            lines += [f"## {name}: {'leaky' if leaky else 'non-leaky'}", ""]
            for rec in sample.itertuples():
                text = bench.at[rec.instance_id, "problem_statement"]
                gold = sorted(bench.at[rec.instance_id, "gold"].entities)
                lines += [f"### [ ] {rec.instance_id}", "", f"gold: `{', '.join(gold)}`", ""]
                if leaky:
                    for n in rec.leaked_names:
                        lines += [f"matched `{n}`:", "", "```", context(text, n), "```", ""]
                else:
                    lines += ["```", text[:800], "```", ""]
    (ROOT / "results" / "leak_audit_sample.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    SPLITS.mkdir(exist_ok=True)
    benches = {}
    for name in ("verified", "pro"):
        bench = load_benchmark(name)
        df = label(bench)
        benches[name] = (bench, df)
        write_labels(df, name)
        for split, keep in SPLIT_FILTERS.items():
            (SPLITS / f"{name}_{split}.txt").write_text("\n".join(df[keep(df)].instance_id) + "\n")
        summarize(name, df)
    write_audit_sample(benches)

    smith = label(load_benchmark("swe_smith"))
    write_labels(smith, "swe_smith")
    summarize("swe_smith (full pool)", smith)
    used = pd.read_parquet(TRAIN_ROLLOUTS / "CodeScout_4B" / "train-00000-of-00001.parquet", columns=["instance_id"])
    summarize("swe_smith (1,640 used by CodeScout-4B)", smith[smith.instance_id.isin(set(used.instance_id))])


if __name__ == "__main__":
    main()
