"""Best-of-N location voting: choose the vote threshold v on SWE-smith, freeze it, apply once to Verified/Pro.

Dev: CodeScout-4B training rollouts (SWE-smith), which come in groups of 8 rollouts per issue and training step.
Primary dev set = steps >= 150 (closest to the released checkpoint); all steps as a sensitivity check. For each
N in 2..5 and v in 1..N, F1 is averaged over every N-subset of a group's 8 rollouts, then over groups. No checker
(no SWE-smith repos), so dev is scored raw.

Rule (fixed before looking at test with it): for each N, v* = argmax mean dev function F1 (ties -> larger v).

Test: the 5 live baseline samples per benchmark (data/live/codescout4b_<bench>[_s2.._s5]); for each N, F1 is
averaged over every N-subset of the 5 samples. Compared, paired by instance, with the mean single-sample F1, raw
and with the offline checker.

python -m src.vote_tuning               # dev tuning + frozen test application
python -m src.vote_tuning --families [--prefix=qwen4b] [verified|pro]   # arms at 1-3 runs (union); default
                                        # prefix codescout4b = round 2 (baseline / annotate / recall+annotate)
"""

import sys
from itertools import combinations

import numpy as np
import pandas as pd

from .checker import submitted_locations, to_prediction
from .data import ROOT, TRAIN_ROLLOUTS, load_benchmark
from .live_components import load, score, vote
from .scoring import score_prediction
from .selection_replay import bootstrap_ci

NS = (2, 3, 4, 5)
LATE = 150


def f1(locs, gold) -> float:
    return score_prediction(to_prediction(locs) if locs is not None else None, gold)["function_f1"]


def dev_table() -> pd.DataFrame:
    pool = load_benchmark("swe_smith")
    tr = pd.read_parquet(TRAIN_ROLLOUTS / "CodeScout_4B" / "train-00000-of-00001.parquet",
                         columns=["instance_id", "step", "rollout_number", "chat_messages"])
    rows = []
    for (iid, step), g in tr.groupby(["instance_id", "step"]):
        if len(g) != 8:
            continue
        gold = pool.loc[iid].gold
        subs = [submitted_locations(m) for m in g.chat_messages]
        single = np.mean([f1(s, gold) for s in subs])
        for n in NS:
            combos = list(combinations(subs, n))
            for v in range(1, n + 1):
                rows.append({"instance_id": iid, "step": step, "n": n, "v": v, "single": single,
                             "vote": np.mean([f1(vote(list(c), v), gold) for c in combos])})
    return pd.DataFrame(rows)


def choose(dev: pd.DataFrame) -> dict[int, int]:
    t = dev.groupby(["n", "v"]).vote.mean().reset_index()
    return {n: int(g.sort_values(["vote", "v"], ascending=False).iloc[0].v) for n, g in t.groupby("n")}


def test_table(bench: str) -> pd.DataFrame:
    b = load_benchmark(bench)
    tag = f"codescout4b_{bench}"
    samples = [load(tag)] + [load(f"{tag}_s{k}") for k in (2, 3, 4, 5)]
    rows = []
    for iid, inst in b.iterrows():
        locs = [s.get(iid, {}).get("locs") for s in samples]
        for checker in (False, True):
            single = np.mean([score(l, inst, checker)["function_f1"] for l in locs])
            for n in NS:
                combos = list(combinations(locs, n))
                for v in range(1, n + 1):
                    rows.append({"instance_id": iid, "checker": checker, "n": n, "v": v, "single": single,
                                 "vote": np.mean([score(vote(list(c), v), inst, checker)["function_f1"]
                                                  for c in combos])})
    return pd.DataFrame(rows)


FAMILIES = {  # arm -> tags of its samples (sample 1 first)
    "baseline": ["", "_s2", "_s3", "_s4", "_s5"],
    "annotate": ["_annotate", "_annotate_s2", "_annotate_s3"],
    "recall+annotate": ["_recall", "_recall_s2", "_recall_s3"],
}
FROZEN = {1: 1, 2: 1, 3: 1}  # dev rule for N = 2, 3 (union); N = 1 is the single sample


def family_table(bench: str, prefix: str = "codescout4b", families: dict | None = None) -> pd.DataFrame:
    """Per instance, arm, N in 1..3 and checker: F1 averaged over every N-subset of the arm's samples (union vote).
    Arms whose runs are missing are skipped; N stops at the number of runs an arm has."""
    b = load_benchmark(bench)
    fams = {f: [load(f"{prefix}_{bench}{s}") for s in sfx] for f, sfx in (families or FAMILIES).items()}
    fams = {f: [x for x in s if len(x)] for f, s in fams.items()}
    fams = {f: s for f, s in fams.items() if s}
    rows = []
    for iid, inst in b.iterrows():
        for fam, samples in fams.items():
            locs = [s.get(iid, {}).get("locs") for s in samples]
            for checker in (False, True):
                for n in range(1, min(3, len(samples)) + 1):
                    vals = [score(vote(list(c), FROZEN[n]), inst, checker) for c in combinations(locs, n)]
                    rows.append({"instance_id": iid, "arm": fam, "checker": checker, "n": n,
                                 **{k: np.mean([v[k] for v in vals]) for k in
                                    ("function_p", "function_r", "function_f1")}})
    return pd.DataFrame(rows)


def family_summary(t: pd.DataFrame) -> pd.DataFrame:
    """Each arm at N runs vs the baseline at the same N (matched compute) and vs the baseline single run."""
    out = []
    for (checker, n), g in t.groupby(["checker", "n"]):
        p = g.pivot(index="instance_id", columns="arm", values="function_f1")
        base1 = t[(t.checker == checker) & (t.n == 1) & (t.arm == "baseline")].set_index("instance_id").function_f1
        for arm in p.columns:
            d_same = (p[arm] - p["baseline"]).to_numpy() if "baseline" in p else np.full(len(p), np.nan)
            d_one = (p[arm] - base1.reindex(p.index)).to_numpy()
            lo, hi = bootstrap_ci(d_same) if "baseline" in p else (np.nan, np.nan)
            lo1, hi1 = bootstrap_ci(d_one)
            a = g[g.arm == arm]
            out.append({"checker": checker, "runs": n, "arm": arm, "fn_p": 100 * a.function_p.mean(),
                        "fn_r": 100 * a.function_r.mean(), "fn_f1": 100 * p[arm].mean(),
                        "vs_base_same_N": 100 * d_same.mean(), "lo": 100 * lo, "hi": 100 * hi,
                        "vs_base_1run": 100 * d_one.mean(), "lo1": 100 * lo1, "hi1": 100 * hi1})
    return pd.DataFrame(out)


def summary(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = []
    for k, g in df.groupby(keys):
        d = (g.vote - g.single).to_numpy()
        lo, hi = bootstrap_ci(d)
        out.append(dict(zip(keys, k), single=100 * g.single.mean(), vote=100 * g.vote.mean(),
                        diff=100 * d.mean(), lo=100 * lo, hi=100 * hi, n_inst=len(g)))
    return pd.DataFrame(out)


def main():
    pd.set_option("display.width", 200)
    if "--families" in sys.argv:
        prefix = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--prefix=")), "codescout4b")
        benches = [a for a in sys.argv[1:] if not a.startswith("--")] or ["verified", "pro"]
        for bench in benches:
            t = family_table(bench, prefix)
            name = "round2" if prefix == "codescout4b" else prefix
            t.to_parquet(ROOT / "results" / f"{name}_{bench}.parquet", index=False)
            print(f"\n===== {bench}: arms at N runs (union vote), function F1 x100")
            print(family_summary(t).round(2).to_string(index=False))
        return
    dev = dev_table()
    dev.to_parquet(ROOT / "results" / "vote_dev.parquet", index=False)
    late = dev[dev.step >= LATE]
    # Dev rows are (issue, step) groups; average per issue first so issues seen at several steps count once.
    late_i = late.groupby(["instance_id", "n", "v"])[["single", "vote"]].mean().reset_index()
    all_i = dev.groupby(["instance_id", "n", "v"])[["single", "vote"]].mean().reset_index()
    rule = choose(late_i)
    print(f"dev (steps >= {LATE}): {late.drop_duplicates(['instance_id', 'step']).shape[0]} groups, "
          f"{late_i.instance_id.nunique()} issues")
    print(summary(late_i, ["n", "v"]).round(2).to_string(index=False))
    print(f"\ndev, all steps ({all_i.instance_id.nunique()} issues), chosen v would be {choose(all_i)}")
    print(summary(all_i, ["n", "v"]).round(2).to_string(index=False))
    print(f"\nFROZEN RULE (dev steps >= {LATE}): v* per N = {rule}")

    for bench in ("verified", "pro"):
        t = test_table(bench)
        t.to_parquet(ROOT / "results" / f"vote_test_{bench}.parquet", index=False)
        s = summary(t, ["checker", "n", "v"])
        s["chosen"] = [rule[n] == v for n, v in zip(s.n, s.v)]
        print(f"\n===== {bench}: best-of-N vs mean single sample (function F1 x100); chosen = dev rule")
        print(s[s.chosen].round(2).to_string(index=False))
        print(f"  all (n, v), for reference:")
        print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
