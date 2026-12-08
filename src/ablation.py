"""Final harness and one-component-removed ablations, per model and benchmark.

Full harness (fixed before this table, same on both benchmarks):
  CodeScout-4B: recall prompt + annotate, best-of-3 union (the SWE-smith rule), offline checker
  base Qwen3-4B: annotate, best-of-3 union, offline checker (the recall prompt was not run on the base model)
Each row removes one component; "baseline" rows remove everything. A row's score is averaged over every N-subset
of its arm's runs (N = 3 when voting, 1 without), per instance; deltas are paired by instance with bootstrap CIs.
Cost columns (tokens_k = prompt, compl_k = completion, turns, tool_calls) are means per instance summed over
the N runs used; the checker and voting run offline and add no model tokens.

python -m src.ablation [--fetch]
"""

import sys
from itertools import combinations

import numpy as np
import pandas as pd

from .data import ROOT, load_benchmark
from .live_components import fetch, load, score, vote
from .selection_replay import bootstrap_ci, labels_for

ARMS = {  # model -> arm -> tag suffixes of its runs
    "codescout4b": {"baseline": ["", "_s2", "_s3", "_s4", "_s5"], "annotate": ["_annotate", "_annotate_s2", "_annotate_s3"],
                    "recall": ["_recallonly", "_recallonly_s2", "_recallonly_s3"],
                    "recall+annotate": ["_recall", "_recall_s2", "_recall_s3"]},
    "qwen4b": {"baseline": ["", "_s2", "_s3"], "annotate": ["_annotate", "_annotate_s2", "_annotate_s3"]},
}
ROWS = {  # model -> [(row name, arm, runs, checker)]
    "codescout4b": [("full: recall + annotate, best-of-3, checker", "recall+annotate", 3, True),
                    ("- checker", "recall+annotate", 3, False),
                    ("- voting (1 run)", "recall+annotate", 1, True),
                    ("- recall prompt", "annotate", 3, True),
                    ("- annotate", "recall", 3, True),
                    ("baseline best-of-3 + checker", "baseline", 3, True),
                    ("baseline + checker", "baseline", 1, True),
                    ("baseline best-of-3 (union only)", "baseline", 3, False),
                    ("annotate only", "annotate", 1, False),
                    ("recall prompt only", "recall", 1, False),
                    ("baseline (nothing)", "baseline", 1, False)],
    "qwen4b": [("full: annotate, best-of-3, checker", "annotate", 3, True),
               ("- checker", "annotate", 3, False),
               ("- voting (1 run)", "annotate", 1, True),
               ("- annotate", "baseline", 3, True),
               ("baseline + checker", "baseline", 1, True),
               ("baseline best-of-3 (union only)", "baseline", 3, False),
               ("annotate only", "annotate", 1, False),
               ("baseline (nothing)", "baseline", 1, False)],
}


def per_instance(model: str, bench: str) -> pd.DataFrame:
    b = load_benchmark(bench)
    labels = labels_for(bench)
    runs = {arm: [load(f"{model}_{bench}{s}") for s in sfx] for arm, sfx in ARMS[model].items()}
    missing = [f"{model}_{bench}{s}" for arm, sfx in ARMS[model].items() for s, r in zip(sfx, runs[arm]) if not r]
    if missing:
        raise SystemExit(f"missing runs (fetch them first): {missing}")
    rows = []
    for name, arm, n, checker in ROWS[model]:
        samples = runs[arm]
        cost = {k: np.mean([np.nanmean([s[i][k] or np.nan for i in s if i in b.index]) for s in samples])
                for k in ("prompt_tokens", "completion_tokens", "steps", "calls")}
        for iid, inst in b.iterrows():
            locs = [s.get(iid, {}).get("locs") for s in samples]
            vals = [score(vote(list(c), 1), inst, checker) for c in combinations(locs, n)]
            rows.append({"row": name, "instance_id": iid, "leaky": bool(labels.leaky[iid]),
                         "count_bucket": labels.count_bucket[iid], "tokens": n * cost["prompt_tokens"],
                         "compl_tokens": n * cost["completion_tokens"], "turns": n * cost["steps"],
                         "tool_calls": n * cost["calls"],
                         **{k: np.mean([v[k] for v in vals]) for k in ("function_p", "function_r", "function_f1", "file_f1")}})
    return pd.DataFrame(rows)


def table(df: pd.DataFrame, model: str) -> pd.DataFrame:
    p = df.pivot(index="instance_id", columns="row", values="function_f1")
    full, base = ROWS[model][0][0], ROWS[model][-1][0]
    out = []
    for name, *_ in ROWS[model]:
        g = df[df.row == name]
        d_full, d_base = (p[name] - p[full]).to_numpy(), (p[name] - p[base]).to_numpy()
        (lf, hf), (lb, hb) = bootstrap_ci(d_full), bootstrap_ci(d_base)
        out.append({"row": name, "fn_p": 100 * g.function_p.mean(), "fn_r": 100 * g.function_r.mean(),
                    "fn_f1": 100 * g.function_f1.mean(), "vs_full": 100 * d_full.mean(), "full_lo": 100 * lf,
                    "full_hi": 100 * hf, "vs_baseline": 100 * d_base.mean(), "base_lo": 100 * lb, "base_hi": 100 * hb,
                    "file_f1": 100 * g.file_f1.mean(), "tokens_k": g.tokens.iloc[0] / 1000,
                    "compl_k": g.compl_tokens.iloc[0] / 1000, "turns": g.turns.iloc[0],
                    "tool_calls": g.tool_calls.iloc[0]})
    return pd.DataFrame(out)


def splits(df: pd.DataFrame, model: str) -> pd.DataFrame:
    full, base = ROWS[model][0][0], ROWS[model][-1][0]
    out = []
    for split, m in {"non-leaky": ~df.leaky, "leaky": df.leaky, "4+ fns": df.count_bucket == "4+"}.items():
        g = df[m]
        out.append({"split": split, "n": g.instance_id.nunique(),
                    "baseline": 100 * g[g.row == base].function_f1.mean(),
                    "full": 100 * g[g.row == full].function_f1.mean()})
    t = pd.DataFrame(out)
    t["gain"] = t.full - t.baseline
    return t


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 48)
    if "--fetch" in sys.argv:
        for model, arms in ARMS.items():
            for bench in ("verified", "pro"):
                for sfx in (s for v in arms.values() for s in v):
                    fetch(f"{model}_{bench}{sfx}")
    for model in ARMS:
        for bench in ("verified", "pro"):
            df = per_instance(model, bench)
            df.to_parquet(ROOT / "results" / f"ablation_{model}_{bench}.parquet", index=False)
            print(f"\n===== {model} / {bench}: function F1 x100 (deltas: paired bootstrap 95% CI)")
            print(table(df, model).round(2).to_string(index=False))
            print(splits(df, model).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
