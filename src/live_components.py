"""Phase 6 live components vs the live baseline, per benchmark.

Arms (tags in the `cs593-runs` Modal volume, written by live/modal_app.py QUEUE):
  baseline  codescout4b_<bench>            (also best-of-N sample 1)
  retry     codescout4b_<bench>_retry      checker feedback + one resubmission
  annotate  codescout4b_<bench>_annotate   search hits labeled with the enclosing entity
  outline   codescout4b_<bench>_outline    >300-line .py reads replaced by an outline
  best-of-5 codescout4b_<bench>[_s2.._s5]  5 baseline samples; keep locations submitted in >= v samples
            (v = 3, majority, fixed in advance; other v reported as sensitivity)

Every arm is scored raw and with the offline checker (canon_drop, needs data/repos), paired against the baseline
by instance (missing instance = 0, averages over the benchmark), with a bootstrap CI on the function F1 change.

python -m src.live_components [--fetch] [verified|pro]
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from .checker import check_location, to_prediction
from .data import ROOT, load_benchmark
from .scoring import score_prediction
from .selection_replay import bootstrap_ci, labels_for

LIVE = ROOT / "data" / "live"
ARMS = ("retry", "annotate", "outline")
VOTES = (1, 2, 3, 4, 5)
MAJORITY = 3


def fetch(tag: str):
    """Download every output.jsonl under the tag (directory downloads fail on large log trees)."""
    def ls(p):
        r = subprocess.run(["modal", "volume", "ls", "--json", "cs593-runs", p], capture_output=True, text=True)
        return json.loads(r.stdout) if r.returncode == 0 else []

    def walk(p):
        for f in ls(p):
            if f["Type"] == "dir" and not f["Filename"].endswith("/logs"):
                walk(f["Filename"])
            elif f["Filename"].endswith("/output.jsonl"):
                dest = LIVE / f["Filename"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["modal", "volume", "get", "--force", "cs593-runs", f["Filename"], str(dest)],
                               capture_output=True)
    walk(tag)


def load(tag: str) -> dict[str, dict]:
    """instance_id -> {locs, steps, calls, prompt_tokens, completion_tokens} (last record wins)."""
    out = {}
    for f in sorted((LIVE / tag).rglob("output.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            tr = o.get("test_result") or {}
            raw = tr.get("raw_prediction") or ""
            usage = ((o.get("metrics") or {}).get("accumulated_token_usage") or {})
            out[o["instance_id"]] = {"locs": json.loads(raw) if raw else None, "steps": tr.get("num_steps"),
                                     "calls": tr.get("num_tool_calls"),
                                     "prompt_tokens": usage.get("prompt_tokens"),
                                     "completion_tokens": usage.get("completion_tokens")}
    return out


def score(locs, inst, checker: bool) -> dict:
    if locs is None:
        return score_prediction(None, inst.gold)
    if checker:
        locs = [d for d in (check_location(l, inst.repo, inst.base_commit)[1] for l in locs) if d]
    return score_prediction(to_prediction(locs), inst.gold)


def vote(samples: list[list[dict] | None], v: int) -> list[dict] | None:
    """Locations (normalized file/class/function) submitted in at least v samples."""
    subs = [s for s in samples if s is not None]
    if not subs:
        return None
    count = Counter()
    for s in subs:
        keys = {(l.get("file") or "", l.get("class_name") or "", l.get("function_name") or "") for l in s}
        count.update(keys)
    return [{"file": f, "class_name": c, "function_name": fn} for (f, c, fn), k in count.items() if k >= v]


def arm_rows(bench: str) -> pd.DataFrame:
    b = load_benchmark(bench)
    labels = labels_for(bench)
    base_tag = f"codescout4b_{bench}"
    runs = {"baseline": load(base_tag)}
    runs |= {a: load(f"{base_tag}_{a}") for a in ARMS}
    # Extra baseline samples, also scored alone: their change vs sample 1 is pure run-to-run noise.
    runs |= {f"sample{k}": load(f"{base_tag}_s{k}") for k in (2, 3, 4, 5)}
    samples = [runs["baseline"]] + [runs[f"sample{k}"] for k in (2, 3, 4, 5)]
    have_bon = all(len(s) for s in samples)
    rows = []
    for iid, inst in b.iterrows():
        arms = {name: (r.get(iid) or {}).get("locs") for name, r in runs.items() if r}
        if have_bon:
            for v in VOTES:
                arms[f"best5_v{v}"] = vote([s.get(iid, {}).get("locs") for s in samples], v)
        for name, locs in arms.items():
            meta = runs.get(name, {}).get(iid, {}) if name in runs else {}
            for checker in (False, True):
                s = score(locs, inst, checker)
                rows.append({"instance_id": iid, "arm": name, "checker": checker,
                             "leaky": bool(labels.leaky[iid]), "count_bucket": labels.count_bucket[iid],
                             "ran": name.startswith("best5") or iid in runs.get(name, {}),
                             "submitted": locs is not None, **{k: s[k] for k in
                             ("file_f1", "function_p", "function_r", "function_f1")},
                             **{k: meta.get(k) for k in ("steps", "calls", "prompt_tokens", "completion_tokens")}})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    splits = {"all": df, "non-leaky": df[~df.leaky], "leaky": df[df.leaky],
              **{f"{c} fns": df[df.count_bucket == c] for c in ("1", "2-3", "4+")}}
    for split, d in splits.items():
        for checker in (False, True):
            dc = d[d.checker == checker].set_index("instance_id")
            base = dc[dc.arm == "baseline"]
            for arm in dc.arm.unique():
                a = dc[dc.arm == arm]
                diff = (a.function_f1 - base.function_f1.reindex(a.index)).to_numpy()
                lo, hi = bootstrap_ci(diff) if arm != "baseline" else (0.0, 0.0)
                out.append({"split": split, "checker": checker, "arm": arm, "n": len(a), "ran": int(a.ran.sum()),
                            "no_submit": int((~a.submitted).sum()), "fn_p": 100 * a.function_p.mean(),
                            "fn_r": 100 * a.function_r.mean(), "fn_f1": 100 * a.function_f1.mean(),
                            "d_fn_f1": 100 * diff.mean(), "ci_lo": 100 * lo, "ci_hi": 100 * hi,
                            "file_f1": 100 * a.file_f1.mean(), "steps": a.steps.mean(),
                            "prompt_tok": a.prompt_tokens.mean(), "compl_tok": a.completion_tokens.mean()})
    return pd.DataFrame(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    benches = args or ["verified", "pro"]
    if "--fetch" in sys.argv:
        for bench in benches:
            base = f"codescout4b_{bench}"
            for tag in [base] + [f"{base}_{a}" for a in ARMS] + [f"{base}_s{k}" for k in (2, 3, 4, 5)]:
                fetch(tag)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for bench in benches:
        df = arm_rows(bench)
        df.to_parquet(ROOT / "results" / f"live_components_{bench}.parquet", index=False)
        t = summarize(df)
        print(f"\n===== {bench}: function F1 x100, paired vs baseline (best-of-5 majority = best5_v{MAJORITY})")
        print(t[t.split == "all"].round(2).to_string(index=False))
        print(f"\n===== {bench}: by split, with checker")
        print(t[(t.split != "all") & t.checker].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
