"""Score a live run (CodeScout's harness output.jsonl from live/modal_app.py) and compare it, instance by
instance, with the released CodeScout-4B rollouts.

Our scoring re-derives entities from `raw_prediction` with `checker.to_prediction` and scores them against our
edited-only gold; the harness's own `entity_reward` is printed alongside as a cross-check.
Averages divide by the number of instances run (subset) or by the benchmark size (full runs: instances
with no output score 0, as in the paper).

python -m src.live_score data/live/codescout4b_verified_n10 verified [released_setup, default codescout_4b]
"""

import json
import sys
from pathlib import Path

import pandas as pd

from .checker import to_prediction
from .data import ROOT, load_benchmark
from .scoring import score_prediction
from .selection_replay import bootstrap_ci


def load_run(run_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(run_dir.rglob("output*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            tr = o.get("test_result") or {}
            raw = tr.get("raw_prediction") or ""
            rows.append({"instance_id": o["instance_id"], "locs": json.loads(raw) if raw else None,
                         "harness_f1": (tr.get("reward") or {}).get("entity_reward"),
                         "steps": tr.get("num_steps"), "calls": tr.get("num_tool_calls"),
                         "error": o.get("error"), "file": f.name})
    df = pd.DataFrame(rows)
    # Retried attempts can repeat an instance; keep the last.
    return df.drop_duplicates("instance_id", keep="last").set_index("instance_id")


def main():
    run_dir, bench = Path(sys.argv[1]), sys.argv[2]
    setup = sys.argv[3] if len(sys.argv) > 3 else "codescout_4b"
    b = load_benchmark(bench)
    run = load_run(run_dir)
    run = run[run.index.isin(b.index)]  # Pro: the harness has 266 instances, our benchmark 264 (docs/data_schema.md)
    rows = []
    for iid, r in run.iterrows():
        s = score_prediction(to_prediction(r.locs) if r.locs is not None else None, b.gold[iid])
        rows.append({"instance_id": iid, **s})
    live = pd.DataFrame(rows).set_index("instance_id").join(run[["harness_f1", "steps", "calls", "error"]])
    ref = pd.read_parquet(ROOT / "results" / "per_instance_scores.parquet")
    ref = ref[(ref.setup == setup) & (ref.benchmark == bench)].set_index("instance_id")

    ids = live.index
    print(f"{run_dir.name}: {len(live)} instances, {live.error.notna().sum()} errors, "
          f"{run.locs.isna().sum()} without localization_finish")
    print(f"  harness entity_reward vs our function F1: max abs diff "
          f"{(live.harness_f1.fillna(0) - live.function_f1).abs().max():.4f}")
    print(f"  steps mean {live.steps.mean():.1f} (max {live.steps.max()}), tool calls mean {live.calls.mean():.1f}")
    for lvl in ("file", "function"):
        a, r = live[f"{lvl}_f1"], ref.loc[ids, f"{lvl}_f1"]
        lo, hi = bootstrap_ci((a - r).to_numpy())
        print(f"  {lvl:8s} F1 on these {len(ids)}: live {100 * a.mean():.2f}  released {100 * r.mean():.2f}  "
              f"diff {100 * (a - r).mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")
    if len(ids) > 0.9 * len(b):
        print(f"  over all {len(b)} (missing = 0): function F1 {100 * live.function_f1.sum() / len(b):.2f} "
              f"(released {setup}: {100 * ref.function_f1.sum() / len(b):.2f})")


if __name__ == "__main__":
    main()
