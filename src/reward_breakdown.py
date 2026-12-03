"""Reward breakdown: where each gold function is lost, by split, for the released eval runs.

Each gold function reaches exactly one stage (furthest first):
  correct       in the stored prediction
  wrong_name    not in the stored prediction, but in the checker's canonical rewrite of it (right code, wrong
                path / class qualifier)
  def_seen      its `def` line appeared in tool output tied to the gold file, never submitted
  file_read     the gold file was read, the `def` line never shown
  file_seen     the gold path appeared (search hit, ls) but the file was never read
  missed_file   the gold path never appeared

Stages other than correct / wrong_name come from results/gold_stages.parquet (src.trajectories); the canonical
rewrite is the same `canon` replay as src.checker. Splits: leaky / non-leaky (issues with no gold function have
no rows here, so non-leaky is automatically "has gold") and gold-function count bucket.

Needs src.trajectories outputs and data/repos. Writes results/reward_breakdown.parquet (one row per gold
function) and results/reward_breakdown.csv (% of gold functions per setup x benchmark x split x stage).

python -m src.reward_breakdown
"""

import pandas as pd

from .checker import check_location, same_prediction, submitted_locations, to_prediction
from .data import ROOT, as_list, load_benchmark, load_rollouts

RESULTS = ROOT / "results"
STAGES = ("correct", "wrong_name", "def_seen", "file_read", "file_seen", "missed_file")
SETUPS = ("qwen3_4b_instruct", "codescout_4b", "codescout_14b", "claude_sonnet_4_5_with_reminder")


def canon_entities(bench: str, setup: str) -> dict[str, set[str]]:
    b = load_benchmark(bench)
    r = load_rollouts(setup, bench, columns=("instance_id", "chat_messages", "prediction"))
    r = r.drop_duplicates("instance_id").set_index("instance_id")
    out = {}
    for iid, row in r.iterrows():
        if iid not in b.index:
            continue
        inst, pred = b.loc[iid], row.prediction
        locs = submitted_locations(row.chat_messages)
        if pred is not None and locs and len(as_list(pred["files"])) and same_prediction(to_prediction(locs), pred):
            out[iid] = set(to_prediction([check_location(l, inst.repo, inst.base_commit)[0] for l in locs])["entities"])
    return out


def main():
    g = pd.read_parquet(RESULTS / "gold_stages.parquet")
    g = g[g.setup.isin(SETUPS)].copy()
    canon = {(b, s): canon_entities(b, s) for b in ("verified", "pro") for s in SETUPS}
    in_canon = [e in canon[(b, s)].get(i, set()) for b, s, i, e in zip(g.benchmark, g.setup, g.instance_id, g.entity)]
    g["stage"] = g.stage.where(g.stage != "submitted", "correct")
    g.loc[(g.stage != "correct") & pd.Series(in_canon, index=g.index), "stage"] = "wrong_name"
    g.to_parquet(RESULTS / "reward_breakdown.parquet", index=False)

    rows = []
    for split, mask in (("all", None), ("leaky", g.leaky), ("non-leaky", ~g.leaky),
                        ("1 fn", g.count_bucket == "1"), ("2-3 fn", g.count_bucket == "2-3"),
                        ("4+ fn", g.count_bucket == "4+")):
        sub = g if mask is None else g[mask]
        t = pd.crosstab([sub.setup, sub.benchmark], sub.stage, normalize="index").reindex(columns=STAGES, fill_value=0) * 100
        t["n_gold_fns"] = sub.groupby(["setup", "benchmark"]).size()
        rows.append(t.reset_index().assign(split=split))
    out = pd.concat(rows)[["setup", "benchmark", "split", "n_gold_fns", *STAGES]]
    out.to_csv(RESULTS / "reward_breakdown.csv", index=False)
    pd.set_option("display.width", 220)
    for b in ("verified", "pro"):
        print(f"\n===== {b}: % of gold functions by furthest stage")
        print(out[out.benchmark == b].drop(columns="benchmark").round(1).to_string(index=False))


if __name__ == "__main__":
    main()
