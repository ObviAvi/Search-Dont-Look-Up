"""Aggregate analyses over data/features.parquet. Prints a text report."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)

df = pd.read_parquet(ROOT / "data/features.parquet")


def failure_mode(r):
    if r.finish == "text":
        return "a_finish_as_text"
    if r.finish == "none":
        return "b_no_finish"
    if r.n_pred_files == 0:
        return "c_empty_submission"
    if r.file_rec == 0 and not r.gold_file_seen:
        return "d_gold_file_never_surfaced"
    if r.file_rec == 0:
        return "e_gold_file_seen_not_picked"
    if r.file_rec < 1:
        return "f_partial_file_recall"
    if r.file_prec < 1:
        return "g_extra_files"
    if r.n_gold_ents and r.ent_rec == 0 and r.near_miss_ents:
        return "h_right_func_wrong_qualifier"
    if r.n_gold_ents and r.ent_rec == 0:
        return "i_right_file_wrong_func"
    if r.n_gold_ents and r.ent_rec < 1:
        return "j_partial_func_recall"
    if r.n_gold_ents and r.ent_prec < 1:
        return "k_extra_funcs"
    return "z_perfect_or_nonentity"


df["mode"] = df.apply(failure_mode, axis=1)
df["step_bin"] = pd.cut(df.step, [0, 25, 50, 100, 150, 200, 250, 300])

for model, g in df.groupby("model"):
    print(f"\n################ {model} ({len(g)} rollouts)")

    print("\n-- training curve --")
    print(g.groupby("step_bin", observed=True).agg(
        reward=("reward", "mean"), file_f1=("file_f1", "mean"), ent_f1=("entity_f1", "mean"),
        turns=("n_turns", "mean"), calls=("n_calls", "mean"), out_kchars=("out_chars", lambda s: s.mean() / 1000),
        no_finish=("finish", lambda s: (s != "tool").mean()), n_pred_files=("n_pred_files", "mean"),
        n_pred_ents=("n_pred_ents", "mean"), err_calls=("n_err_calls", "mean"), reason_chars=("reason_chars", "mean"),
    ).round(3))

    late = g[g.step > g.step.max() * 0.66]
    print(f"\n-- failure modes (last third of training, n={len(late)}) --")
    print(pd.concat([late["mode"].value_counts(normalize=True), late.groupby("mode").reward.mean()], axis=1).round(3))

    print("\n-- search vs selection (late) --")
    print("gold file surfaced in any output:", round(late.gold_file_seen.mean(), 3),
          "| all gold files surfaced:", round(late.all_gold_files_seen.mean(), 3),
          "| gold file explicitly read:", round(late.gold_file_read.mean(), 3))
    seen = late[late.gold_file_seen]
    print("P(file recall=1 | gold surfaced) =", round((seen.file_rec == 1).mean(), 3),
          "| P(gold read | surfaced) =", round(seen.gold_file_read.mean(), 3))
    print("P(file recall=1 | read) =", round((late[late.gold_file_read].file_rec == 1).mean(), 3),
          "| P(file recall=1 | surfaced but not read) =", round((seen[~seen.gold_file_read].file_rec == 1).mean(), 3))
    print("hallucinated pred file:", round(late.pred_hallucinated_file.mean(), 4), "| test file predicted:", round(late.pred_test_file.mean(), 4))

    print("\n-- difficulty: by #gold files / #gold entities (late) --")
    late = late.assign(gf=late.n_gold_files.clip(upper=4), ge=late.n_gold_ents.clip(upper=6))
    print(late.groupby("gf").agg(n=("reward", "size"), file_rec=("file_rec", "mean"), file_prec=("file_prec", "mean"),
                                 n_pred_files=("n_pred_files", "mean")).round(3))
    print(late.groupby("ge").agg(n=("reward", "size"), ent_rec=("ent_rec", "mean"), ent_prec=("ent_prec", "mean"),
                                 n_pred_ents=("n_pred_ents", "mean")).round(3))

    print("\n-- issue leakage: does issue text name the gold function? (late) --")
    print(late.groupby("issue_names_gold_func").agg(n=("reward", "size"), reward=("reward", "mean"),
                                                   ent_f1=("entity_f1", "mean"), calls=("n_calls", "mean")).round(3))

    print("\n-- by bug type (late, top 12) --")
    bt = late.groupby("bug_type").agg(n=("reward", "size"), reward=("reward", "mean"), file_f1=("file_f1", "mean"),
                                      ent_f1=("entity_f1", "mean"), gold_ents=("n_gold_ents", "mean"))
    print(bt.sort_values("n", ascending=False).head(12).round(3))

    print("\n-- GRPO signal: groups (instance, step) with zero reward variance --")
    grp = g.groupby(["instance_id", "step"]).reward.agg(["std", "mean", "size"])
    zero = grp["std"].fillna(0) < 1e-9
    print("groups:", len(grp), "| zero-variance:", round(zero.mean(), 3),
          "| of which all-perfect(3.0):", round((zero & (grp["mean"] == 3)).mean(), 3),
          "| all-zero:", round((zero & (grp["mean"] == 0)).mean(), 3))
    g2 = grp.reset_index()
    g2["step_bin"] = pd.cut(g2.step, [0, 50, 100, 150, 200, 250, 300])
    print(g2.assign(zero=g2["std"].fillna(0) < 1e-9).groupby("step_bin", observed=True).zero.mean().round(3).to_dict())

    print("\n-- tool usage share by step bin --")
    rows = []
    for b, gg in g.groupby("step_bin", observed=True):
        c = Counter()
        for p in gg.progs:
            c.update(json.loads(p))
        tot = sum(c.values())
        rows.append({"bin": str(b), **{k: round(v / tot, 3) for k, v in c.most_common(8)}})
    print(pd.DataFrame(rows).fillna(0).set_index("bin"))

    print("\n-- per-repo (late, worst 8 by reward, n>=40) --")
    rp = late.groupby("repo").agg(n=("reward", "size"), reward=("reward", "mean"), ent_f1=("entity_f1", "mean"))
    print(rp[rp.n >= 40].sort_values("reward").head(8).round(3))
