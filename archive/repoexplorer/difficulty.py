"""Per-instance difficulty scores for SWE-smith-py-code-search.

1. Empirical: mean reward from CodeScout rollouts, adjusted for training step.
2. Reliability: test-retest on 4B instances visited at multiple steps.
3. Proxy model: predict difficulty from rollout-free features, so all 39K instances get a score.

Output: data/difficulty.parquet
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 250)

df = pd.read_parquet(ROOT / "data/features.parquet")

# --- 1. empirical difficulty, step-adjusted ---
# early-step policies are weaker, so raw mean reward conflates instance difficulty with checkpoint strength
df["step_bin"] = df.step // 10
df["step_mean"] = df.groupby(["model", "step_bin"]).reward.transform("mean")
df["solved"] = df.reward == 3
emp = df.groupby(["model", "instance_id"]).agg(
    n=("reward", "size"), first_step=("step", "min"), mean_reward=("reward", "mean"),
    solve_rate=("solved", "mean"), adj_reward=("reward", lambda s: 0), ent_f1=("entity_f1", "mean"),
).reset_index()
emp["adj_reward"] = (df.reward - df.step_mean).groupby([df.model, df.instance_id]).mean().values

for model, e in emp.groupby("model"):
    print(f"\n#### {model}: {len(e)} instances")
    bucket = pd.cut(e.solve_rate, [-0.01, 0, 0.49, 0.99, 1.0], labels=["never perfect", "<50% perfect", "50-99% perfect", "always perfect"])
    print(pd.concat([bucket.value_counts(sort=False), bucket.value_counts(sort=False, normalize=True).round(3)], axis=1))

# --- 2. test-retest: same instance, different visits (4B only) ---
v = df[df.model == "4B"].groupby(["instance_id", "step"]).reward.mean().reset_index()
v["visit"] = v.groupby("instance_id").step.rank()
w = v.pivot(index="instance_id", columns="visit", values="reward").dropna(subset=[1.0, 2.0])
print(f"\n#### reliability: 4B instances visited twice (n={len(w)}), 8 samples per visit")
print("spearman(visit1 mean, visit2 mean) =", round(spearmanr(w[1.0], w[2.0]).statistic, 3))
# simulate a 4-sample estimate (what the 14B data gives you) by subsampling visit 1
rng = np.random.default_rng(0)
v4 = df[(df.model == "4B")].merge(w.reset_index()[["instance_id"]])
first = v4[v4.step == v4.groupby("instance_id").step.transform("min")]
sub4 = first.groupby("instance_id").reward.apply(lambda s: s.sample(4, random_state=0).mean())
print("spearman(4-sample visit1, visit2) =", round(spearmanr(sub4.loc[w.index], w[2.0]).statistic, 3))

# --- 3. proxy features for every instance ---
gold = pq.read_table(ROOT / "data/swesmith_codesearch/data/train-00000-of-00001.parquet",
                     columns=["instance_id", "file_changes", "problem_statement"]).to_pylist()
rows = []
for r in gold:
    files, ents, added = set(), set(), 0
    for fc in r["file_changes"]:
        files.add(fc["file"])
        ch = fc["changes"] or {}
        ents.update(ch.get("edited_entities") or [])
        added += len(ch.get("added_entities") or [])
        ents.update(ch.get("added_entities") or [])
    issue = r["problem_statement"]
    funcs = {e.split(":")[-1].split(".")[-1] for e in ents}
    iid = r["instance_id"]
    rows.append(dict(
        instance_id=iid, repo=iid.split(".")[0], bug_type=re.sub(r"__[a-z0-9]+$", "", iid.split(".")[-1]),
        n_gold_files=len(files), n_gold_ents=len(ents), n_added_ents=added,
        n_dirs=len({str(Path(f).parent) for f in files}),
        frac_funcs_named=np.mean([bool(re.search(rf"\b{re.escape(f)}\b", issue)) for f in funcs]) if funcs else 0.0,
        file_named=any(f in issue or Path(f).stem in issue for f in files),
        issue_len=len(issue), has_traceback="Traceback" in issue,
    ))
feat = pd.DataFrame(rows)
feat["bug_type"] = feat.bug_type.str.replace(r"^pr_\d+$", "pr", regex=True)
rare = feat.bug_type.map(feat.bug_type.value_counts()) < 50
feat.loc[rare, "bug_type"] = "other"
cat_cols = ["repo", "bug_type"]
for c in cat_cols:
    feat[c] = feat[c].astype("category")
X_cols = [c for c in feat.columns if c != "instance_id"]

train = feat.merge(emp[emp.model == "14B"][["instance_id", "adj_reward"]], on="instance_id")
model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, categorical_features="from_dtype", random_state=0)
# group folds by repo so the score reflects generalization to unseen repos too
pred = cross_val_predict(model, train[X_cols], train.adj_reward, cv=GroupKFold(5), groups=train.repo.astype(str))
print(f"\n#### proxy model (14B targets, n={len(train)}, repo-grouped 5-fold CV)")
print("R2 =", round(1 - ((train.adj_reward - pred) ** 2).sum() / ((train.adj_reward - train.adj_reward.mean()) ** 2).sum(), 3),
      "| spearman =", round(spearmanr(pred, train.adj_reward).statistic, 3))
no_repo = [c for c in X_cols if c != "repo"]
pred_nr = cross_val_predict(model, train[no_repo], train.adj_reward, cv=GroupKFold(5), groups=train.repo.astype(str))
print("without repo feature: spearman =", round(spearmanr(pred_nr, train.adj_reward).statistic, 3))

print("\n#### single-feature view (14B adj_reward, higher = easier)")
for c in ["n_gold_ents", "frac_funcs_named", "n_added_ents"]:
    b = train[c].clip(upper=4) if c != "frac_funcs_named" else pd.cut(train[c], [-0.01, 0, 0.5, 1.0])
    print(train.groupby(b, observed=True).adj_reward.agg(["size", "mean"]).round(3).T.to_string(), "\n")

model.fit(train[X_cols], train.adj_reward)
feat["pred_adj_reward"] = model.predict(feat[X_cols])
out = feat.merge(emp.pivot(index="instance_id", columns="model", values=["mean_reward", "solve_rate", "adj_reward", "n", "first_step"]).pipe(
    lambda p: p.set_axis([f"{a}_{b}" for a, b in p.columns], axis=1)).reset_index(), on="instance_id", how="left")
out["has_rollouts"] = out.n_14B.notna() | out.n_4B.notna()
out.to_parquet(ROOT / "data/difficulty.parquet")
print("wrote data/difficulty.parquet:", out.shape, "| with rollout-based scores:", int(out.has_rollouts.sum()))

z = df[df.model == "14B"].groupby("instance_id").agg(mx=("reward", "max"), bt=("bug_type", "first"))
print("\n#### 14B never-scored-anything instances by bug type:")
print(z[z.mx == 0].bt.value_counts(normalize=True).head(6).round(3).to_dict())
