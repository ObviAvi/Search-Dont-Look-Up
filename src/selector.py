"""Learned selector: score each function an agent saw but didn't submit, add the top ones, re-score.

Rows are the "fresh" candidates from `selection_replay.extract_candidates()` (def line seen in tool output,
not the same file + bare name as a submitted location). Features come only from the trajectory, the
submitted locations and the issue text. Label: the candidate's entity is in the issue's edited gold.

Split:
  train/dev  CodeScout-4B training rollouts on SWE-smith (15,805 rollouts, 1,640 issues, 131 repos).
             Model choice, threshold t and cap K are picked on out-of-fold predictions, folds grouped by repo.
  test       released eval rollouts on Verified and Pro (12 + 3 repos, none shared with SWE-smith),
             frozen model, run once, with and without the checker. CodeScout-4B is the main result;
             the other setups are a transfer check.

Decision rule: add the top K candidates whose probability is >= t.

Feature tables are cached in data/selector/ (delete to rebuild). Writes results/selector_dev_grid.csv and
results/selector_eval_scores.parquet.

python -m src.selector
"""

import json
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .checker import SETUPS, check_location, same_prediction, submitted_locations, to_prediction
from .data import ROOT, TRAIN_ROLLOUTS, as_list, load_benchmark, load_rollouts
from .scoring import score_prediction
from .selection_replay import (SEARCH, _loc_key, _same_file, bootstrap_ci, extract_candidates, issue_words,
                               labels_for, name_words, terminal_calls)
from .trajectories import read_files

CACHE = ROOT / "data" / "selector"
RESULTS = ROOT / "results"
TOK = re.compile(r"[A-Za-z_]\w*")
TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_tests?\.py$")
THRESHOLDS = np.round(np.arange(0.05, 0.85, 0.05), 2)
CAPS = (1, 2, 3)

FEATURES = [
    # search evidence
    "n_seen", "seen_rel", "first_seen", "last_seen", "seen_in_search", "def_hit_named", "search_hit",
    "name_in_outputs", "name_in_cmds", "file_read",
    # relation to the submission
    "same_file_sub", "same_class_sub", "ln_dist",
    # relation to the issue
    "name_in_issue", "name_words", "name_words_in_issue", "class_in_issue", "file_in_issue",
    # candidate
    "is_test", "private", "dunder", "cls_unknown", "is_method", "name_len", "path_depth", "cands_in_file",
    # episode
    "n_cands", "n_fresh", "n_sub", "n_sub_files", "n_calls",
]


# ---------------------------------------------------------------- features


def episode_features(calls: list[dict], locs: list[dict], issue: str) -> list[tuple[dict, dict]]:
    """(location, features) for each fresh candidate of one episode. Gold-free."""
    cands = extract_candidates(calls)
    sub_keys = [_loc_key(l) for l in locs]

    def submitted(c):
        return any(_same_file(c.file, f) and c.name == fn for f, _, fn in sub_keys)

    fresh = [c for c in cands.values() if not submitted(c)]
    if not fresh:
        return []
    sub_classes = {(c.file, cls) for c in cands.values() for f, cls, _ in sub_keys if cls and _same_file(c.file, f)}
    sub_lns = defaultdict(list)
    for c in cands.values():
        if c.ln is not None and submitted(c):
            sub_lns[c.file].append(c.ln)
    out_toks = [set(TOK.findall(x["out"])) for x in calls]
    cmd_toks = [set(TOK.findall(x["cmd"])) for x in calls]
    is_search = [bool(SEARCH.search(x["cmd"])) for x in calls]
    reads = [read_files(x["cmd"]) for x in calls]
    issue_toks = set(TOK.findall(issue))
    iwords = issue_words(issue)
    per_file = Counter(c.file for c in cands.values())
    n, max_seen = len(calls), max(len(c.calls) for c in fresh)
    sub_files = {f for f, _, _ in sub_keys}

    rows = []
    for c in fresh:
        nw = name_words(c.name)
        stem = c.file.rsplit("/", 1)[-1].removesuffix(".py")
        d = sub_lns.get(c.file)
        dunder = c.name.startswith("__") and c.name.endswith("__")
        rows.append((c.location(), {
            "n_seen": len(c.calls), "seen_rel": len(c.calls) / max_seen,
            "first_seen": min(c.calls) / n, "last_seen": max(c.calls) / n,
            "seen_in_search": sum(is_search[i] for i in c.calls),
            "def_hit_named": c.def_hit_named, "search_hit": c.search_hit,
            "name_in_outputs": sum(c.name in t for t in out_toks),
            "name_in_cmds": sum(c.name in t for t in cmd_toks),
            "file_read": sum(any(_same_file(c.file, r) for r in rs) for rs in reads),
            "same_file_sub": any(_same_file(c.file, f) for f in sub_files),
            "same_class_sub": bool(c.cls) and (c.file, c.cls) in sub_classes,
            "ln_dist": min(abs(c.ln - x) for x in d) if d and c.ln is not None else np.nan,
            "name_in_issue": c.name in issue_toks,
            "name_words": len(nw), "name_words_in_issue": len(nw & iwords),
            "class_in_issue": bool(c.cls) and c.cls in issue_toks,
            "file_in_issue": stem in issue_toks or c.file in issue,
            "is_test": bool(TEST_PATH.search(c.file)),
            "private": c.name.startswith("_") and not dunder, "dunder": dunder,
            "cls_unknown": c.cls == "?", "is_method": bool(c.cls),
            "name_len": len(c.name), "path_depth": c.file.count("/"), "cands_in_file": per_file[c.file],
            "n_cands": len(cands), "n_fresh": len(fresh), "n_sub": len(locs),
            "n_sub_files": len(sub_files), "n_calls": n,
        }))
    return rows


def entity(loc: dict | None) -> str | None:
    ents = to_prediction([loc])["entities"] if loc else []
    return ents[0] if ents else None


# ---------------------------------------------------------------- tables


def build_dev() -> tuple[pd.DataFrame, pd.DataFrame]:
    pool = load_benchmark("swe_smith")
    labels = labels_for("swe_smith")
    tr = pd.read_parquet(TRAIN_ROLLOUTS / "CodeScout_4B" / "train-00000-of-00001.parquet")
    eps, rows = [], []
    for e, r in enumerate(tr.itertuples()):
        inst = pool.loc[r.instance_id]
        locs = submitted_locations(r.chat_messages)
        eps.append({"ep": e, "instance_id": r.instance_id, "repo": inst.repo, "step": r.step,
                    "leaky": bool(labels.leaky[r.instance_id]), "count_bucket": labels.count_bucket[r.instance_id],
                    "locs": json.dumps(locs)})
        if locs is None:
            continue
        for loc, f in episode_features(terminal_calls(r.chat_messages), locs, inst.problem_statement):
            rows.append({"ep": e, "loc": json.dumps(loc), "label": entity(loc) in inst.gold.entities, **f})
    return pd.DataFrame(eps), pd.DataFrame(rows)


def build_eval() -> tuple[pd.DataFrame, pd.DataFrame]:
    eps, rows, e = [], [], 0
    for bench in ("verified", "pro"):
        b = load_benchmark(bench)
        labels = labels_for(bench)
        for setup in SETUPS:
            ro = load_rollouts(setup, bench, columns=("instance_id", "chat_messages", "prediction"))
            ro = ro.drop_duplicates("instance_id").set_index("instance_id")
            for iid, inst in b.iterrows():
                row = ro.loc[iid] if iid in ro.index else None
                pred = row.prediction if row is not None else None
                locs = submitted_locations(row.chat_messages) if row is not None else None
                # Same guard as src.checker / src.selection_replay: only episodes whose call rebuilds the stored prediction.
                if not (pred is not None and locs and len(as_list(pred["files"]))
                        and same_prediction(to_prediction(locs), pred)):
                    locs = None

                def canon(loc, inst=inst):
                    return check_location(loc, inst.repo, inst.base_commit)[1]

                eps.append({"ep": e, "setup": setup, "benchmark": bench, "instance_id": iid, "repo": inst.repo,
                            "leaky": bool(labels.leaky[iid]), "count_bucket": labels.count_bucket[iid],
                            "locs": json.dumps(locs),
                            "locs_checker": json.dumps(None if locs is None else [d for d in map(canon, locs) if d])})
                if locs is not None:
                    for loc, f in episode_features(terminal_calls(row.chat_messages), locs, inst.problem_statement):
                        cl = canon(loc)
                        rows.append({"ep": e, "loc": json.dumps(loc), "loc_checker": json.dumps(cl),
                                     "label": entity(loc) in inst.gold.entities,
                                     "label_checker": entity(cl) in inst.gold.entities, **f})
                e += 1
    return pd.DataFrame(eps), pd.DataFrame(rows)


def cached(name: str, build):
    CACHE.mkdir(parents=True, exist_ok=True)
    ep_path, c_path = CACHE / f"{name}_episodes.parquet", CACHE / f"{name}_candidates.parquet"
    if not (ep_path.exists() and c_path.exists()):
        eps, cands = build()
        eps.to_parquet(ep_path, index=False)
        cands.to_parquet(c_path, index=False)
    return pd.read_parquet(ep_path), pd.read_parquet(c_path)


# ---------------------------------------------------------------- models and selection


def models() -> dict:
    return {
        "logreg": make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), LogisticRegression(max_iter=3000)),
        "gbt": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
    }


def X(cands: pd.DataFrame) -> np.ndarray:
    return cands[FEATURES].astype(float).to_numpy()


def oof_predict(model, cands: pd.DataFrame, groups: np.ndarray) -> np.ndarray:
    p = np.zeros(len(cands))
    for tr, te in GroupKFold(5).split(cands, groups=groups):
        p[te] = model.fit(X(cands.iloc[tr]), cands.label.iloc[tr]).predict_proba(X(cands.iloc[te]))[:, 1]
    return p


def ranking(cands: pd.DataFrame, p: np.ndarray, label: str = "label") -> dict:
    """Pooled AUCs, and per episode: share of on-list gold ranked in the top 1 / 5."""
    c = cands.assign(p=p)
    c["rank"] = c.groupby("ep").p.rank(ascending=False, method="first")
    g = c[c[label]]
    return {"roc_auc": roc_auc_score(c[label], p), "pr_auc": average_precision_score(c[label], p),
            "base_rate": c[label].mean(), "gold_top1": (g["rank"] <= 1).mean(), "gold_top5": (g["rank"] <= 5).mean()}


def base_scores(eps: pd.DataFrame, gold: dict, variant: str = "raw") -> dict:
    """ep -> (base locations or None, base score)."""
    col = "locs" if variant == "raw" else "locs_checker"
    out = {}
    for ep, iid, locs in zip(eps.ep, eps.instance_id, eps[col]):
        base = json.loads(locs)
        out[ep] = base, score_prediction(to_prediction(base) if base is not None else None, gold[iid])
    return out


def apply(eps: pd.DataFrame, base: dict, cands: pd.DataFrame, p: np.ndarray, gold: dict, t: float, k: int,
          variant: str = "raw") -> pd.DataFrame:
    """Per-episode function metrics before and after adding the top k candidates with p >= t."""
    loc_col = "loc" if variant == "raw" else "loc_checker"
    picks = defaultdict(list)
    sel = cands.assign(p=p)
    sel = sel[sel.p >= t].sort_values("p", ascending=False).groupby("ep").head(k)
    for ep, loc in zip(sel.ep, sel[loc_col]):
        if (loc := json.loads(loc)) is not None:
            picks[ep].append(loc)
    out = []
    for ep, iid in zip(eps.ep, eps.instance_id):
        locs, b = base[ep]
        a, added = b, set()
        if locs is not None and picks[ep]:
            pred = to_prediction(locs + picks[ep])
            a = score_prediction(pred, gold[iid])
            added = set(pred["entities"]) - set(to_prediction(locs)["entities"])
        out.append({"ep": ep, "base_f1": b["function_f1"], "sel_f1": a["function_f1"],
                    "base_p": b["function_p"], "sel_p": a["function_p"], "base_r": b["function_r"],
                    "sel_r": a["function_r"], "n_added": len(added), "n_added_gold": len(added & gold[iid].entities)})
    return eps.merge(pd.DataFrame(out), on="ep")


def delta(s: pd.DataFrame, unit: list[str]) -> dict:
    per = s.groupby(unit)[["base_f1", "sel_f1", "base_p", "sel_p", "n_added", "n_added_gold"]].mean()
    d = (per.sel_f1 - per.base_f1).to_numpy()
    lo, hi = bootstrap_ci(d)
    return {"n": len(per), "base_f1": 100 * per.base_f1.mean(), "sel_f1": 100 * per.sel_f1.mean(),
            "d_f1": 100 * d.mean(), "ci_lo": 100 * lo, "ci_hi": 100 * hi,
            "d_prec": 100 * (per.sel_p - per.base_p).mean(), "added": per.n_added.mean(),
            "added_prec": 100 * s.n_added_gold.sum() / max(s.n_added.sum(), 1)}


def split_rows(s: pd.DataFrame):
    yield "all", s
    yield "non-leaky", s[~s.leaky]
    yield "leaky", s[s.leaky]
    for b in ("1", "2-3", "4+"):
        yield f"{b} fns", s[s.count_bucket == b]


# ---------------------------------------------------------------- driver


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    dev_eps, dev = cached("dev", build_dev)
    pool_gold = load_benchmark("swe_smith").gold.to_dict()
    groups = dev.ep.map(dev_eps.set_index("ep").repo).to_numpy()
    print(f"dev: {len(dev_eps)} rollouts, {dev_eps.instance_id.nunique()} issues, {dev_eps.repo.nunique()} repos, "
          f"{len(dev)} candidates, {dev.label.mean():.2%} gold")

    grid, oof = [], {}
    dev_base = base_scores(dev_eps, pool_gold)
    for name, m in models().items():
        oof[name] = p = oof_predict(m, dev, groups)
        print(f"\n{name} out-of-fold ranking:", {k: round(v, 3) for k, v in ranking(dev, p).items()})
        for t in THRESHOLDS:
            for k in CAPS:
                s = apply(dev_eps, dev_base, dev, p, pool_gold, t, k)
                grid.append({"model": name, "t": t, "k": k, **delta(s, ["instance_id"])})
    grid = pd.DataFrame(grid)
    grid.to_csv(RESULTS / "selector_dev_grid.csv", index=False)
    best = grid.sort_values("d_f1", ascending=False).iloc[0]
    print("\ndev grid, top 10 by F1 change (issue-level, out-of-fold):")
    print(grid.sort_values("d_f1", ascending=False).head(10).round(2).to_string(index=False))
    name, t, k = best.model, float(best.t), int(best.k)
    print(f"\nfrozen: model={name} t={t} k={k}")
    s = apply(dev_eps, dev_base, dev, oof[name], pool_gold, t, k)
    print("dev by split:")
    print(pd.DataFrame([{"split": n, **delta(x, ["instance_id"])} for n, x in split_rows(s)]).round(2).to_string(index=False))

    model = models()[name].fit(X(dev), dev.label)

    ev_eps, ev = cached("eval", build_eval)
    p = model.predict_proba(X(ev))[:, 1]
    gold = {**load_benchmark("verified").gold.to_dict(), **load_benchmark("pro").gold.to_dict()}
    out, table = [], []
    for variant in ("raw", "checker"):
        s = apply(ev_eps, base_scores(ev_eps, gold, variant), ev, p, gold, t, k, variant).assign(variant=variant)
        out.append(s)
        for (bench, setup), g in s.groupby(["benchmark", "setup"]):
            for n, x in split_rows(g):
                table.append({"variant": variant, "benchmark": bench, "setup": setup, "split": n,
                              **delta(x, ["instance_id"])})
    pd.concat(out).drop(columns=["locs", "locs_checker"]).to_parquet(RESULTS / "selector_eval_scores.parquet", index=False)
    table = pd.DataFrame(table)
    print("\neval ranking (CodeScout-4B):")
    for bench in ("verified", "pro"):
        sub_eps = ev_eps[(ev_eps.setup == "codescout_4b") & (ev_eps.benchmark == bench)].ep
        m = ev.ep.isin(sub_eps).to_numpy()
        for lab in ("label", "label_checker"):
            print(f"  {bench} {lab}:", {kk: round(v, 3) for kk, v in ranking(ev[m], p[m], lab).items()})
    print("\neval, all issues:")
    print(table[table.split == "all"].round(2).to_string(index=False))
    print("\neval, CodeScout-4B by split:")
    print(table[table.setup == "codescout_4b"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
