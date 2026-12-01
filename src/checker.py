"""Deterministic submission checker, replayed offline on the released eval predictions.

The checker sees only the submitted locations and the repo at `base_commit`, never gold. Per location:
  path      exists -> keep; else rewrite if exactly one repo path ends with it; else invalid
  function  `Class.method` / `func` exists -> keep; else, in order:
            inherited: Class has a same-file base class that defines it -> Base.method
            unique:    exactly one def with that name in the file -> that def
            nested:    exactly one enclosing function/method defines a nested def of that name -> enclosing
            otherwise invalid
  class     exists -> keep; a top-level function of that name -> function; else invalid

Variants scored:
  original    stored predictions
  canon       rewrites only, invalid locations kept as submitted
  canon_drop  rewrites, and invalid functions are reduced to file + class (if the class exists) or file only;
              (dropped entirely if the file is invalid too). Offline stand-in for "reject and retry".

Gold conventions (checked by `check_gold`): entities are `path:func` or `path:Class.method` for top-level
classes, nested defs are attributed to the enclosing entity.

Needs full clones in data/repos/<owner>__<name> (see scripts/clone_repos.sh).
Writes results/checker_scores.parquet and results/checker_actions.parquet.

python -m src.checker
"""

import ast
import json
import subprocess
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache

import pandas as pd

from .data import ROOT, as_list, load_benchmark, load_rollouts
from .scoring import score_prediction

REPOS = ROOT / "data" / "repos"
RESULTS = ROOT / "results"
SPLITS = ROOT / "splits"
SETUPS = (
    "qwen3_4b_instruct",
    "codescout_1_7b",
    "codescout_4b",
    "codescout_14b",
    "gpt_5_with_reminder",
    "claude_sonnet_4_5_with_reminder",
)


# ---------------------------------------------------------------- repo access


def git(repo: str, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPOS / repo.replace("/", "__")), *args],
        capture_output=True, text=True, errors="replace", check=False,
    ).stdout


@cache
def tree(repo: str, commit: str) -> frozenset[str]:
    return frozenset(git(repo, "ls-tree", "-r", "--name-only", commit).splitlines())


@dataclass
class FileIndex:
    parsed: bool
    entities: set = field(default_factory=set)          # canonical: "f", "C.m"
    classes: dict = field(default_factory=dict)         # top-level class -> list of base simple names
    methods: dict = field(default_factory=dict)         # top-level class -> set of method names
    functions: set = field(default_factory=set)         # top-level function names
    by_name: dict = field(default_factory=lambda: defaultdict(set))   # def name -> canonical entities
    nested: dict = field(default_factory=lambda: defaultdict(set))    # nested def name -> enclosing entities


def _base_name(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _nested_defs(node):
    for child in ast.walk(node):
        if child is not node and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield child.name


def _top_level(body):
    """Module-level statements, descending into module-level if/try blocks (conditional defs count as top level)."""
    for node in body:
        if isinstance(node, ast.If):
            yield from _top_level(node.body + node.orelse)
        elif isinstance(node, ast.Try):
            yield from _top_level(node.body + node.orelse + node.finalbody + [s for h in node.handlers for s in h.body])
        else:
            yield node


@cache
def file_index(repo: str, commit: str, path: str) -> FileIndex:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            mod = ast.parse(git(repo, "show", f"{commit}:{path}"))
    except (SyntaxError, ValueError):
        return FileIndex(parsed=False)
    idx = FileIndex(parsed=True)
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in _top_level(mod.body):
        if isinstance(node, funcs):
            idx.functions.add(node.name)
            idx.entities.add(node.name)
            idx.by_name[node.name].add(node.name)
            for n in _nested_defs(node):
                idx.nested[n].add(node.name)
        elif isinstance(node, ast.ClassDef):
            idx.classes[node.name] = [b for b in map(_base_name, node.bases) if b]
            idx.methods[node.name] = set()
            for item in node.body:
                if isinstance(item, funcs):
                    ent = f"{node.name}.{item.name}"
                    idx.methods[node.name].add(item.name)
                    idx.entities.add(ent)
                    idx.by_name[item.name].add(ent)
                    for n in _nested_defs(item):
                        idx.nested[n].add(ent)
    return idx


# ---------------------------------------------------------------- the checker


def resolve_path(path: str, files: frozenset[str]) -> tuple[str | None, str]:
    path = path.strip().removeprefix("./").lstrip("/")
    if path in files:
        return path, "ok"
    matches = [f for f in files if f.endswith("/" + path)]
    if len(matches) == 1:
        return matches[0], "path_suffix"
    return None, "path_invalid"


def resolve_inherited(idx: FileIndex, cls: str, fn: str) -> str | None:
    seen, todo = set(), list(idx.classes.get(cls, []))
    while todo:
        base = todo.pop(0)
        if base in seen or base not in idx.classes:
            continue
        seen.add(base)
        if fn in idx.methods[base]:
            return f"{base}.{fn}"
        todo += idx.classes[base]
    return None


def resolve_function(idx: FileIndex, cls: str, fn: str) -> tuple[str | None, str]:
    q = f"{cls}.{fn}" if cls else fn
    if q in idx.entities:
        return q, "ok"
    if cls and (hit := resolve_inherited(idx, cls, fn)):
        return hit, "inherited"
    if len(idx.by_name[fn]) == 1:
        return next(iter(idx.by_name[fn])), "unique_name"
    if len(idx.nested[fn]) == 1:
        return next(iter(idx.nested[fn])), "nested"
    return None, "func_ambiguous" if idx.by_name[fn] else "func_invalid"


def check_location(loc: dict, repo: str, commit: str) -> tuple[dict | None, dict | None, list[str]]:
    """Returns (canon location, canon_drop location or None, actions)."""
    files = tree(repo, commit)
    path, act = resolve_path(loc.get("file") or "", files)
    actions = [] if act == "ok" else [act]
    cls = (loc.get("class_name") or "").strip()
    fn = (loc.get("function_name") or "").strip()
    if not cls and "." in fn:  # "Class.method" put in function_name
        cls, fn = fn.rsplit(".", 1)
        actions.append("split_qualified")
    elif not fn and "." in cls:  # "Class.method" put in class_name
        cls, fn = cls.rsplit(".", 1)
        actions.append("split_qualified")
    if path is None:
        return dict(loc), None, actions
    if not path.endswith(".py"):
        return {"file": path}, {"file": path}, actions

    idx = file_index(repo, commit, path)
    if not idx.parsed or not (cls or fn):
        out = {"file": path, "class_name": cls, "function_name": fn}
        return out, out, actions + ([] if idx.parsed else ["unparsed"])

    if fn:
        ent, act = resolve_function(idx, cls, fn)
    else:  # class-only location
        if cls in idx.classes:
            ent, act = cls, "ok"
        elif cls in idx.functions:
            ent, act = cls, "class_was_function"
        else:
            ent, act = None, "class_invalid"
    if act != "ok":
        actions.append(act)
    if ent is None:
        # Unknown method on a real class (e.g. one the fix adds): keep file + class, per the tool's own rule 4.
        fallback = {"file": path, "class_name": cls, "function_name": ""} if cls in idx.classes else {"file": path}
        return {"file": path, "class_name": cls, "function_name": fn}, fallback, actions
    if fn and "." in ent:
        c, f = ent.split(".", 1)
        out = {"file": path, "class_name": c, "function_name": f}
    elif fn or ent in idx.functions:
        out = {"file": path, "class_name": "", "function_name": ent}
    else:
        out = {"file": path, "class_name": ent, "function_name": ""}
    return out, out, actions


# ---------------------------------------------------------------- CodeScout prediction format


def to_prediction(locs: list[dict]) -> dict:
    """Same conversion CodeScout applies to localization_finish (verified against stored predictions)."""
    files, modules, entities = set(), set(), set()
    for loc in locs:
        f, c, fn = loc.get("file") or "", loc.get("class_name") or "", loc.get("function_name") or ""
        files.add(f)
        if c and fn:
            entities.add(f"{f}:{c}.{fn}")
            modules.add(f"{f}:{c}")
        elif fn:
            entities.add(f"{f}:{fn}")
            modules.add(f"{f}:{fn}")
        elif c:
            modules.add(f"{f}:{c}")
    return {"files": sorted(files), "modules": sorted(modules), "entities": sorted(entities)}


def same_prediction(a: dict, b) -> bool:
    return all(set(a[k]) == set(as_list(b[k])) for k in ("files", "modules", "entities"))


def submitted_locations(chat_messages) -> list[dict] | None:
    locs = None
    for m in chat_messages["messages"]:
        for tc in as_list(m.get("tool_calls")):
            if tc["function"]["name"] == "localization_finish":
                try:
                    locs = json.loads(tc["function"]["arguments"]).get("locations") or []
                except (json.JSONDecodeError, TypeError, AttributeError):
                    pass
    return locs


# ---------------------------------------------------------------- driver


def check_gold():
    """Every gold entity should be canonical in our index. Prints the exceptions."""
    for bench in ("verified", "pro"):
        b = load_benchmark(bench)
        n = bad = 0
        examples = []
        for _, inst in b.iterrows():
            for ent in inst.gold.entities:
                path, q = ent.split(":", 1)
                n += 1
                idx = file_index(inst.repo, inst.base_commit, path)
                if not idx.parsed or q not in idx.entities:
                    bad += 1
                    examples.append(ent)
        print(f"gold check {bench}: {n - bad}/{n} gold entities canonical in index; e.g. {examples[:4]}")


def main():
    check_gold()
    rows, actions = [], []
    for bench in ("verified", "pro"):
        b = load_benchmark(bench)
        labels = pd.read_json(SPLITS / f"labels_{bench}.jsonl", lines=True).set_index("instance_id")
        for setup in SETUPS:
            r = load_rollouts(setup, bench, columns=("instance_id", "chat_messages", "prediction"))
            r = r.drop_duplicates("instance_id").set_index("instance_id")
            for iid, inst in b.iterrows():
                row = r.loc[iid] if iid in r.index else None
                pred = row.prediction if row is not None else None
                locs = submitted_locations(row.chat_messages) if row is not None else None
                variants = {"original": pred, "canon": pred, "canon_drop": pred}
                # Only replay when the stored prediction is non-empty and rebuilds exactly from the call.
                if pred is not None and locs and len(as_list(pred["files"])) and same_prediction(to_prediction(locs), pred):
                    canon, drop = [], []
                    for loc in locs:
                        c, d, acts = check_location(loc, inst.repo, inst.base_commit)
                        canon.append(c)
                        if d is not None:
                            drop.append(d)
                        actions += [{"setup": setup, "benchmark": bench, "instance_id": iid, "action": a} for a in acts]
                    variants["canon"] = to_prediction(canon)
                    variants["canon_drop"] = to_prediction(drop)
                for name, p in variants.items():
                    rows.append({"setup": setup, "benchmark": bench, "instance_id": iid, "variant": name,
                                 "leaky": bool(labels.leaky[iid]), "count_bucket": labels.count_bucket[iid],
                                 "n_entities": len(as_list((p or {}).get("entities"))),
                                 **score_prediction(p, inst.gold)})
    scores, actions = pd.DataFrame(rows), pd.DataFrame(actions)
    scores.to_parquet(RESULTS / "checker_scores.parquet", index=False)
    actions.to_parquet(RESULTS / "checker_actions.parquet", index=False)
    report(scores, actions)


def report(scores: pd.DataFrame, actions: pd.DataFrame):
    pd.set_option("display.width", 220)
    order = list(SETUPS)
    for bench in ("verified", "pro"):
        s = scores[scores.benchmark == bench]
        print(f"\n===== {bench}: function F1 (x100) by variant")
        for split, sub in (("all", s), ("non-leaky", s[~s.leaky]), ("leaky", s[s.leaky])):
            t = (100 * sub.pivot_table(index="setup", columns="variant", values="function_f1", aggfunc="mean"))
            t = t.loc[order, ["original", "canon", "canon_drop"]]
            t["gain"] = t.canon_drop - t.original
            print(f"-- {split}\n{t.round(1).to_string()}")
        print(f"\n-- {bench}: all levels, original -> canon_drop")
        lv = 100 * s.pivot_table(index="setup", columns="variant",
                                 values=["file_f1", "module_f1", "function_p", "function_r", "function_f1"], aggfunc="mean")
        cols = [(m, v) for m in ("file_f1", "module_f1", "function_p", "function_r", "function_f1") for v in ("original", "canon_drop")]
        print(lv.loc[order, cols].round(1).to_string())
        a = actions[actions.benchmark == bench]
        print(f"\n-- {bench}: checker actions per setup")
        print(pd.crosstab(a.setup, a.action).loc[[x for x in order if x in set(a.setup)]].to_string())


if __name__ == "__main__":
    main()
