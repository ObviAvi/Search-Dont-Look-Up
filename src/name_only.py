"""Name-only baseline: submit the repo functions whose names appear in the issue, with no search.

How far does "look up the name the issue gives you" go on its own? The rules see only the issue
text and the repo at `base_commit`, never gold:

  1. Take whole-word identifiers of 4+ chars from the issue (the leak rule's length cut).
     `code` mode keeps only code-like ones: in backticks or a code block, followed by `(`, after a
     `.`, or containing `_` or an inner capital. `any` mode keeps every word.
  2. Find every `def <name>` in the repo's non-test .py files (`git grep` at base_commit) and map each
     to its canonical entity with the checker's AST index (`path:func`, `path:Class.method`).
  3. A dotted mention `Class.method` selects that entity directly. For a bare name, submit all its
     defs if there are at most K; skip it if there are more (too ambiguous to guess).

K is fixed a priori at 1 and 3 (no repos for SWE-smith, so nothing to tune on). An `oracle` row
submits exactly the gold functions whose names leak: the ceiling for any name-only rule under the
leak label, not a baseline.

Needs data/repos (scripts/clone_repos.sh) and src.rescore / src.labels outputs.
Writes results/name_only_scores.parquet and prints function P/R/F1 by split next to CodeScout.

python -m src.name_only
"""

import re
from collections import defaultdict

import pandas as pd

from .checker import file_index, git
from .data import ROOT, load_benchmark
from .labels import MIN_NAME_LEN, SPLITS, unqualified
from .scoring import score_prediction

RESULTS = ROOT / "results"
KS = (1, 3)
COMPARE = ("codescout_4b", "codescout_14b", "claude_sonnet_4_5_with_reminder")

WORD = re.compile(rf"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]{{{MIN_NAME_LEN - 1},}}(?![A-Za-z0-9_])")
DOTTED = re.compile(r"(?<![A-Za-z0-9_.])([A-Z][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])")
CODE_SPAN = re.compile(r"```.*?```|`[^`\n]+`", re.S)
TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_tests?\.py$|(^|/)conftest\.py$")
DEF_LINE = re.compile(r"^(?P<path>[^:]+):\d+:\s*(?:async\s+)?def\s+(?P<name>\w+)")


def code_like(text: str, m: re.Match) -> bool:
    w = m.group()
    if "_" in w.strip("_") or re.search(r"[a-z][A-Z]", w):
        return True
    before, after = text[max(0, m.start() - 1): m.start()], text[m.end(): m.end() + 1]
    return before == "." or after == "("


def issue_names(text: str, mode: str) -> set[str]:
    if mode == "any":
        return {m.group() for m in WORD.finditer(text)}
    spans = [(s.start(), s.end()) for s in CODE_SPAN.finditer(text)]
    in_code = lambda i: any(a <= i < b for a, b in spans)  # noqa: E731
    return {m.group() for m in WORD.finditer(text) if in_code(m.start()) or code_like(text, m)}


def repo_defs(repo: str, commit: str, names: set[str]) -> dict[str, set[str]]:
    """name -> canonical entities 'path:func' / 'path:Class.method' in non-test .py files."""
    out = defaultdict(set)
    names = sorted(names)
    for i in range(0, len(names), 200):  # keep the regex a manageable size
        alt = "|".join(names[i: i + 200])
        hits = git(repo, "grep", "-n", "-E", rf"^[[:space:]]*(async[[:space:]]+)?def[[:space:]]+({alt})[[:space:]]*\(",
                   commit, "--", "*.py")
        for line in hits.splitlines():
            m = DEF_LINE.match(line.split(":", 1)[1])  # drop the "<commit>:" prefix
            if not m or TEST_PATH.search(m["path"]):
                continue
            for ent in file_index(repo, commit, m["path"]).by_name.get(m["name"], ()):
                out[m["name"]].add(f"{m['path']}:{ent}")
    return out


def predict(text: str, defs: dict[str, set[str]], names: set[str], k: int) -> list[str]:
    picked = set()
    dotted = {(c, f) for c, f in DOTTED.findall(text)}
    for cls, fn in dotted:
        picked |= {e for e in defs.get(fn, ()) if e.split(":", 1)[1] == f"{cls}.{fn}"}
    for n in names:
        ents = defs.get(n, set())
        if 0 < len(ents) <= k:
            picked |= ents
    return sorted(picked)


def as_prediction(entities: list[str]) -> dict:
    files = sorted({e.split(":", 1)[0] for e in entities})
    modules = sorted({f"{e.split(':', 1)[0]}:{e.split(':', 1)[1].split('.')[0]}" for e in entities})
    return {"files": files, "modules": modules, "entities": entities}


def run() -> pd.DataFrame:
    rows = []
    for bench_name in ("verified", "pro"):
        bench = load_benchmark(bench_name)
        for inst in bench.itertuples():
            text = inst.problem_statement or ""
            names = {"any": issue_names(text, "any"), "code": issue_names(text, "code")}
            defs = repo_defs(inst.repo, inst.base_commit, names["any"])
            preds = {f"{mode}_k{k}": predict(text, defs, names[mode], k) for mode in names for k in KS}
            preds["oracle"] = sorted(e for e in inst.gold.entities
                                     if unqualified(e) in names["any"] and len(unqualified(e)) >= MIN_NAME_LEN)
            for rule, ents in preds.items():
                rows.append({"benchmark": bench_name, "instance_id": inst.instance_id, "rule": rule,
                             "n_pred": len(ents), **score_prediction(as_prediction(ents), inst.gold)})
    return pd.DataFrame(rows)


def report(scores: pd.DataFrame):
    labels = pd.concat(pd.read_json(SPLITS / f"labels_{b}.jsonl", lines=True).assign(benchmark=b)
                       for b in ("verified", "pro"))[["benchmark", "instance_id", "leaky"]]
    released = pd.read_parquet(RESULTS / "per_instance_scores.parquet")
    released = released[released.setup.isin(COMPARE)].rename(columns={"setup": "rule"}).assign(n_pred=float("nan"))
    df = pd.concat([scores, released[scores.columns]]).merge(labels, on=["benchmark", "instance_id"])
    for bench_name in ("verified", "pro"):
        b = df[df.benchmark == bench_name]
        print(f"\n== {bench_name}: function P / R / F1 x100, and locations submitted per issue")
        parts = {"all": b, "leaky": b[b.leaky], "nonleaky": b[~b.leaky]}
        table = pd.concat({s: (d.groupby("rule")[["function_p", "function_r", "function_f1"]].mean() * 100)
                           .join(d.groupby("rule").n_pred.mean()) for s, d in parts.items()}, axis=1)
        print(table.round(1).to_string())


def main():
    scores = run()
    scores.to_parquet(RESULTS / "name_only_scores.parquet", index=False)
    report(scores)


if __name__ == "__main__":
    main()
