"""Offline selection-rule replay: can a gold-free rule recover functions the agent saw but didn't submit?

For each trajectory, `extract_candidates()` lists every function whose `def` line appeared in tool output,
with its file and qualifier (`f` or `Class.method`), using only the trajectory text (no gold, no repo).
Each rule below adds some of those candidates to the submitted locations, and the result is re-scored.

Rules (fixed before the eval run; see docs/plan.md "Offline selection-rule replay"). Also submit:
  grep_def     the def line was a match (not context) in a search call whose command names the function
  same_class   a method of a class that has a submitted method in the same file, and a search matched its
               def line or a line in its body
  multi_seen   the def line appeared in 2+ separate tool outputs
  issue_words  a subword of the function name (snake/camel split, 4+ chars, not a stopword) is a word of the issue
  all_seen     every candidate (recall limit)

Candidates that share file + bare name with a submitted location are never added, so a rule can't gain by
fixing a qualifier (that is the checker's job). Rollouts that never submitted stay empty.

Qualifiers come from `class`/`def` headers seen in the same trajectory: by line number when the output has
them (grep -n, sed -n 'a,bp', cat, head, cat -n), else by order within one contiguous output. A method whose
class header was never seen gets class `?` and is submitted with an empty class (`file:method`).

Modes:
  dev   CodeScout-4B training rollouts (SWE-smith), no checker. Rules may be tuned here.
  eval  released Verified/Pro rollouts, frozen rules, with and without the checker (needs data/repos/).

Writes results/selection_<mode>_scores.parquet (rollout x rule x variant) and
results/selection_<mode>_gold.parquet (one row per gold function: on the candidate list? picked by which rule?).

python -m src.selection_replay dev
python -m src.selection_replay eval
"""

import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import ROOT, TRAIN_ROLLOUTS, as_list, load_benchmark, load_rollouts
from .scoring import score_prediction
from .trajectories import parse_turns, rel

RESULTS = ROOT / "results"
SPLITS = ROOT / "splits"
RULES = ("grep_def", "same_class", "multi_seen", "issue_words", "all_seen")
EVAL_SETUPS = ("qwen3_4b_instruct", "codescout_4b", "codescout_14b", "claude_sonnet_4_5_with_reminder")

SEARCH = re.compile(r"\b(rg|grep|ag|ack)\b")
READ = re.compile(r"\b(cat|sed|head|tail|nl|awk)\b")
PY = re.compile(r"[\w./-]+\.py\b")
HEADER = re.compile(r"^(?P<ind>[ \t]*)(?:async\s+)?(?P<kind>def|class)\s+(?P<name>[A-Za-z_]\w*)")
PATH_LINE = re.compile(r"^(?P<path>[\w./-]+\.py)(?P<sep>[:-])(?:(?P<ln>\d+)(?P=sep))?(?P<text>.*)$")
HEADING_LINE = re.compile(r"^\.?/?[\w./-]+\.py$")
NUM_LINE = re.compile(r"^(?P<ln>\d+)(?P<sep>[:-])(?P<text>.*)$")
CATN_LINE = re.compile(r"^\s*(?P<ln>\d+)\t(?P<text>.*)$")
SED_RANGE = re.compile(r"sed\s+-n\s+['\"]?(\d+)(?:,(?:\d+|\$))?p['\"]?")
FOOTER = re.compile(r"^\[(The command completed|Current working directory|Python interpreter|Command finished)")
CLIP = "<response clipped>"


# ---------------------------------------------------------------- parsing tool output into located lines


@dataclass
class Line:
    file: str
    ln: int | None      # 1-based line number in the file, if known
    text: str
    hit: bool           # a search match (not context, not a read)
    seg: int            # contiguous-output id; lines in one segment are consecutive in the file
    call: int


def _read_start(cmd: str) -> int | None:
    if "|" in cmd and re.search(r"\|\s*(tail|awk|grep|rg)\b", cmd):
        return None
    if m := SED_RANGE.search(cmd):
        return int(m.group(1))
    if re.search(r"\b(sed|tail|awk)\b", cmd):
        return None
    return 1  # cat, head


def located_lines(call: dict, idx: int, seg_base: int) -> list[Line]:
    cmd, out = call["cmd"], call["out"]
    paths = sorted({rel(p) for p in PY.findall(cmd)})
    default = paths[0] if len(paths) == 1 else None
    lines, seg = [], seg_base
    if SEARCH.search(cmd):
        prev = None     # (file, ln) of the previous line, to split segments
        heading = None  # rg heading mode: a bare "path.py" line, then "ln:text" lines, blank line between files
        for raw in out.splitlines():
            if FOOTER.match(raw) or raw == "--":
                prev = None
                continue
            if HEADING_LINE.match(raw):
                heading, prev = rel(raw), None
                continue
            if not raw.strip():
                heading = None
                continue
            cur = heading or default
            if (m := PATH_LINE.match(raw)) and not raw.startswith(" "):
                f, ln, sep, text = rel(m["path"]), m["ln"], m["sep"], m["text"]
            elif cur and (m := NUM_LINE.match(raw)):
                f, ln, sep, text = cur, m["ln"], m["sep"], m["text"]
            elif cur:
                f, ln, sep, text = cur, None, None, raw
            else:
                continue
            ln = int(ln) if ln else None
            if prev is None or prev[0] != f or ln is None or prev[1] is None or ln != prev[1] + 1:
                seg += 1
            prev = (f, ln)
            lines.append(Line(f, ln, text, sep != "-", seg, idx))
    elif READ.search(cmd) and default:
        numbered = bool(re.search(r"\bcat\s+-n\b|\bnl\b", cmd))
        ln = None if numbered else _read_start(cmd)
        seg += 1
        for raw in out.splitlines():
            if FOOTER.match(raw):
                continue
            if CLIP in raw:  # middle of the output is cut: later line numbers are unknown
                seg += 1
                ln = None
                raw = raw.split("</NOTE>", 1)[-1]
            text = raw
            if numbered and (m := CATN_LINE.match(raw)):
                ln, text = int(m["ln"]), m["text"]
            lines.append(Line(default, ln, text, False, seg, idx))
            if ln is not None and not numbered:
                ln += 1
    return lines


# ---------------------------------------------------------------- candidates


@dataclass
class Header:
    file: str
    ln: int | None
    indent: int
    kind: str
    name: str
    seg: int
    call: int
    hit: bool


@dataclass
class Candidate:
    file: str
    qual: str                                  # "f", "C.m", or "?.m" (class unknown)
    calls: set = field(default_factory=set)    # tool outputs in which the def line appeared
    def_hit_named: bool = False                # def line matched by a search whose command names it
    search_hit: bool = False                   # a search matched the def line or a line in the body
    ln: int | None = None                      # def line number, if any output showed it

    @property
    def name(self) -> str:
        return self.qual.rsplit(".", 1)[-1]

    @property
    def cls(self) -> str:
        return self.qual.rsplit(".", 1)[0] if "." in self.qual else ""

    def location(self) -> dict:
        cls = "" if self.cls == "?" else self.cls
        return {"file": self.file, "class_name": cls, "function_name": self.name}


def _indent(s: str) -> int:
    return len(s.expandtabs(4))


def _qualify(h: Header, before: list[Header]) -> str | None:
    """Entity for a def header given the headers above it (nearest first). None for classes."""
    chain, cur = [], h.indent
    for p in before:
        if cur == 0:
            break
        if p.indent < cur:
            chain.insert(0, p)
            cur = p.indent
    complete = cur == 0
    path = chain + [h]
    kinds = [x.kind for x in path]
    if "def" not in kinds:
        return None
    if not complete:
        # Enclosing context not seen. A def nested in a seen function still belongs to that function.
        if any(x.kind == "def" for x in chain):
            return None  # its outermost seen function is an incomplete chain too; skip
        return "?." + h.name
    first = kinds.index("def")
    return ".".join(x.name for x in path[: first + 1])


def extract_candidates(calls: list[dict]) -> dict[tuple[str, str], Candidate]:
    lines, seg = [], 0
    for i, c in enumerate(calls):
        ls = located_lines(c, i, seg)
        if ls:
            seg = ls[-1].seg
        lines += ls

    headers = []
    for l in lines:
        if m := HEADER.match(l.text):
            headers.append(Header(l.file, l.ln, _indent(m["ind"]), m["kind"], m["name"], l.seg, l.call, l.hit))
    by_file_ln = defaultdict(dict)
    for h in headers:
        if h.ln is not None:
            by_file_ln[h.file].setdefault(h.ln, h)
    sorted_lns = {f: sorted(d) for f, d in by_file_ln.items()}

    def above(h: Header) -> list[Header]:
        if h.ln is not None:
            d = by_file_ln[h.file]
            return [d[x] for x in reversed(sorted_lns[h.file]) if x < h.ln]
        same = [x for x in headers if x.seg == h.seg and x.call == h.call]
        return list(reversed(same[: same.index(h)]))

    cands: dict[tuple[str, str], Candidate] = {}
    spans = defaultdict(list)  # file -> (start ln, end ln, key) for body attribution
    for h in headers:
        if h.kind != "def":
            continue
        qual = _qualify(h, above(h))
        if qual is None:
            continue
        key = (h.file, qual)
        cand = cands.setdefault(key, Candidate(h.file, qual))
        cand.calls.add(h.call)
        if cand.ln is None:
            cand.ln = h.ln
        cmd = calls[h.call]["cmd"]
        if h.hit and SEARCH.search(cmd):
            cand.search_hit = True
            if re.search(rf"\b{re.escape(h.name)}\b", cmd):
                cand.def_hit_named = True
        if h.ln is not None:
            nxt = [x for x in sorted_lns[h.file] if x > h.ln and by_file_ln[h.file][x].indent <= h.indent]
            if nxt:
                spans[h.file].append((h.ln, nxt[0], key))

    for l in lines:
        if l.hit and l.ln is not None and SEARCH.search(calls[l.call]["cmd"]):
            for start, end, key in spans.get(l.file, ()):
                if start < l.ln < end:
                    cands[key].search_hit = True

    # Drop "?.m" when the same file has a resolved entity with that bare name (merge its evidence).
    for (f, q), c in list(cands.items()):
        if q.startswith("?."):
            known = [k for k in cands if k[0] == f and not k[1].startswith("?.") and k[1].rsplit(".", 1)[-1] == c.name]
            if known:
                for k in known:
                    cands[k].calls |= c.calls
                    cands[k].search_hit |= c.search_hit
                    cands[k].def_hit_named |= c.def_hit_named
                    cands[k].ln = cands[k].ln if cands[k].ln is not None else c.ln
                del cands[(f, q)]
    return cands


# ---------------------------------------------------------------- rules


STOP = {"self", "test", "tests", "none", "true", "false", "init", "main", "call", "with", "from", "data",
        "value", "values", "name", "names", "type", "args", "kwargs", "item", "items", "list", "dict", "func",
        "object", "class", "method", "function", "file", "path", "return", "default", "error", "check"}


def subwords(s: str) -> set[str]:
    out = set()
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9]*", s.replace("_", " ")):
        out.update(p.lower() for p in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+", tok))
    return out


def name_words(name: str) -> set[str]:
    return {w for w in subwords(name) if len(w) >= 4 and w not in STOP}


def issue_words(text: str) -> set[str]:
    words = {w.lower() for w in re.findall(r"[A-Za-z]\w*", text)}
    return words | subwords(text)


def pick(rule: str, c: Candidate, submitted_classes: set, issue: set) -> bool:
    if rule == "grep_def":
        return c.def_hit_named
    if rule == "same_class":
        return bool(c.cls) and c.cls != "?" and (c.file, c.cls) in submitted_classes and c.search_hit
    if rule == "multi_seen":
        return len(c.calls) >= 2
    if rule == "issue_words":
        return bool(name_words(c.name) & issue)
    if rule == "all_seen":
        return True
    raise ValueError(rule)


# ---------------------------------------------------------------- per-rollout replay


def _loc_key(loc: dict) -> tuple[str, str, str]:
    f = (loc.get("file") or "").strip().removeprefix("./").lstrip("/")
    cls = (loc.get("class_name") or "").strip()
    fn = (loc.get("function_name") or "").strip()
    if not cls and "." in fn:
        cls, fn = fn.rsplit(".", 1)
    return f, cls, fn.rsplit(".", 1)[-1]


def _same_file(a: str, b: str) -> bool:
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def replay(calls, locs, issue_text, gold, canon=None) -> tuple[list[dict], list[dict]]:
    """Returns (score rows per rule x variant, gold rows). `locs` is the submitted list (None = never submitted).
    `canon(loc) -> loc | None` is the checker (canon_drop); None skips the checker variant."""
    cands = extract_candidates(calls) if locs is not None else {}
    sub_keys = [_loc_key(l) for l in (locs or [])]
    fresh = {k: c for k, c in cands.items()
             if not any(_same_file(c.file, f) and c.name == fn for f, _, fn in sub_keys)}
    sub_classes = {(c.file, cls) for c in cands.values() for f, cls, _ in sub_keys if cls and _same_file(c.file, f)}
    words = issue_words(issue_text)
    picked = {r: [c for c in fresh.values() if pick(r, c, sub_classes, words)] for r in RULES}

    from .checker import to_prediction
    variants = {"raw": lambda ls: ls}
    if canon is not None:
        variants["checker"] = lambda ls: [d for d in map(canon, ls) if d is not None]
    rows = []
    for vname, f in variants.items():
        base_locs = f(list(locs or []))
        base_ents = set(to_prediction(base_locs)["entities"])
        for rule in ("base",) + RULES:
            added = [] if rule == "base" else f([c.location() for c in picked[rule]])
            pred = to_prediction(base_locs + added) if locs is not None else None
            s = score_prediction(pred, gold)
            new = set(pred["entities"]) - base_ents if pred else set()
            rows.append({"variant": vname, "rule": rule, "n_added": len(new), "n_added_gold": len(new & gold.entities),
                         "n_entities": len(pred["entities"]) if pred else 0,
                         **{k: s[k] for k in ("file_f1", "function_p", "function_r", "function_f1")}})

    # Gold coverage: is each gold function on the candidate list (exact qualifier, or same file + bare name)?
    sub_ents = set(to_prediction(locs)["entities"]) if locs else set()
    gold_rows = []
    for ent in sorted(gold.entities):
        gf, q = ent.split(":", 1)
        bare = q.rsplit(".", 1)[-1]
        exact = (gf, q) in cands
        loose = [c for c in cands.values() if c.file == gf and c.name == bare]
        row = {"entity": ent, "submitted": ent in sub_ents, "on_list": exact, "on_list_loose": bool(loose),
               "n_candidates": len(cands), "n_fresh": len(fresh)}
        for r in RULES:
            row[f"pick_{r}"] = any((c.file, c.qual) == (gf, q) for c in picked[r])
        gold_rows.append(row)
    return rows, gold_rows


# ---------------------------------------------------------------- drivers


def terminal_calls(chat_messages) -> list[dict]:
    return [c for t in parse_turns(chat_messages["messages"]) for c in t if c["name"] == "terminal"]


def labels_for(bench: str) -> pd.DataFrame:
    return pd.read_json(SPLITS / f"labels_{bench}.jsonl", lines=True).set_index("instance_id")


def run_dev():
    from .checker import submitted_locations
    pool = load_benchmark("swe_smith")
    labels = labels_for("swe_smith")
    tr = pd.read_parquet(TRAIN_ROLLOUTS / "CodeScout_4B" / "train-00000-of-00001.parquet")
    rows, gold_rows, mism = [], [], 0
    for r in tr.itertuples():
        inst = pool.loc[r.instance_id]
        locs = submitted_locations(r.chat_messages)
        key = {"instance_id": r.instance_id, "step": r.step, "rollout": r.rollout_number,
               "leaky": bool(labels.leaky[r.instance_id]), "count_bucket": labels.count_bucket[r.instance_id]}
        s, g = replay(terminal_calls(r.chat_messages), locs, inst.problem_statement, inst.gold)
        base = next(x for x in s if x["rule"] == "base")
        mism += locs is not None and abs(base["function_f1"] - r.reward_dict["entity_reward"]) > 1e-6
        rows += [key | x for x in s]
        gold_rows += [key | x for x in g]
    print(f"dev: {len(tr)} rollouts; base function F1 differs from logged entity_reward on {mism}")
    return pd.DataFrame(rows), pd.DataFrame(gold_rows)


def run_eval():
    from .checker import check_location, same_prediction, submitted_locations, to_prediction
    rows, gold_rows = [], []
    for bench in ("verified", "pro"):
        b = load_benchmark(bench)
        labels = labels_for(bench)
        for setup in EVAL_SETUPS:
            ro = load_rollouts(setup, bench, columns=("instance_id", "chat_messages", "prediction"))
            ro = ro.drop_duplicates("instance_id").set_index("instance_id")
            for iid, inst in b.iterrows():
                key = {"setup": setup, "benchmark": bench, "instance_id": iid,
                       "leaky": bool(labels.leaky[iid]), "count_bucket": labels.count_bucket[iid]}
                row = ro.loc[iid] if iid in ro.index else None
                pred = row.prediction if row is not None else None
                locs = submitted_locations(row.chat_messages) if row is not None else None
                # Same guard as src.checker: replay only when the call rebuilds the stored prediction exactly.
                if not (pred is not None and locs and len(as_list(pred["files"]))
                        and same_prediction(to_prediction(locs), pred)):
                    locs, calls = None, []
                    if pred is not None and len(as_list(pred["entities"])):
                        print(f"  {setup}/{bench}/{iid}: stored prediction not rebuilt; scored as empty")
                else:
                    calls = terminal_calls(row.chat_messages)

                def canon(loc, inst=inst):
                    return check_location(loc, inst.repo, inst.base_commit)[1]

                s, g = replay(calls, locs, inst.problem_statement, inst.gold, canon=canon)
                rows += [key | x for x in s]
                gold_rows += [key | x for x in g]
    return pd.DataFrame(rows), pd.DataFrame(gold_rows)


# ---------------------------------------------------------------- report


def bootstrap_ci(deltas: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = deltas[rng.integers(0, len(deltas), (n, len(deltas)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(scores: pd.DataFrame, unit: list[str], group: list[str]) -> pd.DataFrame:
    """Mean metrics per rule, and the paired bootstrap CI of the function F1 change vs base.
    `unit` identifies a resampling unit (issue); rollouts of one issue are averaged first."""
    out = []
    for gkey, g in scores.groupby(group + ["variant"]):
        per = g.groupby(unit + ["rule"])[["function_p", "function_r", "function_f1", "file_f1", "n_added", "n_added_gold"]].mean()
        base = per.xs("base", level="rule")
        for rule in ("base",) + RULES:
            p = per.xs(rule, level="rule")
            d = (p.function_f1 - base.function_f1).to_numpy()
            lo, hi = bootstrap_ci(d) if rule != "base" else (0.0, 0.0)
            out.append(dict(zip(group + ["variant"], gkey if isinstance(gkey, tuple) else (gkey,)),
                            rule=rule, n=len(p), fn_p=100 * p.function_p.mean(), fn_r=100 * p.function_r.mean(),
                            fn_f1=100 * p.function_f1.mean(), d_f1=100 * d.mean(), ci_lo=100 * lo, ci_hi=100 * hi,
                            file_f1=100 * p.file_f1.mean(), added=p.n_added.mean(),
                            added_prec=100 * p.n_added_gold.sum() / max(p.n_added.sum(), 1e-9)))
    return pd.DataFrame(out)


def splits(df: pd.DataFrame):
    yield "all", df
    yield "non-leaky", df[~df.leaky]
    yield "leaky", df[df.leaky]
    for b in ("1", "2-3", "4+"):
        yield f"{b} fns", df[df.count_bucket == b]


def report(scores: pd.DataFrame, gold: pd.DataFrame, mode: str):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    unit = ["instance_id"] if mode == "dev" else ["setup", "benchmark", "instance_id"]
    outer = [] if mode == "dev" else ["benchmark", "setup"]
    for name, sub in splits(scores):
        t = summarize(sub, unit, outer)
        print(f"\n===== {mode} / {name}: function metrics x100 (CI = paired bootstrap on F1 change, by issue)")
        print(t.round(1).to_string(index=False))

    # Candidate lists: length per rollout and gold coverage.
    key = ["instance_id", "step", "rollout"] if mode == "dev" else ["setup", "benchmark", "instance_id"]
    per_ro = gold.drop_duplicates(key)
    g = outer or None
    lens = per_ro.groupby(g).n_candidates.describe(percentiles=[.5, .9]) if g else per_ro.n_candidates.describe(percentiles=[.5, .9])
    print(f"\n===== {mode}: candidate list length per rollout (gold-bearing rollouts)")
    print(lens.round(1).to_string())
    for name, sub in splits(gold):
        miss = sub[~sub.submitted]
        cols = {"on_list": "mean", "on_list_loose": "mean", **{f"pick_{r}": "mean" for r in RULES}}
        t = (miss.groupby(g).agg(cols) if g else miss.agg(cols).to_frame().T) * 100
        t.insert(0, "n_missing_gold", miss.groupby(g).size() if g else len(miss))
        allg = (sub.groupby(g).on_list_loose.mean() if g else pd.Series([sub.on_list_loose.mean()])) * 100
        t.insert(1, "all_gold_on_list_loose", allg.values)
        print(f"\n===== {mode} / {name}: % of unsubmitted gold functions on the list / picked by each rule")
        print(t.round(1).to_string())


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    scores, gold = run_dev() if mode == "dev" else run_eval()
    scores.to_parquet(RESULTS / f"selection_{mode}_scores.parquet", index=False)
    gold.to_parquet(RESULTS / f"selection_{mode}_gold.parquet", index=False)
    report(scores, gold, mode)


if __name__ == "__main__":
    main()
