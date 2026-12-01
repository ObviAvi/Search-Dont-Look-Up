"""Parse CodeScout eval trajectories into per-episode behavior stats and a readable review sample.

Writes results/episode_stats.parquet (one row per setup x benchmark x episode) and
results/trajectory_review.md (a fixed-seed sample of CodeScout-4B episodes on non-leaky or
multi-function issues, mostly failures).

"Surfaced" here is a heuristic: a gold file path appears in any tool output, or `def <name>`
for a gold function appears in any tool output. Same-named defs in other files count as hits.

python -m src.trajectory_review
"""

import json
import re

import pandas as pd

from .data import ROOT, load_benchmark, load_rollouts

RESULTS = ROOT / "results"
SETUPS = ("qwen3_4b_instruct", "codescout_4b", "codescout_14b", "claude_sonnet_4_5_with_reminder")
EXIT = re.compile(r"\[Command finished with exit code (\d+)\]")
RG_TYPE_F = re.compile(r"(--type|-t)[ =]f\b")  # `rg --type f` is not a valid rg file type; it always fails

# Hand notes for the seed-0 review sample, written after reading each trajectory.
NOTES = {
    "django__django-13112": "Loops on a hallucinated path (`fields/related/__init__.py`; the real file is `fields/related.py`) 6 times without ever running `ls`. 4 `rg --type f` errors. Runs 14 turns against a 6-turn prompt and submits an unrelated `Field.__str__`. The 100% surfaced is a heuristic false positive: a different `def deconstruct` in `fields/__init__.py`.",
    "sphinx-doc__sphinx-8475": "Right file, read in full. Submits `check_uri`, a function nested inside the gold `check_thread`. Gold credits the enclosing method, so this scores 0. A granularity mismatch, not a search failure.",
    "sympy__sympy-20801": "Finds `numbers.py` and the relevant `__eq__` region, then submits `__eq__` with no class, so it can't match `Float.__eq__`. Also several 500-1000 line `cat`s.",
    "sympy__sympy-17630": "Stops at the traceback's top frame (`BlockMatrix._blockmul`). The root cause is in `matexpr.py`, which it never opens. Repeats `rg -n \"Zero\"` verbatim in turns 2 and 4. 3 `rg --type f` errors.",
    "matplotlib__matplotlib-24177": "Submits the user-facing API (`Axes.hist`); the fix is in `_AxesBase._update_patch_limits` in another file. Turns 3-5 are near-identical `rg -A 100 -B 50 density | grep step` floods instead of tracing what `hist` calls.",
    "sphinx-doc__sphinx-9602": "The turn-1 searches for \"nitpick\" and \"py:class\" (the leads to `domains/python.py`) used `rg --type f` and failed. Never retries them; anchors on \"Literal\" in `util/typing.py` and reruns an empty search twice.",
    "sphinx-doc__sphinx-10673": "Opens 2 of the 3 gold files. Searches the warning text inside one file only, never repo-wide. Submits gold method `TocTree.resolve` under the wrong file (`collectors/` instead of `adapters/`), and only 1 of 3 locations.",
    "django__django-15563": "Keyword drift: \"update\" leads to `select_for_update`, which is irrelevant. Never opens `sql/subqueries.py`. Submits the public API `QuerySet.update` for a 2-function fix.",
    "pylint-dev__pylint-6528": "10 failed commands in turns 1-3 (`rg --type f`, hallucinated `src/`), and keeps the same broken pattern after seeing the error. Recovers in turns 6-7 and reads both gold files, then submits a helper (`_is_in_ignore_list_re`) instead of the 2 gold functions. 9 turns.",
    "sphinx-doc__sphinx-9461": "Reads the right files. Submits `getdoc` under the file that imports it (`ext/autodoc/__init__.py`) instead of where it's defined (`util/inspect.py`). 1 location for a 6-function fix.",
    "sphinx-doc__sphinx-7590": "Context floods (`sed -n '1,2000p'`, `rg -A 500 -B 500`). Searches an invented identifier `user_defined_literal` 3 times after it returns nothing. Submits `_parse_literal` without its class `DefinitionParser`, so 0 despite the right file and method.",
    "matplotlib__matplotlib-14623": "Leaky. Finds the named `set_ylim` but submits `Axes.set_ylim`; the method is defined on `_AxesBase`, so 0. Misses `set_xlim`, the 3D variants and `Locator.nonsingular`.",
    "django__django-16631": "Leaky: the issue names `get_session_auth_hash` and `AbstractBaseUser`, but all 3 greps for them used `rg --type f` and failed. Looks in `auth/models.py` (the class is in `base_user.py`), reruns the same empty search, submits `Signer.unsign`.",
    "matplotlib__matplotlib-26342": "Leaky: the issue names `ContourSet.set_paths`, a method the fix adds. The model submits it, but it doesn't exist yet; gold is the existing `Collection.set_paths` and `PathCollection.set_paths`. The repo-wide `rg set_paths` was tried only with `--type f`.",
    "instance_internetarchive__openlibrary-8a9d9d323dfcf2a5b4f38d70b1108b030b20ebf3-v13642507b4fc1f8d234172bf8129942da2c2ca26": "Every tool output is prefixed with scaffold junk (`[Previous command outputs are truncated...]` plus PS1 JSON). Reads the gold file with all 3 gold defs visible, then submits the driver `batch_import` instead of the parser functions that change.",
    "instance_internetarchive__openlibrary-7bf3238533070f2d24bafbb26eedf675d51941f6-v08d8e8889ec945ab821fb156c04c7d2e2810debb": "7 of 12 commands are `rg --type f`. Greps for function names it invented (`get_reading_log_counts`, `merge_into_solr_document`) and submits the invented one. 1 location for a 9-function change.",
}


def text(msg) -> str:
    return "" if msg["content"] is None else "\n".join(c.get("text") or "" for c in msg["content"])


def parse(messages) -> list[dict]:
    """One dict per assistant turn: its terminal commands with outputs, and the finish args if it submitted."""
    turns, by_id = [], {}
    for m in messages:
        if m["role"] == "assistant":
            turn = {"thought": text(m).strip(), "calls": [], "finish": None}
            for tc in m["tool_calls"] if m["tool_calls"] is not None else []:
                try:
                    args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    args = {}
                if tc["function"]["name"] == "localization_finish":
                    turn["finish"] = args.get("locations", [])
                else:
                    call = {"cmd": args.get("command", ""), "out": ""}
                    turn["calls"].append(call)
                    by_id[tc["id"]] = call
            turns.append(turn)
        elif m["role"] == "tool" and m["tool_call_id"] in by_id:
            by_id[m["tool_call_id"]]["out"] = text(m)
    return turns


def exit_code(out: str):
    m = EXIT.search(out)
    return int(m.group(1)) if m else None


def stats(turns, gold) -> dict:
    calls = [c for t in turns for c in t["calls"]]
    outs = "\n".join(c["out"] for c in calls)
    finish = next((t["finish"] for t in turns if t["finish"] is not None), None)
    names = {e.split(":")[-1].split(".")[-1] for e in gold.entities}
    codes = [exit_code(c["out"]) for c in calls]
    subs = [l for l in finish or [] if l.get("function_name")]
    sub_names = [l["function_name"].split(".")[-1] for l in subs]
    sub_keys = {f"{l.get('file')}:{l['class_name'] + '.' if l.get('class_name') else ''}{l['function_name']}" for l in subs}
    return {
        "turns": len(turns),
        "commands": len(calls),
        "repeated_commands": len(calls) - len({c["cmd"] for c in calls}),
        "errored_commands": sum(c is None or c >= 2 for c in codes),
        "rg_type_f": sum(bool(RG_TYPE_F.search(c["cmd"])) for c in calls),
        "submitted": finish is not None,
        "n_submitted": len(finish or []),
        "gold_files_surfaced": sum(f in outs for f in gold.files) / len(gold.files) if gold.files else None,
        "gold_defs_surfaced": sum(bool(re.search(rf"def {re.escape(n)}\b", outs)) for n in names) / len(names) if names else None,
        # right function name, wrong file or class: a gold short name was submitted but no exact gold entity
        "qualifier_miss": bool(set(sub_names) & names) and not sub_keys & gold.entities,
        # proxy for a submitted function that doesn't exist: its `def` never showed up in any output
        "submitted_def_unseen": sum(not re.search(rf"def {re.escape(n)}\b", outs) for n in sub_names),
        "scaffold_noise": "###PS1END###" in outs,
    }


def episode_stats() -> pd.DataFrame:
    scores = pd.read_parquet(RESULTS / "per_instance_scores.parquet")
    rows = []
    for benchmark in ("verified", "pro"):
        bench = load_benchmark(benchmark)
        for setup in SETUPS:
            ro = load_rollouts(setup, benchmark, ("instance_id", "chat_messages")).drop_duplicates("instance_id")
            for iid, chat in zip(ro.instance_id, ro.chat_messages):
                if iid in bench.index:
                    s = stats(parse(chat["messages"]), bench.at[iid, "gold"])
                    rows.append({"setup": setup, "benchmark": benchmark, "instance_id": iid, **s})
    df = pd.DataFrame(rows)
    return df.merge(scores, on=["setup", "benchmark", "instance_id"], how="left")


def clip(s: str, lines: int) -> str:
    s = EXIT.sub("", s.split("[The command completed")[0]).rstrip()
    ls = s.splitlines()
    return "\n".join(ls[:lines] + ([f"... ({len(ls) - lines} more lines)"] if len(ls) > lines else []))


def render(row, turns, problem: str, gold) -> str:
    out = [
        f"## {row.instance_id} ({row.benchmark}, {'leaky' if row.leaky else 'non-leaky'}, {row.count_bucket} gold fns)",
        f"function F1 {row.function_f1:.2f} (P {row.function_p:.2f}, R {row.function_r:.2f}), file F1 {row.file_f1:.2f}; "
        f"{row.turns} turns, {row.commands} commands, {row.errored_commands} errored; "
        f"gold defs surfaced {row.gold_defs_surfaced:.0%}",
        "",
        "Notes: " + NOTES.get(row.instance_id, "TODO"),
        "",
        "Gold functions: " + ", ".join(f"`{e}`" for e in sorted(gold.entities)),
        "",
        "<details><summary>Issue</summary>\n\n```\n" + clip(problem, 40) + "\n```\n</details>",
        "",
    ]
    for i, t in enumerate(turns, 1):
        out.append(f"**Turn {i}**" + (f": {t['thought'][:300]}" if t["thought"] else ""))
        for c in t["calls"]:
            out.append(f"```\n$ {c['cmd'][:300]}\n{clip(c['out'], 10)}\n```")
        if t["finish"] is not None:
            locs = [f"{l.get('file')}:{l.get('class_name') or ''}.{l.get('function_name') or ''}".replace(":.", ":") for l in t["finish"]]
            out.append("Submitted: " + ", ".join(f"`{l.rstrip('.')}`" for l in locs))
    return "\n".join(out) + "\n"


def review_sample(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    labels = pd.concat(
        pd.read_json(ROOT / "splits" / f"labels_{b}.jsonl", lines=True).assign(benchmark=b) for b in ("verified", "pro")
    )
    d = df[df.setup == "codescout_4b"].merge(labels, on=["benchmark", "instance_id"])
    d = d[d.count_bucket != "0"]
    v, p = d[d.benchmark == "verified"], d[d.benchmark == "pro"]
    picks = [
        # non-leaky single-function misses: gold def shown but not submitted, and gold file never seen
        v[~v.leaky & (v.count_bucket == "1") & (v.function_f1 == 0) & (v.gold_defs_surfaced == 1)].sample(3, random_state=seed),
        v[~v.leaky & (v.count_bucket == "1") & (v.function_f1 == 0) & (v.gold_files_surfaced == 0)].sample(3, random_state=seed),
        # non-leaky multi-function, partial or no recall
        v[~v.leaky & (v.count_bucket == "2-3") & (v.function_r < 1)].sample(3, random_state=seed),
        v[~v.leaky & (v.count_bucket == "4+")].sample(2, random_state=seed),
        # leaky multi-function: does it stop at the named function?
        v[v.leaky & (v.count_bucket != "1") & (v.function_r < 1)].sample(3, random_state=seed),
        p[~p.leaky & (p.function_f1 < 0.5)].sample(2, random_state=seed),
    ]
    return pd.concat(picks)


def main():
    df = episode_stats()
    df.to_parquet(RESULTS / "episode_stats.parquet", index=False)

    sample = review_sample(df)
    chats = {
        b: load_rollouts("codescout_4b", b, ("instance_id", "chat_messages")).drop_duplicates("instance_id").set_index("instance_id")
        for b in ("verified", "pro")
    }
    benches = {b: load_benchmark(b) for b in ("verified", "pro")}
    parts = ["# CodeScout-4B trajectory review\n", "Generated by `python -m src.trajectory_review`. Tool outputs clipped to 10 lines.\n"]
    for row in sample.itertuples():
        bench = benches[row.benchmark]
        turns = parse(chats[row.benchmark].at[row.instance_id, "chat_messages"]["messages"])
        parts.append(render(row, turns, bench.at[row.instance_id, "problem_statement"], bench.at[row.instance_id, "gold"]))
    (RESULTS / "trajectory_review.md").write_text("\n".join(parts), encoding="utf-8")

    cols = ["turns", "commands", "repeated_commands", "errored_commands", "rg_type_f", "submitted", "n_submitted",
            "gold_files_surfaced", "gold_defs_surfaced", "function_f1"]
    print(df.groupby(["benchmark", "setup"])[cols].mean().round(2).to_string())


if __name__ == "__main__":
    main()
