"""Behavioral stats from the released eval trajectories: discovery vs commit, pivoting, wasted calls.

For each gold function, a trajectory reaches one of these stages (the furthest one counts):
  missed_file   the gold file path never appears in any command or tool output
  file_seen     the path appeared (search hit, ls, etc.) but the agent never read the file
  file_read     the agent read part of the file but its `def name` line never appeared in tool output
  def_seen      the `def name` line appeared in output tied to the gold file, but it was not submitted
  submitted     the function is in the final prediction

"Seen but not submitted" = def_seen. It is approximate: `def name` in a truncated cat may be missed,
and a same-named method in the gold file counts as seen.

Writes results/trajectory_stats.parquet (one row per setup x benchmark x instance) and
results/gold_stages.parquet (one row per setup x benchmark x instance x gold function).

python -m src.trajectories
"""

import json
import re
from collections import Counter

import pandas as pd

from .data import ROOT, as_list, load_benchmark, load_rollouts

RESULTS = ROOT / "results"
SPLITS = ROOT / "splits"
SETUPS = (
    "qwen3_4b_instruct",
    "codescout_4b",
    "codescout_14b",
    "gpt_5_with_reminder",
    "claude_sonnet_4_5_with_reminder",
)
STAGES = ("missed_file", "file_seen", "file_read", "def_seen", "submitted")
READ_CMD = re.compile(r"\b(cat|sed|head|tail|nl|awk|less|view)\b")
SEARCH_CMD = re.compile(r"\b(rg|grep|ag|ack|find|git grep)\b")
EXIT = re.compile(r"exit code (-?\d+)")
PY_PATH = re.compile(r"[\w./-]+\.py\b")


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(x.get("text") or "" for x in content)


def parse_turns(messages) -> list[list[dict]]:
    """Group tool calls into turns. Each call: {cmd, out, name}. Outputs are paired to calls in order."""
    turns, pending = [], []
    for m in messages:
        if m["role"] == "assistant":
            calls = []
            for tc in as_list(m.get("tool_calls")):
                try:
                    args = json.loads(tc["function"]["arguments"])
                except (json.JSONDecodeError, TypeError):
                    args = {}
                calls.append({"name": tc["function"]["name"], "cmd": args.get("command", "") or "", "out": ""})
            turns.append(calls)
            pending = list(calls)
        elif m["role"] == "tool" and pending:
            pending.pop(0)["out"] = text_of(m["content"])
    return [t for t in turns if t]


def rel(path: str) -> str:
    """Strip /tmp/testbed/<hash>/<repo_dir>/ and ./ prefixes."""
    path = re.sub(r"^/tmp/testbed/[^/]+/[^/]+/", "", path)
    return path.removeprefix("./")


def read_files(cmd: str) -> set[str]:
    if not READ_CMD.search(cmd):
        return set()
    return {rel(p) for p in PY_PATH.findall(cmd)}


def directory(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else "."


def def_seen_in(calls, gold_file: str, name: str) -> bool:
    pat = re.compile(rf"\b(def|class)\s+{re.escape(name)}\b")
    for c in calls:
        if gold_file in c["cmd"]:
            if pat.search(c["out"]):
                return True
        else:  # multi-file grep output: line must be prefixed by the gold path
            for line in c["out"].splitlines():
                if gold_file in line and pat.search(line):
                    return True
    return False


def analyze(instance, row) -> tuple[dict, list[dict]]:
    gold = instance.gold
    turns = parse_turns(row.chat_messages["messages"]) if row is not None else []
    calls = [c for t in turns for c in t if c["name"] == "terminal"]
    pred = row.prediction if row is not None else None
    pred_entities = set(as_list(pred["entities"])) if pred is not None else set()
    pred_files = set(as_list(pred["files"])) if pred is not None else set()

    all_text = "\n".join(c["cmd"] + "\n" + c["out"] for c in calls)
    files_read_by_turn = [set().union(*(read_files(c["cmd"]) for c in t)) for t in turns]
    files_read = set().union(*files_read_by_turn) if files_read_by_turn else set()

    exits = [int(m.group(1)) for c in calls if (m := EXIT.search(c["out"]))]
    failed = sum(e not in (0,) for e in exits)

    # first turn (1-indexed) at which any gold file path shows up in a command or output
    first_gold_turn = None
    for i, t in enumerate(turns, 1):
        if any(g in c["cmd"] or g in c["out"] for c in t for g in gold.files):
            first_gold_turn = i
            break

    # pivoting: consecutive turns whose reads stay inside one directory
    read_dirs = [{directory(f) for f in fs} for fs in files_read_by_turn if fs]
    max_same_dir_streak, streak, prev = 0, 0, None
    for ds in read_dirs:
        streak = streak + 1 if (prev is not None and ds & prev) else 1
        max_same_dir_streak = max(max_same_dir_streak, streak)
        prev = ds

    stages = []
    for ent in sorted(gold.entities):
        gfile, qual = ent.split(":", 1)
        name = qual.rsplit(".", 1)[-1]
        if ent in pred_entities:
            stage = "submitted"
        elif def_seen_in(calls, gfile, name):
            stage = "def_seen"
        elif gfile in files_read:
            stage = "file_read"
        elif gfile in all_text:
            stage = "file_seen"
        else:
            stage = "missed_file"
        stages.append({"entity": ent, "stage": stage, "gold_file_submitted": gfile in pred_files})

    stats = {
        "has_rollout": row is not None,
        "submitted": pred is not None,
        "n_turns": len(turns),
        "n_calls": len(calls),
        "n_failed_calls": failed,
        "n_clipped": sum("<response clipped>" in c["out"] for c in calls),
        "tool_chars": sum(len(c["out"]) for c in calls),
        "n_search_calls": sum(bool(SEARCH_CMD.search(c["cmd"])) for c in calls),
        "n_read_calls": sum(bool(READ_CMD.search(c["cmd"])) for c in calls),
        "n_files_read": len(files_read),
        "n_dirs_read": len({directory(f) for f in files_read}),
        "read_any_gold_file": bool(files_read & gold.files),
        "first_gold_turn": first_gold_turn,
        "max_same_dir_streak": max_same_dir_streak,
        "n_pred_entities": len(pred_entities),
        "n_gold_entities": len(gold.entities),
    }
    return stats, stages


def main():
    stat_rows, stage_rows = [], []
    for bench in ("verified", "pro"):
        b = load_benchmark(bench)
        labels = pd.read_json(SPLITS / f"labels_{bench}.jsonl", lines=True).set_index("instance_id")
        for setup in SETUPS:
            r = load_rollouts(setup, bench, columns=("instance_id", "chat_messages", "prediction"))
            r = r.drop_duplicates("instance_id").set_index("instance_id")
            for iid, inst in b.iterrows():
                row = r.loc[iid] if iid in r.index else None
                stats, stages = analyze(inst, row)
                key = {"setup": setup, "benchmark": bench, "instance_id": iid,
                       "leaky": labels.leaky[iid], "count_bucket": labels.count_bucket[iid]}
                stat_rows.append(key | stats)
                stage_rows += [key | s for s in stages]
    stats = pd.DataFrame(stat_rows)
    stages = pd.DataFrame(stage_rows)
    stats.to_parquet(RESULTS / "trajectory_stats.parquet")
    stages.to_parquet(RESULTS / "gold_stages.parquet")
    report(stats, stages)


def report(stats: pd.DataFrame, stages: pd.DataFrame):
    pd.set_option("display.width", 200)
    for bench in ("verified", "pro"):
        print(f"\n===== {bench}: furthest stage reached per gold function (% of gold functions)")
        s = stages[stages.benchmark == bench]
        for split, sub in (("all", s), ("non-leaky", s[~s.leaky]), ("leaky", s[s.leaky]),
                           ("4+ fns", s[s.count_bucket == "4+"])):
            t = pd.crosstab(sub.setup, sub.stage, normalize="index")[list(STAGES)] * 100
            print(f"\n-- {split} (n gold fns per setup = {len(sub) // sub.setup.nunique()})")
            print(t.round(1).to_string())

        print(f"\n===== {bench}: behavior per trajectory (means)")
        st = stats[(stats.benchmark == bench) & stats.has_rollout]
        cols = ["submitted", "n_turns", "n_calls", "n_failed_calls", "n_clipped", "tool_chars",
                "n_files_read", "n_dirs_read", "read_any_gold_file", "max_same_dir_streak",
                "n_pred_entities", "n_gold_entities"]
        print(st.groupby("setup")[cols].mean().round(2).T.to_string())


if __name__ == "__main__":
    main()
