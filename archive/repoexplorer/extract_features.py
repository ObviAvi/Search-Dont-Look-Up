"""Per-rollout features for CodeScout training rollouts, joined with SWE-smith gold locations.

Output: data/features.parquet (one row per rollout).
"""
import json
import re
import shlex
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
ROLLOUTS = {
    "4B": ROOT / "data/codescout_rollouts/CodeScout_4B/train-00000-of-00001.parquet",
    "14B": ROOT / "data/codescout_rollouts/CodeScout_14B/train-00000-of-00001.parquet",
}
GOLD = ROOT / "data/swesmith_codesearch/data/train-00000-of-00001.parquet"
READ_CMDS = {"cat", "sed", "head", "tail", "nl", "less", "awk"}
EXIT_RE = re.compile(r"\[Command finished with exit code (\d+)\]")


def load_gold():
    t = pq.read_table(GOLD, columns=["instance_id", "file_changes", "problem_statement"]).to_pylist()
    gold = {}
    for r in t:
        files, mods, ents = set(), set(), set()
        for fc in r["file_changes"]:
            files.add(fc["file"])
            ch = fc["changes"] or {}
            for k in ("edited_modules", "added_modules"):
                mods.update(ch.get(k) or [])
            for k in ("edited_entities", "added_entities"):
                ents.update(ch.get(k) or [])
        gold[r["instance_id"]] = (files, mods, ents, r["problem_statement"])
    return gold


def text_of(m):
    return "".join((c.get("text") or "") for c in (m["content"] or []))


def programs(cmd):
    """First token of each pipeline/&& segment, skipping `cd`."""
    out = []
    for seg in re.split(r"\|\||&&|\||;", cmd):
        seg = seg.strip()
        if not seg:
            continue
        tok = seg.split()[0]
        if tok != "cd":
            out.append(tok)
    return out


def read_targets(cmd):
    """Paths passed to file-reading commands."""
    paths = set()
    for seg in re.split(r"\|\||&&|\||;", cmd):
        try:
            toks = shlex.split(seg)
        except ValueError:
            toks = seg.split()
        if toks and toks[0] in READ_CMDS:
            paths.update(t.lstrip("./") if t.startswith("./") else t for t in toks[1:] if t.endswith(".py"))
    return paths


def prf(pred, gold):
    if not pred or not gold:
        return 0.0, 0.0
    tp = len(pred & gold)
    return tp / len(pred), tp / len(gold)


def norm_path(p):
    p = (p or "").strip()
    return p[2:] if p.startswith("./") else p.lstrip("/")


def featurize(model, r, gold):
    msgs = r["chat_messages"]["messages"]
    iid = r["instance_id"]
    g_files, g_mods, g_ents, issue = gold.get(iid, (set(), set(), set(), ""))
    assistants = [m for m in msgs if m["role"] == "assistant"]
    tools = [m for m in msgs if m["role"] == "tool"]

    cmds, prog_counter = [], Counter()
    finish_args, finish_status = None, "none"
    for i, m in enumerate(assistants):
        for tc in m["tool_calls"] or []:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"])
            except json.JSONDecodeError:
                args = {}
            if name == "terminal":
                c = args.get("command", "")
                cmds.append(c)
                prog_counter.update(programs(c))
            elif name == "localization_finish":
                finish_args, finish_status = args, "tool"
    if finish_status == "none" and assistants and "localization_finish" in text_of(assistants[-1]):
        finish_status = "text"

    outputs = [text_of(m) for m in tools if m.get("name") == "terminal"]
    exit_codes = [int(x) for o in outputs for x in EXIT_RE.findall(o)[-1:]]
    observed = "\n".join(outputs + cmds)
    read_files = set().union(*[read_targets(c) for c in cmds]) if cmds else set()

    p_files, p_mods, p_ents = set(), set(), set()
    locs = (finish_args or {}).get("locations") or []
    for loc in locs if isinstance(locs, list) else []:
        if not isinstance(loc, dict):
            continue
        f = norm_path(loc.get("file"))
        if not f:
            continue
        p_files.add(f)
        cls, fn = loc.get("class_name"), loc.get("function_name")
        if cls and fn:
            p_mods.add(f"{f}:{cls}")
            p_ents.add(f"{f}:{cls}.{fn}")
        elif cls:
            p_mods.add(f"{f}:{cls}")
        elif fn:
            p_mods.add(f"{f}:{fn}")
            p_ents.add(f"{f}:{fn}")

    fp, fr = prf(p_files, g_files)
    ep, er = prf(p_ents, g_ents)
    g_func_names = {e.split(":")[-1].split(".")[-1] for e in g_ents}
    p_func_names = {e.split(":")[-1].split(".")[-1] for e in p_ents}
    # right function name, wrong qualifier (class missing/wrong or wrong file)
    near_miss_ents = len({e for e in p_ents if e not in g_ents and e.split(":")[-1].split(".")[-1] in g_func_names})

    rd = r["reward_dict"]
    return {
        "model": model,
        "instance_id": iid,
        "repo": iid.split(".")[0],
        "bug_type": re.sub(r"__[a-z0-9]+$", "", iid.split(".")[-1]),
        "step": r["step"],
        "rollout": r["rollout_number"],
        "reward": rd["multilevel_localization_f1_reward"],
        "file_f1": rd["file_reward"],
        "module_f1": rd["module_reward"],
        "entity_f1": rd["entity_reward"],
        "turn_reward": rd["multiturn_reward"],
        "n_turns": len(assistants),
        "n_calls": len(cmds),
        "finish": finish_status,
        "n_pred_files": len(p_files),
        "n_pred_ents": len(p_ents),
        "n_gold_files": len(g_files),
        "n_gold_ents": len(g_ents),
        "file_prec": fp,
        "file_rec": fr,
        "ent_prec": ep,
        "ent_rec": er,
        "near_miss_ents": near_miss_ents,
        "pred_func_names_hit": len(p_func_names & g_func_names),
        "gold_file_seen": any(f in observed for f in g_files),
        "all_gold_files_seen": bool(g_files) and all(f in observed for f in g_files),
        "gold_file_read": bool(g_files & read_files),
        "gold_func_seen": any(re.search(rf"\b{re.escape(n)}\b", observed) for n in g_func_names),
        "issue_names_gold_file": any(f in issue or Path(f).name in issue for f in g_files),
        "issue_names_gold_func": any(re.search(rf"\b{re.escape(n)}\b", issue) for n in g_func_names if len(n) > 3),
        "pred_hallucinated_file": any(f not in observed for f in p_files),
        "pred_test_file": any(re.search(r"(^|/)tests?(/|_)|_test\.py$|conftest", f) for f in p_files),
        "n_err_calls": sum(c != 0 for c in exit_codes),
        "n_nosuchfile": sum("No such file" in o for o in outputs),
        "out_chars": sum(map(len, outputs)),
        "max_out_chars": max(map(len, outputs), default=0),
        "reason_chars": sum(len(text_of(m)) for m in assistants),
        "dup_cmds": len(cmds) - len(set(cmds)),
        "full_cat": sum(bool(re.search(r"(^|&&|;|\|)\s*cat\s+\S+\.py\s*($|&&|;)", c)) for c in cmds),
        "progs": dict(prog_counter),
    }


def main():
    gold = load_gold()
    rows = []
    for model, path in ROLLOUTS.items():
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=500, columns=["instance_id", "reward_dict", "chat_messages", "step", "rollout_number"]):
            rows.extend(featurize(model, r, gold) for r in batch.to_pylist())
        print(model, "done", len(rows))
    df = pd.DataFrame(rows)
    df["progs"] = df["progs"].map(json.dumps)
    df.to_parquet(ROOT / "data/features.parquet")
    print(df.shape, "missing gold:", (df.n_gold_files == 0).sum())


if __name__ == "__main__":
    main()
