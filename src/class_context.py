"""Do qualifier errors happen because the enclosing class was never in context?

For every submitted method the checker resolves (src.checker), checks whether the correct `class C` header
appeared in tool output tied to that file, and compares error rates (missing/wrong class) with and without it.

python -m src.class_context results/class_context.parquet
"""

import re, collections, pandas as pd
from src.data import load_benchmark, load_rollouts, as_list
from src.checker import submitted_locations, check_location, to_prediction, same_prediction
from src.trajectories import parse_turns

def tied_outputs(calls, path):
    """Tool outputs (or output lines) attributable to `path`."""
    for c in calls:
        if path in c["cmd"]:
            yield c["out"], "grep" if re.search(r"\b(rg|grep)\b", c["cmd"]) else "read"
        else:
            lines = [l for l in c["out"].splitlines() if path in l]
            if lines:
                yield "\n".join(lines), "grep"

rows = []
for bench in ["verified", "pro"]:
    b = load_benchmark(bench)
    for setup in ["qwen3_4b_instruct", "codescout_4b", "codescout_14b", "claude_sonnet_4_5_with_reminder"]:
        r = load_rollouts(setup, bench, columns=("instance_id", "chat_messages", "prediction")).drop_duplicates("instance_id").set_index("instance_id")
        for iid, inst in b.iterrows():
            if iid not in r.index or r.prediction[iid] is None: continue
            msgs = r.chat_messages[iid]
            locs = submitted_locations(msgs)
            if not locs or not same_prediction(to_prediction(locs), r.prediction[iid]): continue
            calls = [c for t in parse_turns(msgs["messages"]) for c in t if c["name"] == "terminal"]
            for loc in locs:
                if not (loc.get("function_name") or "").strip(): continue
                canon, _, acts = check_location(loc, inst.repo, inst.base_commit)
                bad = [a for a in acts if a.endswith("invalid") or a == "func_ambiguous"]
                if bad or not canon.get("class_name"): continue      # only resolved targets that are methods
                cls, fn, path = canon["class_name"], canon["function_name"], canon["file"]
                sub_cls = (loc.get("class_name") or "").strip()
                if "." in (loc.get("function_name") or ""): sub_cls = loc["function_name"].rsplit(".", 1)[0]
                if not acts: kind = "correct"
                elif not sub_cls: kind = "missing class"
                else: kind = "wrong class"
                cpat = re.compile(rf"^(\S+?:)?\W*(\d+[:-])?\s*class\s+{re.escape(cls)}\b", re.M)
                dpat = re.compile(rf"\bdef\s+{re.escape(fn)}\b")
                cls_any = cls_above = def_any = False; def_via = set()
                for out, via in tied_outputs(calls, path):
                    d = dpat.search(out); cm = cpat.search(out)
                    if d: def_any = True; def_via.add(via)
                    if cm: cls_any = True
                    if d and cm and cm.start() < d.start(): cls_above = True
                rows.append(dict(bench=bench, setup=setup, kind=kind, cls_any=cls_any, cls_above=cls_above,
                                 def_any=def_any, def_grep_only=def_via == {"grep"}))
df = pd.DataFrame(rows); df.to_parquet(__import__("sys").argv[1] if len(__import__("sys").argv) > 1 else "results/class_context.parquet")
pd.set_option("display.width", 200)
print("Share with the correct class header visible (anywhere for that file / above the def in the same output):")
g = df.groupby(["bench", "setup", "kind"]).agg(n=("cls_any", "size"), cls_any=("cls_any", "mean"), cls_above=("cls_above", "mean"),
                                                def_seen=("def_any", "mean"), def_grep_only=("def_grep_only", "mean"))
print((g.assign(**{c: (100 * g[c]).round(0) for c in ["cls_any", "cls_above", "def_seen", "def_grep_only"]})).to_string())
print("\nError rate (missing or wrong class) by whether the class header was visible:")
df["err"] = df.kind != "correct"
t = df.groupby(["bench", "setup", "cls_any"]).err.agg(["mean", "size", "sum"]).unstack(); t["mean"] = (100 * t["mean"]).round(1); print(t.to_string())
