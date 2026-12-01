"""Check whether training-rollout weaknesses show up in CodeScout's SWE-bench Verified eval trajectories."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from extract_features import programs, read_targets, text_of

ROOT = Path(__file__).resolve().parent.parent
pd.set_option("display.width", 250)

gold = {}
for r in pq.read_table(ROOT / "data/verified_gold/data/test-00000-of-00001.parquet").to_pylist():
    files, ents = set(), set()
    for fc in r["file_changes"] or []:
        files.add(fc["file"])
        ch = fc["changes"] or {}
        for k in ("edited_entities", "added_entities"):
            ents.update(ch.get(k) or [])
    gold[r["instance_id"]] = (files, ents, r["problem_statement"])


def pr(pred, g):
    tp = len(pred & g)
    p = tp / len(pred) if pred else 0.0
    rc = tp / len(g) if g else 0.0
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0)


MODELS = sys.argv[1:] or ["codescout_14b", "codescout_4b"]
for model in MODELS:
    rows, seqs = [], Counter()
    path = ROOT / f"data/codescout_eval/data/{model}/swe_bench_verified-00000-of-00001.parquet"
    for r in pq.read_table(path).to_pylist():
        g_files, g_ents, issue = gold[r["instance_id"]]
        pred = r["prediction"] or {}
        p_files, p_ents = set(pred.get("files") or []), set(pred.get("entities") or [])
        msgs = r["chat_messages"]["messages"]
        cmds, seq = [], []
        for m in msgs:
            if m["role"] != "assistant":
                continue
            step = []
            for tc in m["tool_calls"] or []:
                c = json.loads(tc["function"]["arguments"]).get("command")
                if c:
                    cmds.append(c)
                    step.append((programs(c) or ["?"])[0])
                else:
                    step.append(tc["function"]["name"])
            seq.append("+".join(step))
        seqs[" > ".join(seq)] += 1
        observed = "\n".join([text_of(m) for m in msgs if m["role"] == "tool"] + cmds)
        reads = set().union(*[read_targets(c) for c in cmds]) if cmds else set()
        fp, fr, ff = pr(p_files, g_files)
        ep, er, ef = pr(p_ents, g_ents)
        g_funcs = {e.split(":")[-1].split(".")[-1] for e in g_ents}
        rows.append(dict(
            n_gold_files=len(g_files), n_gold_ents=len(g_ents), n_pred_files=len(p_files), n_pred_ents=len(p_ents),
            file_rec=fr, file_prec=fp, file_f1=ff, ent_rec=er, ent_prec=ep, ent_f1=ef, n_calls=len(cmds),
            submitted=bool(p_files),
            gold_seen=any(f in observed for f in g_files), gold_read=bool(g_files & reads),
            issue_names_func=any(re.search(rf"\b{re.escape(n)}\b", issue) for n in g_funcs if len(n) > 3),
        ))
    d = pd.DataFrame(rows)
    print(f"\n######## {model} on SWE-bench Verified (n={len(d)})")
    print(d[["file_f1", "ent_f1", "n_calls", "n_pred_files", "n_pred_ents", "submitted"]].mean().round(3).to_dict())
    print("top call patterns:", seqs.most_common(3))
    print("issue names gold func:", round(d.issue_names_func.mean(), 3))
    print(d.groupby("issue_names_func")[["file_f1", "ent_f1"]].mean().round(3))
    print("gold file surfaced:", round(d.gold_seen.mean(), 3), "| read:", round(d.gold_read.mean(), 3),
          "| P(file_rec=1|read):", round((d[d.gold_read].file_rec == 1).mean(), 3),
          "| P(file_rec=1|seen,not read):", round((d[d.gold_seen & ~d.gold_read].file_rec == 1).mean(), 3))
    d["gf"], d["ge"] = d.n_gold_files.clip(upper=3), d.n_gold_ents.clip(upper=4)
    print(d.groupby("gf").agg(n=("file_rec", "size"), file_rec=("file_rec", "mean"), file_prec=("file_prec", "mean"), pred_files=("n_pred_files", "mean")).round(3))
    print(d.groupby("ge").agg(n=("ent_rec", "size"), ent_rec=("ent_rec", "mean"), ent_prec=("ent_prec", "mean"), pred_ents=("n_pred_ents", "mean")).round(3))
