"""Cost per episode for every released CodeScout eval setup: turns, tool calls, tokens, latency.

The baseline for comparing components at a matched budget (professor feedback 2: report F1 next to
turns, tool calls and tokens). Episode counts come from `chat_messages`; tokens and latency come
from `metrics.token_usages` (one entry per LLM call).

  turns            assistant messages with at least one tool call (the finish call counts as a turn)
  tool_calls       all tool calls; terminal_calls excludes localization_finish
  prompt_tokens    summed over LLM calls (what a provider bills; context is re-sent every turn)
  completion_tokens summed over LLM calls, reasoning tokens included
  final_context    prompt + completion tokens of the last LLM call
  peak_context     the largest prompt + completion of any call

Quirk: qwen3_1_7b logs one token_usages entry per episode however many turns it takes, so its
token columns undercount. `llm_calls != turns` flags such episodes (`token_mismatch`).

Writes results/costs_episodes.parquet (one row per rollout, joined to scores and labels) and
results/costs.csv (per setup x benchmark). Needs src.rescore and src.labels outputs.

python -m src.costs
"""

import json

import numpy as np
import pandas as pd

from .data import ROOT, as_list, load_rollouts, rollout_setups
from .labels import SPLITS

RESULTS = ROOT / "results"


def episode_costs(chat_messages, metrics) -> dict:
    turns = tool_calls = terminal_calls = 0
    submitted = False
    for m in chat_messages["messages"]:
        if m["role"] != "assistant":
            continue
        calls = as_list(m.get("tool_calls"))
        if not calls:
            continue
        turns += 1
        tool_calls += len(calls)
        for tc in calls:
            if tc["function"]["name"] == "localization_finish":
                submitted = True
            else:
                terminal_calls += 1

    usages = as_list(metrics.get("token_usages")) if metrics else []
    per_call = [u["prompt_tokens"] + u["completion_tokens"] for u in usages]
    latencies = as_list(metrics.get("response_latencies")) if metrics else []
    return {
        "turns": turns,
        "tool_calls": tool_calls,
        "terminal_calls": terminal_calls,
        "submitted": submitted,
        "llm_calls": len(usages),
        "prompt_tokens": sum(u["prompt_tokens"] for u in usages),
        "completion_tokens": sum(u["completion_tokens"] for u in usages),
        "reasoning_tokens": sum(u.get("reasoning_tokens") or 0 for u in usages),
        "final_context": per_call[-1] if per_call else 0,
        "peak_context": max(per_call, default=0),
        "latency_s": sum(x["latency"] for x in latencies),
    }


def load_episodes() -> pd.DataFrame:
    rows = []
    for benchmark in ("verified", "pro"):
        for setup in rollout_setups():
            r = load_rollouts(setup, benchmark, columns=("instance_id", "chat_messages", "metrics"))
            r = r.drop_duplicates("instance_id")  # same rule as src.rescore
            for iid, msgs, metrics in zip(r.instance_id, r.chat_messages, r.metrics):
                rows.append({"setup": setup, "benchmark": benchmark, "instance_id": iid, **episode_costs(msgs, metrics)})
    df = pd.DataFrame(rows)
    df["token_mismatch"] = df.llm_calls != df.turns

    scores = pd.read_parquet(RESULTS / "per_instance_scores.parquet")
    labels = pd.concat(
        pd.read_json(SPLITS / f"labels_{b}.jsonl", lines=True).assign(benchmark=b) for b in ("verified", "pro")
    )[["benchmark", "instance_id", "leaky", "count_bucket"]]
    # inner join on scores drops the 2 Pro rollout ids that aren't in the benchmark
    df = df.merge(scores[["setup", "benchmark", "instance_id", "function_f1", "function_p", "function_r", "file_f1"]],
                  on=["setup", "benchmark", "instance_id"], validate="one_to_one")
    return df.merge(labels, on=["benchmark", "instance_id"], validate="many_to_one")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    scores = pd.read_parquet(RESULTS / "per_instance_scores.parquet")
    # F1 over the whole benchmark (missing rollouts score 0), so it matches overall.csv
    f1 = (100 * scores.groupby(["setup", "benchmark"]).function_f1.mean()).rename("function_f1")
    g = df.groupby(["setup", "benchmark"])
    out = pd.DataFrame({
        "episodes": g.size(),
        "submit_rate": 100 * g.submitted.mean(),
        "turns_mean": g.turns.mean(),
        "turns_p95": g.turns.quantile(0.95),
        "tool_calls_mean": g.tool_calls.mean(),
        "terminal_calls_mean": g.terminal_calls.mean(),
        "prompt_tokens_mean": g.prompt_tokens.mean(),
        "completion_tokens_mean": g.completion_tokens.mean(),
        "reasoning_tokens_mean": g.reasoning_tokens.mean(),
        "final_context_median": g.final_context.median(),
        "final_context_p95": g.final_context.quantile(0.95),
        "peak_context_p95": g.peak_context.quantile(0.95),
        "latency_s_median": g.latency_s.median(),
        "token_mismatch_rate": 100 * g.token_mismatch.mean(),
    }).join(f1)
    out["f1_per_10k_prompt_tokens"] = out.function_f1 / (out.prompt_tokens_mean / 1e4)
    return out.reset_index()


def by_split(df: pd.DataFrame, setups=("codescout_4b", "codescout_14b", "claude_sonnet_4_5_with_reminder")) -> pd.DataFrame:
    """Turns and tokens for CodeScout-4B and peers by leak and count split (episodes with a rollout)."""
    d = df[df.setup.isin(setups)].copy()
    d["split"] = np.where(d.leaky, "leaky", "nonleaky")
    parts = [d, d.assign(split="f" + d.count_bucket.astype(str))]
    d = pd.concat(parts)
    return (d.groupby(["setup", "benchmark", "split"])
            .agg(episodes=("turns", "size"), turns=("turns", "mean"), terminal_calls=("terminal_calls", "mean"),
                 prompt_tokens=("prompt_tokens", "mean"), final_context=("final_context", "median"),
                 function_f1=("function_f1", lambda x: 100 * x.mean()))
            .round(1).reset_index())


def main():
    df = load_episodes()
    df.to_parquet(RESULTS / "costs_episodes.parquet", index=False)
    out = summarize(df)
    out.round(2).to_csv(RESULTS / "costs.csv", index=False)

    cols = ["setup", "episodes", "submit_rate", "turns_mean", "terminal_calls_mean", "prompt_tokens_mean",
            "completion_tokens_mean", "final_context_median", "final_context_p95", "token_mismatch_rate", "function_f1"]
    for benchmark in ("verified", "pro"):
        print(f"\n== {benchmark}")
        print(out[out.benchmark == benchmark].sort_values("function_f1")[cols].round(1).to_string(index=False))
    print("\n== by split (episodes with a rollout; F1 here excludes missing rollouts)")
    print(by_split(df).to_string(index=False))


if __name__ == "__main__":
    main()
