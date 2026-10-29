#!/bin/sh
# Downloads all datasets used by the project into data/raw/
set -e
cd "$(dirname "$0")/.."
for r in CodeScout_Eval_Rollouts CodeScout_Training_Rollouts SWE-bench_Verified-locagent SWE-bench_Pro-locagent SWE-rebench-code-search SWE-smith-py-code-search; do
  hf download "OpenHands/$r" --repo-type dataset --local-dir "data/raw/$r"
done
