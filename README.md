# Search, Don't Look Up

Measuring issue-text leakage and other failures in RL-trained code localization agents, and improving a fixed CodeScout-4B with tooling around the model (CS593 ASE project).
Builds on CodeScout ([paper](https://arxiv.org/abs/2603.17829), [code](https://github.com/OpenHands/codescout)). Proposal: `CS59300ASE_Project_Proposal.pdf`. Interim write-up: `docs/Search, Don't Look Up Part C Report.md`; phase log: `docs/plan.md`; final numbers: `results/ablation.md`.

## Results

Function-level F1 (×100). The harness keeps the model's weights fixed: annotated search output, best-of-3 union voting (threshold tuned on SWE-smith), offline AST name checker, plus a recall prompt for CodeScout-4B. Details and one-component-removed ablations: `results/ablation.md`.

| | Verified (500) | Pro (264) |
|---|---|---|
| CodeScout-4B, single run | 38.6 | 27.4 |
| CodeScout-4B + harness | 47.9 (+9.3) | 36.9 (+9.5) |
| base Qwen3-4B, single run | 13.7 | 9.2 |
| base Qwen3-4B + harness | 37.2 (+23.5) | 26.1 (+16.9) |

- Leakage: 38% of Verified issues name a gold function; CodeScout-4B scores 56 on those vs 25 on the rest (`results/split_scores.csv`, `results/split_cis.csv`).
- Found, not submitted: 34% of gold functions appear in the agent's own tool output but are never submitted (`results/reward_breakdown.md`).
- For CodeScout-4B the checker and voting carry the gain; annotate and the recall prompt are redundant once both are in. The harness gains equally on leaky and non-leaky issues (`results/live_splits.md`).
- Live runs reproduce the released CodeScout-4B run within noise (`results/live_reproduction.md`).

## Setup

```sh
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # .venv/bin/pip on Linux/macOS
sh scripts/download_data.sh                      # ~950MB into data/raw/
```

## Run

```sh
python -m src.rescore   # re-score the 12 CodeScout setups, check vs paper -> results/
python -m src.labels    # leak / location-count labels -> splits/, audit sample -> results/
python -m src.split_scores  # every setup scored on every split -> results/split_scores.csv
python -m src.trajectory_review  # per-episode behavior stats + hand-annotated review sample -> results/
python -m src.trajectories       # discovery/commit stages per gold function -> results/
sh scripts/clone_repos.sh        # benchmark repos into data/repos/ (needed by the next three)
python -m src.checker            # offline submission checker on released predictions -> results/checker.md
python -m src.class_context      # class header shown vs naming errors -> results/
python -m src.selection_replay dev|eval  # selection rules for seen-but-unsubmitted functions -> results/selection_replay.md
python -m src.selector                   # learned selector over seen-but-unsubmitted functions -> results/selector.md
python -m src.costs              # turns, tool calls, tokens per episode -> results/costs.csv
python -m src.split_cis          # bootstrap CIs on leak gaps -> results/split_cis.csv
python -m src.reward_breakdown   # furthest stage reached per gold function -> results/reward_breakdown.md
python -m pytest
```

Live runs (CodeScout-4B / Qwen3-4B served with vLLM on Modal, inference only; needs a Modal account):

```sh
modal deploy live/modal_app.py
python live/launch.py verified 8 16      # 8 shards x 16 episodes; keep <=16 concurrent requests per GPU
python -m src.live_score data/live/codescout4b_verified verified   # score a live run vs the released run
python -m src.live_components --fetch    # retry / annotate / outline arms -> results/live_components.md
python -m src.vote_tuning                # best-of-N threshold tuned on SWE-smith -> results/vote_tuning.md
python -m src.ablation [--fetch]         # final harness + ablations, both models -> results/ablation.md
python -m src.live_splits                # live results by leak / count split -> results/live_splits.md
modal app stop cs593-codescout
```

## Layout

- `src/data.py`: loaders and gold extraction
- `src/scoring.py`: P/R/F1 at file, module and function level, matching CodeScout's reward
- `src/rescore.py`: re-scores the released eval rollouts
- `src/labels.py`: leak and count labels
- `src/trajectory_review.py`: parses eval trajectories into per-episode stats; writes `results/trajectory_review.md`
- `src/trajectories.py`: `parse_turns()` and discovery/commit stages per gold function
- `src/checker.py`: resolves submitted locations against the repo's AST at `base_commit` (no gold)
- `src/selection_replay.py`: candidate extractor and selection-rule replay
- `src/selector.py`: learned selector over the extracted candidates
- `live/`: Modal app serving the model plus the CodeScout agent loop (`modal_app.py`), harness components (`cs593_components.py`: retry, annotate, outline, recall), launcher and prompts
- `src/live_score.py`, `src/live_components.py`, `src/vote_tuning.py`, `src/ablation.py`, `src/live_splits.py`: scoring and analysis of live runs
- `splits/`: released labels (`labels_<bench>.jsonl`) and id lists (`<bench>_<split>.txt`, with split one of `leaky`, `nonleaky`, `f1`, `f2-3`, `f4plus`, `multi`)
- `docs/data_schema.md`: dataset schemas and quirks

## Label definitions

- **leaky**: any unqualified gold function name (`path.py:Class.method` -> `method`) of 4+ chars appears as a whole word (case-sensitive) in `problem_statement`.
- **count bucket**: number of gold functions (`edited_entities`), bucketed `0`, `1`, `2-3` or `4+`. Bucket `0` means no function gold; those instances score 0 function F1 under CodeScout's metric.
