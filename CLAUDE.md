# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CS593 research project: "Search, Don't Look Up" (`CS59300ASE_Project_Proposal.pdf`). It measures and reduces issue-text leakage in RL-trained code localization agents, building on CodeScout (`CodeScout.pdf`, https://github.com/OpenHands/codescout).

- **Part A** (no GPU): label benchmark issues as leaky or non-leaky and by number of gold functions, then re-score the 12 released CodeScout eval setups on each split.
- **Part B** (GPU): continued RL training from CodeScout-4B, changing only the training data. This uses the external CodeScout/SkyRL codebase, which is not vendored here.

- **Part C** (agentic harness): keep the model fixed and change only the harness around it. The submission checker has been replayed offline (`results/checker.md`); live components still need the inference setup shared with Part B.

Status: Phases 0-2 are done. Phase 3 (diagnosis) is in progress: per-split scores, discovery/commit stages, the trajectory review, the checker replay and the selection-rule replay are done. The replay found no rule that gains, so the candidate ledger is deprioritized (`results/selection_replay.md`). **Next no-GPU Part C task: the reward-breakdown figure** (Part C work order in `docs/plan.md`). Part B (RL training) status isn't tracked in this file; check `docs/plan.md` and ask.

The midpoint report lives in Overleaf; don't add it to this repo (`report/` is gitignored for local copies). `archive/repoexplorer/` holds pre-proposal training-rollout scripts (not maintained).

## Commands

Use the project venv; the system Python may lack pytest. Paths below are for Linux/macOS/WSL; on Windows replace `.venv/bin/` with `.venv/Scripts/`.

```sh
uv venv && uv pip install -r requirements.txt   # or: python -m venv .venv && .venv/bin/pip install -r requirements.txt
. .venv/bin/activate                        # the download script needs the venv's `hf` on PATH
sh scripts/download_data.sh                 # ~950MB of HF datasets into data/raw/ (gitignored)
.venv/bin/python -m src.rescore         # re-score the 12 setups; exits non-zero unless all 216 paper values match
.venv/bin/python -m src.labels          # writes splits/ and results/leak_audit_sample.md
.venv/bin/python -m src.split_scores    # needs the two above; per-split metrics -> results/split_scores.csv
.venv/bin/python -m src.trajectories    # discovery/commit stages + behavior stats -> results/trajectory_*.parquet, gold_stages.parquet
.venv/bin/python -m src.trajectory_review   # per-episode stats + 16 hand-annotated failures -> results/episode_stats.parquet, trajectory_review.md
sh scripts/clone_repos.sh                   # ~2.2GB full clones of the 15 benchmark repos into data/repos/ (gitignored)
.venv/bin/python -m src.checker         # AST submission checker replayed on released predictions -> results/checker_*.parquet
.venv/bin/python -m src.class_context       # class header shown vs naming errors -> results/class_context.parquet (needs data/repos)
.venv/bin/python -m src.selection_replay dev    # selection rules on CodeScout-4B training rollouts -> results/selection_dev_*.parquet
.venv/bin/python -m src.selection_replay eval   # frozen rules on Verified/Pro, with and without checker (needs data/repos)
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_labels.py::test_whole_word_only
```

Run modules as `python -m src.<name>` from the repo root. `src` is a package with relative imports.

## Architecture

`src/data.py` → `src/scoring.py` → `src/rescore.py` / `src/labels.py`. Part C adds `src/trajectories.py` (`parse_turns()`), `src/checker.py` (`check_location()`), `src/class_context.py`, which uses both, and `src/selection_replay.py` (`extract_candidates()`: every `def` seen in tool output, gold-free). `src/trajectory_review.py` is a separate, older parser (Part A trajectory review); new code should use `parse_turns()`.

- `data.py`: paths to `data/raw/`, the benchmark and rollout loaders, and `parse_gold()`. Every metric and label is built on `parse_gold()`.
- `scoring.py`: `prf()` and `score_prediction()`, mirroring CodeScout's `compute_file_f1_score` and `multilevel_localization_f1_reward`.
- `rescore.py`: writes `results/per_instance_scores.parquet` (one row per setup × benchmark × instance; this is the input for Phase 3) and `results/overall.csv`. The `PAPER` dict holds CodeScout Tables 3-4 as the regression check.
- `labels.py`: writes `splits/labels_<bench>.jsonl` and the `splits/<bench>_<split>.txt` id lists.

## Conventions

Each of these was checked against the paper, and `src.rescore` breaks if one changes:

- **Gold** = `edited_entities` / `edited_modules` / `file`. `added_*` is ignored. The leak and count labels use the same edited-only gold; the user chose this deliberately over edited + added.
- F1, precision and recall are 0 when gold is empty or nothing matches. Verified has 46 issues with no function gold and Pro has 30; those always score 0 function F1.
- A benchmark instance with no rollout scores 0. Averages divide by the benchmark size.
- **Pro denominator:** the paper uses 266 instances, the HF dataset has 264, and 2 rollout ids have no gold. Columns prefixed `paper_*` divide by 264 + extras to match the paper. Plain columns use 264, and per-split analysis uses only benchmark instances.
- Stored rollout `prediction`s are scored as-is, including CodeScout's module quirk: `function_name="Class.method"` with an empty class yields the module `path:Class.method`, which never matches gold.
- `load_benchmark()` indexes by `instance_id` with the index name cleared, to avoid pandas merge ambiguity with the `instance_id` column.
- Leak rule: an unqualified gold function name (`path:Class.method` → `method`) of 4+ characters appears as a whole word, case-sensitive, in `problem_statement`. Known noise: dunders and common-word names such as `where`, `later` and `update`. Keep the rule; the hand audit in `results/leak_audit_sample.md` quantifies the noise.

`docs/plan.md` tracks each phase's status, the results tables, open decisions, and pending proposal edits. Update it when a phase step finishes.

`docs/data_schema.md` holds dataset schemas, CodeScout training and eval config details, and quirks: `*_without_reminder` setups almost never submit, and turn limits are 6 in the prompt but about 8 in training and 15 at eval.

## Decisions for Part B

- The turn budget is our choice (the professor confirmed 6 isn't required). Use the same budget with forced submission in training and eval, re-evaluate CodeScout-4B under it, and report F1 next to turns, tool calls and tokens per episode. Under a hard 6-turn cap CodeScout-4B's Verified function F1 is about 35.4, not 36.8.
- Continue training CodeScout-4B with LoRA for ~100 steps (about 300 total), not a new base from scratch (decided 2026-11-01). Budget: $800 in credits (~270-400 H100-hours).
- Keep CodeScout's reward and advantage setup (no std normalization) unchanged in every arm unless a change is justified by data and piloted. The professor flagged reward design as risky.
- The proposal plans 16 issues × 4 rollouts per step; CodeScout-4B used 8 × 8.
