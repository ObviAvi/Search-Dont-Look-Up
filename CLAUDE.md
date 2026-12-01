# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CS593 research project: "Search, Don't Look Up" (`CS59300ASE_Project_Proposal.pdf`). It measures and reduces issue-text leakage in RL-trained code localization agents, building on CodeScout (`CodeScout.pdf`, https://github.com/OpenHands/codescout).

- **Part A** (no GPU): label benchmark issues as leaky or non-leaky and by number of gold functions, then re-score the 12 released CodeScout eval setups on each split.
- **Part B** (GPU): continued RL training from CodeScout-4B, changing only the training data. This uses the external CodeScout/SkyRL codebase, which is not vendored here.

Phases 0-2 are done: data download, scoring harness, labels and splits. Phase 3 (diagnosis) is in progress: per-split scores and the trajectory review are done; discovery/commit rates, bootstrap CIs, the qualifier-loss table and the name-only baseline remain. Phase 4+ (GPU training) has not started. The midpoint report is in `report/`; `archive/repoexplorer/` holds pre-proposal training-rollout scripts (not maintained).

## Commands

Windows dev box. Use the project venv; the system Python lacks pytest.

```sh
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
sh scripts/download_data.sh                 # ~950MB of HF datasets into data/raw/ (gitignored)
.venv/Scripts/python -m src.rescore         # re-score the 12 setups; exits non-zero unless all 216 paper values match
.venv/Scripts/python -m src.labels          # writes splits/ and results/leak_audit_sample.md
.venv/Scripts/python -m src.split_scores    # needs the two above; per-split metrics -> results/split_scores.csv
.venv/Scripts/python -m src.trajectory_review    # needs rescore + labels; episode stats + results/trajectory_review.md
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m pytest tests/test_labels.py::test_whole_word_only
```

Run modules as `python -m src.<name>` from the repo root. `src` is a package with relative imports.

## Architecture

`src/data.py` → `src/scoring.py` → `src/rescore.py` / `src/labels.py`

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
