# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CS593 research project: "Search, Don't Look Up" (`CS59300ASE_Project_Proposal.pdf`). It measures issue-text leakage and other failures in RL-trained code localization agents, then improves a fixed CodeScout-4B with tooling around the model, building on CodeScout (`CodeScout.pdf`, https://github.com/OpenHands/codescout).

- **Part A** (no GPU): label benchmark issues as leaky or non-leaky and by number of gold functions, then re-score the 12 released CodeScout eval setups on each split.
- **Part B** (RL training): **dropped 2026-12-01 for time.** No LoRA, no from-scratch runs, no reward changes. Don't propose training work.
- **Part C** (main track): keep CodeScout-4B's weights fixed and change only what's around it: name/path fixes (checker), choosing among seen-but-unsubmitted functions (learned selector, ledger), context management, prompt and sampling changes. Offline pieces run on the released trajectories; live pieces need CodeScout-4B served on one GPU (inference only).

Status: Phases 0-2 are done. Phase 3 (diagnosis) is done, including the reward breakdown (`results/reward_breakdown.md`) and a first-pass label audit (`results/leak_audit.md`: Verified leaky ~97% precise, Pro ~20% noise). Phase 4 (offline tooling): the checker replay is done (+7.2 Verified F1), and the selection-rule replay found no fixed rule that gains (`results/selection_replay.md`), and the learned selector ranks well but gives no F1 gain (`results/selector.md`), so the live ledger is dropped. First live round done (`results/live_components.md`): retry no effect, annotate +4.5 raw / +1.5 with checker on Verified, outline hurts, best-of-5 majority no effect, but best-of-N with a SWE-smith-chosen threshold gains on both benchmarks (`results/vote_tuning.md`; union of 2 samples +2.2 to +3.3). Round 2 (`results/round2.md`): annotate + best-of-3 union + checker reaches 47.90 Verified / recall+annotate 36.88 Pro (+4.0 / +7.6 over the 1-run baseline with checker). Base Qwen3-4B (`results/qwen4b.md`): same tooling helps more (checker +10.6, best-of-3 +9), reaching 33.2 Verified vs CodeScout-4B's raw 38.6. The live loop (`live/`, Modal) reproduces CodeScout-4B on Verified: live baseline 39.77 function / 69.90 file F1, within noise of the released run on shared instances (`results/live_reproduction.md`); compare components against the live run, not 36.78. By split (`results/live_splits.md`): CodeScout-4B's tooling gains are equal on leaky and non-leaky issues (leak gap unchanged); base Qwen3-4B's are mostly on leaky ones. Hypothesis-first search, the turn sweep and the ledger were dropped for time (2026-12-02). Final ablation (`results/ablation.md`, `python -m src.ablation`): full harness +9.3 Verified / +9.5 Pro on CodeScout-4B (checker and voting carry it; annotate and recall redundant once both are in), +23.5 / +16.9 on base Qwen3-4B (every component matters); base Qwen + harness 37.2 Verified ~ CodeScout-4B single raw run 38.6. Remaining: the presentation and report.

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
.venv/bin/python -m src.costs           # turns, tool calls, tokens per episode for all 12 setups -> results/costs.csv
.venv/bin/python -m src.split_cis       # bootstrap CIs on leak gaps, count buckets, RL effect on the gap -> results/split_cis.csv
.venv/bin/python -m src.name_only       # gold-free name-only baseline (needs data/repos, ~4 min) -> results/name_only_scores.parquet
.venv/bin/python -m src.trajectories    # discovery/commit stages + behavior stats -> results/trajectory_*.parquet, gold_stages.parquet
.venv/bin/python -m src.trajectory_review   # per-episode stats + 16 hand-annotated failures -> results/episode_stats.parquet, trajectory_review.md
sh scripts/clone_repos.sh                   # ~2.2GB full clones of the 15 benchmark repos into data/repos/ (gitignored)
.venv/bin/python -m src.checker         # AST submission checker replayed on released predictions -> results/checker_*.parquet
.venv/bin/python -m src.class_context       # class header shown vs naming errors -> results/class_context.parquet (needs data/repos)
.venv/bin/python -m src.selection_replay dev    # selection rules on CodeScout-4B training rollouts -> results/selection_dev_*.parquet
.venv/bin/python -m src.selection_replay eval   # frozen rules on Verified/Pro, with and without checker (needs data/repos)
.venv/bin/python -m src.selector               # learned selector: dev CV on training rollouts, frozen eval on Verified/Pro (needs data/repos; caches data/selector/)
modal deploy live/modal_app.py && python live/launch.py verified 8 16   # live CodeScout-4B on Modal (8 shards x 16 episodes, <=16 req/GPU); see results/live_reproduction.md
.venv/bin/python -m src.live_score data/live/codescout4b_verified verified   # score a live run vs the released rollouts
.venv/bin/python -m src.live_components --fetch   # Phase 6 arms vs live baseline (Verified + Pro) -> results/live_components.*
.venv/bin/python -m src.vote_tuning              # best-of-N vote threshold chosen on SWE-smith, applied to the live samples
.venv/bin/python -m src.ablation [--fetch]       # final harness + one-component-removed ablations, both models -> results/ablation.*
.venv/bin/python -m src.live_splits              # live results by leak / count split -> results/live_splits.{csv,md}
.venv/bin/python -m src.reward_breakdown         # furthest stage per gold function, incl. checker-fixable names (needs data/repos)
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_labels.py::test_whole_word_only
```

Run modules as `python -m src.<name>` from the repo root. `src` is a package with relative imports.

## Architecture

`src/data.py` → `src/scoring.py` → `src/rescore.py` / `src/labels.py`. Part C adds `src/trajectories.py` (`parse_turns()`), `src/checker.py` (`check_location()`), `src/class_context.py`, which uses both, and `src/selection_replay.py` (`extract_candidates()`: every `def` seen in tool output, gold-free), and `src/selector.py` (classifier over those candidates). `src/trajectory_review.py` is a separate, older parser (Part A trajectory review); new code should use `parse_turns()`.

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

## Decisions for Part C

- No training (decided 2026-12-01). Every intervention keeps CodeScout-4B's weights fixed.
- Live runs reproduce CodeScout-4B (gate passed 2026-12-02, `results/live_reproduction.md`). Keep ≤16 concurrent requests per GPU; more corrupts tool calls.
- The turn budget is our choice (the professor confirmed 6 isn't required). Report F1 next to turns, tool calls and tokens per episode. Under a hard 6-turn cap CodeScout-4B's Verified function F1 is about 35.4, not 36.8.
- Tune only on SWE-smith (training rollouts or a dev set), never on Verified or Pro. Freeze, then run once on the benchmarks.
- Report every result with and without the offline checker. Components that add model calls are compared against best-of-N with location voting at the same token budget.
- Inference compute: $400 Modal credits, with $10K AWS credits as backup.
