# Search, Don't Look Up

Measuring issue-text leakage and other failures in RL-trained code localization agents, and improving a fixed CodeScout-4B with tooling around the model (CS593 ASE project).
See `CS59300ASE_Project_Proposal.pdf`.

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
python -m src.live_score data/live/<tag> verified   # score a live Modal run (live/) vs the released CodeScout-4B run
python -m pytest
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
- `splits/`: released labels (`labels_<bench>.jsonl`) and id lists (`<bench>_<split>.txt`, with split one of `leaky`, `nonleaky`, `f1`, `f2-3`, `f4plus`, `multi`)
- `docs/data_schema.md`: dataset schemas and quirks

## Label definitions

- **leaky**: any unqualified gold function name (`path.py:Class.method` -> `method`) of 4+ chars appears as a whole word (case-sensitive) in `problem_statement`.
- **count bucket**: number of gold functions (`edited_entities`), bucketed `0`, `1`, `2-3` or `4+`. Bucket `0` means no function gold; those instances score 0 function F1 under CodeScout's metric.
