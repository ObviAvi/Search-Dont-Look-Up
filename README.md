# Search, Don't Look Up

Measuring and reducing issue-text leakage in RL-trained code localization agents (CS593 ASE project).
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
python -m pytest
```

## Layout

- `src/data.py`: loaders and gold extraction
- `src/scoring.py`: P/R/F1 at file, module and function level, matching CodeScout's reward
- `src/rescore.py`: re-scores the released eval rollouts
- `src/labels.py`: leak and count labels
- `src/trajectory_review.py`: parses eval trajectories into per-episode stats; writes `results/trajectory_review.md`
- `splits/`: released labels (`labels_<bench>.jsonl`) and id lists (`<bench>_<split>.txt`, with split one of `leaky`, `nonleaky`, `f1`, `f2-3`, `f4plus`, `multi`)
- `docs/data_schema.md`: dataset schemas and quirks

## Label definitions

- **leaky**: any unqualified gold function name (`path.py:Class.method` -> `method`) of 4+ chars appears as a whole word (case-sensitive) in `problem_statement`.
- **count bucket**: number of gold functions (`edited_entities`), bucketed `0`, `1`, `2-3` or `4+`. Bucket `0` means no function gold; those instances score 0 function F1 under CodeScout's metric.
