# RepoExplorer (archived)

Pre-proposal exploration (Sep 30 - Oct 4), copied from the old `CS593-RepoExplorer` folder. Not maintained; not imported by `src/`.

- `extract_features.py`: per-rollout features for CodeScout 4B/14B training rollouts
- `report.py`: training curves, failure taxonomy, leaky vs non-leaky, bug type, zero-variance GRPO groups, tool use -> `report.txt`
- `difficulty.py`: step-adjusted difficulty, test-retest, proxy model over all SWE-smith instances
- `eval_check.py`: same checks on Verified eval trajectories

Differences from `src/`:
- gold is edited + added entities (`src/` uses edited only)
- ad hoc P/R/F1, not CodeScout's scorer, so numbers won't match `results/`
- paths point at the old `data/` layout, not `data/raw/`
