# Learned selector

`python -m src.selector` (first run builds feature tables into `data/selector/`, ~10 min; later runs ~3 min).
Outputs: `results/selector_dev_grid.csv` (model × t × k on dev) and `results/selector_eval_scores.parquet` (episode × variant, frozen rule).

**Question** (design in `docs/plan.md`, Phase 4): can a classifier over trajectory evidence pick the seen-but-unsubmitted functions that are gold, where single hand-written rules couldn't (`results/selection_replay.md`)?

**Answer: no F1 gain.** The classifier ranks candidates well above chance (AUC 0.78-0.86), but its best candidate per episode is rarely likely enough to be gold to be worth adding. The threshold chosen on dev adds almost nothing, so on Verified and Pro the selector is a no-op for every CodeScout setup (ΔF1 = 0.0) and slightly negative for Claude and GPT-5 (−0.1, CI includes 0). Unlike the hand rules, it doesn't lower F1.

## Split

| | data | size | used for |
|---|---|---|---|
| train / dev | CodeScout-4B training rollouts on SWE-smith | 15,805 rollouts, 1,640 issues, 125 repos, 348,967 candidates (1.13% gold) | fitting, model choice, t and k, with 5-fold CV grouped by repo |
| test | released eval rollouts, Verified (500) and Pro (264) | CodeScout-4B main; Qwen3-4B, CodeScout-1.7B/14B, Claude 4.5, GPT-5 as transfer | one run of the frozen model and rule, with and without the checker |

No repo is shared between SWE-smith and Verified/Pro. Gold is used only for labels.

## Method

- Rows: "fresh" candidates from `extract_candidates()` (def line seen in tool output, not the same file + bare name as a submitted location). Label: the candidate's entity is in edited gold.
- 31 gold-free features: search evidence (outputs it appeared in, search hits, mentions in commands and outputs, file reads), relation to the submission (same file, same class, line distance to a submitted def), relation to the issue (name, name subwords, class, file in the issue), candidate (test file, private, dunder, class unknown, ...), and episode size.
- Models: logistic regression (imputer + scaler) and `HistGradientBoostingClassifier`.
- Rule: add the top k candidates with p ≥ t. Grid t ∈ 0.05..0.80, k ∈ {1, 2, 3}, chosen by issue-level ΔF1 on out-of-fold dev predictions.
- Frozen choice: **logreg, t = 0.45, k = 1** (logreg ranked slightly better than GBT out of fold).

## Results

Ranking (logreg; "top-1/top-5" = share of on-list gold ranked first / in the top 5 of its episode):

| | ROC-AUC | PR-AUC | base rate | gold top-1 | gold top-5 |
|---|---|---|---|---|---|
| dev (out of fold) | 0.856 | 0.076 | 1.1% | 22.6% | 62.6% |
| Verified, CodeScout-4B | 0.796 | 0.054 | 0.8% | 17.6% | 47.7% |
| Pro, CodeScout-4B | 0.776 | 0.146 | 3.7% | 11.0% | 38.3% |

Precision of the top-ranked candidates (CodeScout-4B, checker labels):

| | prec@1 | prec@3 | prec@5 | gold per episode in top 5 |
|---|---|---|---|---|
| Verified | 7.0% | 4.8% | 3.9% | 0.19 |
| Pro | 18.9% | 15.9% | 13.4% | 0.66 |

An addition raises F1 only if its chance of being gold is above roughly half the current F1 (15-25% here). Verified top-1 is at 7%; Pro top-1 is at the edge (19%). The model's probabilities agree: the top candidate's p has median 0.03 (Verified) / 0.05 (Pro) and 99th percentile 0.25 / 0.20, so t = 0.45 almost never fires.

F1 change with the frozen rule (function F1 ×100, paired bootstrap CI by issue):

| | base (raw) | Δ | base (checker) | Δ |
|---|---|---|---|---|
| Verified CodeScout-4B | 36.8 | 0.0 | 44.0 | 0.0 |
| Pro CodeScout-4B | 29.3 | 0.0 | 30.5 | 0.0 |
| dev (out of fold) | 49.0 | +0.01 [−0.01, 0.02] | n/a | n/a |
| Verified Claude 4.5 | 61.8 | −0.13 [−0.40, 0.13] | 62.5 | −0.13 [−0.40, 0.13] |
| Verified GPT-5 | 54.8 | −0.07 [−0.20, 0.00] | 56.2 | −0.07 [−0.20, 0.00] |

Every other setup × benchmark cell is 0.0 (no additions). All splits (leak, count) are 0.0 for CodeScout-4B.

Largest logreg weights (standardized): same file as a submission +0.50, name subwords in the issue +0.41, search hit in body +0.21, same class as a submission +0.20; class unknown −1.11 (can't score without the class, a dev label artifact), many candidates in the same file −1.07 (bulk dumps), line distance to a submitted def −0.81, test file −0.71.

## Reading

- **No free post-processing step.** The plan's first outcome (F1 gain with CI above 0) didn't happen. Gold is about 1 in 100 candidates on dev and Verified; a 0.8 AUC ranker lifts that to about 1 in 14 at the top on Verified, still far below breakeven.
- **The ranker does beat the hand rules at being safe**: they lost 1-37 points on Verified; the selector loses nothing because it knows when not to add.
- **Ledger implication** (plan outcome 2 vs 3): a top-5 shortlist holds 0.19 gold per episode on Verified (3.9% precision) and 0.66 on Pro (13.4%). For a live ledger to pay off, CodeScout-4B would need to pick from that list at ≥ 15-25% precision, i.e. 4-6× better than this classifier on Verified. That's unlikely for the model that didn't submit these functions in the first place. Pro is the only place a pilot is plausible.
- Where the remaining Part C headroom is: the other half of missing gold never reaches the candidate list (search), and naming (already taken by the checker).

## Caveats

- Dev lists are shorter than eval lists (median 15 vs 45), and the dev issues are synthetic SWE-smith bugs CodeScout-4B was trained on.
- Dev labels have no checker (no SWE-smith repos), so `?.method` candidates are always negative in training; with the checker some would be gold on eval. This biases toward not adding them.
- Only ΔF1 was used to pick t and k. Optimizing for ranking (e.g. LambdaRank) wouldn't change the conclusion, since precision at rank 1 is what limits F1.
