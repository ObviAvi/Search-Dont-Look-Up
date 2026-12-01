# Offline selection-rule replay

`python -m src.selection_replay dev` (training rollouts, ~10s) and `python -m src.selection_replay eval` (Verified + Pro, needs `data/repos/`, ~45s).
Outputs: `results/selection_{dev,eval}_scores.parquet` (rollout × rule × variant) and `results/selection_{dev,eval}_gold.parquet` (one row per gold function).

**Question** (design in `docs/plan.md`, Part C): without gold or model calls, can a simple rule recover the functions an agent saw but didn't submit? The answer decides whether the live candidate ledger is worth building.

**Answer: no rule helps.** For CodeScout-4B every rule lowers function F1 on Verified, and none gains on Pro overall. The missing gold is often on the candidate list (about half of it), but each list has 37-45 candidates, and only 1-6% of the functions a rule adds on Verified are gold. The oracle ceiling is large (Verified 44.0 → 58.2 with the checker), so the problem is selection, which these heuristics can't do.

## Method

**Candidate extractor** (`extract_candidates`, no gold, no repo). It collects every `def` line in terminal output, along with:
- its file: from a path prefix in grep output, an rg heading line, or the single file the command names.
- its qualifier (`f` or `Class.method`): from the `class`/`def` headers above it. It uses line numbers when the output has them (`rg -n`, `sed -n 'a,bp'`, `cat`, `head`, `cat -n`) and order within one contiguous output otherwise. Headers can come from any output in the same trajectory. Methods whose class header never appeared get class `?` and are submitted as `file:method`.
- its evidence: which outputs showed it, whether a search matched the def line, and whether a search matched a line in its body.

Validation against `gold_stages.parquet`: of the gold functions labeled `def_seen`, the extractor lists 98-100% by file and bare name (CodeScout-4B: 97.9% Verified, 99.8% Pro). The exact qualifier is right for 82% (Verified) and 96% (Pro). Large Verified files such as django's `query.py` are read in chunks that miss the class header. The checker variant fixes most of these from the repo.

**Rules.** Fixed in advance; each adds candidates to the submitted locations:

| rule | adds |
|---|---|
| `grep_def` | def line was a match (not context) in a search whose command names the function |
| `same_class` | method of a class that has a submitted method in the same file, with a search match on its def line or in its body |
| `multi_seen` | def line appeared in 2+ separate tool outputs |
| `issue_words` | a name subword (snake/camel split, 4+ chars, not a stopword) appears in the issue |
| `all_seen` | every candidate (recall limit) |

- A candidate with the same file and bare name as a submitted location is never added. Fixing a qualifier is the checker's job, and allowing it here would mix the two effects.
- Rollouts that never submitted stay empty.
- `checker` variant: base and additions both go through `check_location` (`canon_drop`).
- CIs are paired bootstrap over issues (2,000 resamples). In dev, rollouts are averaged per issue first.

**Protocol.**
- Dev: all 15,805 CodeScout-4B training rollouts over 1,640 SWE-smith issues. Tool output is present at every step, not only steps 180-200 as the plan assumed. Base F1 rebuilt from `localization_finish` matches the logged `entity_reward` on all but 9 rollouts.
- The rules were not changed after dev.
- One extractor fix came after the first eval run. rg's heading-mode output (a bare `path.py` line, then `ln:text` lines) was being dropped, which gave CodeScout-14B exactly 0 on two rules. This was a parsing bug, not a rule change. Dev and eval were both re-run, and dev moved by 0.3 points at most.

## Results: CodeScout-4B

Function F1 ×100. Base, then the change from base with its 95% CI.

**With checker** (base matches `results/checker.md`):

| | base | grep_def | same_class | multi_seen | issue_words | all_seen |
|---|---|---|---|---|---|---|
| Verified all | 44.0 | −1.3 [−2.5, 0.0] | −4.8 [−6.7, −3.1] | −11.0 | −25.4 | −36.8 |
| Verified non-leaky | 30.1 | −0.5 [−1.2, 0.3] | −2.8 [−5.1, −0.7] | −6.6 | −15.0 | −24.6 |
| Verified leaky | 66.4 | −2.5 [−5.4, 0.4] | −8.1 | −18.1 | −42.1 | −56.4 |
| Verified 4+ fns | 21.8 | −0.3 | +2.6 [−0.3, 6.1] | −6.2 | −6.7 | −11.5 |
| Pro all | 30.5 | −0.1 [−0.9, 0.6] | +0.9 [−0.6, 2.3] | −3.5 [−5.8, −1.3] | −9.4 | −17.5 |
| Pro non-leaky | 25.0 | −0.1 | +0.8 [−0.6, 2.2] | −2.5 | −7.3 | −13.2 |
| Pro 4+ fns | 22.9 | +0.3 | **+2.8 [0.8, 5.0]** | **+4.1 [1.7, 6.8]** | +1.8 [−1.5, 4.9] | −2.9 |

**Raw** (no checker; base matches the paper's 36.8 / 29.3): same pattern. On Verified, `grep_def` is −1.2 [−2.4, 0.0] and the other rules are lower. On Pro, `same_class` is +1.1 [−0.4, 2.6].

**Dev** (SWE-smith training rollouts, raw; base 49.0): `grep_def` −1.5, `same_class` −3.9, `multi_seen` −9.3, `issue_words` −23.5, `all_seen` −36.1. All CIs exclude 0. In the dev 4+ bucket (84 issues), `grep_def`, `same_class` and `multi_seen` are within +0.2 to +0.4, and `issue_words` and `all_seen` are lower.

**What the rules add** (CodeScout-4B, checker):

| | Verified: added per issue | Verified: % gold | Pro: added per issue | Pro: % gold |
|---|---|---|---|---|
| grep_def | 0.7 | 4.0 | 0.1 | 18.8 |
| same_class | 1.0 | 5.6 | 0.8 | 23.7 |
| multi_seen | 4.9 | 1.4 | 3.3 | 10.7 |
| issue_words | 10.2 | 1.4 | 7.9 | 8.3 |
| all_seen | 50.0 | 0.8 | 42.5 | 3.8 |

An added function raises F1 only if its chance of being gold is above roughly half the current F1, which here is 15-25%. On Verified every rule is far below that. On Pro only `same_class` comes close, and only on multi-function issues.

## Candidate lists (the input to the ledger decision)

| CodeScout-4B | Verified | Pro |
|---|---|---|
| candidates per rollout, median (p90) | 45 (95) | 37 (86) |
| gold not submitted, on list (exact / file + name) | 38% / 46% | 45% / 47% |
| ... non-leaky | 43% / 49% | 40% / 41% |
| ... leaky | 32% / 42% | 57% / 60% |
| ... 4+ fns | 31% / 38% | 44% / 46% |
| oracle ceiling: add on-list gold, raw (exact / loose) | 36.8 → 50.5 / 58.0 | 29.3 → 54.4 / 56.2 |
| oracle ceiling, with checker | 44.0 → 58.2 / 63.9 | 30.5 → 55.8 / 57.4 |

The loose raw ceiling on Verified (58.0) matches the def_seen oracle in `results/trajectory_analysis.md`.

Other models (median list length; share of missing gold on the list, file + name): Claude 4.5 has 10-13 candidates and 33-37%; CodeScout-14B has 32-39 and 37-40%; Qwen3-4B has 2 and 12-20%. RL-trained CodeScout reads much more code than Claude but selects from it much worse. On the dev set lists are shorter (median 15) and hold 43% of the missing gold.

## Reading

Against the decision rule in the plan:
- **No rule gains F1** (Verified, Pro overall, dev). There is no free component, and the baseline the live ledger must beat is the plain submission.
- **The lists are not short.** About 40-45 candidates hold about half the missing gold, roughly 1 gold per 50 candidates on Verified. That is between the plan's "build the ledger" case (short lists, most gold on them) and its "skip" case (huge lists, gold rarely on them).
- The headroom is real (+14 Verified, +25 Pro with an oracle), but it depends entirely on discrimination these surface features can't provide. A live ledger pays off only if the model, given the list, picks much better than 5-20% per addition.

**Recommendation:** don't build the full ledger now. If it's tested at all, make it a cheap live pilot on the SWE-smith dev set after the reproduction gate. Show the model a pruned list (e.g. candidates from files it read) on its final turn, and require at least 25% precision on its additions before investing more. Put the main Part C time into search (scoped search and hypothesis-first search), which also addresses the half of the missing gold that never reaches the list.

**Exploratory, not a finding:** `same_class` and `multi_seen` gain on Pro 4+ (+2.8, +4.1, CIs exclude 0). This does not replicate on Verified 4+ (`multi_seen` −6.2) or dev 4+ (+0.2), it is one of about 70 split × rule cells, and the gold count isn't known at inference time. It is consistent with sibling expansion for multi-location issues having some value, which the live sibling/caller component would test.

## Caveats

- Without a repo (dev, and the raw variant), methods whose class header was never seen are submitted as `file:method` and can't match gold. This lowers the raw variant's added precision. The checker variant corrects it, and the conclusions hold under both.
- Dev issues were trained on, and the SWE-smith gold is synthetic (`func_pm_*`, `combine_*`). Dev lists are shorter than eval lists.
- This replay can't show how the model behaves when handed the list (plan's stated limit).
- `rg --type f` failures, clipped outputs and multi-file `cat a b` reads are skipped or partly parsed. Extractor recall on gold `def_seen` (98-100%) bounds the loss.
