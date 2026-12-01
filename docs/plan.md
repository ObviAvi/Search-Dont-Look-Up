# Plan and status

Last updated 2026-11-29. Status: **done**, **in progress**, **todo**.

Related docs: `docs/data_schema.md` (dataset schemas and quirks), `CLAUDE.md` (commands and conventions).

---

## What we're targeting

Leakage is one of three CodeScout-4B weaknesses the project addresses. Each gets a Part A diagnostic and a Part B intervention.

| weakness | evidence so far | Part A diagnostic | Part B intervention |
|---|---|---|---|
| **1. Leakage**: test and training issues often name the gold function, so scores overstate search ability | 38% of Verified and 46% of SWE-smith issues are leaky. CodeScout-4B scores 56.4 leaky vs 24.6 non-leaky on Verified. | per-split scores (done); counterfactual masked eval (below) | masked-issue arm |
| **2. Multi-location retrieval**: misses when the fix touches several functions | CodeScout-4B on Verified: function F1 45.8 / 31.1 / 13.4 and recall 0.46 → 0.09 across 1 / 2-3 / 4+ functions. Even Claude gets 34.7 on 4+. The paper's own Figure 2 example finds 1 of 2 gold functions. | per-bucket scores (done); discovery vs commit stages (done, `results/trajectory_analysis.md`) | multi-location arm; prompt-only check |
| **3. Undertrained**: CodeScout-4B trained on only 1,640 randomly sampled issues out of 39K, and much of that gave no signal | Only 4.2% of the available issues were used, and only 1,091 (2.8%) produced any learning signal. 35% of groups were zero-signal, mostly because every attempt was already perfect, and 78% of those were leaky issues. Reward was still rising at step 200, and 12% of rollouts never submit and are loss-masked. | training-rollout analysis (done) | continued training on fresh issues; difficulty filtering; masking (turns too-easy leaky issues into useful ones); forced submission |

CodeScout-4B training data usage (from `CodeScout_Training_Rollouts`):

| | count | share |
|---|---|---|
| SWE-smith issues available | 39,287 | 100% |
| issues CodeScout-4B trained on (random sample) | 1,640 | 4.2% |
| issues with at least one informative group | 1,091 | 2.8% |
| issues never seen | 37,647 | 95.8% |

Groups by reward pattern (1,979 issue-step groups, 8 attempts each):

| group type | groups | share leaky |
|---|---|---|
| informative (attempts got different rewards) | 1,286 | 40% |
| all attempts perfect (reward 3.0), too easy | 409 | **78%** |
| all attempts got the same partial reward | 178 | 38% |
| all attempts scored 0, too hard | 106 | 19% |
| overall | 1,979 | 46% |

This links weaknesses 1 and 3. Most wasted groups were too easy rather than too hard, and the too-easy ones are mostly leaky issues where the model greps the name and gets a perfect score. Masking those issues should turn some of them into informative groups. The difficulty-filtering step in Phase 5 can measure this directly: the zero-signal rate on masked vs original leaky issues.

CodeScout-4B training reward by step (training rollouts, so different issues each step):

| steps | total reward (max 3) | function F1 |
|---|---|---|
| 1-25 | 1.61 | 0.37 |
| 76-100 | 1.84 | 0.51 |
| 151-175 | 2.08 | 0.55 |
| 176-200 | 2.11 | 0.58 |

Over the last 100 steps, function F1 was still gaining about 6 points per 100 steps.

**Consequence of weakness 3 for Part B:** because CodeScout-4B saw so little data and stopped while still improving, the control arm (100 more steps, same kind of data) will probably improve on its own. So:
- Every arm's gain must be measured against the control, never against CodeScout-4B. The "beat CodeScout-4B" gates will be easy to pass and mean little.
- Arm-vs-control differences will be smaller than arm-vs-CodeScout-4B differences. That makes the power check in Open decisions important.

---

## Phase 0: setup (done)

- Git repo, `.venv`, `requirements.txt`, `.gitignore`, `scripts/download_data.sh`.
- Six OpenHands HF datasets (~950MB) are in `data/raw/`, which is gitignored.
- CodeScout code is public: https://github.com/OpenHands/codescout @ `f25decf9` (SkyRL + Ray, GSPO, full fine-tuning). Not vendored here.

Training rollout stats (`CodeScout_Training_Rollouts`):

| model | issues | steps | rollouts / issue | zero-signal groups |
|---|---|---|---|---|
| CodeScout-4B | 1,640 | 200 | 8 | 35.0% |
| CodeScout-14B | 9,760 | 300 | 4 | 65.4% |

The 4B row confirms the proposal's 1,640 issues and 35% zero-signal groups.

---

## Phase 1: scoring harness (done)

`python -m src.rescore` scores each released trajectory's final `prediction` against gold. Output: `results/per_instance_scores.parquet`.

- **Check:** all 216 values in CodeScout Tables 3-4 match to within 0.01 (12 setups × 2 benchmarks × P/R/F1 × file/module/function).
- **Matching rules** (needed to reproduce the paper):
  - gold = `edited_*` only
  - F1 is 0 when gold is empty
  - an instance with no rollout scores 0
  - Pro divides by 266: the HF dataset has 264, plus 2 rollout ids with no gold
- **The 12 setups:**
  - base Qwen3 1.7B / 4B-Instruct / 14B / 32B
  - CodeScout 1.7B / 1.7B-RFT / 4B / 14B
  - Claude Sonnet 4.5 and GPT-5, each with and without the submit reminder

The reminder decides whether the frontier models submit at all (Verified):

| setup | submitted an answer | function F1 |
|---|---|---|
| Claude, no reminder | 4 / 498 (0.8%) | 0.4 |
| Claude, with reminder | 489 / 499 (98%) | 61.8 |
| GPT-5, no reminder | 16 / 499 (3.2%) | 2.6 |
| GPT-5, with reminder | 461 / 495 (93%) | 54.8 |

The frontier baselines are the `with_reminder` setups. CodeScout and the base Qwen models never get a reminder.

---

## Phase 2: labels and splits (done)

`python -m src.labels` writes `splits/labels_<bench>.jsonl` plus id lists `splits/<bench>_<split>.txt` (`leaky`, `nonleaky`, `f1`, `f2-3`, `f4plus`, `multi`).

**Leak rule:** an issue is leaky if an unqualified gold function name (`path:Class.method` → `method`) of 4+ chars appears in `problem_statement` as a whole word, case-sensitive.

**Gold:** `edited_entities` only, the same gold the metric scores (decided 2026-10-28). Added functions are excluded because they don't exist in the repo before the fix and the metric never scores them.

| | Verified | Pro | SWE-smith (39,287) | SWE-smith (1,640 used) |
|---|---|---|---|---|
| leaky | 192 (38.4%) | 65 (24.6%) | 46.5% | 46.4% |
| non-leaky | 308 | 199 | | |
| 0 gold fns | 46 | 30 | 1,318 | 60 |
| 1 fn | 335 | 48 | 29,154 | 1,193 |
| 2-3 fns | 82 | 78 | 6,837 | 303 |
| 4+ fns | 37 | 108 | 1,978 | 84 |
| multi (2+) | 119 | 186 | 22.4% | 23.6% |

Proposal numbers that change under edited-only gold:

| stat | proposal | now |
|---|---|---|
| leaky, Verified / Pro / SWE-smith | 41% / 27% / 50% | 38% / 25% / 47% |
| non-leaky, Verified / Pro | ~290 / 194 | 308 / 199 |
| multi-function, Verified / Pro | 138 / 217 | 119 / 186 |
| Pro multi-function share | 82% | 70% |

Known label noise: dunder names (19 Verified issues are leaky only through a dunder) and common-word names such as `where`, `later`, `display`, `update`. The hand audit is pending: `results/leak_audit_sample.md` holds 25 leaky and 25 non-leaky issues per benchmark.

---

## Phase 3: diagnosis (in progress)

### Per-split scores (done)

`python -m src.split_scores` writes `results/split_scores.csv`: every setup × split × benchmark (Verified, Pro, pooled), P/R/F1 at all levels. Pro here divides by 264.

Function F1, Verified:

| setup | all | leaky (192) | non-leaky (308) | gap | 1 fn (335) | 2-3 (82) | 4+ (37) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (base) | 13.3 | 24.1 | 6.5 | 17.6 | 15.6 | 15.7 | 3.1 |
| Qwen3-14B | 16.1 | 33.5 | 5.2 | 28.3 | 19.7 | 15.6 | 4.4 |
| Qwen3-32B | 24.0 | 51.5 | 6.8 | 44.7 | 30.8 | 18.3 | 4.8 |
| CodeScout-1.7B | 28.2 | 47.2 | 16.4 | 30.8 | 35.1 | 24.8 | 8.8 |
| CodeScout-4B | 36.8 | 56.4 | 24.6 | 31.8 | 45.8 | 31.1 | 13.4 |
| CodeScout-14B | 40.3 | 62.8 | 26.3 | 36.5 | 50.8 | 31.1 | 15.5 |
| GPT-5 (reminder) | 54.8 | 69.6 | 45.6 | 24.0 | 67.6 | 46.3 | 25.7 |
| Claude 4.5 (reminder) | 61.8 | 78.2 | 51.5 | 26.7 | 75.4 | 52.9 | 34.7 |

Function F1, Pro:

| setup | all | leaky (65) | non-leaky (199) | gap | 1 fn (48) | 2-3 (78) | 4+ (108) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (base) | 8.2 | 14.5 | 6.1 | 8.4 | 16.0 | 10.9 | 5.0 |
| Qwen3-32B | 12.4 | 29.0 | 7.0 | 22.0 | 21.3 | 13.5 | 11.1 |
| CodeScout-4B | 29.2 | 45.3 | 24.0 | 21.3 | 47.9 | 40.0 | 21.4 |
| CodeScout-14B | 29.0 | 45.5 | 23.6 | 21.9 | 50.0 | 34.2 | 23.9 |
| GPT-5 (reminder) | 36.1 | 54.5 | 30.1 | 24.4 | 40.6 | 51.2 | 33.3 |
| Claude 4.5 (reminder) | 42.6 | 55.7 | 38.3 | 17.4 | 61.1 | 55.6 | 36.8 |

Function F1, Verified + Pro pooled:

| setup | all (764) | leaky (257) | non-leaky (507) | gap | 1 fn (383) | 2-3 (160) | 4+ (145) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (base) | 11.5 | 21.7 | 6.3 | 15.4 | 15.7 | 13.4 | 4.5 |
| CodeScout-4B | 34.2 | 53.6 | 24.4 | 29.2 | 46.1 | 35.4 | 19.3 |
| CodeScout-14B | 36.4 | 58.4 | 25.2 | 33.2 | 50.7 | 32.6 | 21.7 |
| Claude 4.5 (reminder) | 55.1 | 72.5 | 46.4 | 26.2 | 73.6 | 54.2 | 36.2 |

RL widens the leak gap on single-function issues (leaky-minus-non-leaky function F1):

| | Qwen3-4B (base) | CodeScout-4B | ratio | n leaky / non-leaky |
|---|---|---|---|---|
| Verified | 17.9 | 32.7 | 1.8× | 144 / 191 |
| Pro | 6.2 | 50.3 | (too few) | 13 / 35 |
| pooled | 16.5 | 34.0 | 2.1× | 157 / 226 |

The proposal says the gap goes 0.18 → 0.36 ("roughly doubles"). Verified gives 0.18 → 0.33; pooled gives about 2×.

Where the RL gain comes from (Verified, Qwen3-4B → CodeScout-4B, +23.5 function F1):

| split | share of issues | F1 gain | contribution to the overall gain |
|---|---|---|---|
| leaky | 38.4% | +32.3 | +12.4 (53%) |
| non-leaky | 61.6% | +18.1 | +11.2 (47%) |

So about half of the RL gain comes from the 38% of issues that name their gold function. RL also helps non-leaky issues.

The gap and the ratio tell different stories (Verified):

| setup | gap (leaky − non-leaky) | ratio (leaky ÷ non-leaky) |
|---|---|---|
| Qwen3-4B (base) | 17.6 | 3.7× |
| Qwen3-14B (base) | 28.3 | 6.4× |
| Qwen3-32B (base) | 44.7 | 7.6× |
| CodeScout-4B | 31.8 | 2.3× |
| CodeScout-14B | 36.5 | 2.4× |
| GPT-5 (reminder) | 24.0 | 1.5× |
| Claude 4.5 (reminder) | 26.7 | 1.5× |

- The absolute gap grows with RL, but it grows even more with model size and no RL at all.
- By ratio, RL made the two splits more even: non-leaky improved 3.8× and leaky 2.3×.
- Frontier models have a 24-27 point gap too, so leaky issues are simply easier.
- Correlations alone can't support "RL learns a shortcut". The counterfactual masked eval below is the causal test.

Name use on leaky Verified issues:
- CodeScout-4B's first-turn commands include the leaked name 89% of the time, and 73% of its submissions are only named functions.
- Submitting exactly the named gold functions would score 91.6 function F1, against CodeScout-4B's 56.4. So the model uses names, but not perfectly.
- Grepping a name the issue gives you is the right move. The problem is that leaky issues don't test search, and training on them gives less search signal.

Other findings:
- Every setup does better on leaky issues, frontier models included.
- Larger base models rely on names even more: Qwen3-32B has the largest gap (44.7) and barely beats 4B on non-leaky (6.8).
- Multi-function issues are hard for everyone. Even Claude drops to 34.7 on 4+ functions.
- Recall for CodeScout-4B on Verified falls from 0.46 (1 fn) to 0.09 (4+), matching the proposal's 0.47 → 0.09.

### Counterfactual masked eval (todo, GPU inference only)

**What:** take every leaky test issue (192 Verified + 65 Pro = 257) and make a masked copy: gold function and file names are replaced with natural descriptions using the Phase 5 masking pipeline, and everything else stays the same. Run models on both the original and masked versions, then compare each issue with its own masked copy.

**Why it's useful:**
1. **It's the causal test the correlations can't give.** Leaky and non-leaky issues differ in many ways (specificity, tracebacks, gold count). Comparing an issue with its own masked copy holds everything fixed except the names, so the score drop is how much the model depends on the names.
2. **It tests the RL claim fairly.** If CodeScout-4B drops more than base Qwen3-4B, RL increased name reliance, a claim that stands up to review, unlike "the gap doubled". If it drops less, RL improved search, and the paper's framing changes.
3. **It validates the masking pipeline before training depends on it.** Phase 5 trains on masked issues, so masking has to remove the hint without making the task impossible:

   | outcome on masked leaky issues | what it means |
   |---|---|
   | F1 falls to about the non-leaky level | mask works: hint removed, task still solvable |
   | F1 barely moves | mask still gives the answer away (descriptions too specific) |
   | F1 falls to near 0, below non-leaky | mask destroys needed information, so masked training issues would be unsolvable and turn into zero-signal groups |

4. **It gives Part B a prediction to test.** The masked arm should shrink the original-vs-masked drop compared with the control.
5. **It covers multi-location too.** Split the drop by count bucket to see whether masking hurts multi-function issues more.
6. **It adds hard eval cases.** 257 masked issues require search. This is secondary evidence only, because the masked arm trains on masked-style text and gets a style advantage on them.

**Design:**
- Models: base Qwen3-4B and CodeScout-4B (required); CodeScout-14B (cheap); Claude 4.5 with reminder (optional, API cost). Claude shows how much a strong searcher depends on names.
- Run both the original and masked versions on our own infrastructure, under CodeScout's original eval protocol. Don't pair our masked runs with the released trajectories: the infrastructure and sampling would differ between the two halves.
- 3 samples per issue per version.
- Metric: per-issue paired difference (original − masked) in function and file F1. Bootstrap CIs, per model and per count bucket.
- Masking removes file names too (same as the training arm), so the drop measures name dependence in general, not just function-name dependence.
- Cost: about 257 × 2 × 3 ≈ 1.5K rollouts per model, inference only.

**Dependencies:** Phase 4 inference setup (vLLM + OpenHands-Bash scaffold + repo checkouts at `base_commit`) and Phase 5 step 3 (the masking pipeline). Both now move earlier in the schedule.

### Phase 3 todo
- [ ] Counterfactual masked eval (above). This is now the headline Part A result.
- [ ] Decide whether to drop the zero-gold-function issues from function-level split comparisons (see Open decisions).
- [ ] Bootstrap CIs on the leak gaps and bucket differences.
- [x] Discovery vs commit (`python -m src.trajectories`, write-up in `results/trajectory_analysis.md`). Per gold function: missed_file / file_seen / file_read / def_seen / submitted. CodeScout-4B has the gold `def` in its tool output but doesn't submit it for 34% of gold functions on Verified (40% Pro), more than it submits (27%). Oracle-adding those gives 36.8 → 58.0 Verified function F1. This supports the proposal's "found but not submitted" claim.
- [x] Hand-read 16 failing non-leaky CodeScout-4B trajectories (professor's request). Main failures: wrong qualifier on the right function (11% of predictions; remapping gives 36.8 → 44.6 Verified F1), `rg --type f` killing ~1.6 calls per trajectory, issue-vocabulary-only search (82.5% of non-leaky grep patterns vs Claude's 52%), under-submission on 4+ (1.8 predicted vs 8.1 gold). These motivate the agentic-harness track.
- [x] Submission checker replayed offline (`src/checker.py`, `results/checker.md`): AST canonicalization of submitted locations, no gold. CodeScout-4B Verified function F1 36.8 → 44.0 (+7.2, CI [5.3, 9.6]); Pro +1.3; Claude +0.8. First component of the agentic-harness track.
- [ ] Reward breakdown: where CodeScout loses reward.
- [ ] Name-only baseline on the leaky split: submit the functions named in the issue.
- [ ] Hand audit of `results/leak_audit_sample.md`.

---

## Turn-limit protocol (findings feeding Part B)

CodeScout's prompt says 6 turns for 4B models (4 for others). The paper never justifies the number or tests other budgets.

| where | actual cap | enforced? |
|---|---|---|
| system prompt | 6 | no, it's an instruction |
| training (4B rollouts) | about 8 | yes; rollouts that don't submit are loss-masked |
| eval, open models | 15 | yes; chosen so base models aren't penalized for ignoring the prompt |
| eval, closed models | 6 | yes, plus the reminder for `with_reminder` |

CodeScout-4B training rollouts, by turns used:

| turns used | rollouts | submitted |
|---|---|---|
| 3-6 | 12,502 | ~99% |
| 7 | 1,057 | 95% |
| 8 | 2,152 | 25% |

About 12% of training rollouts never submit, and those carry no learning signal.

Eval behavior (Verified):

| model | finished within 6 turns | notes |
|---|---|---|
| base Qwen3-4B | 350 / 493 (71%) | 26 episodes hit the 15-turn cap |
| CodeScout-4B | 454 / 494 (92%) | mostly 4-5 turns, about 10 commands per episode |
| CodeScout-14B | 492 / 494 at exactly 4 | one command per turn; supports the proposal's "fixed command sequence" claim |

Episodes over 6 turns are scored normally. If those 40 CodeScout-4B episodes on Verified scored 0, function F1 would fall from 36.78 to 35.42.

---

## Phase 4: training infra (todo, GPU)

- Get CodeScout-4B training running with LoRA r16 on 4×H100. CodeScout used 8×H100 split half inference and half training, so the split needs adjusting.
- Settings: 32K context, 16 issues × 4 rollouts per step (CodeScout used 8 × 8), about 100 steps.
- Shared baseline for all runs:
  - **hard 6-turn limit with forced submission on turn 6, in training and eval** (decided)
  - small penalty for failed commands
  - check that submitted functions exist, with one retry
  - relabel the mislabeled `rm_*` issues
- Keep CodeScout's advantage setup in every arm: reward minus group mean, no std normalization. The paper's ablation shows std normalization alone changes Pro function F1 by about 3 points.
- Pilot of 5-10 steps. Verify the reward curve moves.
- Re-evaluate CodeScout-4B under the hard 6-turn protocol as the real baseline (inference only).

## Phase 5: training data (todo)

1. Dev set first: about 200 issues from SWE-smith repos held out of training. The 128 SWE-smith repos don't overlap with the eval benchmarks.
2. Fresh pool = SWE-smith minus the 1,640 CodeScout-4B issues minus the dev repos. `splits/labels_swe_smith.jsonl` already has the leak and count labels.
3. Masking pipeline:
   - replace gold function and file names, tracebacks included, with natural descriptions
   - keep the rest of the traceback and the test names
   - verify: the leak detector finds 0% leaky on the masked set, a diff check shows only names changed, and a hand audit passes
4. Difficulty filtering: CodeScout-4B, 4 attempts on about 5K fresh issues (plus masked versions of the leaky ones). Keep mixed-reward issues and log the zero-signal fraction.
5. Multi-location sampler: oversample 2+ function issues, preferring `pr` instances over `combine_module` ones.

## Phase 6: training runs (todo)

Priority order:
1. Control, seed 1
2. Masked arm
3. Control, seed 2 (noise floor)
4. Multi-location arm

Pick checkpoints on the dev set only. Log generated tokens and GPU-hours for every stage.

## Phase 7: evaluation (todo)

- Benchmarks: Pro, Verified, and a SWE-rebench slice (issues created after Qwen3-4B's release, from repos not in SWE-smith).
- 3 samples per instance; all metrics on all splits; paired bootstrap CIs; hard splits also pooled across Verified and Pro.
- Baselines:
  - base Qwen3-4B with the original and edited prompt
  - CodeScout-4B under both protocols
  - A2Agent and FastContext reported numbers
  - Claude / GPT-5 (`with_reminder`) from the released trajectories
  - the name-only rule on the leaky split
- Prompt-only check: remove "prioritize precision" and ask the model to list every location.
- Success gates:
  - masked arm beats control on non-leaky function F1, with a CI that excludes 0 and a gap larger than the seed-to-seed spread
  - overall function F1 at or above CodeScout-4B under the same protocol
  - function precision at or above CodeScout-4B

## Part C: agentic harness (offline checker and selection replay done, live todo)

Keep the weights fixed (CodeScout-4B main, base Qwen3-4B second, one stronger model to see whether gains hold) and change only the harness. Question: which gaps can a harness close without training, and do harness and training gains add up? Evidence: `results/trajectory_analysis.md`, `results/checker.md`.

### Checker policy (proposed, confirm before Phase 4)

- **Training:** reject an invalid name with a retry message ("`handle` isn't in this file; did you mean `Command.handle`?"). Don't silently correct names before computing reward, or the model is never penalized for sloppy naming. `check_location` in `src/checker.py` can implement Phase 4's "submitted functions exist" check.
- **Evaluation:** apply the post-hoc rewrite to every model, baselines included, and report every result with and without it. With the checker, CodeScout-4B's Verified function F1 to beat is 44.0 (released, looser-protocol runs; the hard-cap value must be re-measured).
- Compare training arms only with the same checker setting.
- **State up front:** part of the +7.2 is an exact-match scoring artifact, since a downstream model could probably resolve many of these names. It improves naming, not search, and doesn't close the leak gap (+10.1 leaky, +5.5 non-leaky; Pro only +1.3).

CodeScout-4B's submitted function locations on Verified (from a one-off analysis, no saved script):

| outcome | share |
|---|---|
| valid as submitted | 72% |
| fixed by rewrite | 14% |
| ambiguous name, wrong file or missing file; a retry could target these | ~5% |
| function not in that file (hallucinated, or one the fix adds) | 8% |

### Work order

No GPU:
- [x] Offline selection-rule replay (`src/selection_replay.py`, `results/selection_replay.md`). **No rule gains F1**: for CodeScout-4B (with checker) the best rule is `grep_def` at −1.3 [−2.5, 0.0] on Verified, and on Pro it is `same_class` at +0.9 [−0.6, 2.3]. Candidate lists have a median of 45 (Verified) / 37 (Pro) functions and hold 46% / 47% of the unsubmitted gold (file + name). Only 1-6% of the functions a rule adds on Verified are gold. Oracle ceiling with the checker: 44.0 → 58.2 Verified, 30.5 → 55.8 Pro. Recommendation: don't build the full ledger now. At most run a cheap live pilot (pruned list on the final turn, SWE-smith dev set, require at least 25% precision on additions), and put the time into search.
- [ ] Reward-breakdown figure (also a Phase 3 todo): missed file / file seen / file read / def seen / wrong name / correct, by leak and count split. Uses `gold_stages.parquet` and the checker outputs.

Live, on the inference setup shared with Parts A and B:
- [ ] Reproduction gate: CodeScout-4B near 36.8 Verified function F1 under CodeScout's eval protocol. Then measure the hard 6-turn baseline. The 35.4 figure only zeroes released episodes over 6 turns, so forced submission may give a different number.
- [ ] Checker with one retry.
- [ ] Scoped search and file outlines: label search hits with their enclosing class and function; replace 500-line dumps with an outline plus targeted reads.
- [ ] Candidate ledger: list every function seen, choose on the last turn. Oracle ceiling 36.8 → 58.0. Deprioritized by the selection replay; pilot only (see above).
- [ ] Hypothesis-first search plus repo map: the component expected to narrow the leak gap. Test on non-leaky and masked issues.
- [ ] Multi-location: the prompt-only check (Phase 7), then sibling/caller expansion.
- [ ] Best harness on the Part B checkpoints.

If time is short, cut sibling/caller expansion first; keep hypothesis-first search. Low priority: rewriting `rg --type f` (the midpoint report found it doesn't lower F1, which supersedes its rank in `trajectory_analysis.md`), per-directory budgets, MCTS.

### Offline selection-rule replay: design

Question: without gold or model calls, can a simple rule recover some of the seen-but-unsubmitted functions? For each released trajectory, list every function seen in tool output, add those a rule picks to the submitted answer, and re-score. Run it with the checker applied and without.

Needs `data/raw/`; add `data/repos/` if class names are resolved from the repo. `def_seen_in()` in `src/trajectories.py` only tests for known gold names, so the candidate list needs a new extractor that finds every `def` and its file and class (and must not use gold). Reuse `parse_turns()`, `src/scoring.py`, and the checker's index for canonical names.

Rules, fixed in advance and all reported. Also submit:
1. functions whose `def` line appeared in a targeted grep
2. methods in the same class as a submitted one that a search also hit
3. functions seen in 2+ separate outputs
4. functions whose name shares words with the issue (likely favors leaky issues)
5. everything seen (recall limit)

Report:
- function precision, recall and F1, by leak and count split, with paired bootstrap CIs on the change
- **candidate list length, and how often each gold function is on it.** This is the main input to the ledger decision.

Reading the result:
- a rule gains F1 → free component, and the baseline the live ledger must beat
- no rule gains, but short lists hold most missing gold → build the live ledger
- lists are huge, or gold is rarely on them → skip the ledger, put the time into search

Avoid tuning on test: develop on CodeScout-4B's training rollouts (`CodeScout_Training_Rollouts/CodeScout_4B`), then run the frozen rules once on Verified and Pro. They include tool output: at steps 180-200, 1,351 of 1,352 rollouts have it, over 169 issues. Caveats: only 34 of those issues have 2+ gold functions, so include earlier steps for multi-location; the issues were trained on; and the SWE-smith repos aren't in `data/repos/`, so class names must come from tool output there.

Limit: this can't show how the model behaves when handed the list.

### Evaluation rules

- Tune prompts and settings only on the SWE-smith dev set (Phase 5 step 1), never on Verified or Pro. Exception: the selection-rule replay develops on the training rollouts, as above.
- Add components one at a time, then remove each from the full harness.
- Components that add model calls are compared against best-of-N with location voting at the same token budget. Report turns, calls and tokens.
- Report precision and recall; function precision should stay at or above CodeScout-4B under the same protocol (40.7 in the released runs).
- Success: higher non-leaky function F1 than CodeScout-4B at the same turn budget, with a paired CI that excludes 0.

## Phase 8: write-up and split release (todo)

---

## Open decisions

1. **Zero-gold-function issues in the non-leaky split** (46 Verified, 30 Pro). They always score 0 function F1, which pulls non-leaky down and inflates the gap. Dropping them moves CodeScout-4B's Verified non-leaky F1 from 24.6 to 28.9 and its gap from 31.8 to about 27.5. Recommendation: drop them for function-level split comparisons and keep them in "all" so it still matches the paper.
2. **Same issues vs difficulty filtering:** the masked arm is filtered on its masked versions, so different issues survive. Recommendation: train both arms on the intersection (issues with mixed rewards both masked and unmasked).
3. **"No teacher model" vs LLM rewriting** for masking: say explicitly that the LLM rewrites data only. Pick the model and budget.
4. **Definition of "surfaced"** for discovery rate: resolved for now as "the `def name` line appears in tool output tied to the gold file" (`src/trajectories.py`). Stricter variant (grep hits only) is also reported.
5. **Compute budget:** roughly 20K rollouts for difficulty scoring plus about 6.4K per run × 4 runs, plus evals and about 1.5K rollouts per model for the masked eval. Confirm the H100-hours available.
6. **Power check before the full runs.** CodeScout-4B was still improving, so the control will gain on its own and the masked-vs-control difference may be only 1-2 F1 points. That's on about 430 pooled non-leaky issues (excluding zero-gold) with unknown seed-to-seed variance. Use the pilot to estimate seed spread, then decide whether two control seeds are enough or whether to trade the multi-location arm for a third seed.
7. **Turn budget for Part C.** Part B is fixed at a hard 6. The professor said 6 turns isn't required. Recommendation: 6 for the main comparison, with a budget sweep (e.g. 4, 6, 10) as secondary.
8. **Checker policy** (Part C): agree on it before training starts.

## Proposal edits to make

- Leak and count numbers: use the edited-only table in Phase 2.
- RL gap: "0.18 → 0.33 on Verified (about 2× pooled)" instead of "0.18 → 0.36".
- Pro size: the paper uses 266; the HF dataset has 264.
- "Qwen3-4B (base)" is Qwen3-4B-Instruct-2507.
- Batch size: CodeScout-4B used 8 × 8; 16 × 4 is a deliberate change.
- Forced submission replaces CodeScout's loss masking of non-submitting rollouts.
- Shared baseline: add "turn limit enforced at 6 in both training and evaluation (CodeScout prompts for 6 but allows about 8 in training and 15 at evaluation)."
- Targets of 36.8 / 29.0 / 40.7 assume CodeScout's loose protocol. Under a hard 6-turn cap, CodeScout-4B scores about 35.4 on Verified.
- 14B "fixed command sequence": back it with the eval data (exactly 4 turns, one command each, on 492/494 issues). The paper only says it uses `rg` and `sed`.
- Optional sharper framing: "53% of RL's Verified gain comes from the 38% of issues that name their gold function."
- Soften "RL roughly doubles this gap": the gap also grows with model size, with no RL involved, and by ratio RL narrows it (3.7× → 2.3×). Lead with the counterfactual masked eval once it exists.
- Frame leakage as a training and evaluation problem (leaky issues don't test or train search), not as the model cheating. Grepping a name the issue gives you is the right move.
- State all three targets up front (leakage, multi-location, undertraining), and cite paper Appendix B for the unsaturated reward curves.
- Undertraining: add "only 1,091 of the 1,640 issues (2.8% of the pool) produced any learning signal; 78% of the all-perfect groups were leaky issues". This links the waste claim to leakage.
