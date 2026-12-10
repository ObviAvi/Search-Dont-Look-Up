# Plan and status

Last updated 2026-12-02. Status: **done**, **in progress**, **todo**.

Related docs: `docs/data_schema.md` (dataset schemas and quirks), `README.md` (commands and label definitions).

**Scope change (2026-12-01): no training.** Part B (RL training of CodeScout-4B, LoRA or from scratch) is dropped for lack of time. The project is now Part A (diagnosis of the released CodeScout data) plus Part C: improve a fixed CodeScout-4B with tooling around it (name/path fixes, selection of seen-but-unsubmitted functions, context management, prompt and sampling changes). RQ4 (masked training) is dropped. The old training plan is in git: `git show 1dd788d:docs/plan.md`.

---

## Professor feedback (2026-10-31)

| feedback | what it means now |
|---|---|
| 1. We may start from a better base model, comparing improvement over our own base | Moot: no training. |
| 2. The 6-turn limit isn't required; make reasonable choices and do a fair cost/turn comparison with CodeScout | Applies to the live eval (Open decisions 3). Report F1 next to turns, tool calls, and generated tokens per episode, and compare with CodeScout at a matched budget. |
| 3. A null result is still a finding if we explain why | Applies to each Part C component (Phase 7). Part A plus diagnosed Part C results is a complete project. |
| 4. Reward design is hard; be careful | Moot: no training, so no reward changes. |

---

## What we're targeting

Three CodeScout-4B weaknesses from Part A, plus naming errors found in the trajectory review. Part C targets them with the model fixed.

| weakness | evidence so far | Part A diagnostic | Part C intervention (no training) |
|---|---|---|---|
| **1. Leakage**: test and training issues often name the gold function, so scores overstate search ability | 38% of Verified and 46% of SWE-smith issues are leaky. CodeScout-4B scores 56.4 leaky vs 24.6 non-leaky on Verified. | per-split scores (done) | hypothesis-first search plus repo map (the only component aimed at search on non-leaky issues) |
| **2. Multi-location retrieval**: misses when the fix touches several functions | CodeScout-4B on Verified: function F1 45.8 / 31.1 / 13.4 and recall 0.46 → 0.09 across 1 / 2-3 / 4+ functions. Even Claude gets 34.7 on 4+. The paper's own Figure 2 example finds 1 of 2 gold functions. | per-bucket scores (done); discovery vs commit stages (done, `results/trajectory_analysis.md`) | prompt-only check; best-of-N location voting; learned selector and ledger; sibling/caller expansion |
| **3. Naming**: right function, wrong or missing qualifier or path | ~9 F1 points lost on Verified; 28% of CodeScout-4B's submitted function locations don't exist as written | trajectory review (done) | submission checker (offline done: 36.8 → 44.0), live checker with retry |
| **4. Undertrained**: CodeScout-4B trained on only 1,640 randomly sampled issues out of 39K, and much of that gave no signal | Only 4.2% of the available issues were used, and only 1,091 (2.8%) produced any learning signal. 35% of groups were zero-signal, mostly because every attempt was already perfect, and 78% of those were leaky issues. Reward was still rising at step 200. | training-rollout analysis (done) | none (finding only; fixing it needs training) |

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

This links weaknesses 1 and 4. Most wasted groups were too easy rather than too hard, and the too-easy ones are mostly leaky issues where the model greps the name and gets a perfect score.

CodeScout-4B training reward by step (training rollouts, so different issues each step):

| steps | total reward (max 3) | function F1 |
|---|---|---|
| 1-25 | 1.61 | 0.37 |
| 76-100 | 1.84 | 0.51 |
| 151-175 | 2.08 | 0.55 |
| 176-200 | 2.11 | 0.58 |

Over the last 100 steps, function F1 was still gaining about 6 points per 100 steps.

---

## Phase 0: setup (done)

- Git repo, `.venv`, `requirements.txt`, `.gitignore`, `scripts/download_data.sh`.
- Six OpenHands HF datasets (~950MB) are in `data/raw/`, which is gitignored.
- CodeScout code is public: https://github.com/OpenHands/codescout @ `f25decf9` (SkyRL + Ray, GSPO, full fine-tuning). Not vendored here. Its eval scaffold defines the prompt and tools the live loop (Phase 5) must reproduce.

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
- Correlations alone can't support "RL learns a shortcut". Without training we can't run the masked-arm test; state this as a limitation. The inference-only masked eval (optional, Phase 6) is the remaining causal check.

Name use on leaky Verified issues:
- CodeScout-4B's first-turn commands include the leaked name 89% of the time, and 73% of its submissions are only named functions.
- Submitting exactly the named gold functions would score 91.6 function F1, against CodeScout-4B's 56.4. So the model uses names, but not perfectly.
- Grepping a name the issue gives you is the right move. The problem is that leaky issues don't test search, and training on them gives less search signal.

Other findings:
- Every setup does better on leaky issues, frontier models included.
- Larger base models rely on names even more: Qwen3-32B has the largest gap (44.7) and barely beats 4B on non-leaky (6.8).
- Multi-function issues are hard for everyone. Even Claude drops to 34.7 on 4+ functions.
- Recall for CodeScout-4B on Verified falls from 0.46 (1 fn) to 0.09 (4+), matching the proposal's 0.47 → 0.09.

### Trajectory review (done)

`python -m src.trajectory_review` writes `results/episode_stats.parquet` (per-episode behavior for base 4B, CodeScout-4B, CodeScout-14B and Claude) and `results/trajectory_review.md` (16 CodeScout-4B episodes on non-leaky or multi-function issues, mostly failures, each with hand notes).

Failure modes seen in the 16, with rates over all CodeScout-4B episodes that have function gold (Verified + Pro, n = 682):

| failure mode | in the 16 | rate across all episodes | notes |
|---|---|---|---|
| **Under-submits on multi-function issues** | all 10 multi-fn episodes submit exactly 1 location | 73% of multi-fn episodes submit ≤1 function; mean 1.56 submitted | Main driver of weakness 2. Fits "prioritize precision" in the prompt. |
| **Right name, wrong qualifier** (missing class, parent vs subclass, importing file instead of defining file) | 6 | 23% of zero-F1 episodes | Strict vs lenient F1 on Verified issues with function gold: CodeScout-4B 40.5 strict, 49.6 ignoring class, 52.4 name only. Base 4B: 14.6 → 27.2. Claude: 68.0 → 69.6. About 9 points of CodeScout-4B's F1 are lost to qualification alone. |
| **Broken `rg --type f`** (confusing `find -type f`; always errors) | 8 | 18% of all CodeScout-4B commands; 53% of episodes. Base 4B, 14B and Claude: ~0. | Learned during RL: 0.6% of training commands at steps 1-25, ~30% by steps 151-200. No reward cost because a parallel valid call usually covers it, so mean F1 is the same with or without it (0.38 vs 0.39). Sometimes it kills the decisive search (sphinx-9602, django-16631). |
| **Stops at the symptom**: user-facing API or top traceback frame, never traces callees | 4 | not measured | `Axes.hist`, `QuerySet.update`, `BlockMatrix._blockmul`, a driver `batch_import`. |
| **Found but not submitted**: gold def shown in output, something else submitted | 7 | gold def surfaced in 65% of zero-F1 episodes (heuristic, overcounts same-named defs) | Supports the proposal's ">40% found but not submitted". Stricter version done: 34% of gold functions on Verified (40% Pro) are def_seen but not submitted (`results/trajectory_analysis.md`). |
| **Repeats a failed or empty command** | 6 | 12% of non-leaky episodes have an exact repeat | Includes 6× `cat` of a hallucinated path (django-13112). Doesn't adapt after errors. |
| **Submits a function that doesn't exist** (invented name, or a method the fix adds) | 2 | 10% of submitted functions never appear as a `def` in any output | An existence check catches these and some qualifier misses. |
| **Context floods** (`sed -n '1,2000p'`, `rg -A 500 -B 500`) | 5 | not measured | Ignores the prompt's 100-line chunk rule. |
| **Runs past 6 turns** | 2 (9 and 14 turns) | 10-15% | Scored normally under CodeScout's eval. |

Other:
- **Gold granularity.** sphinx-8475 submits `check_uri`, a function nested inside the gold `check_thread`, and scores 0. Gold credits enclosing methods. Worth counting how often this happens.
- **Scaffold noise on Pro.** Every CodeScout-4B Pro episode (and 29% of 14B ones) has tool outputs prefixed with `[Previous command outputs are truncated...]` plus PS1 JSON. Verified, base 4B and Claude are clean. This is an eval-infra artifact in the released runs; our re-eval should check for it.
- `rg --type f` doesn't hurt mean F1. A tool-side rewrite could remove it, but it's low priority.

Implications:
- The qualifier loss is the cheapest gain available: the checker (Phase 4) recovers +7.2 on Verified without changing search. Report every result with and without it.
- Under-submission is the main multi-location failure. The prompt-only check and best-of-N voting (Phase 6) test it cheaply.
- Most non-leaky failures aren't "never found the file": the gold file appeared in output in 83% of zero-F1 episodes. They're selection and naming errors after search, which the checker, selector and ledger target. Only hypothesis-first search targets search itself.

### Counterfactual masked eval (dropped 2026-11-01; optional again)

Run each model on leaky issues and on copies with the gold names masked, and compare. Dropped on 2026-11-01 because the masked training arm would test the hypothesis. With training dropped, this inference-only eval is the only causal test of name reliance left, so it is an optional Phase 6 item if time remains. It needs a masking pipeline. Full design: `git show 285e800:docs/plan.md`.

### Phase 3 todo
- [x] Zero-gold-function issues: dropped from function-level split comparisons, kept in "all" (decided 2026-12-02, Open decision 1).
- [x] Bootstrap CIs on the leak gaps and bucket differences (`python -m src.split_cis`, `results/split_cis.csv`; stratified bootstrap, 2,000 resamples). Every model's leak gap excludes 0 on Verified, Pro and pooled, in both variants (all issues / zero-gold dropped). CodeScout-4B Verified: +31.8 [24.0, 40.0], +27.5 [18.9, 35.9] with zero-gold dropped. RL's effect on the gap (CodeScout-4B minus Qwen3-4B per issue, leaky minus non-leaky): +14.2 [6.3, 22.3] Verified, +12.9 [3.2, 22.5] Pro, +10.7 [3.7, 17.7] pooled with zero-gold dropped; for 14B it doesn't survive dropping zero-gold (+4.3 [−1.8, 10.4] pooled). The 1.7B pair is uninformative (base Qwen3-1.7B scores ~0). Count buckets: F1(1) − F1(4+) excludes 0 for every model on Verified and pooled; F1(1) − F1(2-3) for CodeScout-4B is +14.8 [6.1, 23.1] Verified but not significant on Pro.
- [x] Discovery vs commit (`python -m src.trajectories`, write-up in `results/trajectory_analysis.md`). Per gold function: missed_file / file_seen / file_read / def_seen / submitted. CodeScout-4B has the gold `def` in its tool output but doesn't submit it for 34% of gold functions on Verified (40% Pro), more than it submits (27%). Oracle-adding those gives 36.8 → 58.0 Verified function F1. This supports the proposal's "found but not submitted" claim.
- [x] Hand-read 16 failing non-leaky CodeScout-4B trajectories (professor's request). Main failures: wrong qualifier on the right function (11% of predictions; remapping gives 36.8 → 44.6 Verified F1), `rg --type f` killing ~1.6 calls per trajectory, issue-vocabulary-only search (82.5% of non-leaky grep patterns vs Claude's 52%), under-submission on 4+ (1.8 predicted vs 8.1 gold). These motivate the agentic-harness track.
- [x] Submission checker replayed offline (`src/checker.py`, `results/checker.md`): AST canonicalization of submitted locations, no gold. CodeScout-4B Verified function F1 36.8 → 44.0 (+7.2, CI [5.3, 9.6]); Pro +1.3; Claude +0.8. First component of the agentic-harness track.
- [x] Turns, tool calls and tokens per episode for every setup (`python -m src.costs`, `results/costs.csv`, per episode in `results/costs_episodes.parquet`). CodeScout-4B on Verified: 4.8 turns, 9.3 terminal calls, 57.8K prompt tokens summed over calls, 455 completion tokens, final context median 15.9K (p95 32.8K). On Pro: 5.8 turns, 11.3 calls, 77.8K prompt tokens. CodeScout-14B is cheaper than 4B (4.0 turns, 3.0 calls, 34.4K prompt tokens on Verified) and scores higher; Claude (with reminder) uses 52.2K prompt and 3.2K completion tokens. `qwen3_1_7b` logs one token entry per episode, so its token columns undercount (flagged as `token_mismatch`). This is the matched-budget baseline for retry and best-of-N.
- [x] Reward breakdown (`python -m src.reward_breakdown`, `results/reward_breakdown.md`). CodeScout-4B Verified gold functions: 26.6% correct, 5.5% wrong name (checker recovers), 29.3% def seen but not submitted, 8.5% file read, 17.0% file seen, 13.1% file missed. Non-leaky: def seen 35.6% vs correct 20.8%. Pro: def seen 39.5%.
- [x] Name-only baseline (`python -m src.name_only`, `results/name_only_scores.parquet`). Gold-free: identifiers from the issue matched to `def`s in non-test repo files at `base_commit`, submitted if a name has at most K defs (K fixed at 1 and 3, not tuned); `code` mode keeps only code-like identifiers. On Verified leaky issues `code_k1` gets 34.3 function F1 (P 31.5, R 52.5) with no search, against CodeScout-4B's 56.4 (P 62.0, R 55.1): name lookup alone nearly matches CodeScout-4B's leaky recall, and the gap is precision. Pro leaky: 28.8 vs 45.3. Ceiling (`oracle`, the leaked gold names exactly): 91.6 Verified leaky, 54.3 Pro leaky. Non-leaky is 0 by construction.
- [x] Leak-label audit, first pass (`results/leak_audit.md`): every leaky issue typed by match kind, the 47 prose-only or dunder-only ones read by hand. Verified leaky precision about 97% (4-5 wrong: kwargs like `serialize=False`, SQL "join"); dunders are not noise on Verified. Pro leaky about 20% noise (13 of 65, generic words in spec-style issues), so Pro gaps are underestimates. About 4% of Verified non-leaky name a short gold function (`fit(`, `get(`). A person could still spot-check `leak_audit_sample.md`.

---

## Turn-limit protocol (findings for the live eval)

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

Per-episode cost on Verified (`results/episode_stats.parquet`):

| model | mean turns | mean commands |
|---|---|---|
| base Qwen3-4B | 6.3 | 7.9 |
| CodeScout-4B | 4.9 | 9.3 |
| CodeScout-14B | 4.0 | 3.0 |
| Claude 4.5 (reminder) | 5.9 | 11.3 |

The professor confirmed (2026-10-31) we don't have to cap at 6, as long as the budget is reasonable and we compare cost per turn fairly with CodeScout. See Open decisions 3.

---

## Part C: improve a fixed CodeScout-4B

Keep the weights fixed (CodeScout-4B main, base Qwen3-4B second, one stronger model to see whether gains hold) and change only what happens around the model: what it sees, how its answer is checked, and how answers are chosen. Evidence: `results/trajectory_analysis.md`, `results/checker.md`, `results/selection_replay.md`.

## Phase 4: offline tooling (in progress, no GPU)

Works on the released trajectories; no model calls.

- [x] **Submission checker** (`src/checker.py`, `results/checker.md`). AST canonicalization of submitted locations at `base_commit`, no gold: rewrite unique path suffixes, split `Class.method`, move inherited methods to the defining base class, resolve unique names, map nested defs to the enclosing function. CodeScout-4B Verified function F1 36.8 → 44.0 (+7.2, CI [5.3, 9.6]); Pro +1.3; Claude +0.8. Part of the +7.2 is an exact-match scoring artifact, since a downstream model could probably resolve many of these names. It improves naming, not search, and doesn't close the leak gap (+10.1 leaky, +5.5 non-leaky).
- [x] **Selection-rule replay** (`src/selection_replay.py`, `results/selection_replay.md`). **No rule gains F1**: for CodeScout-4B (with checker) the best rule is `grep_def` at −1.3 [−2.5, 0.0] on Verified, and on Pro it is `same_class` at +0.9 [−0.6, 2.3]. Candidate lists have a median of 45 (Verified) / 37 (Pro) functions and hold 46% / 47% of the unsubmitted gold (file + name). Only 1-6% of the functions a rule adds on Verified are gold. Oracle ceiling with the checker: 44.0 → 58.2 Verified, 30.5 → 55.8 Pro.
- [x] **Learned selector** (`src/selector.py`, `results/selector.md`, design below). **No F1 gain**: ranks well (AUC 0.80 Verified, 0.78 Pro) but the top candidate is gold only 7.0% (Verified) / 18.9% (Pro) of the time, below the 15-25% breakeven; the dev-tuned rule (logreg, t 0.45, k 1) almost never adds, so ΔF1 is 0.0 for CodeScout-4B with and without the checker. A top-5 shortlist holds 0.19 gold per episode on Verified, 0.66 on Pro: a ledger pilot is plausible only on Pro.
- [ ] **Drop selector** (mirror of the above): predict which submitted locations are wrong and drop low-confidence ones. Function precision is 49.1 with the checker.
- [x] **Reward breakdown** (`src/reward_breakdown.py`, `results/reward_breakdown.md`): see Phase 3 todo.

CodeScout-4B's submitted function locations on Verified (from a one-off analysis, no saved script):

| outcome | share |
|---|---|
| valid as submitted | 72% |
| fixed by rewrite | 14% |
| ambiguous name, wrong file or missing file; a retry could target these | ~5% |
| function not in that file (hallucinated, or one the fix adds) | 8% |

### Learned selector: design

Question: can a classifier over trajectory evidence pick the seen-but-unsubmitted functions that are gold, where single hand-written rules couldn't?

- **Rows:** one per candidate (a function whose `def` appeared in tool output but wasn't submitted), from `extract_candidates()`. Dev: the 15,805 CodeScout-4B training rollouts, about 45 candidates each.
- **Label:** 1 if the candidate is in the issue's edited gold functions. Gold is used only for dev labels.
- **Features** (gold-free, from the trajectory):
  - search evidence: outputs it appeared in, def line matched by a search, body matched by a search
  - relation to the answer: same file or class as a submitted location, name appears in a submitted function's body, line distance to a submitted def
  - relation to the issue: name or subword in the issue, file named in the issue, in an issue traceback
  - how it was found: first turn seen, targeted read vs bulk dump, number of distinct searches hitting it, search pattern made of issue words
  - candidate: test file, private, dunder, class unknown
  - episode: candidates, locations submitted, turns
  - not allowed: the leaky label or anything else computed from gold
- **Model:** tabular, CPU only (~700K rows, ~20-30 features). Adds scikit-learn to `requirements.txt`.
  - logistic regression on standardized features first (readable weights; stop here if it ranks gold well)
  - then `HistGradientBoostingClassifier` (feature interactions, no extra dependency)
  - class weights for imbalance (positives are a few percent of rows); report PR-AUC, not accuracy
  - LightGBM `lambdarank` grouped by episode only if the classifier ranks poorly within episodes
  - not planned: a neural cross-encoder over issue + function text (needs training and GPU time); fallback only if the tree model is weak
- **Decision:** add candidates with probability above threshold t, at most 1-2 per episode. An addition raises F1 only when its chance of being gold is above roughly half the current F1 (15-25% here).
- **Protocol:** choose features, model and t on dev with folds grouped by issue and repo. Freeze, then run once on Verified and Pro, with and without the checker. Then run the same frozen model on the other released setups in CodeScout's scaffold (CodeScout-1.7B/14B, base Qwen, Claude) as a transfer check, if their message histories parse with `parse_turns()`. Agents from other papers (LocAgent, OrcaLoca, CoSIL) would need a candidate extractor per tool format plus their trajectories; only if those are public. Agentless has no exploration trace, so only the checker applies there.
- **Report:** function P/R/F1 change by split with paired bootstrap CIs; precision of additions; additions per episode; ranking quality (gold recall in the top 5 vs the full list).
- **Outcomes:**
  - F1 gain with a CI above 0 → a free post-processing step, reported separately from the checker
  - no F1 gain, but gold ranks high → use the top-k as the live ledger's shortlist
  - can't rank → choosing needs a model call; that is the finding
- **Risks:** dev issues are synthetic SWE-smith bugs the model trained on; only 84 dev issues have 4+ gold functions; only ~46% of missing gold is on the list, so the ceiling is 58.2.

### Selection-rule replay: design (done)

Question: without gold or model calls, can a simple rule recover some of the seen-but-unsubmitted functions? For each released trajectory, list every function seen in tool output, add those a rule picks to the submitted answer, and re-score. Run it with the checker applied and without.

Rules, fixed in advance and all reported. Also submit:
1. functions whose `def` line appeared in a targeted grep
2. methods in the same class as a submitted one that a search also hit
3. functions seen in 2+ separate outputs
4. functions whose name shares words with the issue (likely favors leaky issues)
5. everything seen (recall limit)

Avoid tuning on test: develop on CodeScout-4B's training rollouts (`CodeScout_Training_Rollouts/CodeScout_4B`), then run the frozen rules once on Verified and Pro. Caveats: the issues were trained on, and the SWE-smith repos aren't in `data/repos/`, so class names must come from tool output there. Limit: this can't show how the model behaves when handed the list.

## Phase 5: live inference setup (done for Verified, 2026-12-02)

Done: `live/modal_app.py`, `live/launch.py`, `src/live_score.py`, `results/live_reproduction.md`. Reproduction gate passed: on the 494 instances both runs cover, live vs released file F1 69.80 vs 69.35 (+0.45 [−1.79, +2.87]) and function F1 39.58 vs 37.23 (+2.35 [−0.49, +4.93]). Live baseline over all 500: **39.77 function / 69.90 file F1**; Phase 6 components are compared against this run, paired. Fixes needed on the way: ≤16 requests per GPU (overload corrupted 24% of episodes), `COLUMNS=100000` (rich hang on 26 Django issues with zero-width spaces), deployed app + spawn. Pro baseline still to run.

Inference only: CodeScout-4B on one GPU. The agent loop and repo commands don't need the GPU.

- Serve CodeScout-4B (and base Qwen3-4B) with vLLM's OpenAI-compatible server and tool calling, on Modal ($400 credits) or AWS ($10K credits, backup).
- Agent loop: reproduce CodeScout's eval scaffold from https://github.com/OpenHands/codescout @ `f25decf9`: system prompt, `terminal` and `localization_finish` tools, up to 5 parallel bash calls per turn, output format ending `[Command finished with exit code N]`, CodeScout's sampling settings.
- Commands run read-only against `data/repos/` checked out at each issue's `base_commit` (one worktree per concurrent episode).
- SWE-smith dev runs (for tuning) need each issue's buggy repo state; `base_commit` is None in the HF data, so this needs SWE-smith's own repo snapshots. Check how before relying on the dev set.
- **Reproduction gate:** CodeScout-4B within about 1-2 points of 36.8 Verified function F1 under CodeScout's protocol (15-turn cap, no reminder). Nothing in Phase 6 counts until this passes.
- Then measure the baseline under our turn budget (Open decisions 3). The 35.4 figure only zeroes released episodes over 6 turns, so forced submission may give a different number.
- Check our outputs for the Pro scaffold noise seen in the released runs.
- Log GPU-hours, wall clock, turns, calls and tokens per configuration.

## Phase 6: live components (first round done 2026-12-02)

Done on Verified and Pro (`results/live_components.md`), vs the mean of 5 baseline samples (SD 0.3-0.9 F1): retry no effect (+0.3 / +1.0 raw); annotate +4.5 raw on Verified [+1.8, +6.9] but +1.5 with the offline checker (CI includes 0); outline −3 on both (hurts); best-of-5 with the prespecified majority vote no effect, lower vote thresholds +2.5 to +5.8 (post hoc). Threshold then chosen on SWE-smith training rollouts and frozen (`results/vote_tuning.md`): union of 2-3 samples / >=2 of 5; on test every setting gains (+1.6 to +4.6, all CIs above 0), best-of-2 union +2.2 to +3.3 at 2x compute. Pro live baseline 27.68 raw / 29.68 checker (released 29.03). Round 2 (`results/round2.md`): annotate holds over 3 samples (+4.5 raw Verified); a recall prompt (with annotate) helps on Pro only; annotate/recall + best-of-N union stack: best Verified 47.90 (annotate, best-of-3, checker; +4.0 over 1-run baseline with checker), best Pro 36.88 (recall+annotate, best-of-3, checker; +7.6). Generalization (`results/qwen4b.md`): base Qwen3-4B reproduces the released run; checker +10.6 and best-of-3 union about +9 more on Verified, so base + tooling (33.2) recovers about 78% of RL's raw gain at 3x compute. By split (`python -m src.live_splits`, `results/live_splits.md`): CodeScout-4B's tooling gains are the same on leaky and non-leaky issues (pooled difference CIs include 0; best non-leaky +11.4 Verified, +11.2 Pro with recall+annotate best-of-3 + checker, precision up), so the leak gap is unchanged. For base Qwen3-4B the gains are mostly leaky (checker +21.2 leaky vs +4.7 non-leaky Verified); with the final harness on both models, RL's edge shrinks from 35.7 to 7.2 on leaky Verified issues but only from 21.3 to 15.1 on non-leaky ones (Pro 25.2 → 9.5, 18.8 → 13.2). Dropped for time (2026-12-02): hypothesis-first search + repo map, turn sweep, ledger pilot. Final ablation (`results/ablation.md`, `python -m src.ablation`): full harness +9.3 Verified / +9.5 Pro on CodeScout-4B (checker and voting carry it; annotate and recall redundant once both are in), +23.5 / +16.9 on base Qwen3-4B (every component matters); base Qwen + harness 37.2 Verified ~ CodeScout-4B single raw run 38.6.

Run in this order. Each is a switch, tested alone against the reproduced baseline and then combined.

1. **Checker with one retry.** Reject a location the checker can't resolve with a message ("`handle` isn't in this file; did you mean `Command.handle`?") and let the model resubmit once.
2. **Prompt-only multi-location check.** Remove "prioritize precision" and ask for every location. Targets under-submission (≤1 function on 73% of multi-function issues). Watch precision.
3. **Best-of-N with location voting.** Sample N episodes and keep locations above a vote threshold. The baseline every component that adds model calls must beat at the same token budget.
4. **Context management.** CodeScout-4B floods its context (`sed -n '1,2000p'`, `rg -A 500 -B 500`; final context ~17.5K tokens, p95 32.8K) and often misses the class around a method. Variants:
   - cap tool output length, keeping head and tail with a truncation note
   - file outlines (classes and functions with line numbers) instead of bulk dumps, plus targeted reads
   - label search hits with their enclosing class and function
   - compact or drop old tool outputs as the episode goes on

   Report F1 against tokens per episode.
5. **Ledger pilot.** On the last turn, show the selector's shortlist of seen functions and let the model choose. Low priority after the selector result (top-5 precision 3.9% Verified, 13.4% Pro); if run, pilot on Pro-like multi-function issues. Pilot on SWE-smith dev first and require at least 25% precision on additions.
6. **Hypothesis-first search plus repo map.** Before searching, the model lists likely identifiers, error strings and subsystems, with a repository map in the first message. The only component expected to narrow the leak gap; test on non-leaky issues.
7. **Turn-budget sweep** (4 / 6 / 10) for every configuration that survives.

If time is short, cut sibling/caller expansion and the turn sweep first. Low priority: rewriting `rg --type f` (it doesn't lower F1), per-directory budgets.

Optional, if time remains: the counterfactual masked eval (see Phase 3). It is inference-only and is now the only causal test of name reliance, but it needs a masking pipeline.

## Phase 7: evaluation (todo)

- Benchmarks: Verified and Pro, plus a SWE-rebench slice if time allows.
- 3 samples per instance for final numbers; all metrics on all splits; paired bootstrap CIs; hard splits also pooled across Verified and Pro.
- Baselines:
  - CodeScout-4B and base Qwen3-4B, re-run under our loop
  - CodeScout-14B, Claude and GPT-5 (`with_reminder`) from the released trajectories
  - A2Agent and FastContext reported numbers
  - the name-only rule on the leaky split
- Rules:
  - Tune prompts and settings only on the SWE-smith dev set or the training rollouts, never on Verified or Pro.
  - Add components one at a time, then remove each from the full harness.
  - Components that add model calls are compared against best-of-N with location voting at the same token budget. Report turns, calls and tokens.
  - Report every result with and without the offline checker.
  - Report precision and recall; function precision should stay at or above CodeScout-4B under the same protocol (40.7 in the released runs).
- Success for a component: higher non-leaky function F1 than CodeScout-4B at the same turn budget, with a paired CI that excludes 0, without lower function precision.
- Null-result diagnosis (professor: a null is still a finding if explained). For a component that doesn't help, report which holds:
  1. Behavior didn't change: the model ignored the new tool, list or instruction.
  2. Behavior changed but the score didn't: e.g. more locations submitted at lower precision, or better discovery with the same naming errors.
  3. The effect is below sampling noise: smaller than the spread between repeated samples of the baseline.

## Phase 8: write-up and split release (todo)

---

## Open decisions

1. **Zero-gold-function issues in the non-leaky split** (46 Verified, 30 Pro). **Decided 2026-12-02: drop for split comparisons, keep in "all".** They always score 0 function F1, which pulls non-leaky down and inflates the gap. Dropping them moves CodeScout-4B's Verified non-leaky F1 from 24.6 to 28.9 and its gap from 31.8 to about 27.5. Recommendation: drop them for function-level split comparisons and keep them in "all" so it still matches the paper.
2. **Definition of "surfaced"** for discovery rate: resolved for now as "the `def name` line appears in tool output tied to the gold file" (`src/trajectories.py`). Stricter variant (grep hits only) is also reported.
3. **Turn budget for the live eval** (professor: 6 isn't required). Recommendation: reproduce under CodeScout's protocol first (the gate), then use 6 with forced submission for the main comparison, with a 4 / 6 / 10 sweep as secondary. Report F1 alongside turns, tool calls and generated tokens.
4. **Where to run inference:** Modal ($400, per-second GPU billing, simplest for one GPU) or AWS ($10K, needs a GPU quota request). Rough estimate: one configuration on Verified + Pro with 3 samples is about 2.3K episodes, maybe 1-2 GPU-hours; the first runs replace this guess.
5. **Training-scope decision** (decided 2026-12-01): no training of any kind. RQ4 and the masked, control and multi-location arms are dropped.

## Final report notes

Carried over from the proposal and midpoint edits:
- Leak and count numbers: use the edited-only table in Phase 2.
- RL gap: "0.18 → 0.33 on Verified (about 2× pooled)" instead of "0.18 → 0.36".
- Pro size: the paper uses 266; the HF dataset has 264.
- "Qwen3-4B (base)" is Qwen3-4B-Instruct-2507.
- Targets of 36.8 / 29.0 / 40.7 assume CodeScout's loose protocol. Under a hard 6-turn cap, CodeScout-4B scores about 35.4 on Verified.
- Failure modes: cite the trajectory review. CodeScout-4B submits ≤1 function on 73% of multi-function issues, and about 9 points of Verified F1 are lost to wrong or missing class qualifiers.
- 14B "fixed command sequence": back it with the eval data (exactly 4 turns, one command each, on 492/494 issues). The paper only says it uses `rg` and `sed`.
- Optional sharper framing: "53% of RL's Verified gain comes from the 38% of issues that name their gold function."
- Soften "RL roughly doubles this gap": the gap also grows with model size, with no RL involved, and by ratio RL narrows it (3.7× → 2.3×).
- Frame leakage as an evaluation and training-data problem (leaky issues don't test or train search), not as the model cheating. Grepping a name the issue gives you is the right move.
- Undertraining: "only 1,091 of the 1,640 issues (2.8% of the pool) produced any learning signal; 78% of the all-perfect groups were leaky issues".

New for the final report:
- Say that Part B (training) was dropped for time and RQ4 with it, and that the masked-training hypothesis stays untested. Keep the training-signal analysis as a finding about CodeScout's recipe.
- The midpoint report's citations rendered as "[?]" (missing `references.bib` in Overleaf). Fix before the final.
- Generality: claim it across models in CodeScout's scaffold (checker already +0.8 on Claude; selector transfer check). Expect checker gains to shrink with model strength; report that contrast.
- Related work for Part C: OrcaLoca (relevance-scored queue, context pruning), Agentless (file → function narrowing), SweRank-style retrieve-then-rerank, LocAgent (graph tools). Position the selector as a post-hoc reranker limited to what the agent saw, with no retraining and no new index.
