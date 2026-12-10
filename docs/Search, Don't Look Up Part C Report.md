# Search, Don't Look Up: Part C Report

Dec 2, 2026 · @avi

> Interim report written before the final ablation; the final paper supersedes it. Final numbers: `results/ablation.md`.

Without any retraining, tooling around CodeScout-4B raised its function-level F1 by about 9 points on both benchmarks: 38.6 → 47.9 on SWE-bench Verified and 27.4 → 36.9 on SWE-bench Pro.

## Problem

CodeScout-4B is an RL-trained agent that reads a GitHub issue, searches the repository with bash (`rg`, `sed`, `cat`) and submits the files, classes and functions to edit. It scores 36.8 function F1 on Verified and 29.0 on Pro. Our diagnosis of its released runs found that most misses happen after search, not during it:

- **It finds more than it submits.** In 83% of its zero-score Verified episodes the gold file appeared in its tool output. On issues that need several functions, it submits at most one 73% of the time.
- **It names things wrong.** About 9 points of Verified F1 are lost to wrong or missing class names and paths.
- **It leans on names in the issue.** Issues that mention the function to fix score far higher than ones that don't.

Retraining was out of scope for time, so the goal was to improve the fixed model with tooling around it.

## Approaches

We kept the model's weights fixed and changed only what happens around it, in two stages.

**Offline, on the released trajectories (no GPU):**

- **Checker:** after the episode, an AST tool rewrites each submitted location to a real path, class and function in the repository.
- **Selection rules:** fixed rules that add functions the agent saw but didn't submit.
- **Learned selector:** a classifier trained on SWE-smith rollouts that picks which of those seen functions to add.

**Live, re-running the agent on Modal:**

1. **Reproduction:** we ran the authors' own harness and settings on all 500 Verified issues; it matched the released run within noise (function F1 39.6 vs 37.2 on shared issues, CI includes 0).
2. **Retry:** if the checker can't resolve a submitted location, the model gets specific feedback and one chance to resubmit.
3. **Annotate:** each search hit is labeled with the class and function it sits in.
4. **Outline:** long file dumps are replaced by the file's outline.
5. **Recall prompt:** "prioritize precision" in the system prompt is replaced by "return every location that must be modified".
6. **Best-of-N:** several independent runs per issue, keeping every location submitted by at least one of them (union).

To keep the results honest, voting thresholds were chosen on SWE-smith (the training set), not on the benchmarks. Each result is compared instance by instance with the average of 5 baseline runs, using bootstrap 95% CIs.

## Findings

What worked fixes the model's output (names and missing functions); what failed tries to second-guess the model or change what it reads. Change in function F1 (points), with the offline checker applied unless noted:

| Approach | Verified | Pro | Verdict |
| --- | --- | --- | --- |
| Checker (offline, released runs, vs raw) | +7.2 \[5.3, 9.6\] | +1.3 | Works; fixes naming only |
| Selection rules | −1.3 to −36.8 | no gain | Fails: too many candidates |
| Learned selector | 0.0 | 0.0 | Ranks well, never confident enough to add |
| Retry | +0.6 \[−1.4, 2.7\] | +1.1 \[−0.4, 2.7\] | No effect |
| Annotate | +1.3 (+4.5 \[2.7, 6.3\] without the checker) | +1.5 | Works; overlaps with the checker |
| Outline | −3.1 \[−5.5, −0.6\] | −2.0 | Hurts |
| Recall prompt + annotate | +1.2 | +2.4 \[1.0, 3.9\] | Helps on Pro only |
| Best-of-3 union | +2.9 \[2.3, 3.6\] | +4.6 \[3.6, 5.7\] | Works, at 3× compute |
| **Combined: annotate (+ recall on Pro) + best-of-3 + checker** | **+4.0 \[2.5, 5.6\]** | **+7.6 \[5.6, 9.8\]** | **Best result** |

Live references (average of 5 runs): Verified 38.6 raw / 43.9 with checker; Pro 27.4 / 29.3. The combined rows reach 47.9 on Verified and 36.9 on Pro. Best-of-2 gets most of the voting gain (+3.7 and +6.1 combined) at 2× compute.

**By split** (`results/live_splits.md`): the combined gain is the same on issues that don't name their function as on those that do (Verified +10.4 non-leaky vs +10.0 leaky over one raw run; Pro +10.1 vs +10.2; pooled difference −0.2 \[−3.7, 3.5\]), and precision rises (non-leaky Verified 32.0 → 39.9). With the same harness on base Qwen3-4B as well (`results/ablation.md`), RL's edge over the base model shrinks from 35.7 to 7.2 points on leaky Verified issues but only from 21.3 to 15.1 on non-leaky ones (Pro: 25.2 → 9.5 and 18.8 → 13.2): what RL adds beyond a harness is mostly search on issues that don't name the function (`results/live_splits.md`).

Results in the repo: `results/live_reproduction.md`, `results/live_components.md`, `results/vote_tuning.md`, `results/round2.md`, `results/live_splits.md`, `results/qwen4b.md`, `results/checker.md`, `results/selector.md`.

## Biggest takeaway

CodeScout-4B's weakness is not search: it already sees most of the right code, then names it wrong and submits too little. Tooling that repairs the output (exact names, plus the union of a few independent runs) gained about 9 F1 points on both benchmarks with no retraining. Tooling that changes what the model reads or second-guesses its choices did nothing or hurt, because the RL-trained model is tuned to its original inputs and its own picks are already its best guesses.

What remains open: none of this closes the gap between issues that name the function and issues that don't. Improving search itself (for example, hypothesis-first search) is the untested next step.
