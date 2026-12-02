# Best-of-N location voting: threshold chosen on SWE-smith, applied once to Verified/Pro

`python -m src.vote_tuning` (full output: `results/vote_tuning.txt`; per-row data: `results/vote_dev.parquet`, `results/vote_test_<bench>.parquet`).

**Why:** in `results/live_components.md` the prespecified majority vote (3 of 5) did nothing and lower thresholds won, but they were picked on the test sets. The protocol (CLAUDE.md) is to tune only on SWE-smith, freeze, then run once on Verified/Pro.

## Method

- **Dev:** CodeScout-4B training rollouts on SWE-smith, which come in groups of 8 rollouts per issue and training step (1,973 groups). Primary: steps ≥ 150 (closest to the released model; 497 groups, 440 issues). For each N in 2-5 and threshold v in 1..N, function F1 is averaged over every N-subset of a group's 8 rollouts, per issue, then over issues. Raw scoring only (no SWE-smith repos for the checker).
- **Rule:** for each N, v* = the v with the highest mean dev F1.
- **Test:** the 5 live baseline samples per benchmark; F1 averaged over every N-subset of the 5; compared with the mean single-sample F1, paired by instance, raw and with the offline checker.
- **Vote:** keep a (file, class, function) location if it appears in ≥ v of the N submissions.

## Dev result (steps ≥ 150): v* = 1, 1, 2, 2 for N = 2, 3, 4, 5

| N | v* | dev gain vs single (57.0) | majority vote for comparison |
|---|---|---|---|
| 2 | 1 (union) | +2.2 [1.7, 2.6] | v=2: −5.1 |
| 3 | 1 (union) | +2.3 [1.6, 2.9] | v=2: +0.9 |
| 4 | 2 | +3.0 [2.2, 3.8] | v=3: −1.8 |
| 5 | 2 | +3.9 [3.0, 4.8] | v=3: +1.1 |

All steps (1,640 issues) choose the same v for N = 2, 3, 5 and v = 1 for N = 4.

## Test result with the frozen rule (function F1 change vs mean single sample)

| | Verified raw (38.6) | Verified + checker (43.9) | Pro raw (27.4) | Pro + checker (29.3) |
|---|---|---|---|---|
| best-of-2, union | +2.2 [1.9, 2.6] | +2.4 [1.9, 2.8] | +2.4 [1.9, 3.0] | +3.3 [2.5, 4.0] |
| best-of-3, union | +2.6 [2.1, 3.2] | +2.9 [2.3, 3.6] | +3.1 [2.3, 3.9] | +4.6 [3.6, 5.7] |
| best-of-4, ≥ 2 | +2.3 [1.4, 3.3] | +1.7 [0.9, 2.7] | +2.0 [1.1, 2.9] | +1.6 [0.7, 2.6] |
| best-of-5, ≥ 2 | +3.3 [2.2, 4.5] | +2.8 [1.7, 4.0] | +2.8 [1.8, 4.0] | +2.8 [1.7, 4.0] |

## Reading

- Best-of-N with a dev-chosen threshold is a real gain on both benchmarks (every CI above 0), and it transfers from SWE-smith even though SWE-smith is easier (single-sample F1 57 vs 39) and was trained on.
- It works by recall: each extra sample adds functions the model looked at but didn't submit (the under-submission found in `results/selection_replay.md`). The majority vote throws those away.
- Most of the gain comes at 2-3× compute (union of 2-3 samples); 5 samples add little.
- Compute-matched comparison: annotate (1×) gives +4.5 raw on Verified, more than any best-of-N; with the checker, best-of-2/3 union (+2.4/+2.9) beats annotate (+1.5). The two attack different errors (annotate: naming; voting: recall), so they may stack (not yet run).
