# Live components (Phase 6): CodeScout-4B on Verified and Pro

Overnight queue 2026-12-02 (`live/modal_app.py` QUEUE, `python live/launch.py queue`), all 15 jobs complete: Pro baseline, each component on both benchmarks, 4 extra baseline samples per benchmark. Scored with `python -m src.live_components --fetch` (full tables: `results/live_components.txt`, per-instance: `results/live_components_<bench>.parquet`, comparison below: `results/live_components_vs_mean5.csv`). Setup as in `results/live_reproduction.md`; at most 12 requests per GPU; malformed tool calls and no-submits stayed at baseline rates in every run except outline.

## Components

| arm | what changes (model weights, prompts and tool schemas unchanged) |
|---|---|
| retry | `localization_finish`: locations the AST checker can't resolve at the checkout get one round of specific feedback; the model may resubmit once |
| annotate | `terminal`: search hit lines get the enclosing entity appended (`  [in QuerySet.filter]`) |
| outline | `terminal`: a read of one .py file printing > 300 lines is replaced by the file outline + a note to read ranges |
| best-of-5 | 5 independent baseline samples; keep locations submitted in ≥ v samples. v = 3 (majority) fixed in advance |

## Run-to-run noise

The 5 baseline samples (function F1 ×100):

| | samples | mean | SD |
|---|---|---|---|
| Verified raw | 39.77, 38.63, 39.14, 37.40, 38.17 | 38.62 | 0.91 |
| Verified + checker | 44.75, 44.28, 44.07, 42.49, 43.78 | 43.87 | 0.85 |
| Pro raw | 27.68, 27.41, 26.88, 27.09, 28.08 | 27.43 | 0.48 |
| Pro + checker | 29.68, 29.22, 29.25, 28.89, 29.42 | 29.29 | 0.29 |

Sample 1 (the reproduction run, 39.77) is the highest of five on Verified. Single-sample comparisons against it understate gains, so the main table compares each arm with the per-instance mean of the five samples (paired bootstrap CI over instances). Against sample 1 alone, see `results/live_components.txt`; the conclusions are the same.

## Results: function F1 change vs mean of 5 baseline samples

| arm | Verified raw | Verified + checker | Pro raw | Pro + checker |
|---|---|---|---|---|
| retry | +0.33 [−1.96, +2.63] | +0.64 [−1.37, +2.71] | +0.96 [−0.89, +2.63] | +1.14 [−0.41, +2.73] |
| annotate | **+4.46 [+1.79, +6.90]** | +1.53 [−0.72, +3.70] | +1.06 [−1.13, +3.17] | +1.32 [−0.71, +3.32] |
| outline | **−3.03 [−5.54, −0.35]** | **−3.12 [−5.46, −0.60]** | **−2.86 [−5.30, −0.52]** | −1.99 [−4.35, +0.35] |
| best-of-5, v = 3 (prespecified) | +0.33 [−0.85, +1.55] | −0.73 [−1.98, +0.52] | +0.50 [−0.59, +1.59] | −0.45 [−1.54, +0.67] |
| best-of-5, v = 2 (post hoc) | +3.29 [+2.18, +4.45] | +2.78 [+1.71, +3.96] | +2.84 [+1.79, +3.95] | +2.80 [+1.71, +3.99] |
| best-of-5, v = 1 (union, post hoc) | +2.46 [+1.53, +3.38] | +2.89 [+1.89, +3.91] | +3.19 [+2.08, +4.36] | +5.84 [+4.42, +7.38] |

Reference: Verified 38.62 raw / 43.87 checker; Pro 27.43 raw / 29.29 checker.

Cost per episode (Verified, vs baseline 4.9 turns, 62K prompt tokens): retry 5.1 turns, 63K; annotate 4.8, 62K; outline 5.4, 55K (−12%); best-of-5 is 5× the baseline.

## Reading

- **Retry: no effect.** The offline checker already fixes the unambiguous naming errors, and the ambiguous/hallucinated ones (≈13% of locations) mostly stay wrong after feedback (in the smoke test the model resubmitted the same invalid location). Retry costs 0.2-0.5 extra turns on the episodes it fires in (Pro +21% prompt tokens).
- **Annotate fixes naming at the source.** +4.5 raw on Verified with a CI above 0, at zero token cost. With the offline checker the gain shrinks to +1.5 (CI includes 0): most of what annotate buys is the same qualifier correction the checker makes afterwards. On Pro (+1.1 raw) the effect is smaller, consistent with Pro having fewer naming errors (checker: +1.3 Pro vs +7.2 Verified on released runs).
- **Outline hurts** on both benchmarks (−2 to −3 F1). It saves 12% of prompt tokens but adds 0.5 turns and triples no-submits on Verified (9 vs 3): hiding code the model asked to read costs more than the context it saves. The RL-trained model was trained on raw dumps; this is a "behavior changed, score fell" null (Phase 7 diagnosis 2).
- **Best-of-5 with the prespecified majority vote does nothing** (precision doesn't improve, recall falls). Lower thresholds help (+2.5 to +5.8, CIs above 0), but they were picked after seeing test results and cost 5× the compute; they need a threshold chosen on dev (SWE-smith) before they count. Union voting raises recall the most, consistent with the selection finding that the model under-submits.
- None of the single-sample components beats best-of-5 at its own compute, and none closes the leak gap; per-split tables are in `results/live_components.txt`.

## Caveats

- One sample per arm for the components; differences of ±1 are within run-to-run noise (SD 0.3-0.9).
- Pro is scored on the 264 instances in our dataset (the harness ran 266).
- Annotate labels only lines with line numbers; outputs without `-n` are unchanged.
