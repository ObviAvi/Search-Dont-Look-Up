# Live results by split (leaky / non-leaky / gold-function count)

`python -m src.live_splits` (2026-12-02): joins the per-instance live tables (`results/round2_<bench>.parquet`, `results/qwen4b_<bench>.parquet`) with `splits/labels_<bench>.jsonl`. Function F1 ×100; best-of-N is the SWE-smith-frozen union vote averaged over N-subsets of the samples. Changes are paired vs the same model's 1-run raw baseline, 95% bootstrap CI by issue. "Non-leaky" below drops the issues with no gold function (Open decision 1: 46 Verified, 30 Pro, always 0); full tables in `results/live_splits.csv`, including non-leaky with those issues kept.

## Update: final harness (`results/ablation.md`)

The base-model rows below use checker + best-of-3 only. With the final base-model harness (annotate + best-of-3 + checker, 37.2 Verified / 26.1 Pro), the cleaner comparison is what RL adds when both models get the same harness (CodeScout-4B full: recall + annotate + best-of-3 + checker). Function F1 points, CodeScout-4B minus base Qwen3-4B, paired 95% CI; non-leaky = has gold:

| | no harness | same harness on both |
|---|---|---|
| Verified, all | 24.9 | 10.7 [7.7, 13.7] |
| Verified, leaky | 35.7 | **7.2** [2.3, 12.1] |
| Verified, non-leaky | 21.3 | **15.1** [10.8, 19.4] |
| Pro, all | 18.3 | 10.8 [7.8, 13.9] |
| Pro, leaky | 25.2 | **9.5** [2.9, 16.1] |
| Pro, non-leaky | 18.8 | **13.2** [9.5, 17.4] |

The harness removes most of RL's edge on leaky issues and much less of it on non-leaky ones: what RL adds beyond what a harness supplies is mostly search on issues that don't name the function. (Share of RL's raw gain recovered by the final base-model harness: Verified 104% leaky / 83% non-leaky, Pro 99% / 89%; this supersedes the 94% / 58% below, which used the weaker harness.)

## CodeScout-4B: the gains hold on non-leaky issues

| config | Verified leaky (192) | Verified non-leaky (262) | Pro leaky (65) | Pro non-leaky (169) |
|---|---|---|---|---|
| 1 run, raw | 61.2 | 28.9 | 43.2 | 26.2 |
| 1 run + checker | 68.1 (+6.9) | 33.8 (+5.0 [3.1, 7.1]) | 45.6 (+2.4) | 28.2 (+2.0 [0.9, 3.6]) |
| annotate, 1 run + checker | 68.4 (+7.2) | 36.2 (+7.3 [4.5, 10.4]) | 47.4 (+4.2) | 29.8 (+3.6 [1.4, 6.3]) |
| best-of-3 union + checker | 70.5 (+9.3) | 37.6 (+8.8 [6.6, 10.9]) | 50.1 (+6.9) | 33.7 (+7.5 [5.5, 9.7]) |
| annotate, best-of-3 + checker | 71.2 (+10.0) | 39.3 (+10.4 [7.4, 13.3]) | 53.4 (+10.2) | 36.4 (+10.1 [7.4, 13.3]) |
| recall+annotate, best-of-3 + checker | 69.7 (+8.5) | **40.3 (+11.4 [8.3, 14.7])** | 52.5 (+9.3) | **37.4 (+11.2 [8.2, 14.6])** |

- Pooled over both benchmarks, the gain on leaky minus the gain on non-leaky has a CI that includes 0 for every CodeScout-4B configuration (e.g. annotate best-of-3: −0.2 [−3.7, +3.5]; recall+annotate: −2.6 [−6.4, +1.3]). The tooling is not riding on leaked names.
- So the leak gap doesn't close either: Verified 32.3 raw → 29.4 to 34.3 across configs, all CIs overlapping. Closing it would need a change to search; the output-side tools leave it as it is.
- Precision doesn't drop. Verified non-leaky precision 32.0 raw → 37.5 to 40.1 across the tooled configs (38.5 to 40.1 for the best-of-3 ones), while recall rises more (27.9 → 41.6 to 46.3 at best-of-3). Pro non-leaky precision 45.4 → 48.6 to 52.5.
- The recall prompt is best on non-leaky and on many-function issues (Pro 4+ functions: 19.5 → 32.6, +13.1 [10.3, 16.1]; Verified 4+: 12.2 → 28.0) and slightly worse on leaky ones, where precision falls (Verified leaky P 75.0 → 72.8 vs annotate).

## Base Qwen3-4B: the tooling gain is mostly on leaky issues

| config | Verified leaky | Verified non-leaky | Pro leaky | Pro non-leaky |
|---|---|---|---|---|
| 1 run, raw | 25.5 | 7.6 | 18.0 | 7.4 |
| 1 run + checker | 46.6 (+21.2) | 12.3 (+4.7) | 24.9 (+6.9) | 10.4 (+3.0) |
| best-of-3 union + checker | 59.1 (+33.7) | 19.9 (+12.4) | 36.7 (+18.7) | 20.2 (+12.8) |
| *CodeScout-4B 1 run, raw (target)* | *61.2* | *28.9* | *43.2* | *26.2* |

- Pooled, the checker's gain is 13.6 [9.7, 17.7] points larger on leaky issues, and best-of-3's 17.4 [12.6, 22.3] larger. The checker alone widens the base model's Verified leak gap from 17.9 to 34.4.
- Share of RL's raw gain that base + checker + best-of-3 recovers (3× compute), by split:

| | all | leaky | non-leaky |
|---|---|---|---|
| Verified | 78% | 94% | 58% |
| Pro | 70% | 74% | 68% |

At 1× compute (checker only) it is 59% leaky vs 22% non-leaky on Verified, 27% vs 16% on Pro.

## Reading

- For CodeScout-4B, the tooling (checker, annotate, recall prompt, best-of-N union) adds about the same on issues that name their function as on issues that don't: +10 to +11 on non-leaky at 3×. This is the Phase 7 success criterion (non-leaky gain, CI above 0, precision not lower) met on both benchmarks, at 3× compute; at 1× compute, annotate + checker gives +7.3 [4.5, 10.4] Verified and +3.6 [1.4, 6.3] Pro non-leaky.
- For the base model the picture differs: on Verified, the "78% of the RL gain" is mostly leaky issues, where an untrained model that's told the function name only needs its output repaired. On non-leaky Verified issues tooling recovers 58%. Pro is more even (74% / 68%). So RL's contribution to search (finding functions the issue doesn't name) is larger than the overall number suggests; the qwen4b.md framing should be qualified this way.
- None of these components narrows the leak gap. That would have needed a search-side change (hypothesis-first search was planned but not run).

## Caveats

- 3 runs per arm except the CodeScout-4B baseline (5; N-subsets averaged). Annotate and recall arms have 3 runs, Qwen annotate 1 (not shown).
- Split sizes on Pro are small (65 leaky), so per-split CIs there are wide.
- The leak rule is noisy (dunders, common-word names); the hand audit is in `results/leak_audit_sample.md`.
