# Generalization: the same tooling on base Qwen3-4B (no RL)

Queue `qwen4b` in `live/modal_app.py` (2026-12-02): base Qwen3-4B-Instruct-2507 (CodeScout-4B's starting point), same harness, prompt (6 turns), sampling, GPU and per-GPU cap as the CodeScout-4B runs. 3 baseline runs + 1 annotate run per benchmark. Scored with `python -m src.vote_tuning --families --prefix=qwen4b` (tables: `results/qwen4b_verified.txt`, `results/qwen4b_pro.txt`).

## Reproduction (first baseline run vs released `qwen3_4b_instruct`)

| | file F1 live / released | function F1 live / released | no `localization_finish` |
|---|---|---|---|
| Verified (500) | 52.09 / 49.73 (+2.4 [−1.6, +6.5]) | 12.67 / 13.27 (−0.6 [−3.4, +2.1]) | 98 |
| Pro (264) | 38.25 / 37.24 (+1.0 [−3.9, +5.7]) | 10.18 / 8.18 (+2.0 [−0.9, +4.8]) | 65 |

Both within noise. About 1 in 5 base-model episodes never submits (CodeScout-4B: about 1 in 170).

## Results (function F1 ×100; baseline = mean over its runs / N-subsets; union vote per the SWE-smith rule)

| | Qwen Verified | Qwen Pro | CodeScout-4B Verified | CodeScout-4B Pro |
|---|---|---|---|---|
| 1 run, raw | 13.74 | 9.18 | 38.62 | 27.43 |
| 1 run + offline checker | 24.34 | 12.79 | 43.87 | 29.29 |
| annotate, 1 run + checker | 26.92 (+2.6 [−0.4, +5.6]) | 15.48 (+2.7 [−0.4, +5.5]) | 45.21 | 30.76 |
| best-of-2 union + checker | 30.57 | 18.72 | 46.24 | 32.57 |
| best-of-3 union + checker | **33.15** (+8.8 [+7.2, +10.5] vs 1 run + checker) | **21.95** (+9.2 [+7.3, +11.2]) | 46.78 | 33.93 |

## Reading

- The output repairs generalize to the untrained model, and help it more: the checker alone is +10.6 on Verified (vs +5.3 for CodeScout-4B), and best-of-3 union adds about +9 more on both benchmarks (vs +3 to +5). Much of what the base model gets wrong at function level is names (right code, wrong qualifier) and not submitting.
- Against the RL gap (overall; see the split below before quoting it): RL takes the base model from 13.7 to 38.6 raw on Verified (+24.9). Base model + checker + best-of-3 reaches 33.2, i.e. about 78% of that gain without training, at 3× compute (Pro: 9.2 → 27.4 by RL, 22.0 with tooling, about 70%). At 1× compute (checker + annotate) it is about 53% on Verified, 34% on Pro. The same tooling also lifts CodeScout-4B (to 46.8 / 47.9 combined), so RL still adds about 14 points on Verified once both get the tooling.
- **By split** (`results/live_splits.md`). *Superseded by the final harness with annotate (`results/ablation.md`): base + harness recovers 104% of RL's raw gain on leaky Verified issues and 83% on non-leaky (Pro 99% / 89%); with the same harness on both models RL still adds 7.2 points on leaky vs 15.1 on non-leaky Verified issues (Pro 9.5 / 13.2).* Earlier, with checker + best-of-3 only, the base model recovers 94% of RL's raw gain on leaky Verified issues (25.5 → 59.1 vs CodeScout-4B's 61.2) but 58% on non-leaky ones (7.6 → 19.9 vs 28.9); Pro 74% / 68%. The checker alone gains 21.2 on leaky Verified issues vs 4.7 on non-leaky. So on Verified the 78% is driven by issues that name their function, where the base model only needs its output repaired; on non-leaky issues 42% of RL's gain is search that tooling doesn't replace. (On CodeScout-4B itself the same tooling helps both splits equally.)
- Implication for the RL story: a large part of what RL training improves in function-level F1 is output discipline (exact names, actually submitting, submitting more than one location), which post-hoc tooling recovers; the remainder is search.

## Caveats

- Annotate has one run per benchmark here; its CIs include 0.
- 3 baseline runs vs 5 for CodeScout-4B.
- "% of the RL gap" compares base + tooling against CodeScout-4B without tooling; it is a framing of the same numbers, not a separate test.
