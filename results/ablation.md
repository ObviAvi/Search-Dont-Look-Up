# Final harness and ablations (CodeScout-4B and base Qwen3-4B)

`python -m src.ablation [--fetch]` (output: `results/ablation.txt`; per-instance: `results/ablation_<model>_<bench>.parquet`). Runs: queues `overnight1`, `round2`, `qwen4b`, `final` in `live/modal_app.py`, 2026-12-02.

**Full harness** (fixed before this table, the same on both benchmarks): CodeScout-4B = recall prompt + annotate + best-of-3 union (SWE-smith rule, `results/vote_tuning.md`) + offline checker; base Qwen3-4B = annotate + best-of-3 union + checker (the recall prompt was not run on the base model). Each row removes one component. Scores average over every N-subset of the arm's runs (3 runs per arm; 5 for the CodeScout baseline, 3 for Qwen's); deltas are paired by instance with bootstrap 95% CIs. Tokens = mean prompt tokens per instance over the runs used.

## CodeScout-4B (function F1 ×100)

| | Verified | Δ vs full | Pro | Δ vs full | tokens/instance (Verified) |
|---|---|---|---|---|---|
| full | **47.87** | — | **36.88** | — | 251K |
| − checker | 45.05 | −2.8 [−3.9, −1.9] | 33.44 | −3.4 [−4.8, −2.3] | 251K |
| − voting (1 run) | 45.03 | −2.8 [−3.8, −1.9] | 31.66 | −5.2 [−6.4, −4.1] | 84K |
| − recall prompt | 47.90 | 0.0 [−1.9, +1.9] | 36.42 | −0.5 [−2.3, +1.5] | 187K |
| − annotate | 48.36 | +0.5 [−1.4, +2.4] | 36.37 | −0.5 [−2.8, +1.7] | 216K |
| baseline best-of-3 + checker | 46.78 | −1.1 [−2.8, +0.6] | 33.93 | −3.0 [−4.9, −1.1] | 181K |
| baseline + checker | 43.87 | −4.0 [−5.8, −2.3] | 29.29 | −7.6 [−9.8, −5.6] | 60K |
| baseline (nothing) | 38.62 | −9.3 [−11.5, −7.1] | 27.43 | −9.5 [−11.9, −7.2] | 60K |

### CodeScout-4B: each component alone (Δ vs baseline, paired bootstrap 95% CI)

| | Verified | Δ vs baseline | Pro | Δ vs baseline |
|---|---|---|---|---|
| baseline (nothing) | 38.62 | — | 27.43 | — |
| checker only | 43.87 | +5.3 [+3.8, +6.9] | 29.29 | +1.9 [+1.0, +3.0] |
| best-of-3 union only | 41.26 | +2.6 [+2.1, +3.2] | 30.49 | +3.1 [+2.3, +3.9] |
| annotate only | 43.08 | +4.5 [+2.7, +6.3] | 29.05 | +1.6 [−0.0, +3.2] |
| recall prompt only | 41.24 | +2.6 [+1.1, +4.0] | 29.52 | +2.1 [+0.7, +3.6] |
| union + checker | 46.78 | +8.2 [+6.6, +9.9] | 33.93 | +6.5 [+5.1, +8.1] |
| full harness | 47.87 | +9.3 [+7.1, +11.5] | 36.88 | +9.5 [+7.2, +11.9] |

## Base Qwen3-4B (function F1 ×100)

| | Verified | Δ vs full | Pro | Δ vs full | tokens/instance (Verified) |
|---|---|---|---|---|---|
| full | **37.21** | — | **26.10** | — | 131K |
| − checker | 23.93 | −13.3 [−15.8, −10.8] | 18.72 | −7.4 [−9.6, −5.3] | 131K |
| − voting (1 run) | 25.75 | −11.5 [−13.3, −9.7] | 15.00 | −11.1 [−13.2, −9.1] | 44K |
| − annotate | 33.15 | −4.1 [−6.7, −1.3] | 21.95 | −4.2 [−7.2, −1.0] | 132K |
| baseline + checker | 24.34 | −12.9 [−15.5, −10.3] | 12.79 | −13.3 [−16.3, −10.6] | 44K |
| baseline (nothing) | 13.74 | −23.5 [−26.5, −20.1] | 9.18 | −16.9 [−20.3, −13.8] | 44K |

### Base Qwen3-4B: each component alone (Δ vs baseline)

| | Verified | Δ vs baseline | Pro | Δ vs baseline |
|---|---|---|---|---|
| baseline (nothing) | 13.74 | — | 9.18 | — |
| checker only | 24.34 | +10.6 [+8.5, +12.7] | 12.79 | +3.6 [+2.3, +5.1] |
| best-of-3 union only | 19.22 | +5.5 [+4.3, +6.8] | 15.84 | +6.7 [+5.1, +8.4] |
| annotate only | 16.18 | +2.4 [+0.6, +4.3] | 10.90 | +1.7 [−0.0, +3.3] |
| union + checker (− annotate) | 33.15 | +19.4 [+16.7, +22.3] | 21.95 | +12.8 [+10.2, +15.4] |
| full harness | 37.21 | +23.5 [+20.1, +26.5] | 26.10 | +16.9 [+13.8, +20.3] |

## Cost per instance (mean over runs, summed over the N runs a row uses)

The checker and voting run offline and add no model tokens, so cost depends only on the arm (prompt/tool changes) and the number of runs. Completion tokens are small because the agent's turns are mostly short tool calls; prompt tokens grow with the tool output re-read each turn.

| model / arm | runs | Verified prompt tok | compl tok | turns | tool calls | Pro prompt tok | compl tok | turns | tool calls |
|---|---|---|---|---|---|---|---|---|---|
| CS-4B baseline | 1 | 60.4K | 0.5K | 4.9 | 10.4 | 59.7K | 0.5K | 5.1 | 11.3 |
| CS-4B annotate | 1 | 62.3K | 0.5K | 4.9 | 10.4 | 58.7K | 0.5K | 5.1 | 11.2 |
| CS-4B recall | 1 | 71.9K | 0.5K | 5.1 | 10.8 | 74.2K | 0.6K | 5.5 | 11.9 |
| CS-4B recall + annotate | 1 | 83.5K | 0.5K | 5.3 | 11.0 | 73.7K | 0.6K | 5.5 | 11.9 |
| CS-4B baseline | 3 | 181.2K | 1.4K | 14.6 | 31.3 | 179.0K | 1.5K | 15.4 | 33.8 |
| CS-4B full harness | 3 | 250.5K | 1.5K | 15.8 | 33.1 | 221.1K | 1.7K | 16.6 | 35.8 |
| Qwen baseline | 1 | 43.9K | 0.5K | 5.8 | 8.1 | 43.1K | 0.6K | 5.4 | 8.9 |
| Qwen annotate | 1 | 43.8K | 0.5K | 5.8 | 8.2 | 46.9K | 0.6K | 5.5 | 9.1 |
| Qwen full harness | 3 | 131.3K | 1.6K | 17.3 | 24.5 | 140.6K | 1.9K | 16.5 | 27.3 |

Compute spend: every live run (reproduction, components, round 2, Qwen, final queue; both benchmarks) ran on Modal L40S GPUs for **$131.54** in total (`modal billing report`, app `cs593-codescout`, billed 2026-12-02 UTC), out of a $400 budget. A row's tokens are an approximate cost multiplier: the full harness costs about 4.1× (Verified) / 3.7× (Pro) the prompt tokens of a single CodeScout-4B run; best-of-3 + checker costs 3.0×.

## Gain of the full harness by split (function F1, full − nothing)

| | CS-4B Verified | CS-4B Pro | Qwen Verified | Qwen Pro |
|---|---|---|---|---|
| non-leaky | 24.6 → 34.3 (+9.7) | 22.3 → 31.8 (+9.5) | 6.4 → 21.4 (+15.0) | 6.3 → 20.6 (+14.3) |
| leaky | 61.2 → 69.7 (+8.5) | 43.2 → 52.5 (+9.3) | 25.5 → 62.5 (+37.1) | 18.0 → 43.0 (+25.0) |
| 4+ functions | 12.2 → 28.0 (+15.8) | 19.5 → 32.6 (+13.1) | 4.5 → 10.6 (+6.1) | 5.7 → 21.0 (+15.3) |

## Reading

- **The full harness gains +9.3 (Verified) / +9.5 (Pro) on CodeScout-4B and +23.5 / +16.9 on base Qwen**, all CIs well above 0.
- **For CodeScout-4B, the checker and voting carry it.** Each costs 3-5 points when removed. Annotate and the recall prompt are redundant once both are present: either alone adds about +3 over plain voting on Pro, both together no more, and neither adds significantly on Verified. The recall prompt also raises tokens per run by about 40% (84K vs 60K), so the cost-efficient CodeScout harness is baseline best-of-3 + checker (+ annotate on Pro, which costs no tokens).
- **Alone, each component helps CodeScout-4B by 2-5 points**; the checker (+5.3) and annotate (+4.5) are largest on Verified, union voting (+3.1) on Pro. The checker and union are complementary (union + checker +8.2 / +6.5, more than either alone), while annotate and recall overlap with them.
- **For the base model every component matters**, annotate included (−4 without it), consistent with the base model misnaming far more.
- **Base Qwen + harness ≈ CodeScout-4B single raw run** (37.2 vs 38.6 Verified; 26.1 vs 27.4 Pro), at about 3× compute. With the same harness, RL still adds about 10 points.
- **Leakage:** for CodeScout-4B the harness helps leaky and non-leaky issues about equally (the absolute gap is unchanged; the ratio narrows from 2.5× to 2.0× on Verified). It helps most on 4+-function issues (+13 to +16). For base Qwen it helps leaky issues far more (+37 vs +15 on Verified): the base model often finds the function the issue names but misnames it or never submits, which is exactly what the harness repairs.

## Caveats

- 3 runs per arm: best-of-3 uses all three, so its estimate does not average over run sets; CIs are over instances.
- The full harness definition was fixed after the component rounds (informed by them), but before this table and identically for both benchmarks.
- Pro is scored on our 264 instances.
