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

## Base Qwen3-4B (function F1 ×100)

| | Verified | Δ vs full | Pro | Δ vs full | tokens/instance (Verified) |
|---|---|---|---|---|---|
| full | **37.21** | — | **26.10** | — | 131K |
| − checker | 23.93 | −13.3 [−15.8, −10.8] | 18.72 | −7.4 [−9.6, −5.3] | 131K |
| − voting (1 run) | 25.75 | −11.5 [−13.3, −9.7] | 15.00 | −11.1 [−13.2, −9.1] | 44K |
| − annotate | 33.15 | −4.1 [−6.7, −1.3] | 21.95 | −4.2 [−7.2, −1.0] | 132K |
| baseline + checker | 24.34 | −12.9 [−15.5, −10.3] | 12.79 | −13.3 [−16.3, −10.6] | 44K |
| baseline (nothing) | 13.74 | −23.5 [−26.5, −20.1] | 9.18 | −16.9 [−20.3, −13.8] | 44K |

## Gain of the full harness by split (function F1, full − nothing)

| | CS-4B Verified | CS-4B Pro | Qwen Verified | Qwen Pro |
|---|---|---|---|---|
| non-leaky | 24.6 → 34.3 (+9.7) | 22.3 → 31.8 (+9.5) | 6.4 → 21.4 (+15.0) | 6.3 → 20.6 (+14.3) |
| leaky | 61.2 → 69.7 (+8.5) | 43.2 → 52.5 (+9.3) | 25.5 → 62.5 (+37.1) | 18.0 → 43.0 (+25.0) |
| 4+ functions | 12.2 → 28.0 (+15.8) | 19.5 → 32.6 (+13.1) | 4.5 → 10.6 (+6.1) | 5.7 → 21.0 (+15.3) |

## Reading

- **The full harness gains +9.3 (Verified) / +9.5 (Pro) on CodeScout-4B and +23.5 / +16.9 on base Qwen**, all CIs well above 0.
- **For CodeScout-4B, the checker and voting carry it.** Each costs 3-5 points when removed. Annotate and the recall prompt are redundant once both are present: either alone adds about +3 over plain voting on Pro, both together no more, and neither adds significantly on Verified. The recall prompt also raises tokens per run by about 40% (84K vs 60K), so the cost-efficient CodeScout harness is baseline best-of-3 + checker (+ annotate on Pro, which costs no tokens).
- **For the base model every component matters**, annotate included (−4 without it), consistent with the base model misnaming far more.
- **Base Qwen + harness ≈ CodeScout-4B single raw run** (37.2 vs 38.6 Verified; 26.1 vs 27.4 Pro), at about 3× compute. With the same harness, RL still adds about 10 points.
- **Leakage:** for CodeScout-4B the harness helps leaky and non-leaky issues about equally (the absolute gap is unchanged; the ratio narrows from 2.5× to 2.0× on Verified). It helps most on 4+-function issues (+13 to +16). For base Qwen it helps leaky issues far more (+37 vs +15 on Verified): the base model often finds the function the issue names but misnames it or never submits, which is exactly what the harness repairs.

## Caveats

- 3 runs per arm: best-of-3 uses all three, so its estimate does not average over run sets; CIs are over instances.
- The full harness definition was fixed after the component rounds (informed by them), but before this table and identically for both benchmarks.
- Pro is scored on our 264 instances.
