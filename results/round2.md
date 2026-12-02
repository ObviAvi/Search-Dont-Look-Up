# Round 2: annotate and the recall prompt, alone and with best-of-N voting

Queue `round2` in `live/modal_app.py` (2026-12-02), 10 runs, all complete: 2 more annotate samples per benchmark (3 total) and 3 samples of the recall prompt with annotate on. Scored with `python -m src.vote_tuning --families` (tables: `results/round2_verified.txt`, `results/round2_pro.txt`; per-instance: `results/round2_<bench>.parquet`).

- **annotate:** search hit lines get the enclosing entity appended (`  [in QuerySet.filter]`); see `results/live_components.md`.
- **recall prompt:** `live/prompts/system_prompt_recall.j2`, the authors' 6-turn prompt with "Prioritize precision" replaced by "Return EVERY location that must be modified ..." and a final check for functions already seen. Run with annotate on.
- **Voting:** union of N samples, the rule chosen on SWE-smith for N = 2, 3 (`results/vote_tuning.md`). Each arm at N runs is averaged over every N-subset of its samples (baseline: 5 samples; arms: 3).
- **Comparisons:** each arm vs the baseline at the same N (matched compute) and vs the baseline single run; paired bootstrap CIs over instances.

## Function F1 (×100), with the offline checker

| | Verified 1 run | Verified 2 | Verified 3 | Pro 1 run | Pro 2 | Pro 3 |
|---|---|---|---|---|---|---|
| baseline | 43.87 | 46.24 | 46.78 | 29.29 | 32.57 | 33.93 |
| annotate | 45.21 | 47.53 | **47.90** | 30.76 | 34.52 | 36.42 |
| recall + annotate | 45.03 | 47.48 | 47.87 | 31.66 | 35.37 | **36.88** |
| best arm vs baseline, same N | +1.3 [−0.1, +2.8] | +1.3 [−0.2, +2.8] | +1.1 [−0.4, +2.7] | +2.4 [+1.0, +3.9] | +2.8 [+1.2, +4.5] | +3.0 [+1.1, +4.9] |
| best arm vs baseline 1 run | +1.3 | +3.7 [+2.2, +5.2] | **+4.0 [+2.5, +5.6]** | +2.4 | +6.1 [+4.3, +7.9] | **+7.6 [+5.6, +9.8]** |

## Raw (no checker)

| | Verified 1 run | Verified 3 | Pro 1 run | Pro 3 |
|---|---|---|---|---|
| baseline | 38.62 | 41.26 | 27.43 | 30.49 |
| annotate | **43.08** (+4.5 [+2.7, +6.3]) | 45.31 | 29.05 (+1.6 [0.0, +3.2]) | 33.33 |
| recall + annotate | 42.87 (+4.3 [+2.4, +6.2]) | 45.05 | 29.69 (+2.3 [+0.8, +3.9]) | 33.44 |
| best vs baseline 1 run | +4.5 | **+6.7 [+4.9, +8.6]** | +2.3 | **+6.0 [+3.9, +8.2]** |

## Reading

- **Annotate is robust on Verified raw:** +4.5 over 3 samples (CI [+2.7, +6.3]), matching the single overnight sample. With the offline checker it shrinks to +1.3 (CI touches 0): most of what it fixes is naming, which the checker also fixes after the fact. On Pro (fewer naming errors) it is +1.5-1.6.
- **The recall prompt helps on Pro, not on Verified.** On Pro it adds about +0.9 over annotate alone at 1 run (recall 25.2 → 26.6 with the checker, precision unchanged); on Verified recall+annotate ≈ annotate. Pro issues are more multi-function (108 / 264 have 4+ gold functions vs 37 / 500 on Verified), which is where asking for every location should matter.
- **The pieces stack.** Annotate (naming) and voting (recall) attack different errors, and the arm's gain over the baseline holds at every N. Best configurations:
  - Verified: annotate, best-of-3 union, offline checker: 47.90 (+4.0 over the 1-run baseline with checker; +6.7 raw). Best-of-2 gets most of it (+3.7).
  - Pro: recall + annotate, best-of-3 union, offline checker: 36.88 (+7.6). Best-of-2: +6.1.
- **At matched compute** (same N), the arms beat the baseline by +1.1 to +1.3 on Verified (with checker; CIs include 0) and +2.4 to +3.0 on Pro (CIs above 0). Raw, +3.8 to +4.5 on Verified.

## Caveats

- 3 samples per arm vs 5 for the baseline; N-subset averaging uses all of each.
- The recall prompt and union voting both raise recall; their combination was not tuned (the SWE-smith rule was chosen for baseline samples).
- No component closes the leak gap; split tables can be produced from the parquet files.
