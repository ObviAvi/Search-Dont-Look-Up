# Live reproduction: CodeScout-4B on SWE-bench Verified

Gate for Phase 6 (`docs/plan.md` Phase 5): our live loop must reproduce the released CodeScout-4B run before any component result counts. **Passed** on the instances both runs cover.

Run: `live/modal_app.py` (deployed) + `live/launch.py verified 8 16`, tag `codescout4b_verified`, 2026-12-02. Scored with `python -m src.live_score data/live/codescout4b_verified verified` (outputs are in the `cs593-runs` Modal volume; `data/` is gitignored).

## Setup (matches the authors')

- Harness: github.com/adityasoni9998/benchmarks @ `7cf83b8` (branch `agentic_code_search`), OpenHands SDK @ `85ecfd9`, local runtime, `terminal` + `localization_finish`, `--max-iterations 15`, no reminder.
- Prompts: `system_prompt_custom_finish_6turns.j2` + `file_module_custom_finish.j2` (identical to the released trajectories' system prompt).
- Model: `OpenHands/CodeScout-4B`, vLLM 0.10.2 (the fork's pin) with `transformers==4.57.3`, hermes tool parser, 131072 max context, one L40S per replica.
- Sampling: temperature 0.7, top-k 20, top-p 0.8 (paper section 4.2).
- Our changes, none of which change what the model sees:
  - repos cloned from bare mirrors in a Modal volume (`git clone --shared --no-checkout` + the same `git checkout <base_commit>`) instead of GitHub
  - 2048 output-token cap per response (released responses max 375 tokens; only cuts runaway generations)
  - `COLUMNS=100000` for the harness (see below)
  - at most 16 concurrent requests per GPU (see below)

## Result

Function / file F1 ×100, paired bootstrap CI by instance against the released run (`results/per_instance_scores.parquet`).

| instances | file F1 live / released | diff | function F1 live / released | diff |
|---|---|---|---|---|
| 494 in both runs (gate) | 69.80 / 69.35 | +0.45 [−1.79, +2.87] | 39.58 / 37.23 | +2.35 [−0.49, +4.93] |
| all 500 (released: 6 missing = 0) | 69.90 / 68.52 | +1.38 [−0.91, +3.65] | **39.77** / 36.78 | +2.99 [+0.30, +5.87] |

- On the shared 494 both CIs include 0. Live function F1 is 2.4 points higher; within sampling noise of one temperature-0.7 sample per instance.
- Over all 500 the gap is 3.0, and about 0.7 of it is the 6 instances missing from the released run (they score 55.6 live, 0 released). The released 36.78 undercounts by those.
- Behavior: 3 / 500 episodes never call `localization_finish`; 2 contain an unparsed tool call (released: 1 / 494); 4.9 turns and 10.5 tool calls per episode.
- Baseline for Phase 6: **39.77 function F1 / 69.90 file F1** on all 500 under this loop. Components are compared against this live run (paired), not against the released 36.78.
- Two instances score differently under the harness's own reward (`adityasoni17/SWE-bench_Verified-code-search` gold) and ours (`OpenHands/SWE-bench_Verified-locagent` gold): `django__django-14631`, `sympy__sympy-17318`. We use our gold throughout, so live and released are scored the same way.

## Problems found while getting here

- **GPU overload corrupts outputs.** With up to 48 in-flight requests per L40S, 81 / 333 episodes (24%) produced malformed tool calls (duplicate JSON keys, truncated commands) and 82 never submitted. At ≤16 per GPU: 2 / 500. Likely KV-cache pressure in vLLM 0.10.2; not diagnosed further. The cap is `@modal.concurrent(max_inputs=16)`.
- **26 Django instances hang before the first model call.** All contain a zero-width space; rich 14.3.1 (the SDK's console logger) loops forever wrapping them at 80 columns (reproduced locally). The 6 instances missing from the released run are all among these 26, so the authors likely hit the same bug. Fixed with `COLUMNS=100000`. These 26 score much higher live than released (function 67.1 vs 47.2), consistent with the released run having partial failures on them; this subset accounts for part of the overall gap.
- An ephemeral `modal run --detach` app is cancelled when the local client loses its connection. Long runs use a deployed app + `spawn` (`live/launch.py`).
- Cost: about $18 of Modal credits in total, $9 of it for the final clean run (8 shards × 16 episodes, up to 8 L40S, ~15 min of episodes plus time lost to the hung instances).
