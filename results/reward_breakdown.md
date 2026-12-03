# Reward breakdown: where each gold function is lost

`python -m src.reward_breakdown` (2026-12-02), released eval runs. Each gold function is placed at the furthest stage it reached (definitions in the module docstring); `wrong_name` = the checker's rewrite of the submission recovers it. % of gold functions; issues with no gold function have no rows, so non-leaky is "has gold". Full table: `results/reward_breakdown.csv`.

## CodeScout-4B

| | correct | wrong name | def seen, not submitted | file read | file seen | file missed |
|---|---|---|---|---|---|---|
| Verified, leaky (386) | 33.2 | 6.0 | 22.3 | 10.9 | 18.1 | 9.6 |
| Verified, non-leaky (433) | 20.8 | 5.1 | **35.6** | 6.5 | 15.9 | 16.2 |
| Verified, 4+ functions (300) | 6.0 | 3.3 | 33.7 | 12.0 | 28.3 | 16.7 |
| Pro, leaky (390) | 22.3 | 1.8 | **45.4** | 6.9 | 14.1 | 9.5 |
| Pro, non-leaky (775) | 14.6 | 0.5 | 36.5 | 7.5 | 25.7 | 15.2 |

## Across models (Verified, all gold functions, 819)

| | correct | wrong name | def seen | file read | file seen | file missed |
|---|---|---|---|---|---|---|
| Qwen3-4B (base) | 10.5 | 7.7 | 16.6 | 23.7 | 21.6 | 19.9 |
| CodeScout-4B | 26.6 | 5.5 | 29.3 | 8.5 | 17.0 | 13.1 |
| CodeScout-14B | 30.0 | 1.3 | 25.4 | 10.0 | 16.0 | 17.2 |
| Claude Sonnet 4.5 | 51.8 | 0.6 | 15.6 | 10.4 | 6.3 | 15.3 |

## Reading

- The biggest loss for CodeScout-4B is **seen but not submitted**: 29% of gold functions on Verified, 40% on Pro, more than it gets right. On non-leaky Verified issues it is 36%, against 21% correct. Search finds the code; the model doesn't commit to it.
- **Wrong names** cost 5.5% of Verified gold functions (the checker recovers these); 0.9% on Pro. The base model has more (7.7%), CodeScout-14B and Claude almost none.
- **Never reaching the file** (file seen or missed) is 30% for CodeScout-4B on Verified, but 45% on 4+ function issues: there search does fall short.
- RL moves base Qwen3-4B mostly from "file read, def never shown" (23.7 → 8.5) and wrong names toward "def seen" and correct: it learned to look at the right functions more than to submit them.
- Claude's correct share is about twice CodeScout-4B's with a similar missed-file rate; the difference is mostly in def seen (15.6 vs 29.3) and file seen (6.3 vs 17.0), i.e. committing and reading.
