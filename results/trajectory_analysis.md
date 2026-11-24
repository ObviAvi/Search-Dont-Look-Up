# Trajectory analysis: where CodeScout-4B loses reward, and what a harness could fix

Inputs: released eval trajectories (`CodeScout_Eval_Rollouts`) for Qwen3-4B, CodeScout-4B/14B, GPT-5 and Claude Sonnet 4.5 (with reminder).
Stats: `python -m src.trajectories` writes `results/trajectory_stats.parquet` and `results/gold_stages.parquet`.
Hand reading: 16 failing (function F1 < 0.5) non-leaky CodeScout-4B trajectories, 10 Verified + 6 Pro, sampled with `random_state=0`.

Sanity check: function F1 recomputed from the same predictions matches the paper (CodeScout-4B 36.8, Claude 61.8 on Verified).

## 1. Discovery vs commit: the gold function is usually in context, just not submitted

For each gold function, the furthest stage the trajectory reached:

- `missed_file`: the gold path never appears.
- `file_seen`: the path appears but the file is never read.
- `file_read`: the file is read but `def name` never appears in output.
- `def_seen`: the `def name` line appears in tool output for that file, but the function isn't submitted.
- `submitted`: the function is in the final prediction.

Function-level, % of gold functions:

| Verified | missed_file | file_seen | file_read | **def_seen** | submitted |
|---|---|---|---|---|---|
| Qwen3-4B | 19.9 | 21.7 | 24.7 | 23.2 | 10.5 |
| CodeScout-4B | 13.2 | 17.0 | 9.0 | **34.2** | 26.6 |
| CodeScout-14B | 17.2 | 16.0 | 10.1 | 26.6 | 30.0 |
| GPT-5 | 16.2 | 14.8 | 9.0 | 15.0 | 44.9 |
| Claude 4.5 | 15.3 | 6.3 | 10.4 | 16.2 | 51.8 |

| CodeScout-4B, `def_seen` share | Verified | Pro |
|---|---|---|
| all | 34.2 | 40.4 |
| non-leaky | 40.2 | 37.0 |
| 4+ functions | 36.7 (6.0 submitted) | 41.3 (13.1 submitted) |

- CodeScout-4B *finds* the gold file about as often as Claude: `missed_file` is 13% vs 15%. It loses at the **selection** step. More of its gold functions are seen and dropped than are submitted.
- Most of the unsubmitted gold was seen through bulk reads (`cat file | sed -n 1,500p`): 211 of 280 on Verified. The rest came from targeted grep hits. So the information was in context, but buried in a 500-line dump.
- **Oracle ceiling:** adding every seen-but-unsubmitted gold function to the prediction takes Verified function F1 from 36.8 to 58.0 (non-leaky: 24.6 to 47.8). Counting only grep hits, it goes to 43.0. These are upper bounds, not achievable numbers. They show that commit is worth more than better search.

Caveat: `def_seen` is a regex heuristic. It misses defs cut off by output clipping, and it counts a same-named method elsewhere in the gold file.

## 2. Right function, wrong name: qualifier errors

Among CodeScout-4B's wrong predictions on Verified, 65 of 578 predicted entities (11%) have the **right file and the right function name but the wrong qualifier**. Examples from the hand sample:
- `makemigrations.py:handle` should be `Command.handle`.
- `options.py:ChangeList.get_search_results` should be `ModelAdmin.get_search_results`.
- `powershell.py:ShellModule._parse_clixml` should be the module-level `_parse_clixml`.
- `Count.as_sql` was submitted; the gold is the inherited `Aggregate.as_sql`.

Remapping those predictions onto the matching gold entity:

| | Verified F1 | Verified non-leaky | Pro F1 |
|---|---|---|---|
| CodeScout-4B | 36.8 → **44.6** | 24.6 → **31.2** | 29.3 → 30.3 |
| Claude 4.5 | 61.8 → 62.6 | 51.5 → 51.9 | 42.6 → 42.9 |

This is a small-model failure that a deterministic harness step can fix:
- **Resolve with an AST index:** look up each submitted `(file, name)` in a symbol index of the repo and rewrite it to the canonical `Class.method`.
- **Reject and retry:** reject entities that don't exist, such as functions the issue asks to *add* (`set_state_for_host`) or hallucinated `babel/...` paths, and give the model one retry.

The resolution is near-oracle: it is exact only when the name is unique in the file.

**Update:** the real checker, which doesn't use gold, is in `results/checker.md`. It gives 36.8 → 44.0 for CodeScout-4B on Verified, close to this 44.6 estimate.

## 3. Broken commands and wasted calls

| Verified, per trajectory | CodeScout-4B | Qwen3-4B | Claude 4.5 |
|---|---|---|---|
| tool calls | 9.3 | 7.9 | 11.3 |
| failed calls (exit ≠ 0) | **2.6** | 2.5 | 0.6 |
| tool output chars | **54.9K** | 21.7K | 17.8K |

- **`rg ... --type f` (`unrecognized file type: f`) accounts for 805 failed calls on Verified, about 1.6 per trajectory.** It's a learned tic: CodeScout-4B's first turn is almost always `find | xargs rg -l X` followed by three `rg -l Y --type f` calls. Three of the four are dead. Sometimes the dead query was exactly the right one: in `django-15037`, `rg -l inspectdb --type f` would have found the gold file. In `sphinx-8056`, `rg -l napoleon` would have too.
- Other failures: nonexistent paths (`src/`, `system/facts/os/`, `src/core/importers/...`), and `grep` with no pattern.
- Output volume is about 3× Claude's, mostly from `cat file | sed -n '1,500p'` (and `1,1000p`). Bulk reads both fill the context and hide the relevant `def` (section 1).

Harness fixes:
- Rewrite or lint commands, e.g. strip `--type f` and turn `-t py` into a real file type. This is trivial and gives back about 1.6 calls per trajectory.
- Return "path does not exist; closest matches: …" for missing paths.
- Replace raw `cat` of big files with an outline view: the class and def skeleton with line numbers, then targeted reads.

## 4. Search terms come from the issue, not from hypotheses

On non-leaky Verified issues, **82.5% of CodeScout-4B's grep patterns use only words that appear in the issue**. Claude's figure is 52%.

CodeScout-4B searches the issue's vocabulary (`"distinct"`, `"Case"`, `"foreign key"`, `"class"`, `"model"`). Claude searches for the identifiers the code probably uses. Examples of the 4B model going wrong:
- `sympy-21612`: a LaTeX *parsing* symptom whose fix is in the *printer*. The model never forms that hypothesis.
- `sphinx-10466`: it guessed `babel/messages`, which isn't in the repo.

This is the "search, don't look up" gap in its most direct form. A harness can:
- Ask for 3–5 **candidate identifiers or code idioms and suspected subsystems** before the first search.
- Seed the first turn with a repo map (top-level packages plus module names), so guesses are grounded. Three of the 16 hand-read failures hallucinated directory structure.

## 5. Multi-location: under-submission

| CodeScout-4B, Verified | 1 fn | 2-3 fns | 4+ fns |
|---|---|---|---|
| mean gold functions | 1.0 | 2.25 | 8.1 |
| mean predicted functions | 1.07 | 1.19 | 1.78 |

The model submits about 1–2 functions no matter how many the fix touches; the prompt says "prioritize precision". Hand-sample examples:
- `sympy-14531`: all 12 gold `StrPrinter._print_*` methods were in context; it submitted 3 unrelated ones.
- `qutebrowser-e57b…`: found 1 of 3 gold methods in `blockutils.py`. It missed the two `adblock_update` callers in sibling files.

Harness fixes:
- **Sibling/caller expansion:** after the first answer, list the same-class siblings matching the pattern, plus callers and callees of submitted functions, and ask "which of these also change?".
- Remove the precision directive. This is the proposal's prompt-only check.

## 6. Turn use and pivoting

- CodeScout-4B usually finishes at turn 4–5 on Verified (370 of 500), while Claude uses all 6. Longer CodeScout-4B trajectories score worse (6+ turns: F1 0.17–0.29). Those are mostly cases where it was lost, not cases where extra search helped.
- **No pivot** (the professor's example) shows up mainly on Pro:
  - `openlibrary-b112…`: 15 turns, the same nonexistent file `cat`'d three times, never submitted.
  - `ansible-748f…`: five turns of greps in an invented `system/facts/os/` directory.

  A per-directory or per-file budget, a "you already ran this" deduplicator, and a coverage note ("explored: X; candidates not yet opened: Y") target this directly. In aggregate, though, it's a smaller effect than sections 1–3.

## Hand-sample tally (16 failing non-leaky CodeScout-4B trajectories)

| failure | count | fixable by |
|---|---|---|
| right function seen, wrong qualifier or nonexistent entity submitted | 7 | AST validation and retry |
| gold `def` in context, other function chosen | 3 | candidate ledger and selection step |
| multi-location under-submission | 3 | sibling/caller expansion |
| hallucinated paths / no pivot | 3 | repo map, path correction, budget |
| wrong subsystem (no hypothesis) | 2 | identifier/subsystem hypotheses |
| key query killed by `--type f` | 3 | command linting |

Categories overlap, so the counts sum to more than 16.

## Suggested harness, in order of expected gain per effort

1. **Submission validator** (sections 2 and 1): AST symbol index, canonicalize qualifiers, reject nonexistent entities, one retry. Deterministic, no extra model calls, up to +7.8 Verified F1 for CodeScout-4B.
2. **Command linting and outline reads** (section 3): fix `--type f`, correct missing paths, replace bulk `cat` with outline plus targeted reads.
3. **Candidate ledger** (section 1): the harness records every `def` the agent saw in grep hits and reads. At submit time it shows a compact candidate list for the model to pick from. The ceiling is the 36.8 → 58.0 gap.
4. **Hypothesis-first search and repo map** (section 4): the most on-thesis intervention, and the one to evaluate on non-leaky and masked issues.
5. **Expansion step for multi-location** (section 5).
6. **Pivot budget** (section 6), plus test-time scaling (best-of-N with location voting) as the compute-matched baseline that 3–5 have to beat.

Items 1–2 are mostly deterministic and could also be applied offline to existing predictions. The qualifier remap above is one such replay. Items 3–6 need live rollouts with a served 4B model.
