# Submission checker, replayed offline on released predictions

`python -m src.checker` (needs `sh scripts/clone_repos.sh`, ~2.2GB into gitignored `data/repos/`). Runs in ~35s.
Outputs: `results/checker_scores.parquet` (setup × benchmark × instance × variant) and `results/checker_actions.parquet`.

## What it does

The checker never looks at gold. It takes each rollout's raw `localization_finish` locations and rebuilds the prediction with CodeScout's conversion; the rebuild reproduces every non-empty stored prediction exactly. Each location is then checked against the AST of the file at `base_commit`:

| rule | example from CodeScout-4B |
|---|---|
| path doesn't exist, exactly one repo path ends with it → rewrite | `lint/pylinter.py` → `pylint/lint/pylinter.py` |
| `Class.method` in `function_name` or `class_name` → split | |
| method not on class, defined on a same-file base class → `Base.method` | `Count.as_sql` → `Aggregate.as_sql` |
| exactly one def with that name in the file → that def | `makemigrations.py:handle` → `Command.handle` |
| name is a nested def inside exactly one function → the enclosing function | `check_uri` → `CheckExternalLinksBuilder.check_thread` |
| still invalid (`canon_drop` only) → file + class if the class exists, else file only | |

- `canon` applies only the rewrites.
- `canon_drop` also prunes invalid functions. It is the offline stand-in for "reject and retry".

Index check: 816/819 Verified and 1163/1165 Pro gold entities are canonical in the index. The misses are classes defined inside functions (django `RelatedManager`) and two others.

## Results (function F1 ×100, `canon_drop`)

| | Verified | Verified non-leaky | Verified leaky | Pro |
|---|---|---|---|---|
| Qwen3-4B | 13.3 → **24.4** (+11.2) | 6.5 → 12.6 | 24.1 → 43.4 | 8.2 → 13.2 (+5.0) |
| CodeScout-1.7B | 28.2 → 31.0 (+2.7) | 16.4 → 19.0 | 47.2 → 50.2 | 18.4 → 18.9 |
| CodeScout-4B | 36.8 → **44.0** (+7.2) | 24.6 → **30.1** | 56.4 → 66.4 | 29.3 → 30.5 (+1.3) |
| CodeScout-14B | 40.3 → 42.5 (+2.2) | 26.3 → 28.3 | 62.8 → 65.1 | 29.0 → 30.3 |
| GPT-5 | 54.8 → 56.2 (+1.4) | 45.6 → 46.3 | 69.6 → 72.0 | 36.1 → 37.3 |
| Claude 4.5 | 61.8 → 62.5 (+0.8) | 51.5 → 51.8 | 78.2 → 79.8 | 42.6 → 43.3 |

Paired bootstrap 95% CIs on the gain (2,000 resamples):

| | Verified | Pro |
|---|---|---|
| CodeScout-4B | +7.2 [5.3, 9.6] (43 instances improved) | +1.3 [0.4, 2.4] |
| Qwen3-4B | +11.2 [8.7, 14.0] | +5.0 [3.1, 7.3] |
| Claude 4.5 | +0.8 [0.2, 1.6] | +0.7 [0.1, 1.5] |

Other levels for CodeScout-4B on Verified:
- Function precision: 40.7 → 49.1. Function recall: 35.7 → 42.8.
- Module F1: 46.0 → 52.3.
- File F1: 68.5 → 68.7.

Of the 43 CodeScout-4B instances that improved on Verified, 31 involve a `unique_name` rewrite, 6 `inherited` and 4 `nested`.

## Reading

- **The checker gives CodeScout-4B on Verified more than half of the RL gain from 4B to 14B, at zero model cost.** With the checker, CodeScout-4B (44.0) beats unchecked CodeScout-14B (40.3) and reaches A²Agent-4B's reported 38.6 and FastContext-4B's 38.5 or better.
- The gain shrinks as models get stronger: Qwen3-4B > CodeScout-4B > 14B > GPT-5 > Claude. Naming errors are a small-model failure.
- The gain is mostly on **leaky** issues (+10.1 vs +5.5 for CodeScout-4B). The model found the named function but wrote its qualifier wrong. So the checker does not close the leak gap. Like better RL, it raises both splits.
- Pro gains are small: CodeScout-4B's Pro misses are mostly search and multi-location failures, not naming.
- Regressions:
  - Function F1 drops on 1 of ~4,600 replayed instances.
  - Module F1 drops on 29, because an `inherited` rewrite removes the subclass's module. Net module change is still positive.

## Caveats

- **Offline replay is a lower bound for a live checker.** It can't retry, so a live harness that rejects invalid entities and lets the model resubmit could gain more. It's also an upper bound in one sense: some `unique_name` rewrites only help because the model happened to name a unique function.
- **It's evaluation-side post-processing.** When reporting, frame it as a harness component, applied identically to every model, and report original numbers alongside.
- **CodeScout's own reward doesn't canonicalize.** RL never rewarded correctly-qualified names. Adding the checker inside the training env is a cheap Part B option too: it would change the reward, so it would need its own arm.

## Why the names are wrong: missing context or the model? (`python -m src.class_context`)

For each submitted method the checker could resolve, we checked whether the correct `class C` header ever appeared in tool output for that file.

| Verified, error rate (missing or wrong class) | class header never shown | class header shown |
|---|---|---|
| Qwen3-4B | 80% (74/93) | 41% (34/83) |
| CodeScout-4B | 55% (17/31) | 13% (42/329) |
| CodeScout-14B | 27% (12/45) | 6% (24/390) |
| Claude 4.5 | 6.5% (12/185) | 0.3% (1/288) |

- **Missing context raises errors for every model.** The hypothesis holds: a `def` seen without its class is much more likely to be misnamed.
- **For the same context, small models err far more.** Without the header, Claude still names the class correctly 93.5% of the time (indentation, imports, prior knowledge of the codebase). With the header shown, CodeScout-4B still errs 13% of the time, against Claude's 0.3%.
- **For CodeScout-4B, most errors happen with the class visible:** 42 of 59 on Verified, 16 of 20 on Pro. It mostly reads files with `cat | sed -n 1,500p`, and the header is often hundreds of lines from the def. Only ~50–60% of the time is it in the same output, above the def.
- **For Qwen3-4B, most errors happen with the class never shown:** 74 of 108. It relies more on grep hits, which show only the def line. That's the grep mechanism exactly.
- Caveat: "shown" means present somewhere in output for that file, not that the model attended to it.
