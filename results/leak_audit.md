# Leak-label audit (first pass, 2026-12-02)

Covers every leaky issue, not the 50-per-benchmark sample in `leak_audit_sample.md`. Each match of a leaked name in the problem statement was typed automatically: call `name(`, attribute `.name`, backticked, traceback frame `in name`, code line, identifier-like (has `_` or camelCase), or plain prose. Issues whose matches are all code-like were taken as correct without reading. **The 25 prose-only issues and the 22 dunder-only issues were read by hand** (Claude, first pass; worth a second look by a person). Script: scratch, logic summarized here.

## Leaky label (false positives)

| | leaky | code-like match (taken as correct) | prose-only, read | dunder-only, read | judged wrong | noise |
|---|---|---|---|---|---|---|
| Verified | 192 | 164 | 9 (4 wrong, 1 borderline) | 19 (0 wrong) | 4-5 | **~2.5%** |
| Pro | 65 | 46 | 16 (12 wrong) | 3 (1 wrong) | 13 | **~20%** |

Wrong (the word is not a reference to the gold function):
- Verified: `serialize` as the `serialize=False` kwarg (django-12125, django-14580), `join` as SQL join (django-15554), `transform` as the `set_output(transform=...)` kwarg (sklearn-25102). Borderline: "the migrate command" for `MigrationExecutor.migrate` (django-15252).
- Pro: ordinary English words in long, spec-style Pro issues: `reset`, `distribution`, `search`, `hash`, `settings`, `save`, `main` (from a Python version string), `deprecated`, `decrypt`, `archive` (×2), `seed`; and `__init__` meaning a package `__init__.py` (ansible module_common).

Correct despite prose-only: named commands and methods written as words, e.g. "database client runshell", "Filter floatformat", "the deconstruct method", ":buffer command", ":rl-rubout", "display, warning, and deprecated messages". All 19 Verified dunder-only issues are real pointers (traceback frames like `legend.py, line 441, in __init__`, or `Field.__hash__()`), so dunders are not a noise source on Verified, contrary to the concern in the plan.

## Non-leaky label (false negatives)

Of the non-leaky issues with gold functions, 11 / 262 on Verified and 2 / 169 on Pro call a gold function whose name is under the 4-character cutoff (`fit(`, `get(`, `y(`, `add(`); 1 per benchmark matches only case-insensitively. About 4% of Verified non-leaky could be called leaky, almost all through generic names like `fit`.

## Effect on the results

- Verified labels are reliable (about 97% precision on leaky); the leak-gap results stand.
- Pro's leaky split is about 20% noise (mostly generic words), which biases the Pro leak gap toward 0, so the Pro gaps are if anything underestimates. Pro leaky has only 65 issues, so Pro split results already carry wide CIs; say both in the report.
- Rule unchanged (per CLAUDE.md conventions); this file quantifies its noise.
