# Presentation script: Search, Don't Look Up

**10 minutes, hard stop, then 2 minutes of Q&A.** The instructor warns at 3 minutes and 1 minute left, and stops talks that run over. Required parts: Motivation, Related Work, Methodology, Results (setup + results), Conclusions and Future Work.

About 1,250 spoken words total (~130 words per minute), targeting 9:15 to leave 45 seconds of slack. **Rehearse with a timer.** If you're over, cut the lines marked *(cut if long)* first.

Deck: https://claude.ai/artifact/6u8UL5CdXMULsVoK7E2bbZ (10 slides, matching the table below; each slide's speaker notes hold its lines).

| # | Slide | Part | Ends by |
|---|---|---|---|
| 1 | Cover | | 0:10 |
| 2 | Problem and leakage | Motivation | 1:10 |
| 3 | Related work | Related Work | 1:55 |
| 4 | Study design | Methodology | 2:55 |
| 5 | Leak gap | Results | 3:45 |
| 6 | Found, not submitted | Results | 4:45 |
| 7 | The harness | Methodology | 6:00 |
| 8 | +9 F1 | Results | 7:15 |
| 9 | Non-leaky and base model | Results | 8:30 |
| 10 | Conclusions and future work | Conclusions | 9:15 |

At the **3-minutes-left** warning you should be on slide 8. At **1 minute left**, on slide 10.

---

## 1. Cover (0:10)

> Hi, we're [names]. Our project is Search, Don't Look Up.

## 2. Problem and leakage — Motivation (1:00)

> Fault localization narrows a repository down to the few functions a fix has to touch, before anyone writes a patch. CodeScout does this with a small model, Qwen3-4B, trained with reinforcement learning. It reads a GitHub issue, runs shell commands like `rg` and `sed`, and submits the functions to edit. RL takes it from 13 to 37 function F1 on SWE-bench Verified.
>
> In the repair lecture we saw solution leakage: for a third of "solved" SWE-bench issues, the fix was already in the issue. We asked the same thing for localization. 38% of Verified issues name the function you need to find, and so do 47% of the issues CodeScout trained on. On those, the agent doesn't search; it looks the name up.
>
> So we asked: what is CodeScout's score actually made of, and how much can we improve it without retraining?

## 3. Related work (0:45)

> Agentic localization tools like OrcaLoca, AutoCodeRover and Agentless improve search with better tools or pipelines, mostly around large API models. CodeScout instead trains a small model with RL. SWE-Bench+ showed solution leakage inflates repair results. And AutoFL showed that running a localizer several times and voting helps.
>
> We differ in two ways. We measure leakage for localization, not repair, both in the benchmarks and in the data the RL model trained on. And we improve a fixed RL-trained model with only the harness around it, and check whether the gains hold on issues that don't leak the answer.

Slide content: three short columns. *Localization agents* (OrcaLoca, AutoCodeRover, Agentless, CodeScout). *Leakage in evaluation* (SWE-Bench+). *Test-time scaling* (AutoFL voting, self-consistency). A bottom line: "Ours: leakage measured for localization + RL training data; harness-only gains on a fixed RL model, split by leakage."

## 4. Study design — Methodology (1:00)

> Two parts. First, a diagnosis: we label every issue as leaky or not, re-score all 12 of CodeScout's released evaluation runs on each split (we reproduce all 216 numbers in the paper), and track, for every correct function, how far the agent got: never found the file, saw it, read it, saw the function, or submitted it.
>
> Second, the fixes. We keep CodeScout-4B's weights fixed and change only the harness. We serve it ourselves on a GPU and reproduce its published score first. We evaluate on SWE-bench Verified, 500 issues, and SWE-bench Pro, 264, with function-level F1. Baselines are the model's own runs and best-of-N sampling at the same compute. Anything tunable is chosen on the training set, never on the benchmarks.

Slide content: two boxes (Diagnosis / Harness fixes) and a setup strip: *Benchmarks* Verified (500), Pro (264). *Metric* function F1, with bootstrap 95% CIs. *Baselines* CodeScout-4B live (39.8, reproduces 36.8), base Qwen3-4B, best-of-N at matched compute. *Rule* tune on SWE-smith only.

## 5. Leak gap — Results (0:50)

> Every model does far better on leaky issues; Claude included, so they're simply easier. CodeScout-4B scores 56 on leaky and 25 on non-leaky. About half of what RL gained on Verified comes from the leaky 38%. And leakage wastes training: GRPO-style RL learns nothing from a group where all attempts score perfectly, and 78% of those groups were leaky.
>
> To be clear, grepping a name you're given is the right move. The problem is that leaky issues don't test search, and training on them doesn't teach it.

## 6. Found, not submitted — Results (1:00)

> So where does CodeScout lose? For 34% of the correct functions, the function's definition was right there in its own tool output, and it never submitted it. That's more than it gets right. On issues that touch several functions, it submits one or fewer 73% of the time.
>
> And when it does find the right function, it often names it wrong: `handle` instead of `Command.handle`, which scores zero under exact match.
>
> So the bottleneck isn't finding code. It's committing to it and naming it.

*(cut if long: the 73% sentence)*

## 7. The harness — Methodology (1:15)

> We built four changes, each aimed at one of those failures.
>
> One: a checker. After the model submits, it parses the repository and fixes names, like `handle` to `Command.handle`, without ever seeing the answer.
>
> Two: annotate. Every search hit gets the class and function it sits in, so the model sees the full name while it's searching.
>
> Three: a recall prompt. The original prompt says "prioritize precision"; ours says return every location, and check the functions you've already seen.
>
> Four: run it three times and submit the union of the answers.

Slide content: four before/after boxes.
1. **Checker**: `makemigrations.py:handle` → `makemigrations.py:Command.handle`
2. **Annotate**: `query.py:1435:  clone = self._chain()` → `…  [in QuerySet.filter]` (the code on this line is illustrative; the suffix format is real)
3. **Recall prompt**: "Prioritize precision" → "Return EVERY location that must be modified … check the functions you have already seen"
4. **Best-of-3 union**: {A}, {A, B}, {C} → {A, B, C}

## 8. +9 F1 — Results (1:15)

> With one fixed harness, the same on both benchmarks, CodeScout-4B goes from 38.6 to 47.9 on Verified, and from 27.4 to 36.9 on Pro. About 9 points on both, with no training.
>
> Our ablation shows what carries it: take out the checker and you lose about 3 points; take out voting and you lose 3 to 5. Annotate and the recall prompt barely matter once both of those are in. And against plain best-of-3 at the same compute, we're still 3 points ahead on Pro, and 1 on Verified, which is within noise.
>
> Some things didn't work. Retrying bad names did nothing. Replacing long file reads with outlines hurt, because the model was trained on raw files. And no rule or classifier could pick the dropped functions back out offline.

*(cut if long: the "didn't work" paragraph down to one sentence)*

## 9. Non-leaky and base model — Results (1:15)

> Does this only help the easy, leaky issues? No. CodeScout-4B gains about 9 points on leaky issues and 11 on non-leaky ones, and its precision goes up.
>
> Then we gave the base model, before RL, the same harness. Without a harness, RL adds 36 points on leaky Verified issues and 21 on non-leaky ones. With the same harness on both, RL's edge on leaky issues shrinks to 7. On non-leaky issues, 15 remain. So a lot of what RL taught is output discipline, which a harness can supply. What it can't supply is search on issues that don't name the answer. Search, don't look up.

## 10. Conclusions and future work (0:45)

> To sum up: leakage inflates localization scores and wastes RL training. CodeScout's bottleneck is committing to what it finds, not finding it. A harness around the fixed model adds about 9 F1, as much on non-leaky issues. Next: closing the leak gap needs better search, like hypothesis-first search from the debugging lecture, and training on issues with the names masked out. Thanks.

---

## Q&A (2 minutes; keep answers to one or two sentences)

- **"Isn't using the name in the issue just correct?"** Yes, we don't call it cheating. The problem is that leaky issues don't measure or train search.
- **"Is +9 just from sampling 3 times?"** Partly. Plain best-of-3 with the checker reaches 46.8 Verified and 33.9 Pro; our changes add 1.1 and 3.0 on top at the same compute.
- **"Did you tune on the test set?"** No. Vote thresholds and selector settings were chosen on CodeScout's training issues and frozen first.
- **"Why not retrain?"** We planned to and cut it for time. The base-model result shows what training adds over a harness: about 11 points overall, mostly on non-leaky issues.
- **"Why keep annotate and the recall prompt if the ablation says they don't matter?"** They each help alone (about +3 over plain voting on Pro) but overlap with the checker and voting. The cheapest version is best-of-3 + checker. On the base model annotate does matter (−4 without it).
- **"Does the checker just game exact match?"** Partly, so every result is reported with and without it. Without it, annotate alone still adds 4.5 on Verified.
- **"How good is the leak label?"** We audited every leaky label: about 97% right on Verified, about 80% on Pro.
