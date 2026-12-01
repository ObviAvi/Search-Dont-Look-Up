# Data notes

All datasets from the OpenHands HF org, downloaded 2026-10-28 into `data/raw/` (`scripts/download_data.sh`).
CodeScout code: https://github.com/OpenHands/codescout @ `f25decf9`.

## Benchmarks (`SWE-bench_Verified-locagent`, `SWE-bench_Pro-locagent`)

| col | notes |
|---|---|
| `instance_id`, `repo`, `base_commit`, `problem_statement`, `patch` | standard SWE-bench fields |
| `file_changes` | list of `{file, changes: {edited_entities, edited_modules, added_entities, added_modules}}`; any field may be None |

- Gold (as used by CodeScout's reward): files = `file`; modules = `edited_modules`; functions = `edited_entities`. `added_*` is ignored.
- Entity format: `path.py:func` or `path.py:Class.method`. Module format: `path.py:Class` or `path.py:func`.
- Verified: 500 rows; 1 has `file_changes=None`; 46 have no gold function, so function F1 is always 0.
- Pro: 264 rows (ansible 96, openlibrary 90, qutebrowser 78); 26 have `file_changes=None`; 30 have no gold function.

## Eval rollouts (`CodeScout_Eval_Rollouts`)

`data/<setup>/<swe_bench_verified|swe_bench_pro|swe_bench_lite>-*.parquet`, 12 setups.

| col | notes |
|---|---|
| `instance_id` | |
| `chat_messages` | `{messages, tools}`; messages are OpenAI-style (`role`, `content[].text`, `tool_calls[].function.{name,arguments}`); tools are `terminal` and `localization_finish` |
| `prediction` | `{files, modules, entities}` parsed from the `localization_finish` call; None if the agent never finished |
| `metrics` | token usage and latencies |

- Not every instance has a rollout (Verified: 1-7 missing per setup). Missing = score 0.
- Pro rollouts include 2 instance ids that are not in the HF Pro benchmark. The paper evaluates on 266 Pro instances and divides by 266 (those 2 score 0). `src/rescore.py` reports both; with the 266 denominator, all 216 values in paper Tables 3-4 match to within 0.01.
- Predictions are stored as CodeScout scored them. When the model puts `Class.method` in `function_name` with an empty `class_name`, the stored module is `path:Class.method`, which never matches gold modules. This is a CodeScout reward quirk, left as-is.
- `*_without_reminder` setups (Claude, GPT-5) almost never call `localization_finish` (function F1 < 3%). The `*_with_reminder` setups add a message before the last turn telling the model to submit (paper section 4.3). Use those as frontier baselines.
- Assistant messages have empty `content`; everything is in `tool_calls`. Terminal outputs end with `[Command finished with exit code N]`.
- All CodeScout-4B Pro rollouts (and 29% of 14B ones) have tool outputs prefixed with `[Previous command outputs are truncated...]` plus a PS1 JSON block. Verified and the other setups don't. This is a scaffold artifact.
- Eval turn limits (paper section 4.3): the system prompt says 6 turns for 4B models and 4 for the rest. The backend allows 15 turns for open models and 6 for closed ones.

## Training rollouts (`CodeScout_Training_Rollouts`)

`CodeScout_4B/`: 15,805 rows, columns `instance_id, reward_dict{multilevel_localization_f1_reward, file_reward, module_reward, entity_reward, multiturn_reward}, chat_messages, step, rollout_number`.

- 4B: 1,640 unique issues, 200 steps, 8 rollouts per issue, 35.0% zero-signal groups.
- 14B: 9,760 issues, 300 steps, 4 rollouts per issue, 65.4% zero-signal groups.

## SWE-smith pool (`SWE-smith-py-code-search`)

39,287 rows, same schema as the benchmarks (`base_commit` is None). CodeScout's own `data/swe_smith/train.parquet` has 39,187 rows plus 100 validation rows.

## CodeScout-4B training config (paper section 4.1 + scripts/run_async_training_4b.sh)

- Base model Qwen3-4B-Instruct-2507. GSPO loss, full fine-tuning, lr 1e-6, clip 3e-4/4e-4, no KL, no entropy loss.
- Advantages are reward minus group mean, with no std normalization (Dr. GRPO). In the paper's Pro ablation (Appendix E, 4-turn setup), turning std normalization on raised function F1 from 23.3 to 26.4.
- Loss is masked for rollouts that hit the step limit without calling `localization_finish`.
- 200 steps on 1.6K issues, 8 issues x 8 rollouts = 64 per step. The proposal uses 16 x 4: same total per step, smaller groups.
- 6 turns in the system prompt. The script sets `generator.max_turns=10` as the backend cap.
- 40K context; 8xH100, split half inference and half training. Async training with up to 4 steps of staleness.
- The training data covers 128 SWE-smith repos, none of which overlap with the eval benchmarks (section 4.1).
- Gold extraction comes from LocAgent's scripts. Issues whose PRs create or delete files are dropped, and non-Python files are ignored (section 3.1). Function gold is "functions or methods edited by the patch", the same as our edited-only labels.
