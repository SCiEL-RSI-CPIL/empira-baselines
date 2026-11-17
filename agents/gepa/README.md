# GEPA adapter (gepa-ai/gepa @ 15ee314f, v0.1.4)

`setup.sh` creates `frameworks/gepa/.venv` (Python 3.12) and installs the pinned checkout
(`frameworks/gepa/src`, non-editable) plus the runtime part of its `[full]` extra that is needed here
(`litellm>=1.83,<1.92`, `tqdm`, `cloudpickle`; the optional mlflow/wandb/datasets trackers/loaders are
not installed). Nothing under `frameworks/gepa/src` is modified and nothing is monkeypatched.

## How GEPA is driven

`run.py` calls GEPA's public **`gepa.optimize_anything.optimize_anything`** with
`OptimizeAnythingConfig(engine="gepa", engine_config=<GEPAConfig fields>)`. The `gepa` engine runs the
GEPA core (`GEPAEngine`): Pareto candidate selection, round-robin component selection, reflective mutation
of the selected component from minibatch side information, strict-improvement acceptance on the
minibatch, valset scoring of accepted candidates. Reflection prompt = optimize_anything's template built
from `objective` + `background` (the task statement). Reflection LM = litellm `openai/<AR_MODEL>` with
`api_base=OPENAI_BASE_URL`, `api_key=OPENAI_API_KEY` (via `reflection_lm_kwargs`).

### Program tasks (EVOLVE-BLOCK code) - single-task search
* `seed_candidate` = `Task.block` (the seed EVOLVE-BLOCK text); no dataset/valset.
* `evaluator(candidate)` = `RunEvaluator.evaluate_block(candidate)` -> `(combined_score, side_info)`, where
  side_info = `score`, `combined_score`, `valid`, `error` (the evaluator's error text, e.g. overlap /
  traceback) and the remaining evaluator output (JSON, truncated; best-known/reference-value keys removed, see
  Deviations). This is GEPA's ASI for reflection.
* Invalid candidates get the finite score `-1e12` (GEPA averages/sorts scores; the harness sentinel
  -1.8e308 is not used inside GEPA). Valid scores are clamped at `-5e11` (never reached in practice).
* `cache_evaluation=True` (as in GEPA's circle-packing example), so the parent's minibatch re-evaluation
  and the child's valset evaluation are cache hits: **one logged evaluation per GEPA iteration**.
* Reflection `max_tokens=16000` (full code blocks); minibatch size 1 (optimize_anything default for
  single-task mode); merge/refiner off (optimize_anything defaults).

### Model-driven language tasks (`solve(question, llm)`) - generalization mode
* Candidate = `{"instruction": ..., "system_prompt": ...}` (seed = `harness.prompt_tasks.SEED_INSTRUCTION`,
  `SEED_SYSTEM`); rendered with `harness.prompt_tasks.instruction_block(instruction, system_prompt)`, i.e. the
  fixed prompt-only `solve()` template. GEPA co-optimises both components (round robin).
* `dataset` = `harness.prompt_tasks.train_items(task, 50)` (seed 1, disjoint from the evaluation sample;
  loaded in the tasks interpreter). Per-example evaluator = `run_items(merge_block(block), [item], run_id)`:
  task model calls are metered on `<run_id>__task` and are **not** evaluations. Side info per example:
  question, model output (truncated to 4k chars), expected answer, correct/incorrect feedback.
* `valset` = 30 further training items (`GEPA_N_VAL`), one instance each, scored like the minibatch items, so
  GEPA keeps a Pareto front per validation item. The first time GEPA scores a candidate on the valset (the seed,
  then each child accepted on its minibatch) the adapter logs the run's evaluation of it,
  `RunEvaluator.evaluate_block(instruction_block(...))` on the task's fixed 20-item evaluation sample. GEPA does
  not see that result. (Until 2026-11-16 the valset was one pseudo-instance standing for the evaluation sample.)
* Minibatch size 3 (paper / optimize_anything default), `perfect_score=1.0`, `skip_perfect_score=True`
  (the `gepa.optimize` defaults for prompt optimisation: no reflection on an all-correct minibatch),
  `parallel=True, max_workers=3` for minibatch rollouts, reflection `max_tokens=8000`.

## Budget mapping
* The binding limit is a GEPA stop callback (`HarnessBudgetStopper`) that stops at an iteration boundary
  once the run's evaluation counter (`<run_dir>/.evals.count`) reaches `AR_MAX_EVALS`. Each iteration
  makes at most one new logged evaluation, so runs end at exactly `AR_MAX_EVALS` evaluations unless
  stopped earlier. (`OptimizeAnythingConfig.max_evals` sets GEPA's `max_metric_calls`, which also counts
  cache hits and training rollouts, so it is used only as a backstop.)
* Stops besides the budget: 50 iterations in a row without a new evaluation on program tasks, 100 on prompt
  tasks (`IdleStopper`); a wall limit of 285 min (agent.json timeout 300 min). GEPA's metric-call cap is set out
  of reach (1000 per evaluation). Until 2026-11-16 the caps were 3 and 25 metric calls per evaluation and the wall
  limit 135 min.
* Budget exhaustion inside an iteration (harness refusal, task-model 402) raises
  `gepa.oa.budget.BudgetExhausted`, which the OA engine handles by returning the best saved state.
* Campaign budgets: program tasks 100 evaluations; prompt tasks 50 (each accepted candidate costs 30 valset
  rollouts and one 20-question evaluation; each iteration up to 6 minibatch rollouts).

Outputs: `<run_dir>/gepa_oa/` (eval-server records, summary), `<run_dir>/gepa_state/` (GEPA state,
`run_log.txt`), `<run_dir>/gepa_result.json` (best candidate, GEPA's best valset score, metric calls),
`<run_dir>/train_items.json` (prompt tasks).

## Deviations
* On prompt tasks GEPA selects on its own validation items, not on the evaluation sample; the logged evaluations
  are measurements it does not see (MIPRO's adapter works the same way).
* `skip_perfect_score=True` on prompt tasks follows `gepa.optimize` rather than optimize_anything's default.
* Side info carries the eval server's `_budget` field (added by optimize_anything's eval server itself); it
  shows the run's evaluation budget, not GEPA's metric-call counter (second audit).
* **2026-11-02 (arena rule: no corrective instructions).** The prompt-task `background` ended with "…so the prompt
  must work for any question of this benchmark; do not hard-code answers to specific questions." The clause after
  the semicolon was ours, not GEPA's, and is removed; the factual part (fixed model, unseen questions) stays. The
  one language run made before (2026-10-16) had already been set aside. The program-task `objective`/`background` (task
  description, candidate format, invalid-score value, fixed program context) carry only task facts and format.
* **2026-11-02 (arena rule: no best-known values / reference outputs).** On program tasks the side info's
  `evaluator_output` forwarded every extra key of the suite evaluator's result. Some evaluators put a best-known
  value there (`reference: 60` on science-tcs-sorting-network-16, `published` on alphaevolve circle packing, first
  autocorrelation and Lennard-Jones-38, `best_known_cycles` on coral), so GEPA's reflection LM saw the target that
  no other workflow receives (the generated facade passes only score, combined_score, valid and error). Keys whose
  name has a part (start of the name or after `_`) beginning with `published`, `reference`, `best_known`, `optimum`
  or `sota` are now dropped at any depth (`_drop_reference_keys`); the other diagnostics stay. `main.gepa.science-tcs-sorting-network-16.s0` saw `reference: 60` and is queued to be redone;
  `main.gepa.eoh-online-bin-packing.s0` had no such key and stands.


## Second audit (2026-11-16)
An independent review of this adapter against the GEPA code and the logs of the finished runs. On program tasks
the adapter is a faithful run of `optimize_anything`'s single-task mode, and budget accounting is exact.

| Found | Evidence | Change |
|---|---|---|
| Language tasks: the validation set was one pseudo-instance, so GEPA had one Pareto front with one key and always mutated the current best. The instance-wise front is the method's defining component. | every front `{0: {k}}`; "Selected program 0" 110 times in the BBH run | `valset` = 30 held-out training items, one instance each; every candidate GEPA scores on it is logged once as the run's evaluation |
| The feedback of every evaluation carried GEPA's metric-call cap as the budget. | bin packing: "max_evals 303 ... remaining_evals 302" in all 102 reflection prompts of a run of 100 evaluations | the block shows the run's evaluation budget (`BudgetTracker.status` is replaced) |
| The metric-call caps (3 per evaluation on program tasks, 25 on language tasks) could end a run with evaluations unused. | sorting network: 251 of 303 metric calls used | cap out of reach (1000 per evaluation); stop after 50 (program) or 100 (language) iterations in a row with no new evaluation |
| The adapter's own wall limit was 135 minutes, from when the runner's was 150; the campaign's limit is 300. | `run.py` | 285 minutes, `agent.json` 300 |
| A failed training rollout was cached as a score of 0, and any error containing "budget" ended the run. | code; 0 occurrences in the logs | the failure is marked transient (not cached); only the gateway's 402 ends the run |
| A run cut off by the wall limit or the task-model cap ended "completed". | code | exit code 3 (`GEPA_SHORT`) unless the idle stop ended the run |

What a reader should know about GEPA on **program tasks**: with one task and one score there is a single
instance, so the Pareto front has one key there by upstream's own design, and with strict-improvement
acceptance GEPA is a hill-climber that always mutates the best program and rejects ties. The one final run
(`eoh-online-bin-packing`) never left the seed: all 102 reflection prompts were identical, and the model kept
returning best-fit variants that tie on integer item sizes. That is the method's behaviour in this mode, not an
integration fault. Upstream's code example for circle packing also switches on a refiner and an objective
frontier; the adapter uses the launcher defaults (arena rule 4: no repair calls the paper does not have).

Kept and stated: both prompt components (`instruction` and `system_prompt`) are evolved, where EvoPrompt, ProTeGi
and PromptAgent keep the system prompt fixed; program-task feedback includes the evaluator's extra diagnostics.

Checked after the change with the offline mock gateway: a program task (8 of 8 evaluations, stopped by the
budget) and a language task (validation set scored per item, one logged evaluation per candidate, idle stop).
Not checked: a language run with the real models. Expect about 3,000 task-model calls for 50 evaluations.

The final run on `eoh-online-bin-packing` was made with the old budget block and is queued to be redone
(`results/main/_set_aside/`, each with its reason).
## Smoke tests
Two paid smoke runs were made on 2026-10-16 with the code of that day (`runs/adapter-smoke-gepa`, `runs/adapter-smoke-gepa-prog`): circle packing,
10 of 10 evaluations, 2.141 → 2.627; BBH logical deduction, 4 of 4 evaluations, 0.05 → 0.45. The mock-gateway checks
of the current code are in the second audit above.
