# LoongFlow adapter (math agent, Plan-Execute-Summarize)

Official code: baidu-baige/LoongFlow @ `945c78bc` (checked out at `frameworks/loongflow/src`, never edited).
`setup.sh` builds `frameworks/loongflow/.venv` (Python 3.12, uv) from the repo's `uv.lock` (`uv export --frozen`,
no dev group; packages from PyPI instead of the lock's Tsinghua mirror) and puts `src/src` (package `loongflow`)
and the repo root (package `agents`) on `sys.path` with a `.pth` file.

## How it is driven
`run.py` runs LoongFlow's own math-agent runner `agents.math_agent.math_evolve_agent.MathPESAgent` (what
`run_math.sh <example>` starts) in-process with its native CLI arguments
`--config task_config.yaml --task-file task.txt --eval-file eval_program.py --initial-file initial_program.py`,
all generated in `AR_RUN_DIR/loongflow/` (LoongFlow's workspace, database checkpoints and logs go to
`AR_RUN_DIR/loongflow/output/`). Workers: planner `evolve_planner` (ReAct with database tools), executor
`evolve_executor_fuse` (Chat mode below the score threshold, ReAct mode with an `evaluate_solution` tool above
it), summarizer `evolve_summary` (ReAct reflection, every child stored with its weight). LLM calls use
LiteLLM with model `openai/<AR_MODEL>`, `model_provider: openai`, `url: OPENAI_BASE_URL` (native tool calling
through the gateway).

**Evaluator shim** (`eval_program.py`, LoongFlow's `evaluate(path) -> {status, score, summary, metrics,
artifacts}` contract): runs `harness.task.RunEvaluator.evaluate_path` (suite evaluator in the task interpreter,
logged in `evals.jsonl`, budget enforced) and maps the result:
- valid → `status: success`, `score = s(combined_score)`, summary with the objective value, `combined_score`
  and `s`; metrics `{objective_value, combined_score, eval_seconds}`;
- invalid → `status: execution_failed`, `score: 0.0` (LoongFlow's failure value), summary = suite error.

**Score normalisation (engine side only; `evals.jsonl` keeps the true scores).** LoongFlow's prompts, Fuse
mode switch, sample weights (`+3*score`), Boltzmann selection (tau ~ 1) and stagnation tests (0.01) all assume
score = "completion ratio", 1.0 = target met. The adapter therefore uses, on every task,
`s = 0.5 + atan((combined_score - c0) / |c0|) / pi` (c0 = seed's combined_score; strictly monotone, seed = 0.5,
→ 1 as the score keeps improving; the target 1.0 is never reached because no target is given).
A one-paragraph note stating the formula is appended to the task text so the LLM can interpret the score.
(Before 2026-11-02, tasks with a published reference R used `value / R` and the note named R; see
"Harness-rule changes" below.)

## Settings
LoongFlow's example config for this paper's headline task (`examples/packing_circle_in_unit_square/task_config.yaml`)
with only run-specific fields replaced:
- LLM: temperature 0.8, max_tokens 12000, context_length 128000, timeout 1200 s; `top_p: 1.0` dropped (the API
  default; Anthropic models reject temperature and top_p together).
- planner `react_max_steps: 10`; executor Fuse `max_rounds: 3` (1, 2, 3 parallel candidates, stop at the first
  child that beats the parent), `react_max_steps: 15`, `score_threshold`: **just above the seed's 0.5** (example: 0.95; see the second audit);
  summary `react_max_steps: 6`.
- evolve: `concurrency: 1` (so at most 3 evaluations run in parallel), `target_score: 1.0` (LoongFlow stops
  when the published value is matched; unreachable for no-reference tasks), database in-memory, 1 island (the example's value; the code default and 14 of the 15 upstream examples
  use 3, so there is no migration here), population 90, `sampling_weight_power: 2`, checkpoint every iteration; evaluator timeout = harness limit + 30 s.
- Budget: `max_iterations = AR_MAX_EVALS` (**100 for a 100-eval budget**) is an upper bound: one PES
  iteration performs 1-6 evaluations in Chat mode (more in ReAct mode), so the evaluation budget ends the run
  (patch 2). The seed is evaluated once by the adapter (evaluation 0) and handed to LoongFlow as
  `initial_score`/`initial_evaluation`, exactly what `PESAgent.run` would compute itself.
- Task statement: `Task(id).description` (+ the score note). The example config's own task text (circle-packing
  "Key geometric insights") is replaced by `--task-file`, so it never reaches the model.

## Runtime patches (run.py, `apply_runtime_patches`)
1. `base_runner.PESAgent` → subclass that records the agent instance (for the stop event).
2. Evaluator = `LoongFlowEvaluator` subclass: no evaluation once `AR_MAX_EVALS` are used (returns
   `execution_failed`, "budget exhausted"); when the last budgeted evaluation has finished (nothing in flight; until 2026-11-16 two code
   paths set the stop without that check) the agent's own `_stop_event` is set, so LoongFlow ends its loop, cancels running cycles and runs its finalizer.
3. `LiteLLMModel.generate`: after the budget is used up, returns an error response instead of calling the LLM.
   After 8 failed model calls in a row the run is stopped, and a run that ends with evaluations unused exits with
   code 3 (`LOONGFLOW_SHORT`), so the harness records an error and queues it again (second audit).
4. Package installation disabled: `EvolveExecuteAgentFuse.install_missing_package` is a no-op and the ReAct
   `install_package` tool reports that installation is unavailable (candidates run in the harness' fixed task
   interpreter, so `pip install` with `shell=True` into this process' environment could not help and is unsafe).

## Smoke test (12 evals, `adapter-smoke-loongflow`)
| task | status | evals / valid | best (seed) | LLM calls | cost |
|---|---|---|---|---|---|
| alphaevolve-circle-packing-in-unit-square | completed: **LoongFlow's target stop** (normalised score 1.000046 >= target 1.0 at evaluation 8) | 9 / 3 | 2.635983 (2.1407; published 2.635863) | 26 | $0.043 |
| eoh-online-bin-packing | completed (budget used, agent stopped itself) | 12 / 12 | 4.890 = seed | 21 | $0.022 |

Gateway logs show LoongFlow's own agents: planner (Evolux planner prompt, DB tools + Write + generate_final_answer),
Chat-mode executor (full rewrite), ReAct-mode executor once the parent scored >= 0.95 (evaluate_solution/Read/Write/
LS/install_package tools) and the summary agent; tool calls pass through the gateway.

**Design choice to revisit if needed:** with a published reference, LoongFlow ends the run as soon as the reference
is matched (`target_score: 1.0`, as in its examples and the paper), leaving the rest of the budget unused. To
force full-budget runs, set `agent.target_score = float("inf")` in `TrackedPESAgent.__init__` (the config schema
caps `target_score` at 1.0).

## Campaign setting: full budget
For the evaluation campaign the native early stop on `target_score` is disabled at runtime
(`TrackedPESAgent.__init__` sets `self.target_score = inf`; the config schema caps it at 1.0). Every
workflow in the campaign spends its full evaluation budget, and LoongFlow would otherwise stop as soon
as it matched a task's published value, while other workflows keep searching past it.

## Harness-rule changes (2026-11-02, arena rule: no solving advice the paper does not give)
- **Published value removed.** On tasks whose `problem.json` has a positive `parameters.published` value
  (alphaevolve-circle-packing-in-unit-square, alphaevolve-first-autocorrelation-inequality), the engine score was
  `value / R`, and task.txt said "fraction of the best published result R; 1.0 means it is matched". That gave
  LoongFlow a best-known value that no other workflow receives (rule 3/5). Every task now uses the seed-anchored
  atan score. This had a side effect that the second audit (below) found and fixed: with the example's `score_threshold` 0.95
  the Fuse executor's ReAct mode could no longer be reached on any task. With atan scores the native
  `target_score` stop can never trigger, so the `target_score = inf` override is now redundant (kept).
  `main.loongflow.alphaevolve-circle-packing-in-unit-square.s0` was made with the old text and is queued to be redone.
- **install_package message.** The ReAct tool's refusal listed packages to use (numpy, scipy, numba, cvxpy, …).
  It now only says that installation is disabled and the installed packages are available. No finished main run
  ever received this message (checked in the gateway logs).

## Second audit (2026-11-16)
An independent review of this adapter against the upstream code and the logs of the finished runs. Budget
accounting, model access and what the agent can see or run were found clean (no shell or code-execution tool,
every tool path inside the workspace, no evaluator source or published value in a prompt).

| Found | Evidence | Change |
|---|---|---|
| The Fuse executor never used its ReAct mode. It switches when the parent's score reaches `score_threshold`; the example's 0.95 means "within 5% of the target". On the seed-anchored score, 0.95 needs a relative gain of tan(0.45π) = 6.3 times the seed's value. | 0 "using React Mode" against 199 "using Chat Mode" lines in the two final runs; best engine score 0.663. The run made on 2026-10-16 with the old value/published score used ReAct for 49 of 50 candidates | `score_threshold` = 0.500001: Chat mode on the seed, ReAct mode on any parent that improved on it. The paper's ablation has Fuse ahead of Chat-only and of ReAct-only |
| ReAct mode costs about $0.01 an evaluation; the run of 2026-10-16 hit its cap at 51 evaluations. | gateway log of that run: 63% of the money went to the ReAct executor | per-run cap $2.00 (`run_cap_usd` in `experiments/main.toml`) |
| After its money cap, that run turned 91 failed model calls into finished iterations and ended "completed". | `stdout.log` of the superseded circle-packing run | stop after 8 failed calls in a row; exit code 3 when evaluations are unused |
| The stop was set while budgeted evaluations were still running. | cap-set run: "Main loop finished" before evaluations 98 and 99 were logged (none was lost) | the stop waits for evaluations in flight |
| The task note ended "(no known optimum, so keep improving)", our text, and wrong for tasks whose description names a putative optimum. | `run.py` | removed |

Kept as it is and stated here: one island (see Settings), and the upstream prompts' own "evaluation score >=
1.0" wording, which no run can reach on this scale.

Checked after the change with the offline mock gateway: 8 of 8 evaluations in Chat mode, threshold 0.500001 in
the generated config. The mock returns no tool calls, so it cannot drive ReAct mode; forcing ReAct with it ends
in `LOONGFLOW_SHORT`, which shows the short-run exit works. **Not checked: ReAct mode with the real model under
the current code.** The first paid run should show "using React Mode" lines in `stdout.log` and cost about $1.

The two final runs (`funsearch-re-implementation-cap-set`, `science-chemistry-lennard-jones-38`) were made
Chat-only and are queued to be redone (`results/main/_set_aside/`, each with its reason).
