# AdaEvolve adapter (SkyDiscover `--search adaevolve`)

Official code: skydiscover-ai/skydiscover @ `0d932b69` (checked out at `frameworks/adaevolve/src`, never
edited). `setup.sh` builds `frameworks/adaevolve/.venv` (Python 3.12, uv) from the repo's own `uv.lock`
(`uv export --frozen`, no dev group/extras) and puts the pinned checkout on `sys.path` with a `.pth` file.
In the full campaign (repository autoresearch-agents) the same driver also runs EvoX, another search of SkyDiscover; that adapter is not part of this repository.

## How it is driven
`run.py` calls SkyDiscover's public Python API `skydiscover.optimize.api.run_discovery(evaluator,
initial_program, config, iterations, output_dir)` (the code path behind `skydiscover optimize`). It
builds a run-local task dir `AR_RUN_DIR/task/`:

| file | content |
|---|---|
| `initial_program.py` | `Task(id).seed_program` (EVOLVE-BLOCK markers kept; SkyDiscover applies SEARCH/REPLACE diffs to the file) |
| `evaluator.py` | thin wrapper around `harness.task.RunEvaluator.evaluate_path` (logged in `evals.jsonl`, budget enforced). Candidates run in the suite interpreter in a subprocess, so the suite's SIGALRM deadline works although SkyDiscover calls `evaluate()` from a worker thread. |
| `requirements.txt` | packages importable by candidates (task interpreter); read by EvoX's operator generator |
| `config.yaml` | SkyDiscover's own template `optimize/configs/adaevolve.yaml`, with the fields below filled in |

Outputs (checkpoints, `best/best_program.py`, AdaEvolve iteration stats, logs) go to `AR_RUN_DIR/skydiscover/`.

**Score mapping.** Valid → `{combined_score, score}` (true values; `combined_score` is maximised, minimisation
tasks are already negated by the suite). Invalid → `{validity: 0, error: <suite error>, combined_score: -1e18}`,
which is SkyDiscover's failure contract: the child is rejected and the error-retry prompt is used; the
-1.8e308 sentinel never enters the archive (the finite -1e18 is only reachable if the seed itself is invalid).
No other shift is needed: AdaEvolve normalises improvements by |f*|+eps and works with negative scores.

## Settings (template `adaevolve.yaml` = paper/repo defaults)
- LLM: `llm.models = [{name: AR_MODEL, api_base: OPENAI_BASE_URL, api_key: OPENAI_API_KEY}]` (per-model base/key so
  the `provider/model` name is not rewritten), temperature 0.7, max_tokens 32000 (the gateway clamps to 16384),
  timeout 600 s, 3 retries; guide (tactic) model = same model.
- Search: 2 islands, population 20, decay 0.9, intensity [0.15, 0.5], UCB island selection, unified QD archive
  (fitness weight 1, novelty 0, code diversity), ring migration every 15 iterations (top 5), dynamic islands
  (max 5, productivity threshold 0.015, cooldown 30), paradigm breakthrough (window 10, threshold 0.12,
  3 tactics per trigger, max 2 uses, 10 tracked), error retry (2 retries), 4 context programs,
  diff-based generation, max solution length 60000, `database.random_seed = AR_SEED`.
- Evaluator: timeout = the task's time limit (120 s on most tasks), which SkyDiscover also quotes to the LLM; the
  engine waits 30 s longer (patch 6). Until 2026-11-16 it was limit + 30 s, so the prompts said 150 s;
  `cascade_evaluation: false` (suite evaluators have no stages; the template value would only fall back
  with a warning).
- Budget: nominal N = `AR_MAX_EVALS - 1` iterations (+1 seed evaluation), sequential
  (`max_parallel_iterations: 1`, SkyDiscover's default; 1 evaluation at a time). Iterations do not map 1:1 to
  evaluations (error retries evaluate extra children inside one iteration; an iteration whose 3 attempts all
  fail to produce an applicable diff costs none), so `max_iterations = 2N` (**198 for a 100-eval budget**) is
  only a safety cap and the evaluation budget ends the run: the engine shuts itself down (patch 2). No AdaEvolve
  parameter depends on `max_iterations` (UCB uses iterations so far; migration/spawn/paradigm use fixed
  windows), so the cap changes nothing else.
- Task statement: `prompt.system_message = Task(id).description`.

## Runtime patches (run.py, `apply_runtime_patches`)
1. `DiscoveryController.__init__` records controllers (for shutdown).
2. `OpenAILLM.generate`: once `AR_MAX_EVALS` evaluations are used, no further LLM call is made; the call raises
   and `request_shutdown()` is invoked on all controllers (the loop then exits and writes its final checkpoint).
3. `skip_test_rescore = True` on `AdaEvolveController`/`CoEvolutionController`: skips the post-run "test-mode"
   re-evaluation of the best program (an evaluation beyond the budget; the Python evaluator ignores the mode).
4. `discovery_utils.load_evaluator_code` / EvoX `format_evaluator_context`: components that show "the evaluator
   code" to the LLM (AdaEvolve tactic generator; EvoX operator generator and meta prompt) get the suite task's
   `evaluator.py` instead of the logging wrapper (the wrapper has no task information). Since 2026-11-02 the
   reference values in the evaluator's parameter dict (`P['published']`, the best-known result, and
   `P['reference']`) are removed from that text (`shown_evaluator_code`); everything else is shown unchanged.

6. `Evaluator._run_stage` waits `evaluator.timeout` + 30 s for an evaluation (the harness reports a timeout at the
   limit + 15 s; without the margin the engine could give up first and evaluate the candidate again).
7. Model calls: after 6 failures in a row the controllers are asked to shut down, and `main` exits with code 3
   when evaluations are unused. (Patch 5, EvoX's "total iterations" figure, belongs to the EvoX adapter of the autoresearch-agents repository.)

## Harness-rule changes (2026-11-02)
- **Evaluator code shown to the LLM no longer carries best-known values** (arena rules 3 and 5: no known optima,
  no evaluator reference outputs). The suite evaluators store the published best result in `P` (e.g.
  `'published': 2.6358627564136983` on circle packing, `1.5052939684401607` on the first autocorrelation
  inequality), and patch 4 put that file into AdaEvolve's tactic (paradigm) prompt and EvoX's operator/meta
  prompts. The paper's meta-guidance does see the evaluator code, so the code is still shown; only the
  `published`/`reference` entries of `P` are dropped. Where the shared task description itself states the value
  (Lennard-Jones 38, sorting network 16) nothing the model can know changes. The same driver serves EvoX
  (in autoresearch-agents). Affected finished run: `main.adaevolve.alphaevolve-first-autocorrelation-inequality.s0`
  (the value appeared in 5 tactic prompts; the description does not state it).

## Smoke test (12 evals, `adapter-smoke-adaevolve`, made 2026-10-16 with the code of that day)
| task | status | evals / valid | best (seed) | LLM calls | cost |
|---|---|---|---|---|---|
| alphaevolve-circle-packing-in-unit-square | completed (engine stopped itself) | 12 / 12 | 2.6055 (2.1407) | 11 | $0.016 |
| eoh-online-bin-packing | completed (engine stopped itself) | 12 / 12 | 4.890 = seed (children were best-fit variants) | 12 | $0.008 |

Gateway logs show AdaEvolve's own prompts (AdaEvolveContextBuilder diff template with search guidance).

## Second audit (2026-11-16)
An independent review of this adapter against the SkyDiscover code and the logs of the three finished runs. The
adapter selects the AdaEvolve controller, changes none of its search parameters, counts every evaluation once and
sends every model call through the gateway. The adaptive parts ran in each run (island choice by UCB, 6 or more
migrations, 5 to 13 generated tactics used in 27 to 78 prompts); dynamic island spawning did not, because its
threshold is not reached in 100 evaluations (upstream's default budget is also 100 iterations).

| Found | Evidence | Change |
|---|---|---|
| Every mutation prompt said "Programs should complete execution within 150 seconds". The limit is 120 s and the harness stops a candidate at 135 s. SkyDiscover quotes `evaluator.timeout`, which was set to the limit + 30 s. | all 255 mutation prompts of the three runs; candidates with `budget = 100.0  # seconds, under the 150s limit` stopped at 135 s; 3 to 7% of evaluations lost to timeouts | `evaluator.timeout` = the task's limit; the engine's longer wait is patch 6 |
| With model calls failing, the run went on to its 2N iteration cap and ended "completed". | superseded autocorrelation run: HTTP 402 from 08:18, 146 failed iterations, exit 0 after 5 hours with 58 evaluations | shut down after 6 failed calls in a row; exit code 3 (`SKYDISCOVER_SHORT`) when evaluations are unused |
| The reference values removed from the evaluator code shown to the tactic model were matched by two exact names. | no value leaks on the 21 main tasks | the harness's marker list (`harness.task.REFERENCE_MARKERS`), matched as substrings |

Known limits, not changed:
- **Score display.** SkyDiscover prints scores with four decimals. On tasks whose scores are smaller than that
  (`coevo-oscillation-1`, `science-economics-consumption-saving`) the prompts show `-0.0000` for almost every
  program (90 of 99 prompts in the one final run) and every tactic is reported as "+0.0000". This is the
  framework's own formatting meeting the scale of two tasks; it affects every OpenEvolve-style framework and is
  listed in `docs/AUDIT.md`, "Not decided".
- A diff whose SEARCH text does not match returns the parent unchanged, and the unchanged child is evaluated
  (3 repeats in 100 evaluations). The statement above that such an iteration "costs none" holds for EvoX only.
- Diffs apply to the whole file, so a candidate could edit code outside the EVOLVE-BLOCK; none of 258 did.

Checked after the change with the offline mock gateway: 8 of 8 evaluations, `evaluator.timeout: 120` in the
generated config and "within 120 seconds" in the prompts. Not checked: a run with the real model.

The one final run (`coevo-oscillation-1`) is queued to be redone (`results/main/_set_aside/`, each with its reason). The other two
finished runs had been set aside before.
