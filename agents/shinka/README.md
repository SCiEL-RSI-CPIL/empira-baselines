# shinka adapter (ShinkaEvolve)

This adapter runs the official SakanaAI/ShinkaEvolve, commit `9912af12`, from `frameworks/shinka/src`
(Apache-2.0, ICLR 2026).

## Setup
`setup.sh` creates `frameworks/shinka/.venv` (Python 3.12, uv). It builds a `git archive` copy of the pinned
commit in a temporary directory and installs it **non-editable**, because the setuptools build would write
`build/` and `*.egg-info` into `src/`. It installs the `[project.dependencies]` only (no W&B). The script checks
that `src` is at the pin, and it verifies that `local/<model>@<url>` resolves to Shinka's `local_openai`
backend.

## How the engine is driven
`run.py` uses Shinka's Python API in the same way as `examples/circle_packing/run_evo.py`:
`EvolutionConfig` + `DatabaseConfig` + `LocalJobConfig` → `ShinkaEvolveRunner.run_async()`. This is the async
runner, which provides:
* concurrent proposals
* local evaluation subprocesses
* the SQLite island database with migration
* weighted parent sampling
* diff, full and crossover patches with EVOLVE-BLOCK enforcement and resampling
* the UCB LLM bandit
* meta-recommendations
* fix mode

The outputs are written to `AR_RUN_DIR/shinka_results`: `programs.sqlite`, `gen_*/`, `meta/`, `best/` and
`evolution_run.log`.

Run-local task, in `AR_RUN_DIR/shinka_task`:
* `initial.py` is `Task(id).seed_program`. Its EVOLVE-BLOCK markers are the ones Shinka uses.
* `evaluate.py` implements Shinka's evaluation contract: `python evaluate.py --program_path P --results_dir D`
  writes `correct.json` and `metrics.json`, in the same format as `shinka.core.wrap_eval.save_json_results`.
  Every call goes through `harness.task.RunEvaluator.evaluate_path`, which logs to `evals.jsonl`, enforces the
  budget, and runs the suite evaluator in `.venv`.
  * **Valid** candidates get `correct=True`, `combined_score` = the harness combined_score (higher is better;
    negative for minimisation tasks), `public={score, combined_score}`, `private={eval_seconds}`, and
    `text_feedback` = the evaluator note.
  * **Invalid** candidates are those with harness `combined_score` ≈ -1.8e308: an exception, an infeasible
    output, a timeout, or a budget refusal. They get `correct=False` with the evaluator error, and
    `combined_score 0.0` (Shinka's own `DEFAULT_METRICS_ON_ERROR`). Shinka never uses an incorrect program as
    a parent, an archive member or the best program, and the UCB bandit gets no reward from it. The 0.0
    therefore never competes with valid scores. `evals.jsonl` keeps the true scores.

LLM: the gateway is used as an OpenAI-compatible server through Shinka's dynamic local model id,
`local/<AR_MODEL>@<OPENAI_BASE_URL>?api_key_env=OPENAI_API_KEY`. That id routes to `chat.completions` with
`max_tokens` and `temperature`. The same id is used as the mutation model and the meta model.
`SHINKA_PRICING_MODE=offline` is set, so the models.dev pricing catalog is not fetched. Shinka's own cost
accounting reads 0 for this unknown model, which is harmless because `max_api_costs` is unset and the gateway
meters the real spend.

System prompt = `EvolutionConfig.task_sys_msg` = `Task(id).description`, the same text every framework gets.
The patch, crossover, fix and meta prompts are Shinka's own (`shinka/prompts/*`).

## Settings (code defaults unless listed)
| setting | value | note |
|---|---|---|
| `num_generations` | `AR_MAX_EVALS` | gen 0 = seed evaluation; gens 1..N-1 = one proposal + one evaluation each |
| `llm_models` | `[local/AR_MODEL@gateway]` | single arm, so the UCB bandit (`llm_dynamic_selection="ucb"`, default) is a no-op |
| `llm_kwargs` | default: temperatures {0, 0.5, 1}, max_tokens 16384 | gateway cap 16384 |
| `patch_types/probs` | default: diff/full/cross 0.6/0.3/0.1 | |
| `max_patch_resamples`, `max_patch_attempts` | default: 3, 1 | |
| `meta_rec_interval` | default 10 | |
| `meta_llm_models` | `[same model]` (default None) | needed to switch on the paper's meta-scratchpad; meta kwargs default (temperature 0.75, max_tokens 4096) |
| `embedding_model` | **None** (default text-embedding-3-small) | no embedding service; see below |
| `novelty_llm_models` | None (default) | the LLM novelty judge runs only after an embedding-similarity hit |
| `use_text_feedback`, `evolve_prompts` | default False | |
| DB | defaults: 2 islands, archive 40, elite ratio 0.3, 1 archive + 1 top-k inspiration, weighted parent selection λ=10, island elitism, archive by combined_score | |
| `migration_rate` | **0.1** (code default 0.0) | 0.0 switches off the paper's migration every 10 generations; the shipped `island_small.yaml`, `island_large.yaml` and `shinka_small.yaml` use 0.1 (`island_medium.yaml`, the Hydra default, has 0.0) |
| `max_evaluation_jobs` | 4 (default 4) | harness cap ≤ 4 |
| `max_proposal_jobs` | 4 (default 6) | harness pool cap ≤ 4 |
| `max_db_workers` | 2 (default) | |
| `LocalJobConfig.time` | evaluation limit + 60 s | backstop; RunEvaluator enforces limit + 15 s |
| `LocalJobConfig.numeric_threads_per_job` | **1** | otherwise Shinka sets `cpu_count // max_evaluation_jobs` = 24 OMP/BLAS threads per evaluation (96-core host) |

At a 100-evaluation budget:
* 1 seed evaluation and up to 99 proposals.
* About 100 proposal LLM calls, plus resamples when a patch fails to apply or touches immutable code.
* About 1 meta "individual program summary" call per evaluated program, and 2 meta calls (global insights,
  recommendations) every 10 generations, plus a final summary. That comes to 219 or 220 LLM calls in the finished runs.
* Up to 4 proposals and 4 evaluations run concurrently.
* A proposal that fails all its patch resamples uses up its generation without an evaluation. The engine stops
  on its own once the generation budget is spent ("Generation budget exhausted"), so evals ≤ `AR_MAX_EVALS`.
  It has not happened in a finished run (100 of 100 in all six); if it does, the run exits with code 3
  (`SHINKA_SHORT`) and is queued again, since 2026-11-16.

## No embeddings
No embedding endpoint is available. With `embedding_model=None`, Shinka's own fallback in
`_generate_evolved_proposal` takes over: "no embedding", so every syntactically valid proposal is accepted
without novelty rejection sampling. As a result, the paper's embedding-similarity novelty filter (threshold 0.99
in code, 0.95 in the paper) and the LLM novelty judge are inactive. Everything else, including
meta-recommendations, is active.

## Runtime patches and deviations
* There are no monkeypatches of Shinka code.
* `asyncio`'s default thread pool is replaced by a 4-thread pool, because the default size would follow
  `os.cpu_count()` (96). Shinka uses it only for short file and IO calls; the scheduler and the DB have their
  own small pools.
* Python `random` and `numpy` are seeded with `AR_SEED`.
* The deviations from Shinka's code defaults are `migration_rate`, `meta_llm_models` (the default `None`
  switches meta-recommendations off; the paper has them), `embedding_model`, the single entry in `llm_models`,
  `LocalJobConfig.time`, `numeric_threads_per_job`, and `max_proposal_jobs` 6→4.
* Nothing under `frameworks/shinka/src` is modified.

## Second audit (2026-11-16)
An independent review of this adapter against the ShinkaEvolve code and the logs of the six finished runs found
nothing that invalidates them. Each run has 100 evaluation launches, 100 generation folders and 100 rows in
`evals.jsonl`; the seed is evaluated once; all 1,315 model calls went through the gateway and returned HTTP 200;
no candidate changed code outside the EVOLVE-BLOCK; the installed package is byte-identical to the pinned source.
Seen running in every run: two islands, 9 migration events, the three patch types at about 57/31/11%, 10
meta-recommendation updates with a recommendation attached to 86 of 99 proposals.

Known limits, stated here and not changed:
- **No novelty rejection** (see "No embeddings"). It is a component of the paper. Measured cost in these runs:
  byte-identical programs were evaluated again once on hartmann and four times on cap-set, out of 100 each. The
  result is ShinkaEvolve without novelty rejection. Switching it on needs an embeddings route in the gateway.
- **Score display.** Shinka's prompts print scores with two decimals. On tasks whose scores vary below that the
  model sees ties: on stress-strain the 50 valid candidates from evaluation 50 on show 8 distinct values, on
  circle packing 42 candidates show 3. Selection and the archive use full precision. This is the framework's own
  formatting meeting the scale of the tasks (`docs/AUDIT.md`, "Not decided").
- **Inspirations:** 1 archive + 1 top-k program, the code default; the paper's notes give 2 plus 2 to 4.
- Error text and evaluation time do not reach the model (`use_text_feedback` is off by default), so a timeout
  appears to the meta-summariser as "incorrect, score 0.0".

Changed: a run that ends with evaluations unused now exits with code 3, and `SHINKA_DONE` reports the
evaluations used and the number of failed proposals and meta-summariser errors found in the engine log.
Checked with the offline mock gateway: 8 of 8 evaluations, no failures counted.

## Smoke test (2026-10-16)
`--max-evals 12 --run-cap 0.15`. Both runs ended on their own (`stopped_by_budget: false`).

| task | status | evals | valid | best score | LLM calls | cost |
|---|---|---|---|---|---|---|
| alphaevolve-circle-packing-in-unit-square | completed | 12 | 11 | 2.6311 | 27 | $0.0210 |
| eoh-online-bin-packing | completed | 12 | 12 | 4.8901 (seed) | 27 | $0.0123 |

The gateway logs confirm Shinka's own prompts:
* the task description as the system message for the diff, full and crossover prompts, at temperatures 0, 0.5
  and 1;
* the meta-summarizer prompts ("analyzing an individual program", global insights, recommendations).

Incorrect candidates are stored with `correct=0`, and migration ran.
