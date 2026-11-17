# codeevolve adapter (CodeEvolve, Inter&Co)

This adapter runs the official inter-co/science-codeevolve, commit `c077959e` (package v0.3.1), from
`frameworks/codeevolve/src` (Apache-2.0, EMNLP 2026 Findings). It is unrelated to the Salesforce CodeEvolve.

## Setup
`setup.sh` creates `frameworks/codeevolve/.venv` with **Python 3.13**, because `requires-python >= 3.13.5`; the
venv has 3.13.16. It exports the pinned commit with `git archive` into a temporary directory and installs it
**non-editable**, because the setuptools build would write `build/` and `src/codeevolve.egg-info` into the
checkout. It installs only the core dependencies (openai, httpx, numpy, psutil, PyYAML). The `[benchmarks]`
extras serve the repo's own problem evaluators and are not needed: suite candidates are scored in
`.venv`.

## How the engine is driven
`run.py` runs the engine's CLI entry point, `codeevolve.cli.main()` (the `codeevolve` console script), with
`--inpt_dir AR_RUN_DIR/codeevolve_input --cfg_path AR_RUN_DIR/codeevolve_config.yaml --out_dir
AR_RUN_DIR/codeevolve_out --y`. It runs in-process so that the dashboard patch below can be applied. The CLI
spawns **one process per island**, and each island runs `codeevolve_loop`:
* parent selection: random on init-population and exploration epochs, rank-roulette on exploitation epochs;
* meta-prompting: the SYS_MSG `PROMPT-BLOCK` is co-evolved by the auxiliary LM;
* generation with lineage chat history and inspirations;
* SEARCH/REPLACE edits confined to the EVOLVE-BLOCK;
* the engine's sandboxed evaluator (a subprocess with a psutil time and memory monitor);
* the population (the paper's; the template's MAP-Elites grid is switched off, see Settings), ring
  migration, checkpoints and early stopping.

The islands are synchronised by a barrier at every epoch. The API comes from the env `API_BASE` =
`OPENAI_BASE_URL` and `API_KEY` = `OPENAI_API_KEY`, which is the engine's single global OpenAI-compatible
endpoint.

Run-local input, in `AR_RUN_DIR/codeevolve_input`:
* `src/initial_program.py` is `Task(id).seed_program`, whose EVOLVE-BLOCK markers are the ones CodeEvolve
  uses.
* `evaluate.py` implements CodeEvolve's contract, `python evaluate.py <code_path> <results_json>`. Every call
  goes through `harness.task.RunEvaluator.evaluate_path`, which logs to `evals.jsonl`, enforces the budget, and
  runs the real suite evaluator in `.venv`.
  * **Valid** candidates: exit 0 and JSON `{fitness, combined_score, score, eval_time}`. The prompts show this
    dict as `PERFORMANCE METRICS`.
  * **Invalid** candidates (harness `combined_score` ≈ -1.8e308, errors, timeouts, budget refusal): exit 1,
    with `InvalidCandidate: <evaluator error>` on stderr. This is CodeEvolve's own failure path
    (`returncode != 0`): no metrics, fitness 0, and the error text is stored on the program and shown as
    `ERROR:` in later prompts.
* `fitness_key: fitness`, with **fitness = 1 + combined_score if combined_score ≥ 0, else
  1 / (1 − combined_score)**. This is a strictly increasing map onto (0, ∞), applied for the engine only.
  `evals.jsonl` keeps the true scores. It is needed because CodeEvolve gives failed or metric-less programs
  fitness 0. Raw `combined_score` is negative on minimisation tasks (for example, about -4.9 on online bin
  packing), so failures would rank above every valid program. The map keeps the order of valid programs and
  puts all of them above failures. Selection (`roulette_by_rank`), MAP-Elites cells, the PlateauScheduler and
  early stopping use fitness only ordinally, so the transform changes no engine decision except the
  failure-vs-valid order.
* SYS_MSG is `# PROMPT-BLOCK-START` + `Task(id).description` + `# PROMPT-BLOCK-END`, followed by one fixed line
  that defines `fitness`. That line sits outside the block, so meta-prompting cannot edit it. The task
  statement is the same text every framework gets. The engine's own task templates (explore/evolve, with or
  without inspirations, and the meta-prompt template) are appended by its prompt sampler.

## Settings
The base is the engine's `configs/templates/config_gemini.yaml`, the Gemini template that matches the backbone
of paper v1. These fields are replaced:

| field | value | template | why |
|---|---|---|---|
| ensembles / `SAMPLER_AUX_LM` | `AR_MODEL`, weight 1 (temps kept: explore 0.9, exploit 0.7, aux 0.7; top_p 0.95; retries 3) | Gemini 2.5 Flash, plus Pro at 0.4 for exploitation | single campaign model |
| `num_islands` | **4** | 5 | islands are the evaluation parallelism (one sequential evaluator per island process); harness cap 4 |
| `num_epochs` | cap 2 × (`AR_MAX_EVALS // 4 − 1`) = 48 (nominal 24) | 100 | evaluations ≤ islands × (1 seed + epochs); the evaluation budget ends the run (see Harness-rule changes) |
| `fitness_key` | `fitness` | `benchmark_ratio` | see above |
| `BUDGET_CONFIG.eval_timeout` | evaluation limit + 60 s | 60 | RunEvaluator enforces limit + 15 s itself. The prompts quote the evaluation limit, not this number (second audit) |
| `BUDGET_CONFIG.max_mem_bytes` | 5 GB | 1 GB | the monitor sums RSS over the whole tree, including the suite evaluator interpreter; 5 GB is the top of the paper's 1–5 GB range, so the engine's sandbox does not reject candidates that other frameworks would accept |
| `use_map_elites` | **false** (the `MAP_ELITES` block is dropped) | true, grid on `eval_time`, 20 bins | second audit: the grid kept one program per island |
| `init_pop` | 10 scaled to the epochs: **2** at 100 evaluations | 10 (of 100 epochs) | second audit: 9 of 24 epochs went to the initial population |
| `migration.interval` | 25 scaled to the epochs: **6** at 100 evaluations | 25 (of 100 epochs) | second audit: migration never ran |
| `SEED` | unset | unset | second audit: the engine gives one `SEED` to every island |
| `max_tok` (all three model entries) | 16384 | unset | the gateway's default of 8192 applied; 16384 is the protocol's cap for every workflow |

Unchanged template values:
* `exploration_rate` 0.2, with a PlateauScheduler between 0.2 and 0.5 (threshold 5, factors 1.05/0.95).
* Selection by roulette with `roulette_by_rank: true`, so it is rank-based and safe for any score sign.
* `num_inspirations` 3, `max_chat_depth` 5.
* `meta_prompting: true`.
* Migration on a ring at rate 0.1 (interval scaled, see the table).
* `early_stopping_rounds` 40, `ckpt` 10, `max_size` null.

For a 100-evaluation budget there are 4 islands × 24 epochs, so the planned evaluation count is 4 + 96 = 100:
* Each island evaluates the seed once at start-up. That is the engine's behaviour, giving 4 identical seed
  evaluations in `evals.jsonl`.
* The first epoch of each island builds the initial population (2 programs with the seed): an exploration
  prompt from the seed, plus meta-prompting.
* The remaining 23 epochs run exploration with p from 0.2 (the plateau scheduler can raise it to about 0.22
  in this many epochs), with meta-prompting, and otherwise exploitation with up to 3 inspirations.
* Migration runs at epochs 6, 12, 18 and 24. Early stopping (40) does not trigger.
* In the runs made before 2026-11-16 the initial population took 9 epochs, there were 36 to 52
  meta-prompting calls, and migration, inspirations and (in four of six runs) exploration did not happen;
  see the second audit below.
* An epoch whose LLM reply has no applicable diff produces no evaluation. Until 2026-11-02 the engine then
  stopped after the nominal 24 epochs with budget left; it now keeps going (up to the 48-epoch cap) until
  `AR_MAX_EVALS` evaluations are used, and all islands stop together at the end of that epoch.

## Harness-rule changes (2026-11-02)
- **Run until the budget is spent (arena rule 6: no budget games).** The fixed `num_epochs` = 24 ended three
  main runs with budget left (dga2d-ode-solver-van-der-pol 93/100, science-quantum-qaoa-maxcut 96/100,
  science-biology-hp-lattice-folding-2d 99/100), because epochs whose reply has no applicable SEARCH/REPLACE
  diff spend no evaluation. `num_epochs` is now a cap (2 × nominal) and `install_budget_stop` ends the run at
  the budget through the engine's own coordinated stop: `codeevolve.evolution.early_stopping_check` is wrapped
  so that, after its two barriers (every island has finished this epoch's evaluation, so all islands read the
  same `.evals.count`), each island that sees `AR_MAX_EVALS` evaluations used sets the shared early-stop
  counter to `early_stopping_rounds` (40). All islands then leave the loop in the same epoch and save their
  final checkpoint and best solution. The island logs then print the engine's "EARLY STOPPING" line after our
  "autoresearch harness: evaluation budget used" line. In the last epoch up to `num_islands − 1` children can
  be refused by the budget gate (logged as failed candidates; their LLM calls are spent). Nothing else changes:
  `num_epochs` is only the loop bound, and migration (every 25), checkpoints and the plateau scheduler do not
  depend on it. Runs that used the full budget within 24 epochs are unaffected.

## Second audit (2026-11-16)
An independent review of this adapter against the upstream code and the logs of the six finished runs found
that accounting, feedback and model access were sound, but that three of the method's components had not run.

| Found | Evidence | Change |
|---|---|---|
| The MAP-Elites grid held one program per island. Its only feature is evaluation time; selection and inspirations draw from the grid's elites, and a task that evaluates in a few seconds fills one cell. | "Selected 0 inspirations" in 96 of 96 epochs on `eoh-online-bin-packing` and `funsearch-re-implementation-cap-set`; 25 to 37 of 60 exploitation requests per run were byte-identical repeats | `use_map_elites: false`: the paper's population (v1: every admitted program stays selectable) and the engine's default. `workflows/codeevolve/PAPER_NOTES.md` had named this choice |
| Migration never ran, and the initial population took 9 of 24 epochs. | 0 "MIGRATION STEP" lines in 24 island logs; 36 of 96 children were direct mutations of the seed | `migration.interval` and `init_pop` scaled from the template's 100 epochs to the run's epochs (arena rule: hyper-parameters scale with the budget) |
| All islands drew the same random numbers, and with seed 0 none took an exploration step after its initial population. | "Exploration: True" 0 times in 16 island logs; on hp-lattice all four islands explored in the same four epochs | `SEED` is not set (the template's behaviour) |
| Every generation prompt said "Time limit: 180 seconds". The limit is 120 s. | 96 of 96 generation requests of every run | the prompts quote the task's limit |
| Replies were capped at 8192 tokens by the gateway's default. | largest reply seen: 5422 tokens, so no reply was cut | `max_tok` 16384 |
| A run with failed model calls would end "completed" with few evaluations. | not observed (816 calls, all HTTP 200) | exit code 3 when evaluations are unused; ERROR lines reach `stdout.log` |

Checked after the change, without model calls (the engine's own mock model, `AR_MODEL=MOCK`, which returns
identity diffs): 40 of 40 evaluations used, the budget stop fired on all four islands, 16 migration steps,
inspirations selected in 24 of 36 epochs, exploration in different epochs on different islands, one
initial-population epoch per island. Not checked: a run with the real model. The first one should show
"MIGRATION STEP" and "Selected 3 inspirations" lines in `codeevolve_out/island_*/logs/`.

The two runs that counted as final (`eoh-online-bin-packing`, `funsearch-re-implementation-cap-set`) are
queued to be redone (`results/main/_set_aside/`, each with its reason), like the three that had ended early. Each island still
evaluates the seed once, so 3 of 100 evaluations repeat it; that is the engine's behaviour.

## Runtime patches and deviations
* `codeevolve.runner.cli_dashboard` is replaced by a quiet drain of the same log queue, which prints only
  epoch, new-best, migration, ERROR and crash lines (until 2026-11-16 its pattern for migration matched
  nothing and ERROR lines were dropped). The original runs `clear` through `os.system` and reprints every
  island's log tail every 0.5 s, which would spawn 2 processes per second and write megabytes of redraws into
  `stdout.log`. The full island logs are still in `codeevolve_out/island_*/logs/`. The start method is `fork`
  (Python 3.13), so island processes inherit the patch.
* The budget stop (`install_budget_stop`, above), inherited by the forked island processes.
* `codeevolve.evolution.format_eval_budget` is wrapped so that the prompts quote the task's time limit
  (`install_true_time_limit`, second audit).
* A run that ends with evaluations unused exits with code 3 (`CODEEVOLVE_SHORT`), so the harness records an
  error and queues it again. The engine itself swallows failed model calls and exits 0.
* The fitness transform and the failure mapping (above) apply to the engine only.
* `num_islands` 5→4, `max_mem_bytes` 1→5 GB, and the four settings marked "second audit" in the table.
* Nothing under `frameworks/codeevolve/src` is modified.

## Smoke test (2026-10-16, with the settings before the second audit)
`--max-evals 12 --run-cap 0.15`, so 4 islands × 2 epochs. Both runs ended on their own
(`stopped_by_budget: false`).

| task | status | evals | valid | best score | LLM calls | cost |
|---|---|---|---|---|---|---|
| alphaevolve-circle-packing-in-unit-square | completed | 12 | 8 | 2.2261 | 16 | $0.0129 |
| eoh-online-bin-packing | completed | 12 | 12 | 3.1308 (seed 4.8901) | 16 | $0.0089 |

The gateway logs show the engine's prompts: SYS_MSG with the task inside the PROMPT-BLOCK, the
explore/evolve task templates, `PERFORMANCE METRICS` dicts, and the meta-prompting "Prompt Engineer" calls. On
bin packing, two of the four simultaneous start-up seed evaluations waited 30 s and 60 s on the run's
`.evals.lock`. This is NFS lock (`nlmclnt_wait`) contention in `harness.task.RunEvaluator`'s `fcntl.flock`, which
is a harness issue and not specific to this adapter.
