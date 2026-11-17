# Agents

One folder per agent. The five selected ones are adapters: the framework's own search loop runs, and the adapter
connects it to the task, the evaluation budget and the model. The two controls are written directly against the
harness.

```
agents/<id>/
  agent.json   how the runner starts it, and the facts the page and ./bench agents show
  run.py       the adapter: builds the framework's configuration and evaluator for one task, applies runtime patches
  setup.sh     builds frameworks/<id>/.venv from the pinned checkout frameworks/<id>/src (idempotent)
  README.md    how the framework is driven, settings next to upstream defaults, every patch and deviation, the audit
```

## agent.json

```json
{"<id>": {"python": "frameworks/<id>/.venv/bin/python", "entry": "agents/<id>/run.py", "timeout_min": 150,
          "about": {"name": "...", "role": "selected", "order": 1, "tasks": ["program"], "summary": "...",
                    "paper_url": "...", "venue": "...", "repo": "...", "commit": "...", "license": "...",
                    "run_cap_usd": 1.0}}}
```

`python` and `entry` are relative to the repository root (`.venv/bin/python` means the harness interpreter).
`tasks` lists the kinds of task the method can run on (`program`, `language`); the plan leaves out the others.
`run_cap_usd` is the money one run may spend; `expected_usd`, if given, replaces the recorded mean cost in plans.
Optional: `env` (extra environment), `mock_env` (extra environment for `--mock` runs), `cwd`, `args`.

## What the runner gives an agent

| Variable | Meaning |
|---|---|
| `AR_TASK` | task id; `harness.task.Task(id)` finds it in either collection of the tasks checkout |
| `AR_RUN_DIR` | this run's folder: write the framework's own output under it |
| `AR_MAX_EVALS` | the evaluation budget |
| `AR_SEED` | random seed |
| `AR_MODEL` | model name to request (the gateway serves the one model whatever is asked) |
| `OPENAI_BASE_URL`, `OPENAI_API_BASE`, `OPENAI_API_KEY` | the run's gateway endpoint (OpenAI chat completions; streaming and tool calls work) |
| `AR_ROOT` | repository root: put it on `sys.path` to import `harness` |

## Rules for an adapter

1. `ev = RunEvaluator(AR_TASK, AR_RUN_DIR, max_evals=AR_MAX_EVALS)` from `harness.task`. **Every** candidate the
   framework scores goes through it: `ev.evaluate_program(src)`, `ev.evaluate_block(code)`, `ev.evaluate_path(path)`,
   or the generated file `ev.write_facade(dir)` with `evaluate(program_path)`. The result has `combined_score`
   (higher is better; invalid is about -1.8e308), `score`, `valid`, `error`. `evals.jsonl`, written by `ev`, is what
   the run is scored from.
2. The task statement for prompts is `Task(id).description`; the starting program is `Task(id).seed_program`, its
   editable part `Task(id).block`.
3. Point the framework's client at `OPENAI_BASE_URL`. Never another provider or key.
4. Scale the framework's iteration counts so that it performs about `AR_MAX_EVALS` evaluations; keep the paper's
   hyper-parameters otherwise, and record the mapping in the README.
5. Do not edit `frameworks/<id>/src`. Patch at runtime in `run.py` and document each patch.
6. End with a non-zero exit when evaluations are left unused for a reason the method does not define. The runner
   then records an error and the run is started again.
7. Nothing that helps the search beyond what the paper gives: [../docs/PROTOCOL.md](../docs/PROTOCOL.md).

## Adding an agent

```bash
git submodule add <repository url> frameworks/<id>/src && git -C frameworks/<id>/src checkout <commit>
# write agents/<id>/setup.sh, run.py, agent.json, README.md
./bench setup --only <id>
./bench run smoke --mock --agents <id>          # free: the plumbing
./bench run smoke --agents <id> --budget 0.5    # cents: the first real evaluations
```

A check that needs no money says nothing about search quality: the mock model answers every request with the
task's starting program. Read the first real run's `stdout.log` and its prompts in `runs/_gateway/logs/` to see that
the method's own parts are at work.
