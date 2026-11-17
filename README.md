# Empira baselines

Imran Turganov · 2026-11-17

The baselines of the Empira arena: five published autoresearch agents and two controls, run under one harness on the tasks of
[autoresearch-tasks](../autoresearch-tasks). Each agent is the authors' own code at a pinned commit; the harness
gives every agent the same task text, the same model, the same number of evaluations and the same scorer. One
command runs an experiment, and a results page shows what is running and what came out.

| Agent | Paper | What it does | Code (pinned) |
|---|---|---|---|
| **ShinkaEvolve** | [arXiv 2509.19349](https://arxiv.org/abs/2509.19349), ICLR 2026 | Evolves programs on islands with an archive, three kinds of edit, a bandit over models and periodic meta-recommendations | [SakanaAI/ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) `9912af12d4`, Apache-2.0 |
| **GEPA** | [arXiv 2507.19457](https://arxiv.org/abs/2507.19457), ICLR 2026 | Rewrites a text (a prompt or a program) from execution feedback, choosing parents from a Pareto front over instances | [gepa-ai/gepa](https://github.com/gepa-ai/gepa) `15ee314f9c`, MIT |
| **CodeEvolve** | [arXiv 2510.14150](https://arxiv.org/abs/2510.14150), EMNLP 2026 Findings | Island genetic algorithm over programs and over the prompts that produce them, with inspiration programs as crossover | [inter-co/science-codeevolve](https://github.com/inter-co/science-codeevolve) `c077959e1a`, Apache-2.0 |
| **LoongFlow** | [arXiv 2512.24077](https://arxiv.org/abs/2512.24077), preprint | A plan, execute, summarise agent loop over an evolutionary memory; the executor can work with tools | [baidu-baige/LoongFlow](https://github.com/baidu-baige/LoongFlow) `945c78bc15`, Apache-2.0 |
| **AdaEvolve** | [arXiv 2602.20133](https://arxiv.org/abs/2602.20133), preprint | Program evolution that adapts itself: exploration per island, a bandit over islands, new tactics when progress stalls | [skydiscover-ai/skydiscover](https://github.com/skydiscover-ai/skydiscover) `0d932b6906`, Apache-2.0 |
| Hill climbing | control | Mutate the incumbent, keep the child if it is strictly better | `agents/hillclimb/run.py` |
| Best of N | control | N independent rewrites of the starting program: no search, no feedback | `agents/bestofn/run.py` |

Why these five, and what the audit of their integrations found: [docs/WHY_THESE_FIVE.md](docs/WHY_THESE_FIVE.md),
[docs/AUDIT.md](docs/AUDIT.md). The rules every agent runs under: [docs/PROTOCOL.md](docs/PROTOCOL.md).

## State on 2026-11-17

- All seven agents run end to end in this repository against the offline mock model (`./bench run smoke --mock`:
  14 runs, every one uses its full evaluation budget).
- **No run with the real model has been made from this repository.** The record in `results/main/` was taken over
  from the campaign of the parent repository (autoresearch-agents): 6 final runs, all ShinkaEvolve's, and 19
  earlier runs of the other agents kept as history under `results/main/_set_aside/`, each with the reason it no
  longer counts. Four of the five integrations were corrected on 2026-11-16 and have no run since.
- The main experiment is 153 runs; 147 are to do. `./bench plan main` puts them at about $43 (LoongFlow is $21 of
  that: its tool-using mode costs about $1 a run).

## Quick start

Needs Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), git, and a checkout of autoresearch-tasks next to
this repository (or `ARTASK_ROOT` pointing at one).

```bash
git clone --recurse-submodules <this repository> && cd <it>
./bench setup                     # the harness environment, then one environment per framework
./bench doctor                    # what is ready, what is missing
./bench run smoke --mock          # all seven agents on two tasks, free: a mock model answers
./bench status                    # what ran
```

`./bench` with no arguments lists every command. A real run needs an OpenRouter key in `.env`
(`OPENROUTER_API_KEY=...`; the file is ignored by git) and a budget:

```bash
./bench plan main                 # the runs and what they should cost
./bench run main --budget 45      # may spend up to $45, asks before starting, stops starting runs when it is used up
```

The command is resumable: finished runs are skipped, and a run that failed or was interrupted starts again.
`touch runs/main/_STOP` lets the runs in flight finish and starts no more.

## Seeing what is running and what came out

```bash
./bench status                    # per experiment: finished, running, queued; for each running run its
                                  # evaluations used, best value so far, cost and time
./bench status main --watch       # the same, refreshed
./bench results main              # tasks down, agents across: the best value each reached
./bench show main.shinka.alphaevolve-circle-packing-in-unit-square.s0    # one run: improvements, files, last output
```

The **results page** (`site/index.html`) shows the same and more: a task-by-agent table, the best-so-far curve of
every agent on each task, and for each run every evaluation as a point that opens the program behind it. While an
experiment runs, the scheduler rewrites the page's data once a minute and the page reloads it.

```bash
./bench site                      # rebuild site/data from runs/ and results/
./bench serve                     # http://127.0.0.1:8000 ; over ssh: ssh -L 8000:127.0.0.1:8000 <host>
./bench site --single page.html   # one self-contained file to send or attach (--fragment: page content only)
```

`site/` with its data is versioned, so the page of the last recorded state can be read from a clone or published
(`.github/workflows/pages.yml` does that with GitHub Pages, only when started by hand: a Pages site is public).

## Choosing agents and tasks

An experiment is a small file, `experiments/<name>.toml`:

| Experiment | Agents | Tasks | Runs |
|---|---|---|---:|
| `smoke` | all seven | 2 fast program tasks, 8 evaluations | 14 |
| `main` | all seven | 21 program tasks and 2 language tasks (`experiments/tasks/`) | 153 |
| `open-problems` | ShinkaEvolve and the controls | 10 instance-level open problems with a public record | 30 |

A new one from the command line:

```bash
./bench tasks --search packing                       # find task ids (also --area, --collection, --kind, --ready)
./bench run trial --agents shinka,controls --tasks eoh-online-bin-packing,evolcaf-hartmann-6d --budget 2
```

`./bench tasks` sees both collections of the tasks checkout: `main` (`suite/`, 1,081 of its 1,102 tasks have a
Python starting program and can be run) and `open` (`new-open-problems/suite/`, 1,301 instance-level problems).
The column "needs from outside" says what a task wants beyond a checkout and pip packages (data files, another
repository, a key); 745 of the open problems and most of the main suite need nothing.

## Money

Every model call goes through a local gateway (`harness/gateway.py`). It forces the one model of `bench.toml`
whatever a framework asks for, charges each call to its run, and answers HTTP 402 when a run reaches its cap
(`run_cap_usd`, $1 by default, $2 for LoongFlow) or when the session's `--budget` is used up. `./bench gateway
status` shows what is spent and what is left. The ledger is `runs/_gateway/ledger.jsonl`.

## On a cluster

Where login nodes stop long processes, run the experiment as a job. `./bench slurm main --budget 45` writes
`runs/main.sbatch` (resource lines from `[slurm]` in `bench.toml`) and prints the `sbatch` command; `--submit`
submits it. On the mbz-ciai cluster the account's QOS demands one GPU per job even for CPU work, so the job
reserves one: that is the submitter's allocation to spend.

## Layout

```
bench                 the command
bench.toml            the model, prices, limits and Slurm defaults shared by every experiment
agents/<id>/          one folder per agent: run.py (the adapter), setup.sh, agent.json, README.md
frameworks/<id>/src   the authors' code, a git submodule at the pinned commit; never edited
harness/              the shared protocol: task loading and budgeted evaluation, the runner, the gateway, the mock
pipeline/             ./bench: setup, plan, schedule, status, export, the page data, the Slurm job
experiments/          experiment files and task sets
results/              the versioned record: per run result.json, evals.jsonl, best.py, improvements/
site/                 the results page and its data
runs/                 raw state on this machine (not versioned): candidates, logs, the gateway ledger
docs/                 the protocol, why these five, the audit
```

## Where this comes from

The harness and the five adapters are those of autoresearch-agents, the repository that evaluates 99 autoresearch
workflows for the SCiEL and EMPIRA Arena papers, at its commit `1049f00` (2026-11-16). Changed here: the folder
names (`agents/`, `frameworks/`, `harness/`), task lookup in both collections of the tasks checkout, and a new
pipeline and results page. The adapters' search settings and runtime patches are unchanged, so a run here is
the same experiment as a run there.

## Not done

- No real-model run with the corrected integrations (see State). Two things can only be confirmed in one:
  LoongFlow's tool-using mode, and a GEPA run on a language task with its 30-item validation set.
- 21 tasks of the main suite start from a C++ or text program; the harness reads Python starting programs only.
- Three questions about the comparison are open and listed in [docs/AUDIT.md](docs/AUDIT.md).
- There is no licence file yet. The frameworks keep their own licences (table above).
