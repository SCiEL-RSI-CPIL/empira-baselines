# Protocol

The rules every agent runs under. They are the rules of the campaign in autoresearch-agents; this file states the
part that applies to the seven agents here.

## One model, metered

- Every agent searches with `anthropic/claude-haiku-5.5` through OpenRouter, reasoning off, at most 16,384 tokens a
  reply (`bench.toml`). The gateway (`harness/gateway.py`) serves the OpenAI and the Anthropic API and substitutes
  that model for whatever name a framework asks for.
- A request is attributed to its run by its URL (`/run/<run id>/v1/...`). Money is reserved before a call and
  settled with the cost the provider reports. A run has a cap ($1, LoongFlow $2: set so that the evaluation
  budget binds, not money); a session has a budget. Past either, the gateway answers HTTP 402.
- Every request and reply is logged per run under `runs/_gateway/logs/`, so what each framework was told and said
  can be read afterwards.

## The budget is evaluations

- A run gets a fixed number of candidate evaluations: **100 on a program task, 50 on a language task** in the
  main experiment. Every candidate a framework scores goes through `harness.task.RunEvaluator`, which numbers it,
  logs it (`evals.jsonl`, `candidates/`) and refuses any beyond the budget. When the budget is used, the runner
  waits for evaluations in flight and stops the framework.
- One evaluation runs the task's own `evaluator.py` in a fresh interpreter, one thread, at most 120 s (language
  tasks keep the task's own limit). A run may take up to 300 minutes.
- **The score of a run is the best valid `combined_score` in its `evals.jsonl`.** What a framework reports about
  itself is ignored.
- On a language task the candidate is `solve(question, llm)`; the evaluator runs it on 20 benchmark items with a
  fixed task model (`google/gemini-2.5-flash-lite`), at most $0.10 an evaluation and $2.50 a run. Optimisers that
  need examples get training items disjoint from the evaluation items (`harness/prompt_tasks.py`).

## What an agent sees

The same for all: the task statement (`Task.description`), the starting program with its `EVOLVE-BLOCK`, and for
each of its own candidates the evaluator's result. Result keys that carry a reference value (a published or
best-known result, a baseline, a target, a proven bound) are removed before a framework sees them; they stay in
`evals.jsonl`. The results page shows the published value; an agent never does.

## What an integration may contain

An agent here is its paper's method and nothing more. Allowed: the paper's or the official code's prompts and
hyper-parameters (iteration counts scaled to the budget at the paper's ratios), task facts that every agent gets,
output-format instructions needed to parse a reply, and machinery that does not touch the search (parsing, retries
on transport errors, routing evaluations and model calls through the harness). Not allowed:

1. Steering text we wrote: advice, tips, checklists the paper does not give.
2. Corrective instructions added after seeing a failure.
3. Special-casing of a task: branches on the task id, known optima, answer hints.
4. Search components the paper does not have: our own optimisers, repair calls, hidden retries with hints.
5. Leaks: evaluation items in prompts, the evaluator's internals, reference values.
6. Budget games: ending with evaluations unused because iterations that spend no evaluation count against a fixed
   iteration count.

Upstream code is never edited (`frameworks/<id>/src` is a pinned submodule). What must differ is a runtime patch
in `agents/<id>/run.py`, and every patch is listed in that agent's README next to the upstream default.

## A run that ends short is not a result

If a run ends with evaluations unused (model calls that failed, a money cap reached, iterations that produced no
candidate), the adapter exits with an error, the runner records the status `error`, and `./bench run` starts the
run again. The exception is a stop the method defines itself, which is part of the method; GEPA's idle stop is the
only one here, and the result records it.

## When a finished run stops counting

A fix to an integration or to the harness can make earlier runs incomparable. Such a run is set aside:

```bash
./bench set-aside <run id> "<what was wrong>"
```

It moves to `results/<experiment>/_set_aside/` with the reason, stays visible as history on the page, is not
counted, and its job is started again by `./bench run`. Describe the fix in the agent's README.

## Controls

Hill climbing and best-of-N use the same model, budget and scorer, with one neutral instruction ("Improve the
editable code to achieve a better score.") and no search method. They show what the model alone does with 100
evaluations, so an agent's result can be read against it.
