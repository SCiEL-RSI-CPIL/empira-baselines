# The audit of the five integrations

Imran Turganov · 2026-11-16, carried over on 2026-11-17

Each adapter was reviewed independently against three things: the upstream code at the pinned commit, the notes on
its paper, and the logs of every finished run. The questions were the same for all five: does the method's own loop
run with its defining parts switched on; is every evaluation counted once; what does the method see; does every
model call go through the gateway; is each runtime patch needed and neutral. Every finding was then checked against
the code and the logs before anything was changed. The evidence for each row is in the "Second audit" section of
that agent's README.

## Common to all five, and found correct

- The checkouts are at the pinned commits with no modified or untracked file.
- The installed packages are the pinned code.
- Every candidate goes through `harness.task.RunEvaluator` exactly once, and the evaluation counts in the logs agree.
- Every model call went to the gateway with the campaign model. No hint, bound or reference value of ours reaches a
  prompt.

## What differed

| Agent | Verdict | What was wrong | What changed | Its earlier runs |
|---|---|---|---|---|
| ShinkaEvolve | A fair run of the method, without novelty rejection | Nothing that affects results. Novelty rejection, a part of the paper, is off because the gateway serves no embeddings; identical programs were re-evaluated at most 4 times in 100. | Only that a run ending short now reports an error. | 6 runs stand: `results/main/`. |
| GEPA | Fair on program tasks; was not on language tasks | On language tasks the validation set was one aggregate, so the Pareto front had one entry and GEPA always mutated the current best. Every prompt showed "max_evals 303" as the budget of a 100-evaluation run. Two caps and a stale time limit could end a run early. | A validation set of 30 held-out items; the true budget in the prompts; an idle stop in place of the caps. | Set aside. No valid language run yet. |
| CodeEvolve | Was not a fair run | Each island held a single program, because the archive was a grid over evaluation time and fast tasks fill one cell. So there was no inspiration crossover (0 in 96 of 96 epochs on two tasks), nothing to migrate, and migration was scheduled after the last epoch anyway. One random seed for all islands meant no exploration step. The prompts said the time limit was 180 s (it is 120 s). | The paper's population; the schedule scaled to the run; no shared seed; the true time limit. | Set aside. |
| LoongFlow | Was the Chat-only variant | The executor switches to its tool-using mode when the parent's score passes a threshold. With the score it is given here, that threshold needed a 6.3-fold gain, so the mode never ran (0 of 199 candidates). The paper reports the combined mode ahead of Chat-only. | Threshold just above the starting program's score; per-run cap raised to $2 because that mode costs about $1 a run. | Set aside. |
| AdaEvolve | Faithful, with wrong information in the prompts | Every prompt said programs may run 150 s; the limit is 120 s. Candidates budgeted against it and 3 to 7% of evaluations were lost to timeouts. | The true limit in the prompts. | Set aside. |

In all five, a run that ends with evaluations unused used to be recorded as completed. It now exits with an error
and is started again.

The earlier runs are in `results/main/_set_aside/` (19 of these seven agents, the controls' included: their
instruction was made neutral on 2026-11-02), each with its reason, and the results page lists them under the task.

## How the fixes were checked

Without model calls. Every adapter was run end to end against the offline mock model before and after the fixes,
and again in this repository (`./bench run smoke --mock`). CodeEvolve was also run with its own mock model, which
showed the budget stop, 16 migration steps, inspirations and per-island exploration at work.

## What was not checked

No run with the real model has been made with the current code. Two things can only be seen in such a run:
LoongFlow's tool-using mode (the mock returns no tool calls) and a GEPA language run with the new validation set.

What to look for in the first real runs:

- CodeEvolve: "MIGRATION STEP" and "Selected 3 inspirations" in `runs/<experiment>/<run>/codeevolve_out/island_*/logs/`.
- LoongFlow: "using React Mode" in the run's `stdout.log`, and a cost near $1.
- GEPA on a language task: Pareto fronts with 30 keys in `stdout.log`, 50 evaluations used.
- AdaEvolve: "within 120 seconds" in the prompts (`runs/_gateway/logs/<run>.jsonl`), fewer timeouts.

## Not decided

1. **Score display.** ShinkaEvolve prints scores to two decimals and AdaEvolve to four. On tasks whose scores vary
   below that (`coevo-oscillation-1`, `science-economics-consumption-saving`, `coevo-stress-strain`, circle
   packing near its optimum), the model sees ties. Fixing it changes what every such framework is shown, so it is a
   rule for the whole comparison, not for one adapter.
2. **Novelty rejection for ShinkaEvolve** needs an embeddings route in the gateway.
3. **The same audit for the next in line** (HSEvo, EvoX, MCTS-AHD), so that the comparison for the fifth place is
   between systems checked to the same depth.
