# Why these five

Imran Turganov · 2026-11-17

The five agents were selected out of the 57 workflows that are evaluated in autoresearch-agents (99 were
collected; 41 are not evaluated, and SCiEL, the system under study, is not ranked against its own baselines).
The full method, the ranking of all 57 and the robustness checks are in that repository's `docs/TOP5.md`, which
its `eval/select_top.py` writes from the data. This file is the short version.

## The criteria

Each workflow was scored from 0 to 1 on five criteria, and the five with the highest weighted score were taken.

| Criterion | Weight | What counts |
|---|---:|---|
| Results | 0.30 | performance in the arena on the tasks that separate systems, discounted when few tasks are measured |
| Popularity | 0.20 | citations, GitHub stars, and how many comparison sources use the system as a baseline |
| Abilities | 0.20 | which tasks the method can run on, and how many search mechanisms it has |
| Recency | 0.15 | publication date and date of the last upstream commit |
| Practicality | 0.15 | official code, quality of the integration, licence, cost per run |

## The five

| # | Agent | Score | Why it is in |
|---:|---|---:|---|
| 1 | ShinkaEvolve | 0.775 | Strong on every criterion, and in the top five under 97% of random weightings. Best or tied best on three of its six tasks. |
| 2 | GEPA | 0.714 | The most used system of all 57 (565 citations, 7,007 stars) and one of the few that run on both program and language tasks. It is not here for its arena result, which is one run. |
| 3 | CodeEvolve | 0.694 | The best measured results of any system (grade A on five tasks), recent and maintained. All of those results are provisional (below). |
| 4 | LoongFlow | 0.678 | The only agentic evolver of the five, recent, with a first result at the top of its task. That result is provisional too. |
| 5 | AdaEvolve | 0.659 | Highest on abilities and recency (February 2026). No graded result yet. |

## How firm the list is

- **ShinkaEvolve's place is firm.** It is in the top five under every one of the twelve alternative scorings that
  were tried.
- **The fifth place is a tie.** HSEvo scores 0.6585 against AdaEvolve's 0.6586. HSEvo has many more measured tasks
  but evolves a single function and is older. If AdaEvolve's runs come in weak, HSEvo takes the place.
- **Places 3 and 4 rest on provisional evidence.** The audit of 2026-11-16 ([AUDIT.md](AUDIT.md)) found that the
  runs behind CodeEvolve's and LoongFlow's results were made with integrations weaker than the methods. Those runs
  still count in the ranking, as provisional: only these five were audited to that depth, and dropping their runs
  alone would place them below systems that were looked at less closely. **Counted strictly, with final runs only,
  the five would be ShinkaEvolve, GEPA, HSEvo, AdaEvolve and MCTS-AHD.**

So the list is the best reading of the evidence there is, and places 3 to 5 are open until the runs of the main
experiment are redone with the corrected integrations. That is what `./bench run main` is for. If the ranking then
changes, an agent is added here the same way the five were ([../agents/README.md](../agents/README.md)).
