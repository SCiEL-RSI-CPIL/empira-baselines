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

## What the papers themselves report

The ranking above uses our own arena runs for the results criterion. This section is the other view: what each
system's paper claims, where it was published and who uses it. Quoted text is from the abstract or a table of the
paper, read on 2026-11-17; "comparison sources" counts the papers in our sample of 149 that include the system as a
baseline (`docs/community_evidence.json` in autoresearch-agents, read 2026-10-16).

| Agent | Paper | What the paper reports | Used by others |
|---|---|---|---|
| ShinkaEvolve | [arXiv 2509.19349](https://arxiv.org/abs/2509.19349), Sakana AI. Accepted at ICLR 2026 (authors' README). | "discovers a new state-of-the-art circle packing solution using only 150 samples"; improves the AtCoder solutions of ALE-Agent "by approximately 2.3% across the 10 tasks on average" (one moves from 5th to 2nd place); also agent scaffolds for AIME and a mixture-of-experts loss. | 16 comparison sources. Re-run by 10 later systems, CodeEvolve, LoongFlow and AdaEvolve among them. |
| GEPA | [arXiv 2507.19457](https://arxiv.org/abs/2507.19457), UC Berkeley, Stanford, Notre Dame, Databricks, MIT, Bespoke Labs. ICLR 2026 (Oral). | "outperforms GRPO by 6% on average and by up to 20%, while using up to 35x fewer rollouts"; "outperforms the leading prompt optimizer, MIPROv2, by over 10% (e.g., +12% accuracy on AIME-2025)"; "promising results as an inference-time search strategy for code optimization". | 16 comparison sources: the standard prompt-optimiser baseline, and a baseline in program evolution (AdaEvolve re-runs it). |
| CodeEvolve | [arXiv 2510.14150](https://arxiv.org/abs/2510.14150) (v6), Inter&Co, UFMG, WPI. EMNLP 2026 Findings. | "matches or surpasses the reported AlphaEvolve results on 5 of 9 problems"; "under matched conditions, outperforms the open-source frameworks OpenEvolve and ShinkaEvolve on 6 of 9"; with the open-weight Qwen3-Coder-30B it passes AlphaEvolve's score on both circle-packing instances "at roughly an order of magnitude lower cost than a frontier closed-source ensemble". | 3 comparison sources. |
| LoongFlow | [arXiv 2512.24077](https://arxiv.org/abs/2512.24077), Baidu. Preprint. | "outperforms leading baselines (e.g., OpenEvolve, ShinkaEvolve) by up to 60% in evolutionary efficiency while discovering superior solutions" on the AlphaEvolve benchmark and Kaggle competitions; second autocorrelation inequality 0.9027 against AlphaEvolve's 0.8962. | 3 comparison sources. |
| AdaEvolve | [arXiv 2602.20133](https://arxiv.org/abs/2602.20133), UC Berkeley. Preprint. | "consistently outperforms the open-sourced baselines across 185 different open-ended optimization problems" (baselines re-run: GEPA, ShinkaEvolve, OpenEvolve); reaches or matches the best known human or AI solution on 4 of 6 mathematical tasks and is human-competitive or better on 6 of 7 systems benchmarks. | 1 comparison source so far. |

What this adds up to:

- **Two references and three challengers.** ShinkaEvolve and GEPA are the systems later papers measure themselves
  against. CodeEvolve, LoongFlow and AdaEvolve are the three most recent program evolvers, and each reports beating
  ShinkaEvolve. No paper compares all five, and each win is the authors' own, with their choice of model, budget and
  tasks. Putting the five under one protocol is the comparison that does not exist yet.
- **Shared ground with our tasks.** Four of the five report on the AlphaEvolve mathematical problems; circle packing
  appears in all four papers (with 26 circles in ShinkaEvolve, CodeEvolve and AdaEvolve), and that task is in our main
  experiment, as is the first autocorrelation inequality. ShinkaEvolve's claim is sample efficiency at about 150
  evaluations and AdaEvolve's experiments use 100 iterations; our budget is 100 evaluations.
- **What the papers do not settle.** The numbers come from other and mostly stronger models than ours (GPT-5 and
  Gemini 3 Pro in AdaEvolve, a Gemini 2.5 ensemble and Qwen3-Coder in CodeEvolve), so they cannot be set next to arena scores. LoongFlow and AdaEvolve are not peer
  reviewed, and CodeEvolve, LoongFlow and AdaEvolve have little independent replication.
- **One absence.** OpenEvolve, the open stand-in for AlphaEvolve, is the baseline in all three challenger papers and
  is not among the five: in the ranking it is "AlphaEvolve", place 11, a community implementation. To check the
  papers' claims directly it would be the natural sixth system.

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
