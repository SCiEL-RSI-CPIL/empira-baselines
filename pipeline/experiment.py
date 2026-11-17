"""An experiment: which agents run on which tasks, with which budgets (experiments/<name>.toml), and its job list."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field

from . import paths as P
from . import tasks as T

GROUPS = ("selected", "controls", "all")


@dataclass
class Experiment:
    name: str
    title: str = ""
    description: str = ""
    agents: list = field(default_factory=list)
    tasks: list = field(default_factory=list)
    seeds: list = field(default_factory=lambda: [0])
    evals: int = 100                 # evaluations per run on a program task
    language_evals: int = 50         # on a language task (each evaluation runs benchmark items through the task model)
    timeout_min: float = 300
    parallel: int = 6
    task_cap_usd: float = 2.5        # money the evaluators of one run may spend on the task model (language tasks)
    run_cap_usd: dict = field(default_factory=dict)
    skip: dict = field(default_factory=dict)
    file: str = ""


def names() -> list[str]:
    return sorted(f.stem for f in P.EXPERIMENTS.glob("*.toml"))


def resolve_agents(tokens, declared: dict) -> list[str]:
    out = []
    for tok in tokens:
        if tok in ("selected", "controls"):
            role = "selected" if tok == "selected" else "control"
            out += [a for a, s in declared.items() if s.get("about", {}).get("role") == role]
        elif tok == "all":
            out += list(declared)
        elif tok in declared:
            out.append(tok)
        else:
            raise SystemExit(f"unknown agent '{tok}'. Agents: {', '.join(declared)}; groups: {', '.join(GROUPS)}")
    return list(dict.fromkeys(out))


def load(name: str) -> Experiment:
    f = P.EXPERIMENTS / f"{name}.toml"
    if not f.exists():
        raise SystemExit(f"no experiment '{name}' (looked for {f}). Existing: {', '.join(names()) or 'none'}")
    d = tomllib.loads(f.read_text())
    ids = list(d.get("tasks", []))
    for s in d.get("task_sets", []):
        ids += T.task_set(s)
    return Experiment(
        name=name, title=d.get("title", name), description=d.get("description", ""),
        agents=resolve_agents(d.get("agents", ["selected", "controls"]), P.agents()),
        tasks=list(dict.fromkeys(ids)), seeds=[int(s) for s in d.get("seeds", [0])],
        evals=int(d.get("evals", 100)), language_evals=int(d.get("language_evals", 50)),
        timeout_min=float(d.get("timeout_min", 300)), parallel=int(d.get("parallel", 6)),
        task_cap_usd=float(d.get("task_cap_usd", 2.5)), run_cap_usd=dict(d.get("run_cap_usd", {})),
        skip={k: list(v) for k, v in d.get("skip", {}).items()}, file=str(f))


def adhoc(name: str, agents, task_ids, *, evals=100, language_evals=50, seeds=(0,), parallel=6, timeout_min=300) -> Experiment:
    """An experiment given on the command line (./bench run NAME --agents ... --tasks ...); saved so it can be resumed."""
    exp = Experiment(name=name, title=name, agents=resolve_agents(agents, P.agents()), tasks=list(task_ids),
                     seeds=[int(s) for s in seeds], evals=evals, language_evals=language_evals, parallel=parallel,
                     timeout_min=timeout_min)
    f = P.EXPERIMENTS / f"{name}.toml"
    if not f.exists():
        P.EXPERIMENTS.mkdir(exist_ok=True)
        lines = [f'title = "{name}"', 'description = "Written by ./bench run from the command line."',
                 "agents = [" + ", ".join(f'"{a}"' for a in exp.agents) + "]",
                 "tasks = [\n" + "".join(f'  "{t}",\n' for t in exp.tasks) + "]",
                 "seeds = [" + ", ".join(str(s) for s in exp.seeds) + "]",
                 f"evals = {evals}", f"language_evals = {language_evals}", f"parallel = {parallel}",
                 f"timeout_min = {timeout_min}"]
        f.write_text("\n".join(lines) + "\n")
    exp.file = str(f)
    return exp


def run_id(exp_name: str, agent: str, task: str, seed: int) -> str:
    return f"{exp_name}.{agent}.{task}.s{seed}"


def plan(exp: Experiment, catalog: dict | None = None):
    """(jobs, left_out): one job per agent, task and seed that the agent can run; the rest with the reason."""
    catalog = T.load() if catalog is None else catalog
    declared = P.agents()
    jobs, left_out = [], []
    for seed in exp.seeds:
        for task in exp.tasks:
            t = catalog.get(task)
            for agent in exp.agents:
                about = declared[agent].get("about", {})
                if t is None:
                    left_out.append((agent, task, "task not found in the tasks checkout"))
                    continue
                if task in exp.skip.get(agent, []):
                    left_out.append((agent, task, "listed under [skip] in the experiment file"))
                    continue
                if t["kind"] not in about.get("tasks", ["program"]):
                    left_out.append((agent, task, f"{about.get('name', agent)} does not run on {t['kind']} tasks"))
                    continue
                jobs.append({
                    "run_id": run_id(exp.name, agent, task, seed), "agent": agent, "task": task, "seed": seed,
                    "kind": t["kind"], "max_evals": exp.language_evals if t["kind"] == "language" else exp.evals,
                    "run_cap": float(exp.run_cap_usd.get(agent, about.get("run_cap_usd", 1.0))),
                })
    return jobs, left_out
