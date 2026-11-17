"""./bench: install the five agents, run them on autoresearch-tasks, see what is running and what came out."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

from . import paths as P
from . import ui

OVERVIEW = """\
./bench: five autoresearch agents and two controls under one harness, on the tasks of autoresearch-tasks.

  First time
    ./bench setup                    build the environments (harness, then one per framework)
    ./bench doctor                   what is ready, what is missing
    ./bench run smoke --mock         every agent end to end, free: a mock model answers with the starting program

  Choose
    ./bench agents                   the agents, their papers and pinned code
    ./bench tasks --search packing   find tasks (2,400 of them; filters: --area --collection --kind --ready)
    ./bench experiments              the experiments defined in experiments/*.toml
    ./bench plan main                the runs an experiment consists of, and what they should cost

  Run
    ./bench run main --budget 40     run an experiment; real money, never more than the budget (asks first)
    ./bench run trial --agents shinka,controls --tasks eoh-online-bin-packing --budget 2
    ./bench slurm main --budget 40   the same as a Slurm job (for clusters that stop long processes on login nodes)

  Look
    ./bench status                   what is running now: evaluations used, best so far, cost
    ./bench results main             tasks down, agents across: the best value each reached
    ./bench show <run id>            one run: its improvements, files, last output
    ./bench site && ./bench serve    the results page (live while an experiment runs)

Each command has --help. Docs: README.md, docs/PROTOCOL.md (the rules), docs/WHY_THESE_FIVE.md.
"""


def _csv(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def cmd_agents(a):
    rows = []
    for agent, spec in P.agents().items():
        ab = spec.get("about", {})
        rows.append([agent, ab.get("name", agent), ab.get("role", ""), "+".join(ab.get("tasks", [])),
                     ui.green("ready") if P.agent_ready(spec) else ui.yellow("not installed"),
                     (ab.get("commit") or "")[:10], ab.get("venue", ""), ab.get("summary", "")])
    ui.table(["id", "name", "role", "tasks", "state", "pinned", "venue", "what it does"], rows)
    ui.note("details of each: agents/<id>/README.md (settings next to upstream defaults, every runtime patch, the audit)")
    return 0


def cmd_tasks(a):
    from . import tasks as T
    if a.sets:
        for f in sorted((P.EXPERIMENTS / "tasks").glob("*.txt")):
            print(f"{f.stem:12s} {len(T.task_set(f.stem)):4d} tasks   experiments/tasks/{f.name}")
        return 0
    catalog = T.load(refresh=a.refresh)
    ids = T.select(catalog, ids=_csv(a.ids), set_name=a.set, search=a.search, area=a.area, collection=a.collection,
                   kind=a.kind, contribution=a.contribution, ready_only=a.ready) or ([] if any(
                       (a.ids, a.set, a.search, a.area, a.collection, a.kind, a.contribution, a.ready)) else list(catalog))
    if a.count:
        from collections import Counter
        for label, key in (("collection", "collection"), ("area", "area"), ("kind", "kind")):
            c = Counter(catalog[t][key] for t in ids)
            print(ui.bold(label) + ": " + ", ".join(f"{k or '—'} {v:,}" for k, v in c.most_common()))
        return 0
    shown = ids[: a.limit]
    ui.table(["task id", "collection", "area", "kind", "dir", "needs from outside", "name"],
             [[t, catalog[t]["collection"], catalog[t]["area"], catalog[t]["kind"], "min" if catalog[t]["direction"] == "minimize" else "max",
               ", ".join(catalog[t]["needs"])[:40] or ui.dim("nothing"), catalog[t]["name"]] for t in shown])
    ui.note(f"{len(shown)} of {len(ids):,} shown" + (f" (--limit {len(ids)} for all)" if len(ids) > len(shown) else "")
            + ". Collections: main = suite/, open = new-open-problems/ (instance-level open problems).")
    return 0


def cmd_experiments(a):
    from . import experiment as E
    from . import state as S
    rows = []
    for n in E.names():
        exp = E.load(n)
        jobs, left = E.plan(exp)
        c = S.counts(S.views(n, jobs))
        rows.append([n, str(len(exp.agents)), str(len(exp.tasks)), str(len(jobs)), str(c["finished"]), str(c["running"]), exp.title])
    ui.table(["experiment", "agents", "tasks", "runs", "finished", "running", "what it is"], rows, right={1, 2, 3, 4, 5})
    ui.note("defined in experiments/<name>.toml. A new one: copy a file there, or ./bench run NAME --agents ... --tasks ...")
    return 0


def cmd_plan(a):
    from . import experiment as E
    from . import schedule as SC
    from . import state as S
    from . import tasks as T
    exp = E.load(a.experiment)
    catalog = T.load()
    jobs, left = E.plan(exp, catalog)
    vs = S.views(exp.name, jobs)
    declared, costs = P.agents(), SC.mean_costs()
    ui.title(f"{exp.name}: {exp.title}")
    if exp.description:
        print("  " + exp.description)
    print(f"  {exp.evals} evaluations per run ({exp.language_evals} on language tasks), seeds {exp.seeds}, "
          f"{exp.parallel} runs at a time, time limit {exp.timeout_min:g} min")
    rows = []
    for agent in exp.agents:
        mine = [(j, v) for j, v in zip(jobs, vs) if j["agent"] == agent]
        todo = [j for j, v in mine if v["state"] != "finished"]
        per = min(costs.get(agent, SC.DEFAULT_COST), mine[0][0]["run_cap"]) if mine else 0
        rows.append([declared[agent]["about"]["name"], str(len(mine)), str(len(mine) - len(todo)), str(len(todo)),
                     ui.money(per) + ("" if agent in costs else "?"), ui.money(per * len(todo)),
                     ui.money(sum(j["run_cap"] for j in todo))])
    ui.table(["agent", "runs", "finished", "to do", "per run", "expected", "at the caps"], rows, right={1, 2, 3, 4, 5, 6})
    total = sum(min(costs.get(j["agent"], SC.DEFAULT_COST), j["run_cap"]) for j, v in zip(jobs, vs) if v["state"] != "finished")
    print(f"\n  expected for what is left: {ui.bold(ui.money(total))}   (per-run costs are means of the recorded runs; "
          f"'?' = no record, {ui.money(SC.DEFAULT_COST)} assumed)")
    if left:
        print()
        ui.table(["left out", "task", "why"], [[declared[x[0]]["about"]["name"], x[1], x[2]] for x in left[: (None if a.all else 12)]])
        if not a.all and len(left) > 12:
            ui.note(f"{len(left) - 12} more: --all")
    return 0


def cmd_run(a):
    from . import experiment as E
    from . import schedule as SC
    from . import tasks as T
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", a.experiment):
        ui.fail("an experiment name is lower-case letters, digits, '-' and '_' (no dots: run ids are split on them)")
        return 1
    if a.experiment in E.names():
        exp = E.load(a.experiment)
        if a.evals:
            exp.evals = a.evals
    else:
        if not (a.agents and (a.tasks or a.set)):
            ui.fail(f"no experiments/{a.experiment}.toml. To define it here, give --agents and --tasks (or --set): "
                    f"./bench run {a.experiment} --agents selected,controls --tasks <id>,<id>")
            return 1
        ids = T.select(T.load(), ids=_csv(a.tasks), set_name=a.set)
        exp = E.adhoc(a.experiment, _csv(a.agents), ids, evals=a.evals or 100)
        ui.ok(f"experiment written to experiments/{a.experiment}.toml")
        a.agents = a.tasks = None
    return SC.run(exp, mock=a.mock, yes=a.yes, budget=a.budget, parallel=a.parallel,
                  only_agents=E.resolve_agents(_csv(a.agents), P.agents()) if a.agents else None,
                  only_tasks=_csv(a.tasks), mock_evals=a.mock_evals, retry_failed=not a.no_retry)


def cmd_status(a):
    from . import report
    if not a.watch:
        return report.status(a.experiment, a.all)
    import time
    try:
        while True:
            print("\033[2J\033[H", end="")
            report.status(a.experiment, a.all)
            print(ui.dim(f"\n  refreshing every {a.watch} s; Ctrl-C to leave"))
            time.sleep(a.watch)
    except KeyboardInterrupt:
        return 0


def cmd_serve(a):
    if not (P.SITE / "data" / "index.json").exists():
        from . import site
        site.build()
    ui.ok(f"serving site/ at http://127.0.0.1:{a.port}/   (Ctrl-C to stop)")
    ui.note(f"from another machine: ssh -L {a.port}:127.0.0.1:{a.port} <this host>, then open the same address locally")
    try:
        return subprocess.run([sys.executable, "-m", "http.server", str(a.port), "--bind", "127.0.0.1", "--directory", str(P.SITE)]).returncode
    except KeyboardInterrupt:
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="./bench", description=OVERVIEW, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("setup", help="build the environments")
    p.add_argument("--only", help="comma list of agents")
    p.add_argument("--light", action="store_true", help="small harness environment (numpy, scipy, ...): enough for most tasks")
    p.add_argument("--harness-only", action="store_true")
    sub.add_parser("doctor", help="what is ready and what is missing")
    sub.add_parser("agents", help="the agents")

    p = sub.add_parser("tasks", help="find tasks in the tasks checkout")
    p.add_argument("--search"), p.add_argument("--area"), p.add_argument("--collection", choices=["main", "open"])
    p.add_argument("--kind", choices=["program", "language"]), p.add_argument("--contribution")
    p.add_argument("--set", help="a task set of experiments/tasks/"), p.add_argument("--ids")
    p.add_argument("--ready", action="store_true", help="only tasks that need nothing from outside a checkout")
    p.add_argument("--limit", type=int, default=40), p.add_argument("--count", action="store_true", help="counts instead of a list")
    p.add_argument("--sets", action="store_true", help="list the task sets"), p.add_argument("--refresh", action="store_true")

    sub.add_parser("experiments", help="the experiments defined here")
    p = sub.add_parser("plan", help="the runs of an experiment and their expected cost")
    p.add_argument("experiment"), p.add_argument("--all", action="store_true")

    p = sub.add_parser("run", help="run an experiment (resumable)")
    p.add_argument("experiment")
    p.add_argument("--mock", action="store_true", help="free check: a mock model replies with the starting program")
    p.add_argument("--budget", type=float, help="USD this session may spend (starts the gateway with that limit)")
    p.add_argument("--yes", action="store_true", help="do not ask before starting")
    p.add_argument("--parallel", type=int), p.add_argument("--evals", type=int, help="evaluations per run (default: the experiment's)")
    p.add_argument("--agents", help="only these agents (ids or groups: selected, controls)")
    p.add_argument("--tasks", help="only these task ids"), p.add_argument("--set", help="task set, when defining an experiment here")
    p.add_argument("--mock-evals", type=int, default=6), p.add_argument("--no-retry", action="store_true", help="leave failed runs alone")

    p = sub.add_parser("status", help="what is running now")
    p.add_argument("experiment", nargs="?"), p.add_argument("--all", action="store_true")
    p.add_argument("--watch", type=int, nargs="?", const=10, help="refresh every N seconds")
    p = sub.add_parser("results", help="best value per task and agent")
    p.add_argument("experiment")
    p = sub.add_parser("show", help="one run in detail")
    p.add_argument("run_id")

    p = sub.add_parser("site", help="rebuild the data of the results page")
    p.add_argument("--with-mock", action="store_true"), p.add_argument("--all-code", action="store_true", help="every evaluated program, not only improvements")
    p.add_argument("--single", metavar="FILE", help="also write one self-contained HTML file")
    p.add_argument("--fragment", action="store_true", help="with --single: page content only, for hosts that wrap pages themselves")
    p = sub.add_parser("serve", help="serve the results page locally")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("export", help="copy finished runs into results/ (the versioned record)")
    p.add_argument("experiment")
    p = sub.add_parser("set-aside", help="mark a recorded run as not counted, so it is run again")
    p.add_argument("run_id"), p.add_argument("reason")

    p = sub.add_parser("gateway", help="the metered model gateway")
    p.add_argument("action", choices=["start", "stop", "status"]), p.add_argument("--budget", type=float)
    p = sub.add_parser("slurm", help="write (and with --submit, submit) a Slurm job for an experiment")
    p.add_argument("experiment"), p.add_argument("--budget", type=float, required=True)
    p.add_argument("--parallel", type=int), p.add_argument("--submit", action="store_true")

    a = ap.parse_args(argv)
    if not a.cmd:
        print(OVERVIEW)
        return 0
    if a.cmd == "setup":
        from . import setup
        return setup.setup(_csv(a.only), a.light, a.harness_only)
    if a.cmd == "doctor":
        from . import setup
        return setup.doctor()
    if a.cmd == "agents":
        return cmd_agents(a)
    if a.cmd == "tasks":
        return cmd_tasks(a)
    if a.cmd == "experiments":
        return cmd_experiments(a)
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "status":
        return cmd_status(a)
    if a.cmd == "results":
        from . import report
        return report.results(a.experiment)
    if a.cmd == "show":
        from . import report
        return report.show(a.run_id)
    if a.cmd == "site":
        from . import site
        site.build(with_mock=a.with_mock, all_code=a.all_code, single=a.single, fragment=a.fragment)
        return 0
    if a.cmd == "serve":
        return cmd_serve(a)
    if a.cmd == "export":
        from . import export
        return 0 if export.export(a.experiment) else 1
    if a.cmd == "set-aside":
        from . import export
        return 0 if export.set_aside(a.run_id.split(".")[0], a.run_id, a.reason) else 1
    if a.cmd == "gateway":
        from . import gateway as G
        if a.action == "start":
            return 0 if G.start(a.budget) else 1
        if a.action == "stop":
            if not G.stop():
                ui.note("nothing to stop")
            return 0
        G.status()
        return 0
    if a.cmd == "slurm":
        from . import slurm
        return slurm.write(a.experiment, a.budget, a.parallel, a.submit)
    return 1


if __name__ == "__main__":
    sys.exit(main())
