"""What is running and what came out, in the terminal: `./bench status`, `./bench results`, `./bench show`."""
from __future__ import annotations

import time

from . import experiment as E
from . import gateway as G
from . import paths as P
from . import state as S
from . import tasks as T
from . import ui


def _jobs(name: str):
    """Jobs of an experiment: what its scheduler launched if it ran here, else the plan from its file."""
    meta = P.read_json(P.RUNS / name / "_experiment.json") or P.read_json(P.RESULTS / name / "experiment.json")
    if name.endswith("-mock") and not meta:
        raise SystemExit(f"no mock run of '{name.removesuffix('-mock')}' on this machine yet")
    if meta and meta.get("jobs"):
        planned = {j["run_id"]: j for j in (E.plan(E.load(name))[0] if name in E.names() else [])}
        planned.update({j["run_id"]: j for j in meta["jobs"]})
        return list(planned.values()), meta
    exp = E.load(name)
    return E.plan(exp)[0], {"title": exp.title}


def _name(declared, agent):
    return declared.get(agent, {}).get("about", {}).get("name", agent)


def status(name: str | None, show_all: bool = False) -> int:
    declared = P.agents()
    names = [name] if name else sorted(set(E.names()) | {d.name for d in P.RUNS.glob("*") if (d / "_experiment.json").exists()})
    if not names:
        ui.note("no experiment yet: see experiments/ and ./bench run --help")
        return 0
    G.status()
    for n in names:
        try:
            jobs, meta = _jobs(n)
        except SystemExit as e:
            ui.note(str(e))
            continue
        vs = S.views(n, jobs)
        c = S.counts(vs)
        sched = S.scheduler(n)
        ui.title(f"{n}" + (f"  ·  {meta.get('title')}" if meta.get("title") and meta.get("title") != n else ""))
        line = f"  {len(vs)} runs: {c['finished']} finished, {c['running']} running, {c['queued']} queued"
        line += (f", {ui.red(str(c['failed']) + ' failed')}" if c["failed"] else "") + (f", {c['interrupted']} interrupted" if c["interrupted"] else "")
        spent = sum((v.get("cost_usd") or 0) + (v.get("task_cost_usd") or 0) for v in vs)
        print(line + f"   ·   {ui.money(spent)} spent")
        print("  scheduler: " + (ui.green(f"running on {sched['host']}, {sched.get('parallel')} at a time") if sched
                                 else ui.dim("not running" + ("" if c["queued"] + c["failed"] + c["interrupted"] == 0
                                                              else f"   (start or resume: ./bench run {n.removesuffix('-mock')}{' --mock' if n.endswith('-mock') else ''})"))))
        running = sorted((v for v in vs if v["state"] == "running"), key=lambda v: -(v["evals"] or 0))
        if running:
            print()
            ui.table(["running", "task", "evaluations", "", "best so far", "cost", "time"],
                     [[_name(declared, v["agent"]), v["task"], ui.bar(v["evals"], v["max_evals"]),
                       f"{v['evals']}/{v['max_evals']}", ui.num(v["best_score"]), ui.money(v["cost_usd"]), ui.duration(v["wall_s"])]
                      for v in running], right={3, 4, 5, 6})
        bad = [v for v in vs if v["state"] in ("failed", "interrupted")]
        if bad:
            print()
            ui.table(["needs a new start", "task", "evaluations", "why"],
                     [[_name(declared, v["agent"]), v["task"], f"{v['evals']}/{v['max_evals']}", v["note"]] for v in bad], right={2})
        done = sorted((v for v in vs if v["state"] == "finished"), key=lambda v: -(v.get("started") or 0))
        if done:
            print()
            shown = done if show_all else done[:8]
            ui.table(["finished" + ("" if show_all or len(done) <= 8 else f" (latest 8 of {len(done)}; --all)"), "task",
                      "evaluations", "valid", "best", "cost", "time"],
                     [[_name(declared, v["agent"]), v["task"], f"{v['evals']}/{v['max_evals']}", str(v["valid_evals"]),
                       ui.num(v["best_score"]), ui.money((v.get("cost_usd") or 0) + (v.get("task_cost_usd") or 0)),
                       ui.duration(v["wall_s"])] for v in shown], right={2, 3, 4, 5, 6})
    return 0


def results(name: str) -> int:
    """Tasks down, agents across: the best value each agent reached, the best of the row marked."""
    declared = P.agents()
    jobs, meta = _jobs(name)
    vs = S.views(name, jobs)
    catalog = T.load()
    seeds = P.read_json(P.RESULTS / "seed_scores.json", {}) or {}
    agents = [a for a in declared if any(v["agent"] == a for v in vs)]
    task_ids = list(dict.fromkeys(v["task"] for v in vs))
    by = {(v["task"], v["agent"]): v for v in vs if v["seed"] == min(x["seed"] for x in vs)}
    ui.title(f"{name}: best value per task and agent" + ("  (interim: not every run is finished)" if any(v["state"] != "finished" for v in vs) else ""))
    rows, wins = [], {a: 0 for a in agents}
    for t in task_ids:
        sign = -1 if catalog.get(t, {}).get("direction") == "minimize" else 1
        done = {a: by[(t, a)]["best_score"] for a in agents if (t, a) in by and by[(t, a)]["state"] == "finished"
                and by[(t, a)]["best_score"] is not None}
        top = max(done.values(), key=lambda x: sign * x) if done else None
        row = [t[:44], "↓" if sign < 0 else "↑", ui.num((seeds.get(t) or {}).get("score"), 5)]
        for a in agents:
            v = by.get((t, a))
            if v is None:
                cell = ui.dim("n/a")
            elif v["state"] == "finished":
                cell = ui.num(v["best_score"], 5)
                if top is not None and v["best_score"] == top and len(done) >= 2:     # one finished agent is not a comparison
                    cell = ui.bold(ui.green(cell))
                    wins[a] += 1
            elif v["state"] == "running":
                cell = ui.blue(f"{v['evals']}/{v['max_evals']}")
            elif v["state"] == "queued":
                cell = ui.dim("queued" + ("*" if v.get("earlier") else ""))
            else:
                cell = ui.red(v["state"])
            row.append(cell)
        rows.append(row)
    ui.table(["task", "", "start"] + [_name(declared, a) for a in agents], rows, right=set(range(2, 3 + len(agents))))
    print()
    ui.table(["", ""] + [_name(declared, a) for a in agents],
             [["best or tied best (tasks two or more agents finished)", ""] + [str(wins[a]) for a in agents],
              ["finished", "runs"] + [str(sum(1 for v in vs if v["agent"] == a and v["state"] == "finished")) for a in agents],
              ["spent", "USD"] + [ui.money(sum((v.get("cost_usd") or 0) + (v.get("task_cost_usd") or 0) for v in vs if v["agent"] == a)) for a in agents]],
             right=set(range(2, 2 + len(agents))))
    if any(v.get("earlier") for v in vs):
        ui.note("* an earlier run of this job was set aside (results/<experiment>/_set_aside/): it is history, not a result")
    ui.note("↑ higher is better, ↓ lower is better; 'start' is the value of the task's starting program")
    return 0


def show(rid: str) -> int:
    exp_name = rid.split(".")[0]
    jobs, _ = _jobs(exp_name)
    job = next((j for j in jobs if j["run_id"] == rid), None)
    if job is None:
        ui.fail(f"no run '{rid}' in experiment '{exp_name}'. Run ids look like <experiment>.<agent>.<task>.s<seed>")
        return 1
    v = S.view(exp_name, job, S.ledger_by_run(), S.scheduler(exp_name), with_rows=True)
    declared = P.agents()
    ui.title(f"{_name(declared, v['agent'])} on {v['task']} (seed {v['seed']})")
    print(f"  state: {v['state']}" + (f"   {v['note']}" if v["note"] else ""))
    print(f"  evaluations: {v['evals']}/{v['max_evals']} ({v['valid_evals']} valid)   best: {ui.num(v['best_score'], 10)}"
          + (f" at evaluation {v['best_index']}" if v["best_index"] is not None else ""))
    print(f"  cost: {ui.money(v['cost_usd'])}   model calls: {v.get('calls') or '—'}   time: {ui.duration(v['wall_s'])}"
          + (f"   started {time.strftime('%Y-%m-%d %H:%M', time.localtime(v['started']))}" if v.get("started") else ""))
    d = S.run_dir(exp_name, rid) if v["source"] == "runs" else S.record_dir(exp_name, rid)
    print(f"  files: {d}")
    imps, best = [], None
    for r in v.get("rows", []):
        cs = r.get("combined_score")
        if r.get("valid") and isinstance(cs, (int, float)) and cs > S.INVALID and (best is None or cs > best):
            best = cs
            imps.append(r)
    if imps:
        print()
        ui.table(["improvement at evaluation", "value", "source", "program"],
                 [[str(r["i"]), ui.num(r.get("score"), 10), r.get("source") or "", r.get("file") or ""] for r in imps], right={0, 1})
    if v.get("earlier"):
        e = v["earlier"]
        ui.note(f"an earlier run was set aside (best {ui.num(e['best_score'])}, {e['evals']} evaluations): {e['reason']}")
    tail = v.get("log_tail") or ""
    log = d / "stdout.log"
    if not tail and log.exists():
        tail = log.read_text(errors="replace")[-1500:]
    if tail and v["state"] != "finished":
        print(ui.dim("\n  last lines of the framework's output:"))
        for line in tail.splitlines()[-12:]:
            print(ui.dim("    " + line[:200]))
    return 0
