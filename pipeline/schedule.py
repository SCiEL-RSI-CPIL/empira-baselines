"""`./bench run <experiment>`: plan, confirm, run. Resumable: finished runs are skipped, failed ones start again.

While it runs it writes runs/<experiment>/_scheduler.json every few seconds (what `./bench status` reads) and
rebuilds the results page data once a minute, so progress can be followed from another terminal or a browser.
`touch runs/<experiment>/_STOP` makes it finish the runs in flight and start no more.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import experiment as E
from . import gateway as G
from . import paths as P
from . import state as S
from . import tasks as T
from . import ui

DEFAULT_COST = 0.25          # USD per run for an agent with no finished run on record
SEEDS_FILE = P.RESULTS / "seed_scores.json"


def mean_costs() -> dict:
    """agent -> expected USD per run: the mean of its recorded full-length runs (set-aside ones included: they cost
    what a run costs), or `expected_usd` of its agent.json where the record does not describe the current integration."""
    total: dict = {}
    for f in list(P.RESULTS.glob("*/*/result.json")) + list(P.RESULTS.glob("*/_set_aside/*/result.json")):
        r = P.read_json(f) or {}
        if r.get("status") == "completed" and r.get("llm_cost_usd") is not None and (r.get("evals") or 0) >= 0.9 * (r.get("max_evals") or 1):
            a = total.setdefault(r.get("agent"), [0.0, 0])
            a[0] += float(r["llm_cost_usd"]) + float(r.get("task_llm_cost_usd") or 0)
            a[1] += 1
    costs = {a: s / n for a, (s, n) in total.items() if n}
    for a, spec in P.agents().items():
        if spec.get("about", {}).get("expected_usd") is not None:
            costs[a] = float(spec["about"]["expected_usd"])
    return costs


def _pids_guard() -> bool:
    """True while the user's process/thread limit (cgroup pids.max, where there is one) is more than two thirds used."""
    base = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice")
    try:
        limit = (base / "pids.max").read_text().strip()
        return limit != "max" and int((base / "pids.current").read_text()) > 0.67 * int(limit)
    except (OSError, ValueError):
        return False


def seed_scores(task_ids, catalog, mock: bool) -> dict:
    """Score of the starting program of each task (what gains are measured from). Computed once, kept in results/."""
    known = P.read_json(SEEDS_FILE, {}) or {}
    need = [t for t in task_ids if t not in known and not (mock and catalog[t]["kind"] == "language")]
    if not need:
        return known
    ui.step(f"scoring the starting program of {len(need)} task(s) (gains are measured from it)")
    from harness.task import Task

    def one(tid):
        t = Task(tid)
        r = t.evaluate_file(t.dir / "initial_program.py", run_id="seedcheck")
        return tid, {"score": r.get("score"), "combined_score": r.get("combined_score"), "valid": bool(r.get("valid")),
                     "direction": t.direction, "eval_seconds": r.get("eval_seconds")}

    with ThreadPoolExecutor(min(8, len(need))) as ex:
        for tid, rec in ex.map(one, need):
            known[tid] = rec
            if not rec["valid"]:
                ui.warn(f"the starting program of {tid} is not valid here ({'needs ' + ', '.join(catalog[tid]['needs']) if catalog[tid]['needs'] else 'see its evaluator'})")
    SEEDS_FILE.parent.mkdir(exist_ok=True)
    SEEDS_FILE.write_text(json.dumps(dict(sorted(known.items())), indent=1) + "\n")
    return known


def _kill_running(exp_name: str):
    for f in (P.RUNS / exp_name).glob("*/started.json"):
        s = P.read_json(f) or {}
        if (f.parent / "result.json").exists() or s.get("host") != socket.gethostname():
            continue
        try:
            os.killpg(int(s["pid"]), signal.SIGTERM)
        except (OSError, ValueError, KeyError):
            pass


def run(exp: E.Experiment, *, mock=False, yes=False, budget=None, parallel=None, only_agents=None, only_tasks=None,
        mock_evals=6, retry_failed=True) -> int:
    if not P.TASKS_ROOT.is_dir():
        ui.fail(f"no tasks checkout at {P.TASKS_ROOT}. Clone autoresearch-tasks next to this repository or set ARTASK_ROOT.")
        return 1
    if not P.HARNESS_PY.exists():
        ui.fail("the harness environment is missing: ./bench setup")
        return 1
    catalog = T.load()
    if mock:                                   # a mock run never shares a folder with a real one
        exp.name += "-mock"
        exp.evals, exp.language_evals = min(exp.evals, mock_evals), min(exp.language_evals, mock_evals)
    jobs, left_out = E.plan(exp, catalog)
    if only_agents:
        jobs = [j for j in jobs if j["agent"] in only_agents]
    if only_tasks:
        jobs = [j for j in jobs if j["task"] in only_tasks]
    declared = P.agents()
    missing = sorted({j["agent"] for j in jobs if not P.agent_ready(declared[j["agent"]])})
    if missing:
        ui.warn(f"not installed, left out: {', '.join(missing)}   (install: ./bench setup --only {','.join(missing)})")
        jobs = [j for j in jobs if j["agent"] not in missing]
    if not jobs:
        ui.fail("nothing to run")
        return 1

    vs = S.views(exp.name, jobs)
    done = [v for v in vs if v["state"] == "finished"]
    busy = [v for v in vs if v["state"] == "running"]
    todo_states = ("queued", "interrupted") + (("failed",) if retry_failed else ())
    todo = [j for j, v in zip(jobs, vs) if v["state"] in todo_states]
    costs = mean_costs()
    est = 0.0 if mock else sum(min(costs.get(j["agent"], DEFAULT_COST), j["run_cap"]) for j in todo)
    worst = 0.0 if mock else sum(j["run_cap"] for j in todo)
    par = parallel or exp.parallel

    # ------------------------------------------------------------------ the plan
    ui.title(f"Experiment '{exp.name}'" + ("   MOCK: free, every model reply is the starting program" if mock else ""))
    agents = list(dict.fromkeys(j["agent"] for j in jobs))
    task_ids = list(dict.fromkeys(j["task"] for j in jobs))
    lang = [t for t in task_ids if catalog[t]["kind"] == "language"]
    print(f"  agents ({len(agents)}): {', '.join(declared[a]['about']['name'] for a in agents)}")
    print(f"  tasks ({len(task_ids)}): {', '.join(task_ids[:5])}{' …' if len(task_ids) > 5 else ''}"
          + (f"   [{len(lang)} language]" if lang else ""))
    print(f"  runs: {len(jobs)} = {len(done)} finished + {len(busy)} running + {len(todo)} to start"
          + (f"   ({len(left_out)} agent-task pairs left out: ./bench plan {exp.name.removesuffix('-mock')})" if left_out else ""))
    print(f"  per run: {exp.evals} evaluations" + (f" ({exp.language_evals} on language tasks)" if lang else "")
          + f", time limit {exp.timeout_min:g} min, {par} runs at a time")
    if not mock:
        unknown = sorted({declared[j['agent']]['about']['name'] for j in todo if j["agent"] not in costs})
        print(f"  money: about {ui.money(est)} expected, {ui.money(worst)} if every run reached its cap"
              + (f"   (no history for {', '.join(unknown)}: {ui.money(DEFAULT_COST)} a run assumed)" if unknown else ""))
    needs = sorted({t for t in task_ids if catalog[t]["needs"]})
    if needs:
        ui.warn(f"{len(needs)} task(s) need something a checkout does not give (data, a key, another repository): "
                f"{', '.join(needs[:4])}{' …' if len(needs) > 4 else ''}")
    if busy:
        ui.warn(f"{len(busy)} run(s) of this experiment are running already; they are left alone")
    if not todo:
        ui.ok("nothing left to start")
        return 0

    # ------------------------------------------------------------------ the model server
    started_gateway = False
    if mock:
        if not G.start_mock():
            return 1
        os.environ.update({"AR_GATEWAY": G.url(True), "AR_GATEWAY_STATE": str(P.MOCK_STATE / "state")})
    else:
        if not G.usage():
            if budget is None:
                ui.fail(f"the gateway is not running. Say how much this session may spend: "
                        f"./bench run {exp.name} --budget {max(1, round(est * 1.3 + 0.5))}")
                return 1
            if not ui.confirm(f"Start the gateway with a budget of {ui.money(budget)} for this session?", False, yes):
                return 1
            if not G.start(budget):
                return 1
            started_gateway = True
        left = G.headroom()
        print(f"  gateway: {ui.money(left)} left before it refuses calls")
        if est > left:
            ui.warn("the expected cost is more than what is left: runs stop being started when the money is used up")
        os.environ.update({"AR_GATEWAY": G.url(), "AR_GATEWAY_STATE": str(P.GW_STATE)})
    if not ui.confirm(f"Start {len(todo)} run(s)?", True, yes or mock):
        if started_gateway:
            G.stop("gateway")
        return 1

    s = P.settings()
    os.environ.update({"AR_MODEL": s["model"]["name"], "AR_EVAL_TIMEOUT": str(s["evaluation"]["timeout_s"]),
                       "ARTASK_ROOT": str(P.TASKS_ROOT), "ARTASK_PYTHON": str(P.HARNESS_PY),
                       "ARTASK_LLM_MODEL": s["task_model"]["name"], "ARTASK_LLM_SAMPLES": str(s["task_model"]["samples"]),
                       "ARTASK_LLM_BUDGET_USD": str(s["task_model"]["budget_per_evaluation_usd"]), **P.THREADS})
    from harness import runner          # reads the environment set above

    seed_scores(task_ids, catalog, mock)
    exp_dir = P.RUNS / exp.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "_experiment.json").write_text(json.dumps({
        "name": exp.name, "title": exp.title, "description": exp.description, "mock": mock, "agents": agents,
        "tasks": task_ids, "seeds": exp.seeds, "evals": exp.evals, "language_evals": exp.language_evals,
        "model": s["model"]["name"], "jobs": jobs, "left_out": [list(x) for x in left_out],
        "updated": time.time()}, indent=1))
    stop_file = exp_dir / "_STOP"
    stop_file.unlink(missing_ok=True)

    # ------------------------------------------------------------------ heartbeat and page data while running
    progress = {"done": 0, "total": len(todo), "halt": ""}
    alive = threading.Event()

    def heartbeat():
        from . import site
        last_site = 0.0
        while not alive.wait(10):
            (exp_dir / "_scheduler.json").write_text(json.dumps({
                "host": socket.gethostname(), "pid": os.getpid(), "t": time.time(), "mock": mock, "parallel": par,
                "done": progress["done"], "total": progress["total"]}))
            if time.time() - last_site > 60:
                try:
                    site.build(quiet=True)
                except Exception as e:  # noqa: BLE001  the page must never stop a campaign
                    print(ui.dim(f"    (page data not rebuilt: {type(e).__name__}: {e})"))
                last_site = time.time()

    (exp_dir / "_scheduler.json").write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(),
                                                         "t": time.time(), "mock": mock, "parallel": par,
                                                         "done": 0, "total": len(todo)}))
    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()

    def one(job):
        while _pids_guard():
            time.sleep(20)
        if stop_file.exists():
            return None
        if not mock:
            left = G.headroom()
            if left is None or left < min(job["run_cap"], 0.25):
                progress["halt"] = "the session's budget is used up" if left is not None else "the gateway is not answering"
                return None
        spec = declared[job["agent"]]
        if mock and spec.get("mock_env"):      # e.g. CodeEvolve needs its own mock model: the mock's replies carry no diff
            spec = {**spec, "env": {**spec.get("env", {}), **spec["mock_env"]}}
        return runner.run_job(exp.name, job["agent"], spec, job["task"], job["seed"], job["max_evals"],
                              job["run_cap"], exp.task_cap_usd, exp.timeout_min, force=True)

    ui.title(f"Running {len(todo)} run(s).  Follow: ./bench status {exp.name}   Drain: touch {stop_file.relative_to(P.ROOT)}")
    t0, not_started, code = time.time(), 0, 0
    ex = ThreadPoolExecutor(par)
    futs = {ex.submit(one, j): j for j in todo}
    try:
        for f in as_completed(futs):
            j = futs[f]
            name = declared[j["agent"]]["about"]["name"]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                progress["done"] += 1
                print(f"  {ui.red('✗')} [{progress['done']}/{len(todo)}] {name} × {j['task']}  {ui.red(repr(e)[:120])}", flush=True)
                continue
            if r is None:
                not_started += 1
                continue
            progress["done"] += 1
            good = r.get("status") == "completed" and (r.get("valid_evals") or 0) > 0
            print(f"  {ui.green('✓') if good else ui.red('✗')} [{progress['done']}/{len(todo)}] {name} × {j['task']}  "
                  f"{r.get('status')}  best {ui.num(r.get('best_score'))}  {r.get('evals')}/{j['max_evals']} evals "
                  f"({r.get('valid_evals')} valid)  {ui.money(r.get('llm_cost_usd') or 0)}  {ui.duration(r.get('wall_s'))}", flush=True)
    except KeyboardInterrupt:
        print()
        ui.warn("stopping: runs in flight are ended; finished runs are kept. The same command resumes.")
        stop_file.touch()
        _kill_running(exp.name)
        ex.shutdown(wait=False, cancel_futures=True)
        code = 130
    else:
        ex.shutdown()
    alive.set()
    (exp_dir / "_scheduler.json").unlink(missing_ok=True)
    stop_file.unlink(missing_ok=True)
    if started_gateway:
        G.stop("gateway")
    if mock:
        G.stop("mock")
    if not_started:
        ui.warn(f"{not_started} run(s) not started: {progress['halt'] or 'the stop file was set'}. The same command resumes.")
    from . import export, site
    if not mock:
        export.export(exp.name, quiet=True)
    site.build(quiet=True)
    ui.ok(f"done in {ui.duration(time.time() - t0)}.  Results: ./bench results {exp.name}   Page: ./bench site")
    return code
