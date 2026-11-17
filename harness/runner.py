"""Run one (agent, task, seed) job against the metered gateway and record its result.

`./bench run <experiment>` (pipeline/schedule.py) is the usual way in; it plans the jobs and calls `run_job`.
The same function can be driven directly:

    .venv/bin/python -m harness.runner --campaign trial --agents hillclimb,shinka \
        --tasks alphaevolve-circle-packing-in-unit-square --seeds 0 --max-evals 100 --run-cap 0.5

An agent is a folder `agents/<id>/` with an `agent.json`:
    {"<id>": {"python": "<interpreter>", "entry": "<script>", "cwd": "<dir>", "env": {...}, "timeout_min": 150}}
Paths are relative to the repository root. A run lives in runs/<campaign>/<run_id>/:
    started.json   written when the run starts (host, pid, time, budgets): what `./bench status` reads
    evals.jsonl    one line per evaluation, written by harness.task.RunEvaluator: the ground truth of the run
    candidates/    every evaluated program
    stdout.log     the framework's own output
    result.json    written when the run ends; a run that has one is skipped on resume
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.task import TASK_PYTHON, Task, summarize  # noqa: E402

GATEWAY = os.environ.get("AR_GATEWAY", "http://127.0.0.1:8790")
STATE = Path(os.environ.get("AR_GATEWAY_STATE", ROOT / "runs" / "_gateway"))
LOCAL_KEY = os.environ.get("GATEWAY_LOCAL_KEY", "sk-local-autoresearch")
MODEL = os.environ.get("AR_MODEL", "anthropic/claude-haiku-5.5")
BUDGET_GRACE_S = float(os.environ.get("AR_BUDGET_GRACE_S", "60"))
EVAL_TIMEOUT_S = float(os.environ.get("AR_EVAL_TIMEOUT", "120"))
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS")}
THREAD_ENV["TOKENIZERS_PARALLELISM"] = "false"


def load_agents():
    """Every agent declared by an agents/<id>/agent.json."""
    agents = {}
    for spec_file in sorted(ROOT.glob("agents/*/agent.json")):
        agents.update(json.loads(spec_file.read_text()))
    return agents


def run_cost(run_id, since=0.0):
    """Charged USD for a run's own calls and its in-evaluator (task) calls."""
    own = task = Decimal(0)
    calls = task_calls = 0
    p = STATE / "ledger.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("t", 0) < since:
                continue
            if e["run"] == run_id:
                own += Decimal(e["charged_usd"]); calls += 1
            elif e["run"] == run_id + "__task":
                task += Decimal(e["charged_usd"]); task_calls += 1
    return float(own), calls, float(task), task_calls


def run_job(campaign, agent, spec, task_id, seed, max_evals, run_cap, task_cap, timeout_min, force=False):
    run_id = f"{campaign}.{agent}.{task_id}.s{seed}"
    run_dir = ROOT / "runs" / campaign / run_id
    result_path = run_dir / "result.json"
    if result_path.exists() and not force:
        return json.loads(result_path.read_text())
    if run_dir.exists():  # stale partial run: start clean so evals.jsonl is not mixed
        import shutil
        try:
            shutil.rmtree(run_dir)
        except OSError:  # NFS keeps .nfsXXXX files of still-open handles: move it aside instead
            trash = ROOT / "runs" / "_trash"
            trash.mkdir(exist_ok=True)
            run_dir.rename(trash / f"{run_id}.{int(time.time())}")
    run_dir.mkdir(parents=True)
    (STATE / "runs").mkdir(parents=True, exist_ok=True)
    (STATE / "runs" / f"{run_id}.json").write_text(json.dumps({"cap_usd": run_cap}))
    (STATE / "runs" / f"{run_id}__task.json").write_text(json.dumps({"cap_usd": task_cap}))
    base = f"{GATEWAY}/run/{run_id}/v1"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "ANTHROPIC_", "OPENROUTER_"))}
    env.update({"AR_TASK": task_id, "AR_RUN_DIR": str(run_dir), "AR_MAX_EVALS": str(max_evals),
                "AR_SEED": str(seed), "AR_MODEL": MODEL, "AR_GATEWAY": GATEWAY, "AR_ROOT": str(ROOT),
                "OPENAI_BASE_URL": base, "OPENAI_API_BASE": base, "OPENAI_API_KEY": LOCAL_KEY,
                "GATEWAY_LOCAL_KEY": LOCAL_KEY, "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": str(seed),
                "MPLBACKEND": "Agg"})
    # One BLAS/OpenMP thread per process, identical for every agent: an unpinned pool per process
    # exhausts the thread limit of a shared host. Agents may override via agent.json "env".
    env.update(THREAD_ENV)
    env.update({k: str(v).format(root=ROOT, run_dir=run_dir, base=base, model=MODEL, seed=seed)
                for k, v in spec.get("env", {}).items()})
    python = spec["python"]
    if python == ".venv/bin/python":   # agents written against the harness run in the evaluators' interpreter
        python = TASK_PYTHON
    cmd = [str(ROOT / python) if not os.path.isabs(python) else python,
           str(ROOT / spec["entry"])] + [a.format(root=ROOT, run_dir=run_dir, task=task_id, seed=seed,
                                                   max_evals=max_evals, model=MODEL, base=base)
                                         for a in spec.get("args", [])]
    cwd = str(ROOT / spec["cwd"]) if spec.get("cwd") else str(run_dir)
    t0 = time.time()
    status = "completed"
    with open(run_dir / "stdout.log", "w") as out:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        (run_dir / "started.json").write_text(json.dumps({
            "run_id": run_id, "campaign": campaign, "agent": agent, "task": task_id, "seed": seed, "t0": t0,
            "host": socket.gethostname(), "pid": p.pid, "max_evals": max_evals, "run_cap_usd": run_cap, "model": MODEL,
            "gateway": GATEWAY, "timeout_min": max(spec.get("timeout_min") or 0, timeout_min)}))
        deadline = t0 + 60 * max(spec.get("timeout_min") or 0, timeout_min)
        exhausted_at = None
        counter = run_dir / ".evals.count"
        rc = None
        while rc is None:
            try:
                rc = p.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.time()
            # Budget backstop: once the evaluation budget is used up (refused
            # requests included), give the framework a grace period to finish
            # cleanly, then stop it so it cannot keep spending on the LLM.
            if exhausted_at is None and counter.exists():
                try:
                    if int(counter.read_text() or 0) > max_evals:
                        exhausted_at = now
                except ValueError:
                    pass
            # In-budget evaluations may still be running when the counter passes the budget
            # (refused requests count too): wait for them to be logged, up to one eval timeout.
            drained = False
            if exhausted_at is not None and now - exhausted_at > BUDGET_GRACE_S:
                logged = sum(1 for _ in open(run_dir / "evals.jsonl")) if (run_dir / "evals.jsonl").exists() else 0
                drained = logged >= max_evals or now - exhausted_at > BUDGET_GRACE_S + EVAL_TIMEOUT_S + 30
            if now > deadline or drained:
                status = "timeout" if now > deadline else "budget_stop"
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    rc = p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    rc = p.wait()
        try:  # framework children (evaluator pools) must not outlive the run
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    stopped_by_budget = status == "budget_stop"
    if stopped_by_budget:
        status, rc = "completed", 0
    if status == "completed" and rc != 0:
        status = "error"
    task = Task(task_id)
    s = summarize(run_dir, task, max_evals)
    own, calls, tcost, tcalls = run_cost(run_id, since=t0)
    res = {"run_id": run_id, "campaign": campaign, "agent": agent, "task": task_id, "seed": seed,
           "status": status, "stopped_by_budget": stopped_by_budget, "returncode": rc, "wall_s": round(time.time() - t0, 1), "max_evals": max_evals,
           "direction": task.direction, "llm_cost_usd": own, "llm_calls": calls,
           "task_llm_cost_usd": tcost, "task_llm_calls": tcalls, "model": MODEL, **s}
    tail = (run_dir / "stdout.log").read_text(errors="replace")[-3000:]
    res["log_tail"] = tail
    result_path.write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--agents", required=True)
    ap.add_argument("--tasks", required=True, help="comma list or @file")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--max-evals", type=int, default=100)
    ap.add_argument("--run-cap", type=float, default=0.5)
    ap.add_argument("--task-cap", type=float, default=1.0)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--timeout-min", type=float, default=90)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    with urllib.request.urlopen(GATEWAY + "/v1/usage", timeout=5) as r:
        usage = json.loads(r.read())
    print("gateway:", usage["model"], "spent", usage["total_charged_usd"], "of", usage["campaign_cap_usd"], flush=True)
    agents = load_agents()
    tasks = Path(a.tasks[1:]).read_text().split() if a.tasks.startswith("@") else a.tasks.split(",")
    names = a.agents.split(",")
    for n in names:
        if n not in agents:
            sys.exit(f"unknown agent {n}")
    jobs = [(ag, t, int(s)) for s in a.seeds.split(",") for t in tasks for ag in names]
    with ThreadPoolExecutor(a.parallel) as ex:
        futs = {ex.submit(run_job, a.campaign, ag, agents[ag], t, s, a.max_evals, a.run_cap, a.task_cap,
                          a.timeout_min, a.force): (ag, t, s) for ag, t, s in jobs}
        for f in as_completed(futs):
            ag, t, s = futs[f]
            try:
                r = f.result()
                print(json.dumps({k: r.get(k) for k in ("agent", "task", "seed", "status", "evals", "valid_evals",
                                                       "best_score", "llm_calls", "llm_cost_usd", "wall_s")}), flush=True)
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"agent": ag, "task": t, "seed": s, "runner_error": repr(e)}), flush=True)


if __name__ == "__main__":
    main()
