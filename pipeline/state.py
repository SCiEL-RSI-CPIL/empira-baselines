"""What every run of an experiment is doing right now, read from the files the harness writes.

States: queued (planned, nothing on disk), running, interrupted (started, no result, nobody alive), finished,
failed (ended with an error, a timeout, or evaluations unused; `./bench run` starts it again).
A finished run found only in results/ (the versioned record) is reported from there. A record that was set aside
(results/<experiment>/_set_aside/) is history: its job counts as queued and carries the old numbers under "earlier".
"""
from __future__ import annotations

import os
import socket
import time
from decimal import Decimal

from . import paths as P

INVALID = -1.0e300          # the harness scores invalid candidates near -1.8e308
HEARTBEAT_S = 120           # a scheduler that has not written for this long is taken as gone


def run_dir(exp_name: str, rid: str):
    return P.RUNS / exp_name / rid


def record_dir(exp_name: str, rid: str):
    return P.RESULTS / exp_name / rid


def ledger_by_run(state_dir=None) -> dict:
    """run id -> (charged USD, calls) from the gateway ledger; '<run>__task' entries are the evaluators' own calls."""
    out: dict = {}
    for e in P.read_jsonl((state_dir or P.GW_STATE) / "ledger.jsonl"):
        try:
            usd, n = out.get(e["run"], (Decimal(0), 0))
            out[e["run"]] = (usd + Decimal(str(e.get("charged_usd", "0"))), n + 1)
        except (KeyError, ArithmeticError):
            pass
    return out


def scheduler(exp_name: str) -> dict | None:
    """The scheduler of this experiment if it wrote its heartbeat recently."""
    s = P.read_json(P.RUNS / exp_name / "_scheduler.json")
    if s and time.time() - s.get("t", 0) < HEARTBEAT_S:
        return s
    return None


def _alive(started: dict, sched: dict | None) -> bool:
    if started.get("host") == socket.gethostname():
        try:
            os.kill(int(started["pid"]), 0)
            return True
        except (OSError, ValueError, KeyError):
            return False
    return sched is not None        # another machine: trust the scheduler's heartbeat


def evals_summary(rows: list[dict], max_evals: int | None) -> dict:
    """Counts, the best valid evaluation and the best-so-far curve of one run's evals.jsonl rows."""
    rows = sorted((r for r in rows if isinstance(r.get("i"), int)), key=lambda r: r["i"])
    if max_evals:
        rows = rows[:max_evals]
    best, curve, valid = None, [], 0
    for r in rows:
        cs = r.get("combined_score")
        ok = bool(r.get("valid")) and isinstance(cs, (int, float)) and cs > INVALID
        if ok:
            valid += 1
            if best is None or cs > best["combined_score"]:
                best = r
        curve.append(best.get("score") if best else None)
    return {"evals": len(rows), "valid_evals": valid, "best_score": best.get("score") if best else None,
            "best_index": best.get("i") if best else None, "best_file": best.get("file") if best else None,
            "curve": curve, "rows": rows}


def view(exp_name: str, job: dict, ledger: dict | None = None, sched: dict | None = None, with_rows: bool = False) -> dict:
    rid = job["run_id"]
    d, rec = run_dir(exp_name, rid), record_dir(exp_name, rid)
    out = {**job, "state": "queued", "evals": 0, "valid_evals": 0, "best_score": None, "best_index": None,
           "cost_usd": None, "calls": None, "wall_s": None, "started": None, "standing": None, "note": "", "source": None}
    result = P.read_json(d / "result.json")
    src = d
    if result is None and (rec / "result.json").exists() and not (d / "started.json").exists():
        result, src = P.read_json(rec / "result.json"), rec
    started = P.read_json(d / "started.json") if src is d else None
    aside = P.RESULTS / exp_name / "_set_aside" / rid          # an earlier run of this job that no longer counts
    earlier = P.read_json(aside / "result.json")
    if earlier:
        e = evals_summary(P.read_jsonl(aside / "evals.jsonl"), earlier.get("max_evals"))
        out["earlier"] = {"best_score": e["best_score"], "evals": e["evals"], "valid_evals": e["valid_evals"],
                          "cost_usd": earlier.get("llm_cost_usd"), "reason": (earlier.get("record") or {}).get("reason", "")}
        if with_rows:
            out["earlier"]["rows"], out["earlier"]["curve"] = e["rows"], e["curve"]
    if result is None and started is None:
        return out
    out["source"] = "runs" if src is d else "results"
    rows = P.read_jsonl(src / "evals.jsonl")
    s = evals_summary(rows, job.get("max_evals") or (result or {}).get("max_evals"))
    out.update({k: s[k] for k in ("evals", "valid_evals", "best_score", "best_index", "best_file")})
    if with_rows:
        out["rows"], out["curve"] = s["rows"], s["curve"]
    if result is not None:
        # the harness records "error" for a run whose agent exited non-zero, which every adapter does when it ends
        # with evaluations unused; only "completed" is a result
        ok = result.get("status") == "completed"
        out.update({"state": "finished" if ok else "failed", "cost_usd": result.get("llm_cost_usd"),
                    "task_cost_usd": result.get("task_llm_cost_usd"), "calls": result.get("llm_calls"),
                    "wall_s": result.get("wall_s"), "status": result.get("status"), "model": result.get("model"),
                    "max_evals": result.get("max_evals") or job.get("max_evals"),
                    "standing": "final" if ok else None,
                    "note": "" if ok else f"ended as '{result.get('status')}': ./bench run starts it again",
                    "log_tail": (result.get("log_tail") or "")[-1500:] if with_rows else None,
                    "started": started.get("t0") if started else result.get("started")})
        return out
    alive = _alive(started, sched)
    usd, calls = (ledger or {}).get(rid, (Decimal(0), 0))
    counter = 0
    try:
        counter = int((d / ".evals.count").read_text() or 0)
    except (OSError, ValueError):
        pass
    out.update({"state": "running" if alive else "interrupted", "started": started.get("t0"),
                "wall_s": time.time() - started.get("t0", time.time()), "cost_usd": float(usd), "calls": calls,
                "evals": max(out["evals"], min(counter, job.get("max_evals") or counter)), "model": started.get("model"),
                "note": "" if alive else "started but no process is alive: ./bench run starts it again"})
    return out


def views(exp_name: str, jobs: list[dict], with_rows: bool = False) -> list[dict]:
    ledger, sched = ledger_by_run(), scheduler(exp_name)
    return [view(exp_name, j, ledger, sched, with_rows) for j in jobs]


def counts(vs: list[dict]) -> dict:
    c = {k: 0 for k in ("queued", "running", "interrupted", "finished", "failed")}
    for v in vs:
        c[v["state"]] += 1
    return c
