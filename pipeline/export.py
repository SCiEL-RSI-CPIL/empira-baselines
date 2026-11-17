"""`./bench export <experiment>`: copy the compact record of finished runs from runs/ (local, large) to results/ (versioned).

Per run: result.json, evals.jsonl (every evaluation), best.py, and improvements/ (each program that raised the best
so far, so the page can show how the solution developed). Raw candidates, framework logs and model transcripts stay
in runs/. A record is "final" (results/<experiment>/<run_id>/) or "set_aside" with the reason
(results/<experiment>/_set_aside/<run_id>/): kept as history, not counted, and the run is started again by `./bench run`.
"""
from __future__ import annotations

import csv
import json
import shutil

from . import paths as P
from . import state as S
from . import ui

COLUMNS = ["run_id", "agent", "task", "seed", "standing", "status", "evals", "max_evals", "valid_evals", "best_score",
           "llm_cost_usd", "task_llm_cost_usd", "wall_s", "model", "note"]


def improvements(rows: list[dict]) -> list[dict]:
    out, best = [], None
    for r in rows:
        cs = r.get("combined_score")
        if r.get("valid") and isinstance(cs, (int, float)) and cs > S.INVALID and (best is None or cs > best):
            best = cs
            out.append(r)
    return out


def write_record(dest, result: dict, rows: list[dict], candidates_dir, standing="final", reason=""):
    dest.mkdir(parents=True, exist_ok=True)
    summary = S.evals_summary(rows, result.get("max_evals"))
    result = {k: v for k, v in result.items() if k != "curve"}
    result["log_tail"] = P.scrub((result.get("log_tail") or "")[-1500:])
    result["record"] = {"standing": standing, "reason": reason}
    (dest / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    with open(dest / "evals.jsonl", "w") as f:
        for r in summary["rows"]:
            f.write(json.dumps(r) + "\n")
    imp = dest / "improvements"
    if imp.exists():
        shutil.rmtree(imp)
    kept = 0
    if candidates_dir is not None and candidates_dir.is_dir():
        imp.mkdir()
        for r in improvements(summary["rows"]):
            src = candidates_dir / str(r.get("file"))
            if src.exists():
                shutil.copyfile(src, imp / src.name)
                kept += 1
        best = candidates_dir / str(summary["best_file"])
        if summary["best_file"] and best.exists():
            shutil.copyfile(best, dest / "best.py")
    return kept


def write_index(exp_name: str):
    rows = []
    base = P.RESULTS / exp_name
    for f in sorted(base.glob("*/result.json")) + sorted(base.glob("_set_aside/*/result.json")):
        r = P.read_json(f) or {}
        rec = r.get("record") or {}
        rows.append({**{c: r.get(c) for c in COLUMNS}, "standing": rec.get("standing", "final"), "note": rec.get("reason", "")})
    with open(P.RESULTS / exp_name / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def export(exp_name: str, quiet: bool = False) -> int:
    src = P.RUNS / exp_name
    if exp_name.endswith("-mock") and not quiet:
        ui.note("a mock experiment: its record is written, but results/*-mock/ is ignored by git (plumbing checks are not results)")
    if not src.is_dir():
        if not quiet:
            ui.fail(f"no runs of '{exp_name}' on this machine ({src})")
        return 0
    n = 0
    for d in sorted(p for p in src.iterdir() if p.is_dir() and not p.name.startswith("_")):
        result = P.read_json(d / "result.json")
        if not result or result.get("status") != "completed":
            continue                      # a failed run is not a result; it is started again
        started = P.read_json(d / "started.json") or {}
        result.setdefault("started", started.get("t0"))
        result.setdefault("host", started.get("host"))
        write_record(P.RESULTS / exp_name / d.name, result, P.read_jsonl(d / "evals.jsonl"), d / "candidates")
        n += 1
    meta = P.read_json(src / "_experiment.json")
    if meta:
        (P.RESULTS / exp_name).mkdir(parents=True, exist_ok=True)
        (P.RESULTS / exp_name / "experiment.json").write_text(json.dumps(meta, indent=1) + "\n")
    total = write_index(exp_name) if (P.RESULTS / exp_name).is_dir() else 0
    if not quiet:
        ui.ok(f"{n} finished run(s) of '{exp_name}' written to results/{exp_name}/ ({total} records in its index.csv)")
    return n


def set_aside(exp_name: str, rid: str, reason: str) -> bool:
    """Mark a recorded run as not counted, keep it as history, and free its slot so that `./bench run` redoes it."""
    rec = P.RESULTS / exp_name / rid
    result = P.read_json(rec / "result.json")
    live = P.RUNS / exp_name / rid
    if result is None and (live / "result.json").exists():
        export(exp_name, quiet=True)
        result = P.read_json(rec / "result.json")
    if result is None:
        ui.fail(f"no record of {rid} in results/{exp_name}/ or runs/{exp_name}/")
        return False
    result["record"] = {"standing": "set_aside", "reason": reason}
    (rec / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    aside = P.RESULTS / exp_name / "_set_aside"
    aside.mkdir(exist_ok=True)
    if (aside / rid).exists():
        shutil.rmtree(aside / rid)
    rec.rename(aside / rid)
    if live.is_dir():                      # the raw run leaves the plan's slot too
        aside = P.RUNS / exp_name / "_set_aside"
        aside.mkdir(exist_ok=True)
        live.rename(aside / f"{rid}.{len(list(aside.glob(rid + '*')))}")
    write_index(exp_name)
    ui.ok(f"{rid} set aside: {reason}")
    return True
