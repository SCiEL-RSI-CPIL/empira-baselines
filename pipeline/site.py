"""`./bench site`: write the data the results page reads (site/data/), from runs/ and results/.

    site/index.html              the page (static; open it through any web server, or `./bench serve`)
    site/data/index.json         experiments, agents, tasks and one card per run
    site/data/runs/<run>.json    every evaluation of one run
    site/data/code/<sha>.py      programs: the best of each run and every improvement (all of them with --all-code)

The scheduler rebuilds this once a minute while an experiment runs, and the page reloads it, so the page is live.
`./bench site --single out.html` writes one self-contained file (page and data) that can be sent to someone.
"""
from __future__ import annotations

import json
import shutil
import time

from . import experiment as E
from . import export as X
from . import paths as P
from . import state as S
from . import tasks as T
from . import ui

DATA = P.SITE / "data"


def experiments(with_mock: bool) -> dict:
    """name -> metadata (jobs included) of every experiment that is defined, was run here, or has a record."""
    out = {}
    for name in E.names():
        exp = E.load(name)
        jobs, left_out = E.plan(exp)
        out[name] = {"name": name, "title": exp.title, "description": exp.description, "mock": False, "evals": exp.evals,
                     "language_evals": exp.language_evals, "jobs": jobs, "left_out": [list(x) for x in left_out]}
    for f in list(P.RESULTS.glob("*/experiment.json")) + list(P.RUNS.glob("*/_experiment.json")):
        meta = P.read_json(f)
        if meta and meta.get("jobs"):
            known = out.get(meta["name"], {})
            jobs = {j["run_id"]: j for j in known.get("jobs", [])}
            jobs.update({j["run_id"]: j for j in meta["jobs"]})        # what was actually launched wins
            out[meta["name"]] = {**known, **{k: meta[k] for k in ("name", "title", "description", "mock", "evals", "language_evals")
                                             if k in meta}, "jobs": list(jobs.values()),
                                 "left_out": meta.get("left_out", known.get("left_out", []))}
    return {k: v for k, v in out.items() if with_mock or not v.get("mock")}


def spark(curve: list) -> list:
    """The best-so-far curve as its change points [[evaluation, value], ...]."""
    pts, last = [], object()
    for i, v in enumerate(curve):
        if v is not None and v != last:
            pts.append([i, v])
            last = v
    return pts


def _gain(best, seed, top, direction):
    if best is None or seed is None or top is None:
        return None
    sign = -1 if direction == "minimize" else 1
    span = sign * (top - seed)
    if span <= 0:
        return 0.0
    return max(0.0, min(1.0, sign * (best - seed) / span))


def _code_sources(exp_name: str, rid: str, rows: list, all_code: bool, aside: bool = False) -> dict:
    """sha12 -> path of the program text, for the evaluations whose code the page can show."""
    live = P.RUNS / exp_name / rid / "candidates"
    rec = (P.RESULTS / exp_name / "_set_aside" / rid) if aside else (P.RESULTS / exp_name / rid)
    wanted = rows if all_code else X.improvements(rows) + rows[:1]
    out = {}
    for r in wanted:
        name, sha = str(r.get("file") or ""), str(r.get("sha256") or "")[:12]
        if not sha:
            continue
        for path in ((live / name) if not aside else None, rec / "improvements" / name):
            if path is not None and path.exists():
                out[sha] = path
                break
    return out


def build(with_mock: bool = False, all_code: bool = False, quiet: bool = False, single=None, fragment: bool = False) -> dict:
    catalog = T.load()
    seeds = P.read_json(P.RESULTS / "seed_scores.json", {}) or {}
    declared = P.agents()
    exps = experiments(with_mock)
    tmp = P.SITE / "data.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "runs").mkdir(parents=True)
    (tmp / "code").mkdir()

    cards, used_tasks, exp_out = [], set(), []
    ledger = S.ledger_by_run()
    for name, meta in sorted(exps.items()):
        sched = S.scheduler(name)
        vs = [S.view(name, j, ledger, sched, with_rows=True) for j in meta["jobs"]]
        # the best value any counted run reached on each task: the yardstick for "gain"
        top = {}
        for v in vs:
            if v["state"] == "finished" and v["best_score"] is not None:
                sign = -1 if catalog.get(v["task"], {}).get("direction") == "minimize" else 1
                if v["task"] not in top or sign * v["best_score"] > sign * top[v["task"]]:
                    top[v["task"]] = v["best_score"]
        spent = 0.0
        for v in vs:
            t = catalog.get(v["task"], {})
            used_tasks.add(v["task"])
            seed = (seeds.get(v["task"]) or {}).get("score")
            rows, earlier = v.pop("rows", []), v.get("earlier")
            code = _code_sources(name, v["run_id"], rows, all_code)
            detail = {"run_id": v["run_id"], "log_tail": P.scrub(v.pop("log_tail", None) or "") or None, "rows": [
                {"i": r["i"], "ok": bool(r.get("valid")) and isinstance(r.get("combined_score"), (int, float)) and r["combined_score"] > S.INVALID,
                 "v": r.get("score"), "src": r.get("source") or "", "sec": r.get("eval_seconds"),
                 "err": P.scrub((r.get("error") or "")[:300]), "sha": str(r.get("sha256") or "")[:12],
                 "code": str(r.get("sha256") or "")[:12] in code} for r in rows]}
            if earlier:
                erows = earlier.pop("rows", [])
                ecode = _code_sources(name, v["run_id"], erows, False, aside=True)
                code.update(ecode)
                detail["earlier"] = {**earlier, "rows": [
                    {"i": r["i"], "ok": bool(r.get("valid")), "v": r.get("score"), "src": r.get("source") or "",
                     "err": P.scrub((r.get("error") or "")[:300]), "sha": str(r.get("sha256") or "")[:12],
                     "code": str(r.get("sha256") or "")[:12] in ecode} for r in erows]}
                earlier["spark"] = spark(earlier.pop("curve", []))
            for sha, path in code.items():
                if not (tmp / "code" / f"{sha}.py").exists():
                    shutil.copyfile(path, tmp / "code" / f"{sha}.py")
            (tmp / "runs" / f"{v['run_id']}.json").write_text(json.dumps(detail))
            cost = (v.get("cost_usd") or 0) + (v.get("task_cost_usd") or 0)
            spent += cost if v["state"] in ("finished", "failed", "running", "interrupted") else 0
            cards.append({
                "run_id": v["run_id"], "experiment": name, "agent": v["agent"], "task": v["task"], "seed": v["seed"],
                "state": v["state"], "note": v.get("note") or "", "evals": v["evals"], "max_evals": v.get("max_evals"),
                "valid_evals": v["valid_evals"], "best": v["best_score"], "best_index": v["best_index"],
                "cost": round(cost, 4) if v["cost_usd"] is not None else None, "calls": v.get("calls"),
                "wall_s": round(v["wall_s"], 1) if v.get("wall_s") is not None else None, "started": v.get("started"),
                "spark": spark(v.pop("curve", [])), "earlier": earlier,
                "gain": _gain(v["best_score"], seed, top.get(v["task"]), t.get("direction")) if v["state"] == "finished" else None,
            })
        exp_out.append({**{k: meta.get(k) for k in ("name", "title", "description", "mock", "evals", "language_evals")},
                        "left_out": meta.get("left_out", []), "counts": S.counts(vs), "spent": round(spent, 4),
                        "scheduler": {"host": sched.get("host"), "done": sched.get("done"), "total": sched.get("total"),
                                      "parallel": sched.get("parallel")} if sched else None})

    s = P.settings()
    index = {
        "generated_at": time.time(), "model": s["model"]["name"], "task_model": s["task_model"]["name"],
        "eval_timeout_s": s["evaluation"]["timeout_s"],
        "agents": [{"id": a, **spec.get("about", {}), "installed": P.agent_ready(spec)} for a, spec in declared.items()],
        "experiments": exp_out,
        "tasks": {t: {**{k: catalog[t][k] for k in ("name", "collection", "family", "direction", "area", "contribution",
                                                    "important", "kind", "reference", "description", "contract")},
                      "seed": (seeds.get(t) or {}).get("score")} for t in sorted(used_tasks) if t in catalog},
        "runs": cards,
    }
    (tmp / "index.json").write_text(json.dumps(index))
    if DATA.exists():                      # swap in one step so a page that is loading never sees half a folder
        old = P.SITE / "data.old"
        if old.exists():
            shutil.rmtree(old)
        DATA.rename(old)
        tmp.rename(DATA)
        shutil.rmtree(old)
    else:
        tmp.rename(DATA)
    if single:
        _single(index, single, fragment)
    if not quiet:
        n = sum(1 for _ in (DATA / "code").iterdir())
        ui.ok(f"page data written to {DATA.relative_to(P.ROOT)}: {len(exp_out)} experiment(s), {len(cards)} run(s), {n} program(s)")
        if single:
            ui.ok(f"self-contained page written to {single}")
        else:
            ui.note("look at it: ./bench serve   (then open the printed address; over ssh, forward the port first)")
    return index


def _single(index: dict, dest, fragment: bool = False) -> None:
    """One HTML file with the data inside, for sending or attaching: no server and no other file needed.

    With `fragment`, only the page content is written (title, styles, markup, script; no <html>, <head> or <body>
    tags), for hosts that wrap a page in their own document."""
    runs = {f.stem: json.loads(f.read_text()) for f in sorted((DATA / "runs").glob("*.json"))}
    code = {f.stem: f.read_text() for f in sorted((DATA / "code").glob("*.py"))}
    blob = json.dumps({"index": index, "runs": runs, "code": code}).replace("</", "<\\/")
    page = (P.SITE / "index.html").read_text()
    marker = "<!--EMBEDDED-DATA-->"
    assert marker in page, "site/index.html lost its data marker"
    from pathlib import Path
    page = page.replace(marker, f'<script id="embedded" type="application/json">{blob}</script>')
    if fragment:
        page = page.split("<!--PAGE-->", 1)[1].split("<!--/PAGE-->", 1)[0].replace("</head>\n<body>\n", "", 1)
        assert "<body" not in page and "</head>" not in page, "the page wrapper was not removed"
    Path(dest).write_text(page)
