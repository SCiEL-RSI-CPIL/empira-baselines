"""The task library as the pipeline sees it: one small record per task of both collections."""
from __future__ import annotations

import json
import subprocess

from . import paths as P

CACHE = P.RUNS / "_cache" / "tasks.json"


def _checkout_id() -> str:
    """The commit of the tasks checkout, so the cache is rebuilt when the library changes."""
    try:
        return subprocess.run(["git", "-C", str(P.TASKS_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _number(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def record(collection: str, folder) -> dict | None:
    p = P.read_json(folder / "problem.json")
    if not p or not (folder / "evaluator.py").exists() or not (folder / "initial_program.py").exists():
        return None
    labels = p.get("labels") or {}
    params = p.get("parameters") if isinstance(p.get("parameters"), dict) else {}
    requires = p.get("requires") or []
    return {
        "id": folder.name, "name": p.get("name") or folder.name, "collection": collection,
        "family": p.get("family", ""), "direction": p.get("direction", "maximize"),
        "area": labels.get("area", ""), "contribution": labels.get("scientific_contribution", ""),
        "important": bool(labels.get("important_to_science")),
        # a language task's evaluator calls a model: every evaluation costs money
        "kind": "language" if "model_api" in (labels.get("resources") or []) else "program",
        # what a fresh checkout does not give: data files, another repository, a key
        "needs": [r for r in requires if not r.startswith("py:")],
        # the best published value, where the task records one (never shown to an agent; shown on the results page)
        "reference": _number(params.get("published")) if _number(params.get("published")) is not None
        else _number(params.get("best_known")),
        "timeout": int(p.get("timeout") or 120),
        "description": (p.get("description") or "")[:1200], "contract": (p.get("contract") or "")[:600],
    }


def load(refresh: bool = False) -> dict:
    """id -> record for every task of both collections (cached under runs/_cache)."""
    head = _checkout_id()
    cached = P.read_json(CACHE)
    if cached and not refresh and cached.get("checkout") == head and cached.get("root") == str(P.TASKS_ROOT):
        return cached["tasks"]
    tasks = {}
    for name, root in P.COLLECTIONS.items():
        if not root.is_dir():
            continue
        for folder in sorted(root.iterdir()):
            if folder.name.startswith("_") or not folder.is_dir() or folder.name in tasks:
                continue
            r = record(name, folder)
            if r:
                tasks[folder.name] = r
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"checkout": head, "root": str(P.TASKS_ROOT), "tasks": tasks}))
    return tasks


def task_set(name: str) -> list[str]:
    """Task ids of experiments/tasks/<name>.txt (one id per line, # comments)."""
    f = P.EXPERIMENTS / "tasks" / f"{name}.txt"
    if not f.exists():
        raise SystemExit(f"no task set '{name}' (looked for {f})")
    return [ln.split("#")[0].strip() for ln in f.read_text().splitlines() if ln.split("#")[0].strip()]


def select(tasks: dict, *, ids=None, set_name=None, search=None, area=None, collection=None, kind=None,
           contribution=None, ready_only=False, limit=None) -> list[str]:
    out = list(ids or [])
    if set_name:
        out += task_set(set_name)
    filtered = any(v for v in (search, area, collection, kind, contribution)) or ready_only
    if filtered:
        pool = out or list(tasks)
        out = []
        for tid in pool:
            t = tasks.get(tid)
            if not t:
                continue
            if search and search.lower() not in (tid + " " + t["name"] + " " + t["family"]).lower():
                continue
            if area and t["area"] != area:
                continue
            if collection and t["collection"] != collection:
                continue
            if kind and t["kind"] != kind:
                continue
            if contribution and t["contribution"] != contribution:
                continue
            if ready_only and t["needs"]:
                continue
            out.append(tid)
    out = list(dict.fromkeys(out))
    return out[:limit] if limit else out
