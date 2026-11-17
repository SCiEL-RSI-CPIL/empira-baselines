"""Where things are, and the few settings shared by every command (bench.toml)."""
from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENTS = ROOT / "agents"
FRAMEWORKS = ROOT / "frameworks"
EXPERIMENTS = ROOT / "experiments"
RUNS = ROOT / "runs"                    # raw state of experiments on this machine (not versioned)
RESULTS = ROOT / "results"              # compact record of finished runs (versioned)
SITE = ROOT / "site"                    # the results page; site/data is what it reads
GW_STATE = RUNS / "_gateway"            # ledger, per-run caps, request logs
MOCK_STATE = RUNS / "_mock"

# the task library: a checkout of autoresearch-tasks next to this repository, or $ARTASK_ROOT
TASKS_ROOT = Path(os.environ.get("ARTASK_ROOT", str(ROOT.parent / "autoresearch-tasks")))
COLLECTIONS = {"main": TASKS_ROOT / "suite", "open": TASKS_ROOT / "new-open-problems" / "suite"}
# the interpreter that runs task evaluators and the two control agents
HARNESS_PY = Path(os.environ.get("ARTASK_PYTHON", str(ROOT / ".venv" / "bin" / "python")))
THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}


def settings() -> dict:
    return tomllib.loads((ROOT / "bench.toml").read_text())


def env_file() -> Path:
    """The file that holds OPENROUTER_API_KEY: $BENCH_ENV_FILE, .env here, or .env one level up."""
    if os.environ.get("BENCH_ENV_FILE"):
        return Path(os.environ["BENCH_ENV_FILE"])
    here = ROOT / ".env"
    return here if here.exists() else ROOT.parent / ".env"


def key_present() -> bool:
    """Whether a provider key can be found. The key itself is never returned or printed by this module."""
    if os.environ.get("OPENROUTER_API_KEY"):
        return True
    f = env_file()
    return f.exists() and any(line.startswith("OPENROUTER_API_KEY=") and len(line) > 25 for line in f.read_text().splitlines())


def scrub(text: str) -> str:
    """Text for the versioned record or the page: machine paths shortened, so no home directory is published."""
    for path, short in ((str(ROOT), "."), (str(TASKS_ROOT), "<tasks>"), (str(ROOT.parent), ".."), (str(Path.home()), "~")):
        text = text.replace(path, short)
    return text


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return rows


def agents() -> dict:
    """id -> declaration (agents/<id>/agent.json), in the order given by about.order."""
    out = {}
    for f in sorted(AGENTS.glob("*/agent.json")):
        out.update(read_json(f, {}) or {})
    return dict(sorted(out.items(), key=lambda kv: (kv[1].get("about", {}).get("order", 99), kv[0])))


def agent_ready(spec: dict) -> bool:
    py = spec["python"] if os.path.isabs(spec["python"]) else str(ROOT / spec["python"])
    if spec["python"] == ".venv/bin/python":          # the controls run in the harness interpreter, wherever it is
        py = str(HARNESS_PY)
    return Path(py).exists() and (ROOT / spec["entry"]).exists()


def harness_env() -> dict:
    env = dict(os.environ)
    env.update(THREADS)
    env["ARTASK_ROOT"] = str(TASKS_ROOT)
    env["ARTASK_PYTHON"] = str(HARNESS_PY)
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env
