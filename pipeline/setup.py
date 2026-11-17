"""`./bench setup`: the environments. `./bench doctor`: what is ready and what is missing.

Three things are installed, each only if missing:
  1. the harness environment (.venv): the interpreter that runs task evaluators and the two control agents;
  2. the pinned source of each framework (git submodule frameworks/<id>/src);
  3. one environment per framework (frameworks/<id>/.venv), built by agents/<id>/setup.sh from that source.
"""
from __future__ import annotations

import shutil
import subprocess

from . import gateway as G
from . import paths as P
from . import tasks as T
from . import ui


def _run(cmd, **kw) -> bool:
    return subprocess.run(cmd, cwd=P.ROOT, **kw).returncode == 0


def harness(light: bool) -> bool:
    if P.HARNESS_PY.exists():
        ui.ok(f"harness environment: {P.HARNESS_PY}")
        return True
    if P.HARNESS_PY != P.ROOT / ".venv" / "bin" / "python":
        ui.fail(f"ARTASK_PYTHON points to {P.HARNESS_PY}, which does not exist")
        return False
    if not shutil.which("uv"):
        ui.fail("uv is needed to build the environments: https://docs.astral.sh/uv/ (curl -LsSf https://astral.sh/uv/install.sh | sh)")
        return False
    req = "requirements-light.txt" if light else "requirements.txt"
    ui.step(f"building the harness environment .venv from {req}" + ("" if light else " (large: includes torch; --light for the small set)"))
    return _run(["uv", "venv", "-q", "--python", "3.12", ".venv"]) and \
        _run(["uv", "pip", "install", "-q", "--python", ".venv/bin/python", "-r", req])


def framework(agent: str, spec: dict) -> bool:
    name = spec.get("about", {}).get("name", agent)
    script = P.AGENTS / agent / "setup.sh"
    if not script.exists():                 # the controls need nothing beyond the harness environment
        return True
    src = P.FRAMEWORKS / agent / "src"
    if not any(src.glob("*")):
        ui.step(f"{name}: fetching the pinned source")
        if not _run(["git", "submodule", "update", "--init", f"frameworks/{agent}/src"]):
            ui.fail(f"{name}: could not fetch frameworks/{agent}/src")
            return False
    ui.step(f"{name}: building its environment (agents/{agent}/setup.sh)")
    if _run(["bash", str(script)]):
        ui.ok(f"{name} ready")
        return True
    ui.fail(f"{name}: setup failed; run `bash agents/{agent}/setup.sh` to see why")
    return False


def setup(only=None, light=False, harness_only=False) -> int:
    good = harness(light)
    if harness_only:
        return 0 if good else 1
    for agent, spec in P.agents().items():
        if only and agent not in only:
            continue
        good = framework(agent, spec) and good
    print()
    doctor()
    return 0 if good else 1


def doctor() -> int:
    ui.title("Tasks")
    if P.TASKS_ROOT.is_dir():
        catalog = T.load()
        n = {c: sum(1 for t in catalog.values() if t["collection"] == c) for c in P.COLLECTIONS}
        ui.ok(f"{P.TASKS_ROOT}: {n['main']:,} tasks of the main suite and {n['open']:,} instance-level open problems can be run "
              "(tasks whose starting program is not Python are left out)")
    else:
        ui.fail(f"no tasks checkout at {P.TASKS_ROOT}: clone autoresearch-tasks next to this repository, or set ARTASK_ROOT")
    ui.title("Environments")
    (ui.ok if P.HARNESS_PY.exists() else ui.fail)(f"harness interpreter {P.HARNESS_PY}" + ("" if P.HARNESS_PY.exists() else ": ./bench setup"))
    for agent, spec in P.agents().items():
        about = spec.get("about", {})
        ready = P.agent_ready(spec)
        pin = ""
        if about.get("commit"):
            head = subprocess.run(["git", "-C", str(P.FRAMEWORKS / agent / "src"), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip()
            pin = "  source at the pinned commit" if head == about["commit"] else f"  source NOT at the pinned commit {about['commit'][:10]}"
        (ui.ok if ready else ui.warn)(f"{about.get('name', agent):13s} {'ready' if ready else 'not installed: ./bench setup --only ' + agent}{pin}")
    ui.title("Model access")
    (ui.ok if P.key_present() else ui.warn)("provider key found" if P.key_present()
                                             else f"no OPENROUTER_API_KEY (only needed for real runs): put it in {P.ROOT / '.env'}")
    G.status()
    return 0
