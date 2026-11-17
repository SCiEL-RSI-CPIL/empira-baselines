"""The two model servers a run can talk to: the metered gateway (real money) and the offline mock (free).

    ./bench gateway start --budget 10     # may spend up to $10 more than has been spent so far, then refuses
    ./bench gateway status
    ./bench gateway stop

Every model call of every agent goes through the gateway: it forces the one model of bench.toml, counts the money
per run, and answers HTTP 402 once a run's cap or the session's budget is reached.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request

from . import paths as P
from . import ui


def port(mock: bool = False) -> int:
    g = P.settings()["gateway"]
    return int(g["mock_port"] if mock else g["port"])


def url(mock: bool = False) -> str:
    return f"http://127.0.0.1:{port(mock)}"


def usage(mock: bool = False) -> dict | None:
    try:
        with urllib.request.urlopen(url(mock) + "/v1/usage", timeout=3) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return None


def spent() -> float:
    """All money charged so far through this repository's gateway (its ledger)."""
    return sum(float(e.get("charged_usd") or 0) for e in P.read_jsonl(P.GW_STATE / "ledger.jsonl"))


def _launch(cmd: list, state, name: str, mock: bool) -> bool:
    state.mkdir(parents=True, exist_ok=True)
    with open(state / f"{name}.log", "a") as log:
        p = subprocess.Popen(cmd, cwd=P.ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             env=P.harness_env())
    (state / f"{name}.pid").write_text(str(p.pid))
    for _ in range(60):
        if usage(mock):
            return True
        if p.poll() is not None:
            return False
        time.sleep(0.5)
    return False


def start(budget: float | None) -> bool:
    if usage():
        return True
    if not P.HARNESS_PY.exists():
        ui.fail("the harness environment is missing: ./bench setup")
        return False
    if not P.key_present():
        ui.fail(f"no OPENROUTER_API_KEY found. Put it in {P.ROOT / '.env'} as OPENROUTER_API_KEY=... (the file is ignored by git)")
        return False
    if budget is None or budget <= 0:
        ui.fail("say how much this session may spend: --budget <USD>")
        return False
    s = P.settings()
    m, tm = s["model"], s["task_model"]
    so_far = spent()
    cap = round(so_far + budget, 4)
    cmd = [str(P.HARNESS_PY), "-m", "harness.gateway", "--state", str(P.GW_STATE), "--port", str(port()),
           "--model", m["name"], "--campaign-cap", str(cap), "--prompt-price", str(m["prompt_price"]),
           "--completion-price", str(m["completion_price"]), "--max-tokens-cap", str(m["max_tokens"]),
           "--reasoning", json.dumps({"enabled": bool(m["reasoning"])}),
           "--task-models", json.dumps({tm["name"]: [tm["prompt_price"], tm["completion_price"]]}),
           "--env-file", str(P.env_file())]
    ui.step(f"starting the gateway on port {port()}: this session may spend {ui.money(budget)} "
            f"({ui.money(so_far)} spent before, so it stops at {ui.money(cap)})")
    if _launch(cmd, P.GW_STATE, "gateway", False):
        ui.ok(f"gateway running, model {m['name']}")
        return True
    ui.fail(f"the gateway did not start; see {P.GW_STATE / 'gateway.log'}")
    return False


def start_mock() -> bool:
    if usage(mock=True):
        return True
    if not P.HARNESS_PY.exists():
        ui.fail("the harness environment is missing: ./bench setup")
        return False
    cmd = [str(P.HARNESS_PY), "-m", "harness.mock_gateway", "--port", str(port(True))]
    good = _launch(cmd, P.MOCK_STATE, "mock", True)
    (ui.ok if good else ui.fail)(f"mock model server on port {port(True)} (free: every reply is the task's starting program)")
    return good


def _alive(pid: int, needle: str) -> bool:
    try:
        cmd = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
    except OSError:
        return False
    return needle in cmd


def stop(which: str = "both") -> bool:
    stopped = False
    for state, name, needle in ((P.GW_STATE, "gateway", "harness.gateway"), (P.MOCK_STATE, "mock", "harness.mock_gateway")):
        if which not in ("both", name):
            continue
        f = state / f"{name}.pid"
        try:
            pid = int(f.read_text())
        except (OSError, ValueError):
            continue
        if _alive(pid, needle):
            os.kill(pid, signal.SIGTERM)
            ui.ok(f"stopped the {name} server (pid {pid})")
            stopped = True
        f.unlink(missing_ok=True)
    return stopped


def status() -> None:
    u = usage()
    if u:
        used, cap = float(u["total_charged_usd"]), float(u["campaign_cap_usd"])
        ui.ok(f"gateway running on port {port()}: {ui.money(used)} spent, stops at {ui.money(cap)} "
              f"({ui.money(cap - used)} left), model {u.get('model')}")
    else:
        ui.note(f"gateway not running. Spent so far through it: {ui.money(spent())}. Start: ./bench gateway start --budget <USD>")
    if usage(mock=True):
        ui.ok(f"mock model server running on port {port(True)}")


def headroom() -> float | None:
    u = usage()
    return None if not u else float(u["campaign_cap_usd"]) - float(u["total_charged_usd"])
