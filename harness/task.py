"""autoresearch-tasks tasks as a uniform optimisation target.

A ``Task`` exposes the seed program, its EVOLVE-BLOCK, the task description and
an ``evaluate`` call that runs the suite's own ``evaluator.py`` in a separate
interpreter (cwd = the task directory, PYTHONPATH = suite/_lib).

A ``RunEvaluator`` wraps a task for one experiment run: every evaluation is
appended to ``<run_dir>/evals.jsonl`` (the ground truth used for scoring every
framework the same way) and the run's evaluation budget is enforced there.
Frameworks receive either this Python object or a generated ``evaluator.py``
facade (``write_facade``) that routes through the same log.
"""
from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
# autoresearch-tasks checkout (default: next to this repository) and the interpreter that runs its evaluators
TASKS_ROOT = Path(os.environ.get("ARTASK_ROOT", str(_REPO.parent / "autoresearch-tasks")))
TASK_PYTHON = os.environ.get("ARTASK_PYTHON", str(_REPO / ".venv" / "bin" / "python"))
# The task collections of that checkout, searched in this order: the main suite, then the instance-level open
# problems (`new-open-problems/`). A task id is looked up in both, so every task of the repository can be run.
COLLECTIONS = {"main": TASKS_ROOT / "suite", "open": TASKS_ROOT / "new-open-problems" / "suite"}


def find_task(task_id: str):
    """(collection name, task directory) of a task id, or FileNotFoundError."""
    for name, root in COLLECTIONS.items():
        if (root / task_id / "evaluator.py").exists():
            return name, root / task_id
    raise FileNotFoundError(f"unknown task {task_id}: not under {', '.join(str(r) for r in COLLECTIONS.values())}")
START, END = "# EVOLVE-BLOCK-START", "# EVOLVE-BLOCK-END"
INVALID = -sys.float_info.max


class Task:
    def __init__(self, task_id: str):
        self.id = task_id
        self.collection, self.dir = find_task(task_id)
        self.problem = json.loads((self.dir / "problem.json").read_text())
        self.seed_program = (self.dir / "initial_program.py").read_text()
        self.direction = self.problem.get("direction", "maximize")
        self.timeout = int(self.problem.get("timeout") or 120)

    @property
    def is_model_driven(self) -> bool:
        return "model_api" in (self.problem.get("labels", {}).get("resources") or [])

    # ----------------------------------------------------------- program text
    @property
    def name(self):
        return self.problem.get("name", self.id)

    @property
    def description(self) -> str:
        """Problem statement given to every framework (same text for all)."""
        sysmsg = ""
        cfg = self.dir / "config.yaml"
        if cfg.exists():
            m = re.search(r"system_message:\s*\|\n((?:    .*\n|\s*\n)+)", cfg.read_text())
            if m:
                sysmsg = "\n".join(l[4:] for l in m.group(1).splitlines()).strip()
        if not sysmsg:
            sysmsg = f"{self.name}\n\n{self.problem.get('description', '')}"
        goal = "maximize" if self.direction == "maximize" else "minimize"
        return (f"{sysmsg}\n\nThe evaluator reports `score` (to {goal}) and `combined_score` "
                f"(always higher-is-better; invalid programs get a large negative value).")

    @property
    def block(self) -> str:
        return split_block(self.seed_program)[1]

    def program_with_block(self, block: str) -> str:
        pre, _, post = split_block(self.seed_program)
        return f"{pre}{START}\n{block.strip(chr(10))}\n{END}{post}"

    def merge_block(self, new_code: str) -> str:
        """Use ``new_code`` as the EVOLVE-BLOCK, keeping seed-block definitions it omits.

        Heuristic-design frameworks often return only the evolved function; any
        imports/helpers the seed block defined and the new code does not define
        are kept (placed first) so the candidate stays complete.
        """
        if "```" in new_code:  # strip markdown fences only from text that is not already code
            try:  # (a docstring or comment may legitimately contain three backticks)
                ast.parse(new_code)
            except SyntaxError:
                new_code = strip_fences(new_code)
        lines = new_code.splitlines()
        if any(l.startswith(START) for l in lines) and any(l.startswith(END) for l in lines):
            new_code = split_block(new_code)[1]
        elif START in new_code or END in new_code:
            # Markers echoed inside a function body (the task text mentions them): drop those lines.
            new_code = "\n".join(l for l in lines if l.strip() not in (START, END))
        if new_code.strip() == self.block.strip():
            return self.seed_program
        try:
            new_tree = ast.parse(new_code)
            old_tree = ast.parse(self.block)
        except SyntaxError:
            return self.program_with_block(new_code)
        defined = _top_names(new_tree)
        new_imports = {ast.unparse(n) for n in new_tree.body if isinstance(n, (ast.Import, ast.ImportFrom))}
        future, keep = [], []
        lines = self.block.splitlines()
        for node in old_tree.body:
            text = "\n".join(lines[node.lineno - 1: node.end_lineno])
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                future.append(text)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                if ast.unparse(node) not in new_imports:
                    keep.append(text)
            elif (names := _node_names(node)) and not names & defined:
                keep.append(text)
        # __future__ imports must stay the first statements of the module.
        new_lines = new_code.splitlines()
        new_future = [n for n in new_tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        for n in new_future:
            t = "\n".join(new_lines[n.lineno - 1: n.end_lineno])
            if t not in future:
                future.append(t)
        drop = {i for n in new_future for i in range(n.lineno - 1, n.end_lineno)}
        body = "\n".join(l for i, l in enumerate(new_lines) if i not in drop)
        merged = "\n".join(future + keep + ([""] if keep or future else []) + [body])
        return self.program_with_block(merged)

    # -------------------------------------------------------------- evaluate
    def evaluate_file(self, program_path: str | Path, timeout: int | None = None, run_id: str | None = None) -> dict:
        shim = Path(__file__).resolve().parent / "evalshim"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "ANTHROPIC_", "LITELLM_"))}
        # the evaluator's own library folder first, then the main suite's (instance-level tasks import both)
        libs = dict.fromkeys([str(shim), str(self.dir.parent / "_lib"), str(TASKS_ROOT / "suite" / "_lib")])
        env["PYTHONPATH"] = ":".join(libs)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(k, "1")  # one thread per process: see harness/runner.py
        gw = os.environ.get("AR_GATEWAY", "http://127.0.0.1:8790")
        # Model-driven tasks call OpenRouter from inside the evaluator; the shim
        # sends those calls through the metered gateway under "<run>__task".
        env["ARTASK_GATEWAY_URL"] = f"{gw}/run/{run_id or 'seedcheck'}__task/v1/chat/completions"
        env["OPENROUTER_API_KEY"] = os.environ.get("GATEWAY_LOCAL_KEY", "sk-local-autoresearch")
        env.setdefault("ARTASK_LLM_MODEL", "google/gemini-2.5-flash-lite")
        env.setdefault("ARTASK_LLM_SAMPLES", "20")
        env.setdefault("ARTASK_LLM_BUDGET_USD", "0.10")  # per evaluation (20 items): ~20 task-model calls per item
        t = time.time()
        # Harness-wide cap on one evaluation (candidates can otherwise search for
        # minutes); identical for every workflow. Model-driven tasks keep their own.
        cap = float(os.environ.get("AR_EVAL_TIMEOUT", "120"))
        limit = timeout or (self.timeout if self.is_model_driven else min(self.timeout, cap))
        try:
            p = subprocess.run([TASK_PYTHON, "evaluator.py", str(Path(program_path).resolve())],
                               cwd=self.dir, env=env, capture_output=True, text=True,
                               timeout=limit + 15)
            out = p.stdout.strip().splitlines()
            res = None
            for line in reversed(out):
                try:
                    res = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
            if not isinstance(res, dict):
                res = {"combined_score": INVALID, "score": None, "valid": False,
                       "error": ("no JSON result; stderr: " + p.stderr[-1500:]).strip()}
        except subprocess.TimeoutExpired:
            res = {"combined_score": INVALID, "score": None, "valid": False, "error": "evaluation timeout"}
        res["eval_seconds"] = round(time.time() - t, 3)
        cs = res.get("combined_score")
        if not isinstance(cs, (int, float)) or not math.isfinite(cs):
            res["combined_score"] = INVALID
        if res.get("valid") is None and res["combined_score"] > INVALID / 2 and res.get("score") is not None:
            res["valid"] = True
        return res


class RunEvaluator:
    """Budgeted, logged evaluation of candidates for one run of one framework."""

    def __init__(self, task: Task | str, run_dir: str | Path, max_evals: int | None = None):
        self.task = Task(task) if isinstance(task, str) else task
        self.run_dir = Path(run_dir).resolve()
        (self.run_dir / "candidates").mkdir(parents=True, exist_ok=True)
        self.log = self.run_dir / "evals.jsonl"
        self.max_evals = max_evals

    def _lock(self, name):
        # runs/ lives on NFS, where flock can stall for tens of seconds under parallel
        # evaluations; every process of a run is on this host, so lock in local tmpfs.
        # (macOS has no /dev/shm: fall back to the local temp directory.)
        key = hashlib.sha1(str(self.run_dir).encode()).hexdigest()[:20]
        base = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        return open(os.path.join(base, f"ar-{key}.{name}.lock"), "a+")

    def _next_index(self):
        lock = self._lock("count")
        fcntl.flock(lock, fcntl.LOCK_EX)
        counter = self.run_dir / ".evals.count"
        n = int(counter.read_text()) if counter.exists() else 0
        counter.write_text(str(n + 1))
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        return n

    def evaluate_program(self, program: str, source: str = "") -> dict:
        idx = self._next_index()
        if self.max_evals is not None and idx >= self.max_evals:
            return {"combined_score": INVALID, "score": None, "valid": False,
                    "error": "evaluation budget exhausted", "budget_exhausted": True}
        digest = hashlib.sha256(program.encode()).hexdigest()
        path = self.run_dir / "candidates" / f"{idx:05d}_{digest[:12]}.py"
        path.write_text(program)
        res = self.task.evaluate_file(path, run_id=self.run_dir.name)
        rec = {"i": idx, "t": time.time(), "sha256": digest, "file": path.name,
               "combined_score": res.get("combined_score"), "score": res.get("score"),
               "valid": res.get("valid"), "error": (res.get("error") or "")[:500],
               "eval_seconds": res.get("eval_seconds"), "source": source}
        with self._lock("log") as lk, open(self.log, "a") as f:
            fcntl.flock(lk, fcntl.LOCK_EX)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            fcntl.flock(lk, fcntl.LOCK_UN)
        # Frameworks see the evaluator's metrics but never the task's reference values (published records,
        # best-known solutions, baselines, targets): docs/RULES.md, rule 5. Added 2026-11-02 after the
        # harness audit found them in reconstructions' prompts (e.g. reference=60, best_known_cycles).
        return hide_reference_values(res)

    def evaluate_block(self, block_code: str, source: str = "") -> dict:
        return self.evaluate_program(self.task.merge_block(block_code), source)

    def evaluate_path(self, program_path: str | Path, source: str = "") -> dict:
        return self.evaluate_program(Path(program_path).read_text(), source)

    def write_facade(self, dest_dir: str | Path, filename: str = "evaluator.py") -> Path:
        """An OpenEvolve-style ``evaluate(program_path)`` module bound to this run."""
        dest = Path(dest_dir) / filename
        root = Path(__file__).resolve().parent.parent
        dest.write_text(FACADE.format(root=str(root), task=self.task.id, run_dir=str(self.run_dir),
                                      max_evals=repr(self.max_evals)))
        return dest


FACADE = '''"""Evaluator facade generated by the harness (logs + budget)."""
import json, sys
sys.path.insert(0, {root!r})
from harness.task import RunEvaluator

_RUN = RunEvaluator({task!r}, {run_dir!r}, max_evals={max_evals})


def evaluate(program_path, *args, **kwargs):
    res = _RUN.evaluate_path(program_path, source="facade")
    out = {{"combined_score": float(res.get("combined_score")),
           "score": res.get("score") if isinstance(res.get("score"), (int, float)) else 0.0,
           "valid": 1.0 if res.get("valid") else 0.0}}
    if res.get("error"):
        out["error"] = str(res["error"])[:1000]
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1])))
'''


# ------------------------------------------------------------------ helpers
# Result keys that carry a task's reference values: best-known or published results, and proven bounds on the optimum
# ("lower_bound", "trivial_lower_bound", "upper_bound"). A framework never sees them; evals.jsonl keeps the logged fields.
REFERENCE_MARKERS = ("published", "reference", "best_known", "baseline", "target", "sota", "lower_bound", "upper_bound")


def hide_reference_values(obj):
    """Copy of an evaluator result without keys that carry the task's reference values (at any depth)."""
    if isinstance(obj, dict):
        return {k: hide_reference_values(v) for k, v in obj.items()
                if not any(m in str(k).lower() for m in REFERENCE_MARKERS)}
    if isinstance(obj, list):
        return [hide_reference_values(v) for v in obj]
    return obj


def split_block(program: str):
    i, j = program.find(START), program.find(END)
    if i < 0 or j < 0:
        return "", program, ""
    pre = program[:i]
    body = program[i + len(START):j].strip("\n")
    post = program[j + len(END):]
    return pre, body, post


def strip_fences(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return max(m, key=len)
    return text


def _node_names(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {t.id for t in node.targets if isinstance(t, ast.Name)}
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return {node.target.id}
    return set()


def _top_names(tree):
    names = set()
    for node in tree.body:
        names |= _node_names(node)
    return names


def summarize(run_dir: str | Path, task: Task | None = None, max_evals: int | None = None) -> dict:
    """Best valid score within the first ``max_evals`` logged evaluations."""
    run_dir = Path(run_dir)
    rows = []
    if (run_dir / "evals.jsonl").exists():
        for line in (run_dir / "evals.jsonl").read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    rows.sort(key=lambda r: r["i"])
    if max_evals is not None:
        rows = rows[:max_evals]
    valid = [r for r in rows if r.get("valid") and r.get("combined_score", INVALID) > INVALID / 2]
    best = max(valid, key=lambda r: r["combined_score"]) if valid else None
    curve, cur = [], None
    valid_ids = {r["i"] for r in valid}
    for r in rows:
        if r["i"] in valid_ids and (cur is None or r["combined_score"] > cur):
            cur = r["combined_score"]
        curve.append(cur)
    return {"evals": len(rows), "valid_evals": len(valid),
            "best_combined_score": best["combined_score"] if best else None,
            "best_score": best["score"] if best else None, "best_file": best["file"] if best else None,
            "best_index": best["i"] if best else None, "curve": curve}
