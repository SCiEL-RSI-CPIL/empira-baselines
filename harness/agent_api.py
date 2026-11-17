"""Shared scaffolding for agents written directly against the harness (the two controls).

An implementation module defines ``run(ctx: AgentContext) -> None`` and ends
with ``if __name__ == "__main__": cli(run)``. The runner starts it with the
``AR_*`` environment (task id, run directory, evaluation budget, seed) and
the gateway's OpenAI-compatible endpoint. The implementation must:

* propose candidates with ``ctx.llm`` (never another model/provider),
* score every candidate through ``ctx.evaluate_block`` / ``ctx.evaluate_program``
  (this is the logged ground truth and enforces the evaluation budget),
* stop when ``ctx.exhausted`` is true or ``BudgetExhausted`` is raised.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.llm import LLM, BudgetExhausted  # noqa: E402
from harness.task import INVALID, RunEvaluator, Task, strip_fences  # noqa: E402


@dataclass
class Result:
    """Outcome of one candidate evaluation, as seen by an implementation."""
    code: str
    combined_score: float
    score: float | None
    valid: bool
    error: str
    raw: dict = field(default_factory=dict)

    @property
    def fitness(self) -> float:
        """Higher is better; invalid candidates get -inf."""
        return self.combined_score if self.valid and self.combined_score > INVALID / 2 else float("-inf")

    def feedback(self, limit=600) -> str:
        if self.valid:
            return f"valid; score={self.score} (combined_score={self.combined_score:.6g})"
        return f"invalid; error: {self.error[:limit]}"


class AgentContext:
    def __init__(self, task_id, run_dir, max_evals, seed=0, llm=None):
        self.task = Task(task_id)
        self.run_dir = Path(run_dir)
        self.max_evals = max_evals
        self.seed = seed
        self.rng = random.Random(seed)
        self.evaluator = RunEvaluator(self.task, self.run_dir, max_evals=max_evals)
        self.llm = llm or LLM()
        self.n_evals = 0
        self._lock = threading.Lock()  # implementations may evaluate from several threads
        self.best: Result | None = None
        self.notes = self.run_dir / "agent_log.jsonl"

    # ------------------------------------------------------------ task info
    @property
    def description(self) -> str:
        return self.task.description

    @property
    def seed_block(self) -> str:
        return self.task.block

    @property
    def seed_program(self) -> str:
        return self.task.seed_program

    @property
    def exhausted(self) -> bool:
        return self.max_evals is not None and self.n_evals >= self.max_evals

    @property
    def remaining(self) -> int:
        return 10**9 if self.max_evals is None else max(0, self.max_evals - self.n_evals)

    # ----------------------------------------------------------- evaluation
    def evaluate_block(self, code: str, source: str = "") -> Result:
        """Evaluate new EVOLVE-BLOCK content (missing seed helpers are kept)."""
        return self._record(code, self.evaluator.evaluate_block(code, source))

    def evaluate_program(self, program: str, source: str = "") -> Result:
        return self._record(program, self.evaluator.evaluate_program(program, source))

    def _record(self, code, raw):
        r = Result(code=code, combined_score=float(raw.get("combined_score", INVALID)),
                   score=raw.get("score") if isinstance(raw.get("score"), (int, float)) else None,
                   valid=bool(raw.get("valid")) and raw.get("combined_score", INVALID) > INVALID / 2,
                   error=str(raw.get("error") or ""), raw=raw)
        with self._lock:
            self.n_evals += 1
            if raw.get("budget_exhausted"):
                self.n_evals = max(self.n_evals, self.max_evals or self.n_evals)
            if r.valid and (self.best is None or r.fitness > self.best.fitness):
                self.best = r
        return r

    # ------------------------------------------ model-driven (prompt) tasks
    @property
    def is_language_task(self) -> bool:
        from harness.prompt_tasks import is_language_task
        return is_language_task(self.task)

    def evaluate_instruction(self, instruction: str, system: str | None = None, source: str = "") -> Result:
        """Score a prompt-only candidate (fixed solve() template, evolved instruction text)."""
        from harness.prompt_tasks import SEED_SYSTEM, instruction_block
        return self.evaluate_block(instruction_block(instruction, system or SEED_SYSTEM), source)

    def train_items(self, n: int = 20, seed: int = 1):
        """Training examples disjoint from the evaluation sample (question, answer, kind)."""
        from harness.prompt_tasks import train_items
        return train_items(self.task, n, seed)

    def run_on_items(self, items, *, instruction: str | None = None, system: str | None = None,
                     block: str | None = None):
        """Per-item predictions/scores of a candidate on training items (metered, not logged as an evaluation)."""
        from harness.prompt_tasks import SEED_SYSTEM, instruction_block, run_items
        if block is None:
            block = instruction_block(instruction or "", system or SEED_SYSTEM)
        return run_items(self.task.merge_block(block), items, self.run_dir.name)

    def log(self, **kw):
        with open(self.notes, "a") as f:
            f.write(json.dumps({"t": time.time(), **kw}, default=str) + "\n")

    # --------------------------------------------------------------- prompts
    def code_prompt(self, code: str, instruction: str, feedback: str | None = None) -> str:
        """Default way to show the task + one candidate to the LLM."""
        parts = [f"## Task\n{self.description}",
                 f"## Fixed program context (outside the editable block)\n```python\n{self.context_outside_block()}\n```",
                 f"## Current editable code (EVOLVE-BLOCK)\n```python\n{code}\n```"]
        if feedback:
            parts.append(f"## Evaluation feedback\n{feedback}")
        parts.append(f"## Instruction\n{instruction}\n\nReturn the complete new EVOLVE-BLOCK code in a single ```python block. "
                     "Keep the required interface (function names and signatures).")
        return "\n\n".join(parts)

    def context_outside_block(self) -> str:
        from harness.task import split_block
        pre, _, post = split_block(self.seed_program)
        return (pre.strip() + "\n# <EVOLVE-BLOCK goes here>\n" + post.strip()).strip()


def extract_code(text: str) -> str:
    return strip_fences(text).strip("\n")


def extract_tag(text: str, tag: str) -> str | None:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return m.group(1).strip() if m else None


def cli(run_fn):
    task = os.environ["AR_TASK"]
    run_dir = os.environ["AR_RUN_DIR"]
    max_evals = int(os.environ.get("AR_MAX_EVALS", "100"))
    seed = int(os.environ.get("AR_SEED", "0"))
    ctx = AgentContext(task, run_dir, max_evals, seed)
    status = "completed"
    try:
        run_fn(ctx)
    except BudgetExhausted as e:
        status = "llm_budget_exhausted"
        ctx.log(event="budget_exhausted", detail=str(e))
    except Exception:  # noqa: BLE001
        status = "crashed"
        ctx.log(event="crash", traceback=traceback.format_exc())
        traceback.print_exc()
    ctx.log(event="end", status=status, n_evals=ctx.n_evals, llm_calls=ctx.llm.calls,
            best=ctx.best.fitness if ctx.best else None)
    print(json.dumps({"status": status, "n_evals": ctx.n_evals, "llm_calls": ctx.llm.calls}))
    if status == "crashed":  # let the runner record the run as an error instead of "completed"
        sys.exit(1)
