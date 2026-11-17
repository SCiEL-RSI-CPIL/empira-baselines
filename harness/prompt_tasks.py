"""Helpers for prompt/agent optimisers on model-driven suite tasks.

Model-driven tasks (candidate ``solve(question, llm) -> answer``) report only an
aggregate score on a fixed evaluation sample (seed 0). Prompt optimisers that
need per-example feedback (error examples, traces) get a disjoint *training*
sample from the same benchmark here, so they never see evaluation items.
Training calls are metered through the gateway under ``<run_id>__task``.
"""
from __future__ import annotations

import ast
import os
import sys
import types
from pathlib import Path

from harness.task import TASKS_ROOT, Task

_LIB = str(TASKS_ROOT / "suite" / "_lib")
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)


def _route_through_gateway(run_id: str):
    gw = os.environ.get("AR_GATEWAY", "http://127.0.0.1:8790")
    os.environ["ARTASK_GATEWAY_URL"] = f"{gw}/run/{run_id}__task/v1/chat/completions"
    os.environ["OPENROUTER_API_KEY"] = os.environ.get("GATEWAY_LOCAL_KEY", "sk-local-autoresearch")
    os.environ.setdefault("ARTASK_LLM_MODEL", "google/gemini-2.5-flash-lite")
    from harness.evalshim import sitecustomize  # noqa: F401  (patches urllib on import)


def benchmark_params(task: Task) -> dict:
    """The ``P`` dict of a model-driven task's evaluator (benchmark name, options, seed)."""
    tree = ast.parse((task.dir / "evaluator.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "P" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"{task.id} is not a model-driven benchmark task")


def is_language_task(task: Task) -> bool:
    try:
        return "benchmark" in benchmark_params(task)
    except (ValueError, SyntaxError):
        return False


def _spec(task):
    from autoresearch_suite import llm_benchmarks
    p = benchmark_params(task)
    return llm_benchmarks.spec(p["benchmark"], **p.get("benchmark_options", {})), p


def train_items(task: Task, n: int = 20, seed: int = 1):
    """``n`` benchmark items disjoint from the task's evaluation sample."""
    from autoresearch_suite import llm
    spec, p = _spec(task)
    n_eval = int(os.environ.get("ARTASK_LLM_SAMPLES", "20"))
    held = {it["question"] for it in llm.sample_items(spec, n_eval, p.get("seed", 0))}
    pool = llm.sample_items(spec, n + n_eval, seed)
    return [it for it in pool if it["question"] not in held][:n]


def run_items(program_source: str, items, run_id: str, budget_usd: float = 0.5):
    """Run ``solve`` from a candidate program on items; per-item predictions and scores."""
    _route_through_gateway(run_id)
    from autoresearch_suite import llm as L
    mod = types.ModuleType("candidate")
    exec(compile(program_source, "candidate.py", "exec"), mod.__dict__)  # noqa: S102 - LLM-written prompt program
    client = L.LLM(model=os.environ["ARTASK_LLM_MODEL"], budget_usd=budget_usd)
    out = []
    for it in items:
        try:
            pred = mod.solve(it["question"], client) if "extra" not in it else mod.solve(it["question"], client, **it["extra"])
            if it["kind"] == "code":
                s = float(L.run_code_tests(L.extract_code(pred), it["answer"]))
            elif it["kind"] == "judge":
                s = L.judge_score(client, it, pred)
            else:
                s = L.score_answer(it["kind"], str(pred), it["answer"])
        except L.CandidateError:
            raise
        except Exception as e:  # noqa: BLE001
            pred, s = f"<error: {type(e).__name__}: {e}>", 0.0
        out.append({"question": it["question"], "gold": it["answer"], "prediction": str(pred), "score": float(s)})
    return out


INSTRUCTION_TEMPLATE = '''# EVOLVE-BLOCK-START
INSTRUCTION = {instruction!r}
SYSTEM = {system!r}


def solve(question, llm):
    prompt = INSTRUCTION + "\\n\\n" + question + "\\n\\nFinish with a final line of the form 'Answer: <answer>'."
    return llm(prompt, system=SYSTEM, max_tokens=1024)
# EVOLVE-BLOCK-END
'''

SEED_INSTRUCTION = "Let's think step by step."
SEED_SYSTEM = "You are a careful expert. Think step by step, then finish with a final line of the form 'Answer: <answer>'."


def instruction_block(instruction: str, system: str = SEED_SYSTEM) -> str:
    """EVOLVE-BLOCK for a prompt-only candidate (the optimiser changes only the text)."""
    from harness.task import split_block
    return split_block(INSTRUCTION_TEMPLATE.format(instruction=instruction, system=system))[1]
