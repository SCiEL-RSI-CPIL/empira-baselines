"""Run GEPA (gepa-ai/gepa @ arena pin 15ee314f, v0.1.4) on one autoresearch-tasks suite task.

GEPA is driven through its public ``gepa.optimize_anything.optimize_anything`` API (engine="gepa",
which runs the GEPA core loop: Pareto candidate selection, reflective mutation on minibatches,
strict-improvement acceptance, valset scoring of accepted candidates).

* Program tasks (EVOLVE-BLOCK code): single-task search. ``seed_candidate`` = the seed EVOLVE-BLOCK;
  ``evaluator(candidate)`` = ``RunEvaluator.evaluate_block`` -> (combined_score, side info with
  score/valid/error/evaluator output). One evaluator call = one logged evaluation.
* Model-driven language tasks (``solve(question, llm)``): generalization mode on a prompt-only
  candidate ``{"instruction", "system_prompt"}`` rendered with ``harness.prompt_tasks.instruction_block``.
  ``dataset`` and ``valset`` are two disjoint parts of ``train_items`` (themselves disjoint from the
  evaluation sample), scored per example with ``run_items`` (task-budget metered, not an evaluation) and
  textual feedback for reflection. GEPA keeps its per-instance Pareto front over the valset items.
  Every candidate GEPA scores on its valset (the seed, then each accepted child) is logged once through
  ``RunEvaluator.evaluate_block(instruction_block(...))``: that is the run's evaluation, and GEPA does not
  see its result. (Until 2026-11-16 the valset was one pseudo-instance standing for the evaluation
  sample, which left GEPA one Pareto front with one key: it always mutated the current best.)

The evaluation budget is enforced by a stop callback that reads the run's evaluation counter
(GEPA's own metric-call counter also counts cache hits and training rollouts); see README.md.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(os.environ["AR_ROOT"])
sys.path.insert(0, str(ROOT))
from harness.task import INVALID, TASK_PYTHON, RunEvaluator, Task, split_block  # noqa: E402

TASK_ID = os.environ["AR_TASK"]
RUN_DIR = Path(os.environ["AR_RUN_DIR"]).resolve()
RUN_ID = RUN_DIR.name
MAX_EVALS = int(os.environ["AR_MAX_EVALS"])
SEED = int(os.environ.get("AR_SEED", "0"))
MODEL = os.environ.get("AR_MODEL", "anthropic/claude-haiku-5.5")
BASE_URL = os.environ["OPENAI_BASE_URL"]
API_KEY = os.environ["OPENAI_API_KEY"]
# Stop GEPA cleanly before the runner's hard timeout (agent.json timeout_min = 300, the campaign's limit).
# changed 2026-11-16: was 135 minutes, from when the runner's limit was 150; other workflows had 300.
WALL_LIMIT_S = 60 * float(os.environ.get("GEPA_WALL_LIMIT_MIN", "285"))
# Prompt tasks: training-set and validation-set sizes, and GEPA minibatch size (paper / optimize_anything default 3).
N_TRAIN = int(os.environ.get("GEPA_N_TRAIN", "50"))
N_VAL = int(os.environ.get("GEPA_N_VAL", "30"))
MINIBATCH = int(os.environ.get("GEPA_MINIBATCH", "3"))
# changed 2026-11-16 (arena rule: no budget games). GEPA's own budget is metric calls, which also count cached
# re-evaluations and training rollouts; the caps on them (3 per evaluation on program tasks, 25 on prompt tasks)
# could end a run with evaluations unused. The cap is now far out of reach and the run ends when the evaluation
# budget is spent, or after this many iterations in a row without a new evaluation (the search keeps proposing
# programs it has already evaluated, or prompts that never pass the minibatch test).
METRIC_CALLS_PER_EVAL = int(os.environ.get("GEPA_METRIC_CALLS_PER_EVAL", "1000"))
IDLE_LIMIT_PROGRAM = int(os.environ.get("GEPA_IDLE_LIMIT", "50"))
IDLE_LIMIT_PROMPT = int(os.environ.get("GEPA_IDLE_LIMIT_PROMPT", "100"))
# Finite stand-in for invalid programs (GEPA averages/sorts scores; the harness sentinel is -1.8e308).
FLOOR = -1e12

from gepa.oa import budget as oa_budget  # noqa: E402
from gepa.oa.budget import BudgetExhausted  # noqa: E402
from gepa.optimize_anything import OptimizeAnythingConfig, optimize_anything  # noqa: E402

STOP = {}  # why the run ended: "budget", "idle", "wall_limit" or "task_model_budget"


def used_evals() -> int:
    p = RUN_DIR / ".evals.count"
    try:
        return int(p.read_text() or 0) if p.exists() else 0
    except ValueError:
        return 0


class HarnessBudgetStopper:
    """GEPA stop callback: stop at an iteration boundary once the run's evaluation budget is used.

    Each GEPA iteration makes at most one new logged evaluation (the child: on program tasks its
    single-instance evaluation, on prompt tasks its valset evaluation), so stopping when
    ``used >= max_evals`` never overshoots."""

    def __init__(self, max_evals: int):
        self.max_evals = max_evals

    def __call__(self, gepa_state) -> bool:
        if used_evals() >= self.max_evals:
            STOP.setdefault("reason", "budget")
            return True
        return False


class IdleStopper:
    """Stop after ``limit`` GEPA iterations in a row without a new logged evaluation."""

    def __init__(self, limit: int):
        self.limit, self.evals, self.since = limit, None, None

    def __call__(self, gepa_state) -> bool:
        used, it = used_evals(), getattr(gepa_state, "i", None)
        if it is None:
            return False
        if self.evals is None or used > self.evals:
            self.evals, self.since = used, it
        if it - self.since >= self.limit:
            STOP.setdefault("reason", "idle")
            return True
        return False


class WallStopper:
    def __init__(self, seconds: float):
        self.end = time.time() + seconds

    def __call__(self, gepa_state) -> bool:
        if time.time() > self.end:
            STOP.setdefault("reason", "wall_limit")
            return True
        return False


def stoppers(idle_limit: int):
    return [HarnessBudgetStopper(MAX_EVALS), IdleStopper(idle_limit), WallStopper(WALL_LIMIT_S)]


def harness_budget_status(self):
    """added 2026-11-16: the budget block GEPA attaches to every evaluation's feedback (and so to the reflection
    prompt) shows the run's evaluation budget. It showed GEPA's metric-call cap, which here is only a backstop:
    "max_evals 303" on a run of 100 evaluations."""
    used = used_evals()
    return {"exhausted": used >= MAX_EVALS, "max_evals": MAX_EVALS, "used": used,
            "remaining_evals": max(0, MAX_EVALS - used)}


oa_budget.BudgetTracker.status = harness_budget_status


def reflection_config(max_tokens: int) -> dict:
    # litellm model string through the run's gateway (gepa.lm.LM forwards api_base/api_key).
    return {"reflection_lm": f"openai/{MODEL}",
            "reflection_lm_kwargs": {"api_base": BASE_URL, "api_key": API_KEY, "max_tokens": max_tokens,
                                     "timeout": 900}}


_REFERENCE_KEY = re.compile(r"(?:^|_)(?:published|reference|best_known|optimum|sota)", re.I)


def _drop_reference_keys(obj):
    """Evaluator output without keys that carry a best-known / reference value (at any depth)."""
    if isinstance(obj, dict):
        return {k: _drop_reference_keys(v) for k, v in obj.items() if not _REFERENCE_KEY.search(str(k))}
    if isinstance(obj, (list, tuple)):
        return [_drop_reference_keys(v) for v in obj]
    return obj


def _valid(r: dict) -> bool:
    cs = r.get("combined_score", INVALID)
    return bool(r.get("valid")) and isinstance(cs, (int, float)) and cs > INVALID / 2


# --------------------------------------------------------------------------- program tasks
def run_program_task(task: Task, ev: RunEvaluator):
    def evaluator(candidate: str):
        r = ev.evaluate_block(candidate, source="gepa")
        if r.get("budget_exhausted"):
            raise BudgetExhausted("harness evaluation budget exhausted")
        valid = _valid(r)
        info = {"score": r.get("score"), "combined_score": r.get("combined_score") if valid else None,
                "valid": valid}
        if r.get("error"):
            info["error"] = str(r["error"])[:3000]
        extra = {k: v for k, v in r.items() if k not in ("combined_score", "score", "valid", "error")}
        # changed 2026-11-02 (arena rule: no best-known values / reference outputs): some suite evaluators return a
        # best-known value next to their diagnostics (`reference` 60 on sorting-network-16, `published` on circle
        # packing / autocorrelation / LJ-38, `best_known_cycles` on coral); it reached the reflection LM here.
        extra = _drop_reference_keys(extra)
        if extra:
            info["evaluator_output"] = json.dumps(extra, default=str)[:2000]
        score = max(float(r["combined_score"]), FLOOR / 2) if valid else FLOOR
        return score, info

    pre, _, post = split_block(task.seed_program)
    context = (pre.strip() + "\n# <EVOLVE-BLOCK goes here>\n" + post.strip()).strip()
    objective = ("Improve the Python code of the program's EVOLVE-BLOCK so that the task evaluator's "
                 "combined_score (higher is better) increases.")
    background = (f"{task.description}\n\n## Candidate format\nThe candidate is the Python code placed between the "
                  "EVOLVE-BLOCK markers of the program below; the code outside the block is fixed. Keep the "
                  "required interface (function names and signatures) and return the complete block code. "
                  f"Invalid programs (errors, timeouts, constraint violations) get score {FLOOR:g}; their "
                  "evaluation feedback includes the error message.\n\n## Fixed program context\n"
                  f"```python\n{context}\n```")
    config = OptimizeAnythingConfig(
        engine="gepa", name=f"gepa-{TASK_ID}",
        # Backstop only: GEPA counts the cached re-evaluation of the parent as a metric call, so the
        # binding limit is HarnessBudgetStopper (one real evaluation per iteration).
        max_evals=METRIC_CALLS_PER_EVAL * MAX_EVALS,
        max_concurrency=1, output_dir=str(RUN_DIR / "gepa_oa"), run_dir=str(RUN_DIR / "gepa_state"),
        engine_config={
            "engine": {"seed": SEED, "cache_evaluation": True, "parallel": False},
            "reflection": reflection_config(16000),
            "stop_callbacks": stoppers(IDLE_LIMIT_PROGRAM),
        },
    )
    return optimize_anything(task.block, evaluator=evaluator, objective=objective, background=background,
                             config=config)


# ---------------------------------------------------------------------------- prompt tasks
def load_train_items(n: int, seed: int = 1):
    """harness.prompt_tasks.train_items in the tasks interpreter (it may load HF datasets)."""
    code = ("import json, sys; sys.path.insert(0, %r); from harness.task import Task; "
            "from harness.prompt_tasks import train_items; "
            "print(json.dumps(train_items(Task(%r), %d, %d)))" % (str(ROOT), TASK_ID, n, seed))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "ANTHROPIC_"))}
    out = subprocess.run([TASK_PYTHON, "-c", code], capture_output=True, text=True, env=env, timeout=1800)
    if out.returncode != 0:
        raise RuntimeError("train_items failed: " + out.stderr[-2000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def run_prompt_task(task: Task, ev: RunEvaluator):
    from harness.prompt_tasks import SEED_INSTRUCTION, SEED_SYSTEM, instruction_block, run_items
    from autoresearch_suite.runtime import CandidateError

    items = load_train_items(N_TRAIN + N_VAL)
    if len(items) < 2 * MINIBATCH:
        raise RuntimeError(f"only {len(items)} training items available")
    kinds = sorted({it["kind"] for it in items})
    # changed 2026-11-16: GEPA's validation set is a held-out part of the training items, one instance per item,
    # so its per-instance Pareto front (the method's defining component) has something to work on. It was a
    # single pseudo-instance (the evaluation sample's mean score): one front, and the parent was always the
    # current best. MIPRO's adapter splits the training items the same way.
    n_val = min(N_VAL, len(items) // 2)
    train, val = items[:len(items) - n_val], items[len(items) - n_val:]
    dataset = [{"id": f"train_{i}", "item": it} for i, it in enumerate(train)]
    valset = [{"id": f"val_{i}", "item": it} for i, it in enumerate(val)]
    (RUN_DIR / "train_items.json").write_text(json.dumps({"train": train, "val": val}, indent=1))
    lock, logged_lock = threading.Lock(), threading.Lock()
    stats = {"train_rollouts": 0, "val_rollouts": 0, "val_evals": 0, "failed_rollouts": 0}
    logged = set()

    def log_evaluation(block: str):
        """The run's evaluation of a candidate GEPA is scoring on its valset: once per candidate, result unused."""
        key = hashlib.sha256(block.encode()).hexdigest()
        with logged_lock:
            if key in logged:
                return
            r = ev.evaluate_block(block, source="gepa:valset")
            if r.get("budget_exhausted"):
                raise BudgetExhausted("harness evaluation budget exhausted")
            logged.add(key)
            stats["val_evals"] += 1

    def evaluator(candidate: dict, example: dict):
        block = instruction_block(candidate["instruction"], candidate["system_prompt"])
        on_valset = str(example.get("id", "")).startswith("val_")
        if on_valset:
            log_evaluation(block)
        it = example["item"]
        try:
            out = run_items(task.merge_block(block), [it], RUN_ID)[0]
        except CandidateError as e:
            # changed 2026-11-16: only the gateway's 402 (the run's task-model money is spent) ends the run; the
            # test was any message containing "budget", which also matched the per-call reservation error. A
            # failed call is marked transient so that GEPA does not cache its 0.0 for this (candidate, item).
            if "402" in str(e):
                STOP["reason"] = "task_model_budget"
                raise BudgetExhausted(f"task-model budget exhausted: {e}") from e
            with lock:
                stats["failed_rollouts"] += 1
            return 0.0, {"Input": it["question"], "Feedback": f"The model call failed: {e}",
                         "_gepa_transient_failure": True}
        with lock:
            stats["val_rollouts" if on_valset else "train_rollouts"] += 1
        s = float(out["score"])
        pred = out["prediction"]
        if len(pred) > 4000:
            pred = pred[:1500] + "\n...[truncated]...\n" + pred[-2400:]
        fb = ("The final answer is correct." if s >= 1.0 else
              f"The final answer is incorrect (item score {s:.2f}). The expected answer is: {it['answer']}")
        return s, {"Input": it["question"], "Model Output": pred, "Expected Answer": str(it["answer"]),
                   "Feedback": fb}

    task_model = os.environ.get("ARTASK_LLM_MODEL", "google/gemini-2.5-flash-lite")
    objective = (f"Optimize the prompt (instruction and system prompt) given to the language model {task_model} so "
                 f"that it answers unseen questions of this benchmark correctly (score = mean per-question "
                 "score, higher is better).")
    background = (f"Task: {task.name}\n\n{task.problem.get('description', '')}\n\n"
                  "## How the candidate prompt is used\n"
                  "For every benchmark question the task model receives:\n"
                  "- system message: the `system_prompt` component\n"
                  "- user message: the `instruction` component, a blank line, the question, then the fixed line "
                  "\"Finish with a final line of the form 'Answer: <answer>'.\"\n"
                  f"The model's last line is compared with the reference answer (answer type: {', '.join(kinds)}). "
                  "Only the prompt text is optimized (fixed model, temperature 0, max 1024 output tokens), so the "
                  "prompt must work for any question of this benchmark. Keep each component self-contained "
                  "plain text.")
    # removed 2026-11-02 (arena rule: no corrective instructions): "; do not hard-code answers to specific
    # questions" after "benchmark" (GEPA's gepa engine gives no such instruction).
    seed = {"instruction": SEED_INSTRUCTION, "system_prompt": SEED_SYSTEM}
    config = OptimizeAnythingConfig(
        engine="gepa", name=f"gepa-{TASK_ID}",
        max_evals=METRIC_CALLS_PER_EVAL * MAX_EVALS,
        max_concurrency=MINIBATCH, output_dir=str(RUN_DIR / "gepa_oa"), run_dir=str(RUN_DIR / "gepa_state"),
        engine_config={
            "engine": {"seed": SEED, "cache_evaluation": True, "parallel": True, "max_workers": MINIBATCH},
            # perfect_score/skip_perfect_score: gepa.optimize defaults for prompt optimisation (scores in [0,1]).
            "reflection": {**reflection_config(8000), "reflection_minibatch_size": MINIBATCH,
                           "perfect_score": 1.0, "skip_perfect_score": True},
            "stop_callbacks": stoppers(IDLE_LIMIT_PROMPT),
        },
    )
    try:
        return optimize_anything(seed, evaluator=evaluator, dataset=dataset, valset=valset, objective=objective,
                                 background=background, config=config)
    finally:
        print(json.dumps({"gepa_prompt_stats": stats}), flush=True)


def main():
    task = Task(TASK_ID)
    ev = RunEvaluator(task, RUN_DIR, max_evals=MAX_EVALS)
    from harness.prompt_tasks import is_language_task
    prompt_mode = task.is_model_driven and is_language_task(task)
    print(json.dumps({"task": TASK_ID, "mode": "prompt" if prompt_mode else "program", "max_evals": MAX_EVALS,
                      "reflection_lm": f"openai/{MODEL}"}), flush=True)
    t0 = time.time()
    try:
        result = run_prompt_task(task, ev) if prompt_mode else run_program_task(task, ev)
    except Exception:
        traceback.print_exc()
        print(json.dumps({"status": "crashed", "evals": used_evals()}), flush=True)
        sys.exit(1)
    used = used_evals()
    summary = {"status": "completed", "evals": used, "stopped_by": STOP.get("reason", "gepa"),
               "wall_s": round(time.time() - t0, 1),
               "gepa_best_val_score": result.val_aggregate_scores[result.best_idx] if result.candidates else None,
               "n_candidates": len(result.candidates or []), "total_metric_calls": result.total_metric_calls,
               "eval_server_calls": result.eval_server_calls,
               "reflection_cost_usd_litellm": result.metadata.get("total_cost")}
    (RUN_DIR / "gepa_result.json").write_text(json.dumps({**summary, "best_candidate": result.best_candidate},
                                                         indent=1, default=str))
    print(json.dumps(summary, default=str), flush=True)
    if used < MAX_EVALS and STOP.get("reason") != "idle":
        # added 2026-11-16: a run cut off by the wall limit or by the task-model money cap, or one GEPA ended by
        # itself, with evaluations unused, is an error and is started again by `./bench run`. Only the idle stop
        # is a legitimate early end: the search no longer produces anything new to evaluate.
        print(f"GEPA_SHORT: ended by {STOP.get('reason', 'gepa')} with {MAX_EVALS - used} of {MAX_EVALS} "
              "evaluations unused", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
