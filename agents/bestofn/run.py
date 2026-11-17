"""Baseline: N independent LLM rewrites of the seed program (no search, no feedback)."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.agent_api import cli, extract_code  # noqa: E402

# changed 2026-11-02 (arena rule: the controls carry no steering): was "Rewrite the editable code to achieve a
# substantially better score on the task." ("rewrite" / "substantially" push the size of the change); now the same
# neutral goal as baseline_hillclimb (task facts and the output format come from ctx.code_prompt).
INSTRUCTION = "Improve the editable code to achieve a better score."


def run(ctx):
    seed = ctx.evaluate_block(ctx.seed_block, source="seed")

    def one(_):
        if ctx.exhausted:
            return
        text = ctx.llm.chat(ctx.code_prompt(ctx.seed_block, INSTRUCTION, seed.feedback()), temperature=1.0)
        ctx.evaluate_block(extract_code(text), source="sample")

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, range(ctx.remaining)))


if __name__ == "__main__":
    cli(run)
