"""Baseline: greedy (1+1) hill climbing — mutate the incumbent, keep the child if strictly better."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.agent_api import cli, extract_code  # noqa: E402

# changed 2026-11-02 (arena rule: the controls carry no steering): "Make a focused, meaningful change." removed;
# only the task goal remains (task facts and the output format come from ctx.code_prompt).
INSTRUCTION = "Improve the editable code to achieve a better score."


def run(ctx):
    best = ctx.evaluate_block(ctx.seed_block, source="seed")
    while not ctx.exhausted:
        text = ctx.llm.chat(ctx.code_prompt(best.code, INSTRUCTION, best.feedback()), temperature=0.8)
        child = ctx.evaluate_block(extract_code(text), source="mutation")
        if child.fitness > best.fitness:
            best = child


if __name__ == "__main__":
    cli(run)
