"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import re

def solve(question, llm):
    """Structured reasoning prompt with robust answer extraction for logical deduction tasks."""
    system = (
        "You are an expert at logical deduction puzzles. You track ordering constraints precisely, "
        "build a consistent full ordering of all objects, and check every clue before committing to an answer."
    )
    prompt = (
        question
        + "\n\nSolve this carefully:\n"
        "1. List the objects and restate every given clue as a constraint on positions/order.\n"
        "2. Derive the full consistent ordering step by step, eliminating impossibilities.\n"
        "3. Verify your ordering against all clues.\n"
        "4. Identify which option matches the requested fact.\n"
        "Finish with a final line of exactly the form 'Answer: (X)' where X is the option letter."
    )
    reply = llm(prompt, system=system, max_tokens=1536)

    # Robust extraction: prefer explicit "Answer: (X)" pattern, else last option-letter mention.
    matches = re.findall(r"Answer:\s*\(?\s*([A-G])\s*\)?", reply, flags=re.IGNORECASE)
    if matches:
        return f"Answer: ({matches[-1].upper()})"
    letters = re.findall(r"\(([A-G])\)", reply)
    if letters:
        return f"Answer: ({letters[-1].upper()})"
    return reply
# EVOLVE-BLOCK-END
