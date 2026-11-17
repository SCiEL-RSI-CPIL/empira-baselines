"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import re

def solve(question, llm):
    """Logical deduction over seven objects: structured constraint tracking with
    self-verification, then robust answer extraction."""
    system = (
        "You are an expert at logical deduction puzzles. Work methodically:\n"
        "1. Restate the objects and their initial ordering/positions.\n"
        "2. Translate every constraint into an explicit relation (e.g. 'X is directly left of Y', "
        "'X is the second from the left', 'X is cheaper than Y').\n"
        "3. Enumerate the possible positions/assignments for each object, eliminating candidates "
        "using each constraint in turn. Track the state after each step.\n"
        "4. Double-check that the final assignment satisfies ALL constraints.\n"
        "5. Answer the question asked about the object in the requested position or with the requested property.\n"
        "End your response with a single final line of the exact form: Answer: <option letter and text>"
    )
    prompt = (
        question
        + "\n\nWork through the constraints carefully, verify your final arrangement against every clue, "
          "and then end with the line 'Answer: <answer>' matching the option exactly as written in the options."
    )
    reply = llm(prompt, system=system, max_tokens=2048)

    # Extract the final answer robustly.
    matches = re.findall(r"Answer:\s*(.+)", reply)
    if matches:
        ans = matches[-1].strip()
        # Normalize to the option label if present, e.g. "(A)" or "A"
        m = re.search(r"\(([A-G])\)", ans)
        if m:
            return f"({m.group(1)})"
        m2 = re.match(r"([A-G])\b", ans)
        if m2:
            return f"({m2.group(1)})"
        return ans
    # Fallback: last option label mentioned in the reply.
    labels = re.findall(r"\(([A-G])\)", reply)
    if labels:
        return f"({labels[-1]})"
    return reply.strip().splitlines()[-1] if reply.strip() else ""
# EVOLVE-BLOCK-END
