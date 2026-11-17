"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def solve(question, llm):
    """Structured CoT with self-verification; extracts a clean final answer."""
    system = (
        "You are an expert competition mathematician. Work carefully and precisely. "
        "Identify exactly what is asked, write the needed equations, solve them step by step, "
        "and verify the result (e.g., substitute back, check domain restrictions, or check units/sign). "
        "Simplify the final result fully (exact fractions/radicals rather than decimals unless asked). "
        "End your response with a single final line of the form 'Answer: <answer>' containing only the final value."
    )
    prompt = (
        question
        + "\n\nSteps: (1) Restate what is asked and the given data. "
        "(2) Set up the relevant equations or expressions. "
        "(3) Solve step by step. "
        "(4) Verify the result. "
        "(5) Give the final simplified answer on the last line as 'Answer: <answer>'."
    )
    reply = llm(prompt, system=system, max_tokens=1200)
    if not reply:
        return ""
    # Prefer the last explicit 'Answer:' line.
    for line in reversed(reply.strip().splitlines()):
        stripped = line.strip()
        lowered = stripped.lower()
        if lowered.startswith("answer:"):
            ans = stripped[len("answer:"):].strip()
            # Strip surrounding markdown/LaTeX emphasis that breaks matching.
            ans = ans.strip("*` ").strip()
            if ans:
                return ans
    # Fallback: last non-empty line, trimmed of any stray prefix.
    for line in reversed(reply.strip().splitlines()):
        if line.strip():
            return line.strip().split(":")[-1].strip().strip("*` ")
    return reply.strip()
# EVOLVE-BLOCK-END
