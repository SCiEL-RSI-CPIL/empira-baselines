"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def solve(question, llm):
    """Structured CoT with self-verification, answer normalization, and a
    fallback re-solve when the extracted answer looks malformed."""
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

    def _extract(reply):
        if not reply:
            return ""
        for line in reversed(reply.strip().splitlines()):
            stripped = line.strip()
            if stripped.lower().startswith("answer:"):
                ans = stripped[len("answer:"):].strip()
                ans = ans.strip("*` ").strip()
                if ans:
                    return ans
        for line in reversed(reply.strip().splitlines()):
            if line.strip():
                return line.strip().split(":")[-1].strip().strip("*` ")
        return reply.strip()

    def _normalize(ans):
        if not ans:
            return ans
        # Remove LaTeX wrappers and boxed commands that break exact matching.
        out = ans.strip()
        if out.startswith("$") and out.endswith("$"):
            out = out.strip("$").strip()
        if out.startswith("\\boxed{") and out.endswith("}"):
            out = out[len("\\boxed{"):-1].strip()
        out = out.rstrip(".").strip()
        return out

    def _looks_malformed(ans):
        if not ans:
            return True
        # Long prose instead of a value usually means extraction grabbed a sentence.
        if len(ans) > 80 or ans.count(" ") > 8:
            return True
        return False

    reply = llm(prompt, system=system, max_tokens=1200)
    ans = _normalize(_extract(reply))

    if _looks_malformed(ans):
        retry_prompt = (
            question
            + "\n\nSolve concisely. Your final line must be exactly 'Answer: <value>' "
            "with only a number or simplified expression, no words."
        )
        reply2 = llm(retry_prompt, system=system, max_tokens=1200)
        ans2 = _normalize(_extract(reply2))
        if not _looks_malformed(ans2):
            ans = ans2

    return ans
# EVOLVE-BLOCK-END
