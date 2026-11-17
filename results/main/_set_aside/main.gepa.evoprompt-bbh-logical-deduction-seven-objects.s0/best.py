"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
INSTRUCTION = "Let's think step by step."
SYSTEM = "You are a careful expert. Think step by step, then finish with a final line of the form 'Answer: <answer>'."


def solve(question, llm):
    prompt = INSTRUCTION + "\n\n" + question + "\n\nFinish with a final line of the form 'Answer: <answer>'."
    return llm(prompt, system=SYSTEM, max_tokens=1024)
# EVOLVE-BLOCK-END
