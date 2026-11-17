"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import re


def _extract_answer(text):
    """Pull the final option letter / answer from the model reply."""
    if not text:
        return ""
    matches = re.findall(r"Answer\s*[:\-]?\s*\(?([A-Ga-g])\)?", text)
    if matches:
        return matches[-1].upper()
    matches = re.findall(r"\(([A-Ga-g])\)", text)
    if matches:
        return matches[-1].upper()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def solve(question, llm):
    """Few-shot-style structured reasoning: build an explicit ordering of the seven
    objects from each constraint, verify it, then commit to one option letter."""
    system = (
        "You are an expert at logical deduction puzzles about ordered arrangements. "
        "Work carefully:\n"
        "1. List every object and the position/ordering constraints given.\n"
        "2. Translate each statement into a precise relation (e.g. 'X is the second from the left', "
        "'X is more expensive than Y', 'X is above Y').\n"
        "3. Construct a full consistent ordering of all seven objects, checking every statement.\n"
        "4. Check each answer option against the derived ordering and identify the one that is "
        "necessarily true.\n"
        "Keep the reasoning concise and systematic. Finish with a final line exactly of the form "
        "'Answer: (X)' where X is the option letter."
    )
    prompt = (
        question
        + "\n\nDerive the full ordering of the seven objects step by step, verify it against all "
        "statements, then select the option that must be true. End with 'Answer: (X)'."
    )
    reply = llm(prompt, system=system, max_tokens=1500)
    ans = _extract_answer(reply)
    # If the reply did not yield a clean letter, ask once more for just the final answer.
    if not re.fullmatch(r"\(?[A-Ga-g]\)?", ans or ""):
        follow = llm(
            prompt + "\n\nPrevious reasoning:\n" + (reply or "")
            + "\n\nNow output only the final line in the form 'Answer: (X)'.",
            system=system,
            max_tokens=64,
        )
        ans2 = _extract_answer(follow)
        if ans2:
            ans = ans2
    if ans and not ans.startswith("("):
        letter = ans.strip("() ")[:1].upper()
        return f"Answer: ({letter})"
    return reply
# EVOLVE-BLOCK-END
