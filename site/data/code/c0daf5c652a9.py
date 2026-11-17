"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Favour vectors whose symbol counts are balanced across {0,1,2},
    # and mildly penalise the symbol 2 (which tends to create many
    # progressions with the all-ones/all-zeros structure).
    counts = [0, 0, 0]
    for x in vector:
        counts[x] += 1
    balance = -(abs(counts[0] - n / 3.0) + abs(counts[1] - n / 3.0) + abs(counts[2] - n / 3.0))
    twos_penalty = -1.5 * (counts[2] ** 1.2)
    # Small lexicographic tie-breaker keeps the ordering deterministic.
    tie = -0.001 * sum(x * (3 ** (n - 1 - i)) for i, x in enumerate(vector)) / (3 ** n)
    return balance + twos_penalty + tie
# EVOLVE-BLOCK-END