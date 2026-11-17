"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def _digit_counts(vector):
    counts = [0, 0, 0]
    for v in vector:
        counts[v] += 1
    return counts


def priority(vector, n):
    zeros, ones, twos = _digit_counts(vector)
    target = n / 3.0
    # Squared balance across all three symbols.
    imbalance = (zeros - target) ** 2 + (ones - target) ** 2 + (twos - target) ** 2
    # Linear model: reward support (non-zero symbols), reward ones mildly,
    # penalize twos directly.
    support = ones + twos
    score = -1.0 * imbalance + 2.5 * support + 0.75 * ones - 1.5 * twos
    # Tiny deterministic lexicographic tiebreak.
    tie = 0.0
    for i, x in enumerate(vector):
        tie += x * (3.0 ** (n - 1 - i))
    tie = -0.001 * tie / (3.0 ** n)
    return float(score + tie)
# EVOLVE-BLOCK-END