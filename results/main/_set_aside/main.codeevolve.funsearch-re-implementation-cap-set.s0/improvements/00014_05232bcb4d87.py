"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Balance heuristic: vectors with near-equal counts of 0, 1, 2 tend to
    # block fewer future insertions in the affine-line structure over F_3.
    counts = [0, 0, 0]
    for x in vector:
        counts[x] += 1
    ideal = n / 3.0
    imbalance = sum((c - ideal) ** 2 for c in counts)
    balance_score = -imbalance

    # Algebraic invariant: coordinate sum mod 3 spreads vectors across the
    # three cosets, which keeps greedy insertion from clustering on one plane.
    s = sum(vector) % 3
    coset_bonus = 0.5 if s == 0 else 0.0

    # Small positional tie-breaker (base-3 value normalized to [0,1)),
    # favoring vectors with a smaller leading pattern.
    val = 0
    for x in vector:
        val = val * 3 + x
    tie = -val / (3.0 ** n)

    return balance_score + coset_bonus + 0.1 * tie
# EVOLVE-BLOCK-END
