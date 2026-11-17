"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Strategy: favor balanced type-class compositions (counts of 0s, 1s, 2s
    # close to n/3 each), since extremal cap sets concentrate on such classes.
    # Tie-break with a quadratic form mod 3 to spread equal-composition vectors.
    c0 = sum(1 for x in vector if x == 0)
    c1 = sum(1 for x in vector if x == 1)
    c2 = sum(1 for x in vector if x == 2)
    target = n / 3.0
    imbalance = abs(c0 - target) + abs(c1 - target) + abs(c2 - target)
    balance_score = -imbalance

    # Sum-of-squares mod 3 (Edel-style structure): vectors whose squared-weight
    # residue is 0 or 1 tend to participate in fewer progressions.
    sq = sum(x * x for x in vector) % 3
    sq_score = 0.5 if sq == 0 else (0.25 if sq == 1 else 0.0)

    # Position-decayed weighting: earlier coordinates weigh more, so vectors
    # that agree with a "central" (digit-1) pattern on leading positions rank higher.
    pos_score = 0.0
    for i in range(n):
        pos_score += (1.0 if vector[i] == 1 else 0.0) / (i + 1.0)
    pos_score *= 0.05

    # Hamming-distance spread: prefer vectors far from the all-ones centre,
    # which spreads selections across the cube and reduces 3-term line conflicts.
    hamming_to_centre = sum(1 for x in vector if x != 1)
    spread_score = 0.02 * hamming_to_centre

    # Quadratic-form tie-breaker: sum_{i<j} x_i * x_j mod 3, scaled to [0, 0.1)
    q = 0
    for i in range(n):
        xi = vector[i]
        if xi == 0:
            continue
        for j in range(i + 1, n):
            q += xi * vector[j]
    algebraic = (q % 3) / 3.0 * 0.1

    return balance_score + sq_score + algebraic + pos_score + spread_score
# EVOLVE-BLOCK-END
