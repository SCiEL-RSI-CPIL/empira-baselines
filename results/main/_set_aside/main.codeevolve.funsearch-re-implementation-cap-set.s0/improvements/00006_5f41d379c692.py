"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Structural scoring: favor balanced digit compositions, which tend to avoid
    # 3-term arithmetic progressions (x + y + z = 0 mod 3 pattern constraints).
    counts = [0, 0, 0]
    for d in vector:
        counts[d] += 1
    # Ideal balance is n/3 per symbol; penalize deviation from it.
    target = n / 3.0
    imbalance = sum((c - target) ** 2 for c in counts)
    # Secondary term: prefer vectors whose digit-sum mod 3 is 0 (line-avoiding parity).
    digit_sum_mod = sum(vector) % 3
    bonus = 0.5 if digit_sum_mod == 0 else 0.0
    # Tertiary term: slight preference for positions weighted toward later coordinates,
    # breaking ties deterministically.
    positional = sum((i + 1) * (d == 1) for i, d in enumerate(vector)) / (n * (n + 1) + 1.0)
    return -imbalance + bonus + positional
# EVOLVE-BLOCK-END
