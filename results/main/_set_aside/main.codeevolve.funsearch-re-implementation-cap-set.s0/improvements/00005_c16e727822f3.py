"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Weight-based strategy: favor vectors whose digit counts are near-uniform
    # (equal numbers of 0s, 1s and 2s), a profile known to avoid 3-term APs.
    # Penalize vectors heavy in 2s, and break ties toward vectors whose
    # digit-sum is congruent to a balanced residue mod 3.
    c0 = sum(1 for x in vector if x == 0)
    c1 = sum(1 for x in vector if x == 1)
    c2 = sum(1 for x in vector if x == 2)
    target = n / 3.0
    balance = -((c0 - target) ** 2 + (c1 - target) ** 2 + (c2 - target) ** 2)
    # Mild penalty for many 2s (they participate in more potential progressions).
    twos_penalty = -0.5 * c2
    # Digit-sum residue tie-breaker favoring the balanced class.
    s = sum(vector)
    residue_bonus = 0.25 if s % 3 == 0 else 0.0
    return float(balance + twos_penalty + residue_bonus)
# EVOLVE-BLOCK-END
