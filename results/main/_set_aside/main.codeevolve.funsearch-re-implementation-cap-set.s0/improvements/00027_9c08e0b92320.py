"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Digit-composition heuristic: prefer vectors whose digits are balanced
    # across {0, 1, 2}, since large cap sets tend to have near-uniform digit
    # mixes and such vectors complete fewer third points early on.
    counts = [0, 0, 0]
    for d in vector:
        counts[int(d)] += 1
    target = n / 3.0
    # Balance term: closer to uniform digit counts scores higher.
    imbalance = sum(abs(c - target) for c in counts)
    balance = -imbalance / max(n, 1)
    # Penalize heavy use of digit 2 (extreme value), mildly favoring 0 and 1.
    twos_penalty = -0.1 * counts[2] / max(n, 1)
    # Small position-dependent weight that decays with coordinate index,
    # breaking ties between otherwise equally balanced vectors.
    positional = 0.0
    for i, d in enumerate(vector):
        positional += (1.0 if d == 1 else 0.0) * (0.5 ** i)
    return balance + twos_penalty + 0.01 * positional
# EVOLVE-BLOCK-END
