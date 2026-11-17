"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Balanced digit distribution with a superlinear penalty on symbol 2,
    # plus a small lexicographic tie-breaker and a mild end-position bonus for 2s.
    zeros = 0
    ones = 0
    twos = 0
    for v in vector:
        if v == 0:
            zeros += 1
        elif v == 1:
            ones += 1
        else:
            twos += 1
    target = n / 3.0
    imbalance = (zeros - target) ** 2 + (ones - target) ** 2 + (twos - target) ** 2
    twos_penalty = -1.5 * twos
    support = ones + twos
    base = -1.0 * imbalance + twos_penalty + 0.25 * ones + 2.0 * support

    L = len(vector)
    end_bonus = 0.0
    for i, v in enumerate(vector):
        if v == 2:
            end_bonus += 0.05 * min(i, L - 1 - i)

    lex = 0.0
    scale = 1.0
    for v in vector:
        lex += v * scale
        scale *= 0.01
    return base + end_bonus - 0.001 * lex
# EVOLVE-BLOCK-END