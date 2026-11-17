"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Balanced digit distribution with a superlinear penalty on symbol 2.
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
    # Linear penalty on 2s (coefficient swept jointly with the balance term),
    # plus a small reward for ones to keep the support contribution.
    twos_penalty = -1.5 * twos
    support = ones + twos
    return -1.0 * imbalance + twos_penalty + 0.25 * ones + 2.0 * support
# EVOLVE-BLOCK-END