"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def _features(vector, n):
    zeros = 0
    ones = 0
    twos = 0
    alternations = 0
    prev = None
    for v in vector:
        if v == 0:
            zeros += 1
        elif v == 1:
            ones += 1
        else:
            twos += 1
        if prev is not None and v != prev:
            alternations += 1
        prev = v
    return zeros, ones, twos, alternations


def priority(vector, n):
    zeros, ones, twos, alternations = _features(vector, n)
    support = n - zeros
    # Balance between symbols 1 and 2, with an extra penalty on 2s
    # (many 2s create progressions that block candidate lines).
    balance = -abs(ones - twos) - 1.5 * twos
    mixing = 0.5 * alternations
    # Small deterministic lexicographic tie-breaker.
    tie = -0.001 * sum(x * (3 ** (n - 1 - i)) for i, x in enumerate(vector)) / (3 ** n)
    return float(2.0 * support + balance + mixing + tie)
# EVOLVE-BLOCK-END