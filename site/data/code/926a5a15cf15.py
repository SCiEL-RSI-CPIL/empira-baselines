"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Balance-based priority: favor vectors whose count of 1s is close to
    # the count of {0,2} entries (a "third point" balance heuristic), and
    # mildly favor sparser vectors, which leaves more room for later additions.
    ones = sum(1 for x in vector if x == 1)
    twos = sum(1 for x in vector if x == 2)
    zeros = n - ones - twos
    balance = -abs(ones - (zeros + twos) / 2.0)
    weight = sum(1 for x in vector if x != 0)
    return balance - 0.05 * weight
# EVOLVE-BLOCK-END
