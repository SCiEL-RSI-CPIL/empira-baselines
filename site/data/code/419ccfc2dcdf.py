"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
def priority(vector, n):
    # Balance-based priority: penalize extreme Hamming weights, and mildly
    # reward 2s at even positions (a structure that tends to avoid 3-APs).
    twos = sum(1 for v in vector if v == 2)
    ones = sum(1 for v in vector if v == 1)
    weight = ones + twos
    balance_penalty = -abs(weight - n / 2.0)
    even_two_bonus = 0.0
    for i, v in enumerate(vector):
        if v == 2 and i % 2 == 0:
            even_two_bonus += 0.25
        elif v == 2:
            even_two_bonus -= 0.25
    # Penalize adjacent equal nonzero symbols (runs of 1s or 2s tend to
    # create short arithmetic progressions in the coordinate pattern).
    run_penalty = 0.0
    for i in range(len(vector) - 1):
        if vector[i] == vector[i + 1] and vector[i] != 0:
            run_penalty -= 0.5
    # Mild preference for 2s concentrated toward the ends of the vector.
    end_bonus = 0.0
    for i, v in enumerate(vector):
        if v == 2:
            dist_to_end = min(i, len(vector) - 1 - i)
            end_bonus += 0.1 * dist_to_end
    return (2.0 * balance_penalty - 1.0 * twos + 0.5 * ones
            + even_two_bonus + run_penalty + end_bonus)
# EVOLVE-BLOCK-END