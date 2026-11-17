"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 16

# EVOLVE-BLOCK-START
def construct():
    # Green's 60-comparator network for 16 inputs (Knuth, TAOCP Vol. 3).
    # First 32 comparators: 4-dimensional hypercube pattern (depth 4).
    pairs = []
    # Layer 1: distance 1 pairs
    for i in range(0, 16, 2):
        pairs.append((i, i + 1))
    # Layer 2: distance 2 across quartets
    for base in range(0, 16, 4):
        pairs.append((base, base + 2))
        pairs.append((base + 1, base + 3))
    # Layer 3: distance 4 across octets
    for base in range(0, 16, 8):
        for k in range(4):
            pairs.append((base + k, base + k + 4))
    # Layer 4: distance 8 across halves
    for k in range(8):
        pairs.append((k, k + 8))
    # Remaining 28 comparators completing Green's sorting filter.
    tail = [
        (5, 10), (6, 9), (3, 12), (13, 14), (7, 11), (1, 2), (4, 8),
        (1, 4), (7, 13), (2, 8), (11, 14), (5, 6), (9, 10),
        (2, 4), (11, 13), (3, 8), (7, 12),
        (6, 8), (10, 12), (3, 5), (7, 9),
        (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
        (6, 7), (8, 9),
    ]
    pairs.extend(tail)
    return pairs
# EVOLVE-BLOCK-END
