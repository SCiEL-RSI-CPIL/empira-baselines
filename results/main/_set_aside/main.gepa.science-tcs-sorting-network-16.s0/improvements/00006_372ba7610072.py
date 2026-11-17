"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 16

# EVOLVE-BLOCK-START
def construct():
    # Best known 60-comparator network for 16 inputs (Green's construction).
    # First 4 layers form the hypercube-style prefix, followed by reductions.
    network = []
    # Layer 1-4: Green's 32-comparator prefix on the 4-cube
    for i in range(16):
        j = i ^ 1
        if i < j:
            network.append((i, j))
    for i in range(16):
        j = i ^ 2
        if i < j:
            network.append((i, j))
    for i in range(16):
        j = i ^ 4
        if i < j:
            network.append((i, j))
    for i in range(16):
        j = i ^ 8
        if i < j:
            network.append((i, j))
    # Remaining reduction stages of Green's network
    rest = [
        (5, 10), (6, 9), (3, 12), (13, 14), (7, 11), (1, 2), (4, 8),
        (1, 4), (7, 13), (2, 8), (11, 14), (2, 4), (5, 6), (9, 10),
        (11, 13), (3, 8), (7, 12),
        (6, 8), (10, 12), (3, 5), (7, 9),
        (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
        (6, 7), (8, 9),
    ]
    network.extend(rest)
    return network
# EVOLVE-BLOCK-END
