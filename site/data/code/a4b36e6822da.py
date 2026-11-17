"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
N = 16

# EVOLVE-BLOCK-START
def construct():
    # Batcher's odd-even mergesort network for 16 wires (60 comparators, depth 10).
    # Built recursively: sort each half, then odd-even merge.
    network = []

    def oddeven_merge(lo, n, r):
        step = r * 2
        if step < n:
            oddeven_merge(lo, n, step)
            oddeven_merge(lo + r, n, step)
            for i in range(lo + r, lo + n - r, step):
                network.append((i, i + r))
        else:
            network.append((lo, lo + r))

    def oddeven_mergesort(lo, n):
        if n > 1:
            m = n // 2
            oddeven_mergesort(lo, m)
            oddeven_mergesort(lo + m, m)
            oddeven_merge(lo, n, 1)

    oddeven_mergesort(0, N)
    return network
# EVOLVE-BLOCK-END
