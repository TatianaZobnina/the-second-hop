"""Finite check of the proposed ReLU readout on the two encoded blocks.
This checks the switching rule, not a floating-point implementation of attention.
"""
from itertools import product


def relu(t):
    return max(0, t)


def maximum(xs):
    row = list(xs)
    while len(row) > 1:
        row = [a + relu(b - a) for a, b in zip(row[::2], row[1::2])] + (
            row[-1:] if len(row) % 2 else [])
    return row[0]


def response(pointer, table):
    n = len(pointer)
    scores = [maximum(pointer[k] - relu(pointer[k] - table[k][c])
                      for k in range(n)) for c in range(n)]
    return [relu(t - maximum([0] + scores[:c] + scores[c+1:]))
            for c, t in enumerate(scores)]


if __name__ == "__main__":
    for n in range(1, 6):
        count = 0
        for pi in product(range(n), repeat=n):
            for s in range(n):
                # Integer scales cover all orderings of the two positive amplitudes.
                for a, b in [(1, 2), (1, 1), (2, 1)]:
                    p = [a * (k == pi[s]) for k in range(n)]
                    t = [[b * (pi[k] == c) for c in range(n)] for k in range(n)]
                    got = response(p, t)
                    assert got == [min(a, b) * (c == pi[pi[s]]) for c in range(n)]
                count += 1
        print(n, count, "inputs x 3 amplitude pairs")


def layered(p, t):
    """Signed affine decoding after each ReLU layer, omitting the final M/4."""
    n = len(p)
    d = (n-1).bit_length()
    m = 1 << d
    widths = []

    def signed(x):
        return relu(x) - relu(-x)

    def pad(row):
        return row + [row[-1]] * (m-n)

    def reduce_rows(rows):
        return [[signed(v) + relu(u-v) for u, v in zip(row[::2], row[1::2])]
                for row in rows]

    rows = [pad([signed(p[k]) - relu(p[k]-t[k][c]) for k in range(n)])
            for c in range(n)]
    widths.append(3*n*n)
    for _ in range(d):
        rows = reduce_rows(rows)
        widths.append(3*n*len(rows[0]))
    z = [row[0] for row in rows]
    rows = [pad([0 if j == c else z[j] for j in range(n)]) for c in range(n)]
    for _ in range(d):
        rows = reduce_rows(rows)
        z = [signed(x) for x in z]
        widths.append(3*n*len(rows[0]) + 2*n)
    widths.append(n)
    assert len(widths) == 2*d + 2
    assert sum(widths) == 3*n*n + 6*n*(m-1) + 2*n*d + n
    return [relu(x-row[0]) for x, row in zip(z, rows)]


if __name__ == "__main__":
    from random import Random
    rng = Random(20261216)
    total = 0
    for n in (1, 2, 3, 5, 7, 9, 17, 31):
        size = n+n*n
        cases = (product((-1, 0, 1), repeat=size) if n <= 2 else
                 ([rng.randint(-5, 5) for _ in range(size)] for _ in range(100)))
        for x in cases:
            p = x[:n]
            t = [x[k:k+n] for k in range(n, size, n)]
            z = [max(min(p[k], t[k][c]) for k in range(n)) for c in range(n)]
            expected = [max(0, v-max([0]+z[:c]+z[c+1:])) for c, v in enumerate(z)]
            assert layered(p, t) == expected
            total += 1
    print(total, "signed cases and size checks")
