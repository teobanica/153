"""Order 25. Count fixed tables in the nine-dimensional quotient over F_5."""
from itertools import product
from math import comb


def rank5(rows):
    a = [list(row) for row in rows]
    rank = 0
    for col in range(len(a[0])):
        k = next((i for i in range(rank, len(a)) if a[i][col] % 5), None)
        if k is None:
            continue
        a[rank], a[k] = a[k], a[rank]
        pivot = a[rank]
        inv = pow(pivot[col], -1, 5)
        for i in range(rank + 1, len(a)):
            factor = inv * a[i][col] % 5
            a[i] = [(x - factor * y) % 5 for x, y in zip(a[i], pivot)]
        rank += 1
    return rank


def substitution(a, b):
    # Matrix of f(x) -> f(a*x+b) modulo affine functions.
    return [[0 if j < i else comb(j, i) * a**i * b**(j-i) % 5
             for j in (2, 3, 4)] for i in (2, 3, 4)]


def burnside():
    affine = [substitution(a, b) for a, b in product(range(1, 5), range(5))]
    pairs = list(product(range(3), repeat=2))
    names = ('affine', 'with transpose', 'with Galois', 'with both')
    counts = [0] * 4
    sums = [0] * 4
    for a, b, s, t in product(affine, affine, range(1, 5), (0, 1)):
        rows = [[s * (a[j][u]*b[i][v] if t else a[i][u]*b[j][v])
                 - int((i, j) == (u, v)) for u, v in pairs] for i, j in pairs]
        fixed = 5**(9-rank5(rows))
        for k, keep in enumerate((s == 1 and not t, s == 1, not t, True)):
            if keep:
                counts[k] += 1
                sums[k] += fixed
    for label, n, f, expected in zip(names, counts, sums, (5536, 3178, 1416, 816)):
        if f != n * expected:
            raise ValueError((label, n, f))
        print(label, 'group order', n, 'fixed point sum', f, 'orbits', f//n)


if __name__ == "__main__":
    burnside()
