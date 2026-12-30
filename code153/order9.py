"""Exact law for two representatives in order 9 (Section 8)."""
from itertools import product
from math import comb, prod

labels = list(product(range(3), repeat=2))


def law(d):
    # The independent column phases can be normalized by one common phase.
    D = [[(i*j+a*b+d*i*i*b*b)%3 for j,b in labels] for i,a in labels]
    base = 3**18
    weights = [base**a for a in range(10)]
    count = 0
    for digits in product(range(3), repeat=8):
        columns = (0,)+digits
        factors = []
        for row in D:
            mult = [0,0,0]
            for a,b in zip(row,columns):
                mult[(a+b)%3] += 1
            factors.append(sum(weights[x] for x in mult))
        count += prod(factors)
    # The coefficients sum to 3**17 < base, so no carries occur.
    values = [count//base**j % base for j in range(82)]
    assert sum(values) == 3**17
    support = [i for i,n in enumerate(values) if n]
    sums = [sum(comb(i,k)*n for i,n in enumerate(values)) for k in range(10)]
    print("d =",d,"support endpoints",min(support),max(support))
    print("Counts:",[(i,values[i]) for i in support])
    print("Unnormalized binomial moments:",sums)
    return (min(support),max(support)), sums


if __name__ == "__main__":
    low,a = law(0)
    high,b = law(1)
    assert low == (9,45) and high == (12,45)
    assert a[:9] == b[:9]
    assert a[9]-b[9] == 3**15
    print("First difference in binomial moments: order 9, gap 1/9.")
