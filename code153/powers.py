"""Section 2. Compare the forbidden powers with direct sums on the cell orbits."""
from collections import Counter
from itertools import product


def extra(n, p, generators):
    # Work in Z_n^2. Theorem 2.5 permits the smaller component order p.
    points = list(product(range(n), repeat=2))
    color = {}
    for u in points:
        if u in color:
            continue
        color[u] = u
        stack = [u]
        while stack:
            x, y = stack.pop()
            for a,b,c,d in generators:
                w = ((a*x+b*y)%n, (c*x+d*y)%n)
                if w not in color:
                    color[w] = u
                    stack.append(w)
    # Multiply both coordinates by the same unit to normalize the larger component.
    m = 1
    while m < n:
        for t in range(n//p, n, n//p):
            for r,s in sorted({(m,t),(t,m)}):
                seen = set()
                for u,v in points:
                    if (u,v) in seen:
                        continue
                    count = Counter()
                    x,y = u,v
                    while (x,y) not in seen:
                        seen.add((x,y))
                        count[color[x,y]] += 2
                        count[color[(x+r)%n,y]] -= 1
                        count[color[(x-r)%n,y]] -= 1
                        x,y = (x+r)%n, (y+s)%n
                    if not any(count.values()):
                        return True
        m *= p
    return False


swap = (0,1,1,0)
rot = (0,-1,1,0)
examples = [
    ('swap', [swap], []),
    ('minus I', [(-1,0,0,-1)], [4]),
    ('reflection', [(1,1,0,-1)], [8]),
    ('quarter-turn', [rot], [4,5]),
    ('signed permutations', [rot,swap], [4,5]),
    ('third-turn', [(0,1,-1,-1)], [9]),
    ('sixth-turn', [(0,-1,1,1)], [4,7,9,13]),
    ('conjugate quarter-turn', [(7,5,-10,-7)], [4,25]),
]
if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    for name, gens, expected in examples:
        found = []
        for p, powers in [(2,[2,4,8]),(3,[3,9]),(5,[5,25]),(7,[7]),(11,[11]),(13,[13])]:
            first = None
            for n in powers:
                actual = extra(n,p,gens)
                if actual and first is None:
                    first = n
                    found.append(n)
                assert actual == any(n % h == 0 for h in expected), (name,n,actual)
        assert sorted(found) == expected
        print(name, sorted(found))
