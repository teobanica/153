"""Compute all binomial moments by two different counts."""
from collections import Counter
from itertools import combinations, product
from math import comb
from fractions import Fraction


def laws(A,s):
    n=len(A)
    counts=Counter()
    # Fix the first row multiplier at 1 using the redundant global phase.
    for phases in product(range(s),repeat=2*n-1):
        a,b=(0,)+phases[:n-1],phases[n-1:]
        ones=sum((a[i]+b[j]+A[i][j])%s==0
                 for i in range(n) for j in range(n))
        counts[ones]+=1
    total=s**(2*n-1)
    direct=[Fraction(sum(v*comb(l,k) for l,v in counts.items()),total)
            for k in range(n*n+1)]

    cells=list(product(range(n),repeat=2))
    graph=[]
    for k in range(n*n+1):
        terms=Counter()
        for E in combinations(cells,k):
            # Maintain components and potentials modulo s. At each joining
            # add a common amount on one side and subtract it on the other.
            C=list(range(2*n))
            V=[0]*(2*n)
            joins=0
            for i,j in E:
                w=(-A[i][j]-V[i]-V[n+j])%s
                if C[i]==C[n+j]:
                    if w:
                        break
                else:
                    joins+=1
                    old=C[i]
                    for a in range(2*n):
                        if C[a]==old:
                            C[a]=C[n+j]
                            V[a]+=w if a<n else -w
            else:
                terms[joins]+=1
        graph.append(sum(Fraction(v,s**d) for d,v in terms.items()))
    assert direct==graph
    rectangles=sum((A[i][j]+A[u][v]-A[i][v]-A[u][j])%s==0
                   for i,u in combinations(range(n),2)
                   for j,v in combinations(range(n),2))
    assert graph[4]==Fraction(comb(n*n,4)-comb(n,2)**2+s*rectangles,s**4)
    print("N =",n,"level",s,"balanced rectangles",rectangles,
          "moments checked",len(graph),"law counts",sorted(counts.items()))


if __name__=="__main__":
    laws([[i*j%3 for j in range(3)] for i in range(3)],3)
    pairs=list(product(range(2),repeat=2))
    for e in (1,2):
        laws([[(3*(i*j+a*b)+e*i*b)%6 for j,b in pairs] for i,a in pairs],6)
