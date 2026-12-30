"""Exhaustive level-five comparison of two symmetric examples in Section 8."""
from itertools import combinations
p = 5
triples = [[(a,b-c),(b,c-a),(c,a-b)] for a,b,c in combinations(range(p),3)]
def stats(q):
    E=sum(sum(u*v*q(i,y) for i,u in A for y,v in B)%p==0
          for A in triples for B in triples)
    counts=[]
    for r in range(1,p):
        real=rational=0
        for t in range(1,p):
            for c in range(p):
                A=[[q(-r*x,c+t*y)%p for y in range(p)] for x in range(p)]
                def D(x,y):
                    return A[x][x]+A[y][y]-A[x][y]-A[y][x]
                g=[0]
                for x in range(p):
                    g.append((g[-1]+D(x,(x+1)%p))%p)
                if g[p]==0:
                    real+=1
                    rational+=all((D(x,y)-(y-x)*(g[y]-g[x]))%p==0
                                  for x,y in combinations(range(p),2))
        counts.append((real,rational))
    print("Triple pairs",E,"mixed by r",counts)
    return E, counts
assert stats(lambda x,y:x*x*y**4+x**4*y*y+x**4*y**4)==(24,[(4,0),(8,0),(8,0),(4,0)])
assert stats(lambda x,y:x**3*y**4+x**4*y**3)==(24,[(8,1)]*4)
