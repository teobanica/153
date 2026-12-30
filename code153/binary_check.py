from itertools import combinations, product
from math import comb
from random import Random
r=Random(17)
for L,M in [(2,4),(4,4),(4,8),(8,4)]:
 N=L*M;s=6
 ids=list(product(range(L),range(M)))
 for trial in range(8):
  q=[[r.randrange(s) for b in range(M)] for i in range(L)]
  E=sum((2*(q[i][b]+q[j][c]-q[i][c]-q[j][b]))%s==0 for i,j in combinations(range(L),2) for b,c in combinations(range(M),2))
  d=0
  for u,v in ids:
   seen=set()
   for i,b in ids:
    if (i,b) in seen:continue
    j,c=i^u,b^v
    seen.update([(i,b),(j,c)])
    total=0 if (i,b)==(j,c) else 2*(q[i][b]+q[j][c]-q[i][c]-q[j][b])
    d+=total%s==0
  def D(row,col):
   i,a=row;j,b=col
   return (q[i][b]+(s//2)*((i&j).bit_count()+(a&b).bit_count()))%s
  R=sum((D(x,y)+D(z,w)-D(x,w)-D(z,y))%s==0 for x,z in combinations(ids,2) for y,w in combinations(ids,2))
  base=(L*comb(M,2)+M*comb(L,2))*2*comb(N//2,2)-N*comb(L,2)*comb(M,2)
  assert d==N*(L+M)//2+2*E
  assert R==base+N*N*E//2
 print(L,M,"8 trials pass")
