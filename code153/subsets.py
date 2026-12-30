"""Divisor check and direct verification of both rectangle orientations, p=5."""
from itertools import product,combinations
from math import isqrt,comb
import numpy as np
for j in range(-33,-4,2):
    for u in range(3,9*j*j+1,4):
        if 9*j*j%u or (3*u+j)%14:continue
        r=(3*u+j)//14
        if not 0<4*r<u+2 or 9*r*r%u:continue
        t=(u+2)**2-4*(u+3)*r
        assert isqrt(t)**2!=t
        print(j,u,r,t)
p=5
b=np.array([v for v in product(range(1,p),repeat=4) if sum(v)%p==0])
weights=1-np.sum((b[:,0,None]+b[:,1:])%p==0,axis=1)
assert sum(weights)==(p-1)*(p*p-6*p+6)
G=np.array(list(product(range(p),repeat=2)))
X=np.array(list(product(range(p*p),repeat=3)))
first=[]
for k,a in [(2,1),(1,2)]:
    f=(np.arange(p)<k).astype(int)
    c=k*(p-k)
    D=c*(p-2)//2
    U=comb(p,4)-comb(k,4)-comb(p-k,4)
    E=sum(comb(int(np.sum(f*(1-np.roll(f,h)))),2) for h in range(1,p))
    Z=c*(p*p-4*p+5-c)//2-E
    count=0
    for x in combinations(range(p),4):
        v=np.array(x)
        count+=int(weights@((b@v%p==0)&(b@f[v]%p!=0)))
    assert count==(p-1)*(p*U-(p-3)*D-Z)
    # Ordered rows with repeats allowed and excluded, solving linearly for x_4.
    P=(G[:,0]**2-a*G[:,1]**2)%p
    total=0
    for coeff,w in zip(b,weights):
        y=-pow(int(coeff[3]),-1,p)*np.einsum('i,jik->jk',coeff[:3],G[X])%p
        z=np.column_stack([X,p*y[:,0]+y[:,1]])
        fail=P[z]@coeff%p!=0
        assert int(sum(fail))==(p*p)**3*(p-1)*(p*p-1)//p**3
        distinct=np.all(np.diff(np.sort(z,axis=1),axis=1)>0,axis=1)
        total+=int(w)*int(np.count_nonzero(distinct & fail))
    first.append((D,total))
    print(k,count,total)
full=(p*p)**3*(p-1)*(p*p-1)//p**3*int(sum(weights))
assert first[0][0]*(first[0][1]-full)==first[1][0]*(first[1][1]-full)
