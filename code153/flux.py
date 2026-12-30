"""Order 25 dual incidence check by generating the subspaces, not testing symmetry."""
import numpy as np
from itertools import combinations_with_replacement
from collections import Counter
from pathlib import Path
x=np.arange(5)
# A basis of affine dependencies supported on {0,1,i}, i=2,3,4.
V=np.array([[i-1,-i]+[int(k==i) for k in range(2,5)] for i in range(2,5)])
assert not np.any(V@np.stack([x**0,x]).T%5)
B=np.array([np.outer(a,b) for a in V for b in V]).reshape(9,25)
D=np.array([np.outer(a,b)+np.outer(b,a) for a,b in combinations_with_replacement(V,2)]).reshape(6,25)
def digits(n,k):
    return (np.asarray(n)[:,None]//(5**np.arange(k))%5).astype(np.int16)
S=(digits(np.arange(1,5**6),6)@D%5).reshape(-1,5,5)
def key(T):
    # restriction to 2,3,4 in each coordinate determines the whole frequency
    return T[:,2:,2:].reshape(-1,9)@(5**np.arange(9))
A=np.zeros(5**9,dtype=np.int32)
R=A.copy()
for m in range(1,5):
    for t in range(5):
        perm=np.argsort((m*x+t)%5)
        R[key(S[:,:,perm])]+=1
        for j in (1,2):
            I=np.eye(5,dtype=int)
            L=2*I-np.roll(I,j,1)-np.roll(I,-j,1)
            A[key(np.arange(1,5)[:,None,None]*L[:,perm]%5)]+=1
assert int(R.sum())==20*(5**6-1) and int(A.sum())==160
assert np.all(R[A!=0]==6) and A.max()==1
hist=Counter()
for i in range(0,5**9,5**7):
    u=digits(np.arange(i,i+5**7),9)
    w=np.count_nonzero(u@B.astype(np.int16)%5,axis=1)
    sl=slice(i,i+5**7)
    hist.update(zip(w.tolist(),R[sl].tolist(),A[sl].tolist()))
rows=['weight symmetric graph count']+['%d %d %d %d'%(*k,hist[k]) for k in sorted(hist)]
assert rows==Path('flux_gpu.txt').read_text().splitlines()[1:]
print('\n'.join(rows))
