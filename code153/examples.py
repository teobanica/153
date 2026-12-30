"""Direct checks of the individual examples of Sections 4-7.
Integer operations, NumPy and Python 3.10+ with assertions enabled.
"""
from itertools import product, combinations
from math import gcd
import numpy as np


def group(p, k):
    return list(product(range(p), repeat=k))


def add(x, y, p, a=1):
    return tuple((u+a*v) % p for u, v in zip(x, y))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def f(x):
    return dot(x, x)


def matrix(p, k, r, l, Q, level):
    pairs = list(product(group(p, k), group(r, l)))
    assert level % p == level % r == 0
    return np.array([[(dot(i, j)*(level//p)+dot(a, b)*(level//r)+Q(i,b)) % level
                      for j,b in pairs] for i,a in pairs], dtype=np.int64)


def orbit_count(p,k,r,l,Q,level):
    G, H = group(p,k), group(r,l)
    fixed, mixed = 0, 0
    for d,t in product(G,H):
        seen = set()
        for start in product(G,H):
            if start in seen:
                continue
            i,b = start
            total = 0
            while (i,b) not in seen:
                seen.add((i,b))
                j,c = add(i,d,p,-1),add(b,t,r)
                total += Q(i,b)+Q(j,c)-Q(j,b)-Q(i,c)
                i,b = j,c
            assert (i,b) == start
            if total % level == 0:
                if any(d) and any(t):
                    mixed += 1
                else:
                    fixed += 1
    return fixed,mixed


def rank_mod(A,p):
    A = np.asarray(A,dtype=np.int32) % p
    k = 0
    for j in range(A.shape[1]):
        rows, = np.nonzero(A[k:,j])
        if not len(rows):
            continue
        i = k+rows[0]
        if i != k:
            A[[i,k]] = A[[k,i]]
        A[k,j:] = A[k,j:]*pow(int(A[k,j]),p-2,p) % p
        rest = np.flatnonzero(A[k+1:,j])+k+1
        if len(rest):
            A[rest,j:] = (A[rest,j:]-A[rest,j,None]*A[k,j:]) % p
        k += 1
    return k


def direct_bounds(E,level):
    # Work in the dephased coordinates and restore the 2N-1 trivial phases.
    # A primitive level-th root is sent to a primitive root in F_61.
    p = 61
    assert (p-1) % level == 0
    z = next(w for w in range(2,p) if pow(w,level,p)==1 and
             all(pow(w,j,p)!=1 for j in range(1,level)))
    n = len(E)
    rows, result = [], []
    ks = [1,level-1]+[k for k in range(2,level-1) if gcd(k,level)==1]
    for k in ks:
        power = np.array([pow(z,k*j,p) for j in range(level)],dtype=np.int32)
        for i,j in combinations(range(n),2):
            ratios = power[(E[i]-E[j]) % level]
            assert sum(map(int,ratios)) % p == 0
            v = np.zeros((n,n),dtype=np.int32)
            v[i] = ratios
            v[j] = -ratios
            rows.append(v[1:,1:].ravel())
        if k == level-1 or k == ks[-1]:
            result.append(n*n-rank_mod(rows,p))
    return tuple(result)


def verify(label,p,k,r,l,Q,level,expect,rank=None):
    counts = orbit_count(p,k,r,l,Q,level)
    assert counts == expect, (label,counts)
    print(label, 'axis + mixed =', *counts, 'total', sum(counts))
    if rank is not None:
        E = matrix(p,k,r,l,Q,level)
        bounds = direct_bounds(E,level)
        print('  direct upper bounds for d and d_Q:',bounds)
        assert bounds == rank


def test_tables():
    # Test the two different symmetries separately on the actual tables.
    for p,k in [(3,2),(5,1),(7,1),(11,1),(13,1)]:
        V=group(p,k)
        for i,b in product(V,V):
            q=lambda x,y:f(x)*f(y)%p
            assert q(i,b)==q(b,i)==q(b,tuple(-u%p for u in i))
    # The order nine counterexample uses only the signed interchange.
    q=lambda x,y:3*(x==y and x!=0)
    assert all(q(i,j)==q(j,i) for i,j in product(range(3),repeat=2))
    assert q(1,1)!=q(1,2)
    print('Table symmetries verified.')


def endpoints():
    V = group(3,2)
    I = list(product(V,V))
    E = matrix(3,2,3,2,lambda i,b:f(i)*f(b),3)
    col = [j[0]*j[1]+(1-j[1]**2)*f(b) for j,b in I]
    row = [i[0]*i[1]+f(a)*pow(1+i[1]**2,-1,3) for i,a in I]
    low = (E+np.array(row)[:,None]+np.array(col))%3
    col = [-dot(j,b) for j,b in I]
    row = [-dot(a,i)-f(i)**2 for i,a in I]
    high = (E+np.array(row)[:,None]+np.array(col))%3
    for M,counts in [(low,[21,30,30]),(high,[33,24,24])]:
        for u in M:
            assert list(np.bincount(u,minlength=3))==counts
        print('Endpoint',int((M==0).sum()))


def main():
    verify('Order 6',2,1,3,1,lambda i,b:3*i[0]*(b[0]==1),12,
           (13,2),(15,13))
    verify('Order 9, diagonal i',3,1,3,1,lambda i,b:3*(i==b and any(i)),12,
           (21,2),(23,21))
    for e,extra in [(0,12),(6,4),(3,0),(4,0)]:
        verify('Order 9, circle exponent '+str(e)+'/12',3,1,3,1,
               lambda i,b:e*any(i)*any(b),12,(21,extra))
    for p in (5,7,11,13):
        verify('Prime '+str(p),p,1,p,1,lambda i,b:f(i)*f(b),p,
               (3*p*p-2*p,p*(p-1)**2),(145,65) if p==5 else None)
        for i,b,d,t in product(range(p),repeat=4):
            def delta(x,y,h,v):
                return (x*x-(x-h)**2)*(y*y-(y+v)**2)
            diff=delta(i,b,d,t)+delta(i-d,b+t,d,t)-delta(i,b,2*d,2*t)*pow(2,-1,p)
            assert (diff-2*d*d*t*t)%p==0
    G,H=group(2,3),group(3,2)
    def digits(i,b):
        return 0 if i==G[0] else H.index(b)*9**(G.index(i)-1)
    verify('Order 72',2,3,3,2,digits,6*9**7,(516,672))
    assert sum(8*9**k for k in range(7))==9**7-1
    assert 72*(8+9-1)==1152<1188
    verify('Order 81',3,2,3,2,lambda i,b:f(i)*f(b),3,(513,0))
    assert (81**2-2*9**3)//3==1701>513
    endpoints()
    test_tables()

    print('All checks passed.')


if __name__=='__main__':
    main()
