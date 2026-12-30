"""Exact zero probabilities for small deformed Fourier products (Section 11).
Inspired by the independent checks in Claude's report. Python 3.10+ and NumPy.
The output lists G, H by cyclic factors, the interior of the dephased exponent
table in row order, balanced rectangle count, both defects and s^(2N-1) Pr(L=0).
"""
from collections import defaultdict
from itertools import combinations, product
from math import gcd
import numpy as np


def group(factors, s):
    G = list(product(*(range(k) for k in factors)))
    assert all(s % k == 0 for k in factors)
    pair = np.array([[sum((s//k)*a*b for a,b,k in zip(i,j,factors)) % s for j in G] for i in G])
    shifts = [[G.index(tuple((x+y)%k for x,y,k in zip(i,j,factors))) for i in G] for j in G]
    return pair, shifts


def tables(G, H, s):
    # Dephase, add characters to each row and column, translate labels and rescale by units.
    A, left = G
    B, right = H
    m, n = len(A), len(B)
    shift = [np.outer(a, np.arange(n)==b) for a in A[1:] for b in range(1,n)]
    shift += [np.outer(np.arange(m)==i,b) for i in range(1,m) for b in B[1:]]
    units = [u for u in range(2,s) if gcd(s,u)==1]
    trans = [(g,range(n)) for g in left[1:]] + [(range(m),h) for h in right[1:]]
    for k,target in [(m,0),(n,1)]:
        relabel = ([(0,2,1,3),(0,1,3,2)] if target==0 and m==4 and set(A.ravel())=={0,s//2} else [tuple(-x % k for x in range(k))])
        for p in relabel:
            trans.append((list(p),range(n)) if target==0 else (range(m),list(p)))
    seen = set()
    for v in product(range(s),repeat=(m-1)*(n-1)):
        start = bytes(v)
        if start in seen:
            continue
        seen.add(start)
        q = np.zeros((m,n),dtype=int)
        q[1:,1:] = np.array(v).reshape(m-1,n-1)
        yield q.copy()
        stack = [start]
        while stack:
            q[1:,1:] = np.frombuffer(stack.pop(),dtype=np.uint8).reshape(m-1,n-1)
            images = [q+d for d in shift]+[u*q for u in units]
            for g,h in trans:
                w = q[g][:,h]
                images.append(w-w[:1]-w[:,:1]+w[0,0])
            for w in (np.array(images)[:,1:,1:]%s).astype(np.uint8):
                key = w.tobytes()
                if key not in seen:
                    seen.add(key)
                    stack.append(key)
    assert len(seen)==s**((m-1)*(n-1))


def defects(G,H,q,s):
    # Cycle weights and all unit rescalings, Sections 1 and 5.
    _,addi = G
    _,addb = H
    m,n = q.shape
    d = dq = 0
    for r,t in product(range(m),range(n)):
        def step(x):
            i,b = x
            return addi[r].index(i),addb[t][b]
        def w(x,y):
            (i,b),(k,c) = x,y
            return int(q[i,b]+q[k,c]-q[k,b]-q[i,c])
        points = set(product(range(m),range(n)))
        while points:
            cycle = [min(points)]
            while True:
                points.remove(cycle[-1])
                y = step(cycle[-1])
                if y==cycle[0]:
                    break
                cycle.append(y)
            l = len(cycle)
            e = [w(cycle[j], cycle[(j+1)%l]) for j in range(l)]
            if sum(e)%s:
                continue
            d += 1
            # A full turn contributes zero, so reduce path lengths modulo l.
            dq += all((sum((e+e)[j:j+a%l])-u*w(cycle[j],cycle[(j+a)%l]))%s==0
                      for u in range(1,s) if gcd(u,s)==1 for a in [pow(u,-1,s)] for j in range(l))
    return d,dq


def rectangles(E, s):
    return sum(int((h*(h-1)//2).sum()) for i,j in combinations(range(len(E)),2)
               for h in [np.bincount((E[i]-E[j])%s)])


def count0(G,H,q,s):
    # First column shift is zero. Common translation of j allows one representative
    # per orbit for the first block. Translation of a in H fixes the next block's
    # first shift modulo s/n, since H is cyclic in all nontrivial cases.
    A, left = G
    B, _ = H
    m,n = q.shape
    assert n in (2,3) and B[1,1]==s//n
    assert s**(2*m*n-1) < 2**63
    pop = np.array([i.bit_count() for i in range(1<<s)],dtype=np.uint8)
    masks = []
    for b in range(n):
        X = np.array(list(product(range([1,s//n,s][b]),*[range(s)]*(m-1))))
        if b==0:
            power = s**np.arange(m-1)
            code = X[:,1:]@power
            same = np.array([((X[:,p[1:]]-X[:,p[:1]])%s)@power for p in left])
            keep = same.min(0)==code
            mult = (m//(same==code).sum(0))[keep]
            X = X[keep]
            assert sum(mult)==s**(m-1)
        # The negative of each row shift must avoid all residues in each block.
        T = (A[:,None,:]+X[None,:,:])%s
        forbid = np.bitwise_or.reduce(1<<T,axis=2)
        shift = ((q[:,b,None]+B[:,b])%s).reshape(-1,1)
        rotated = np.repeat(forbid,n,axis=0)
        allowed = ((1<<s)-1) ^ (((rotated<<shift)|(rotated>>(s-shift))) & ((1<<s)-1))
        masks.append(allowed.astype(np.uint16))
    total = 0
    for i in range(0,len(mult),16):
        W = masks[0][:,i:i+16,None] & masks[1][:,None,:]
        weights = np.broadcast_to(mult[i:i+16,None], W.shape[1:])
        if n==3:
            good = W.all(0)
            W = W[:,good][:,:,None] & masks[2][:,None,:]
            weights = weights[good]
        else:
            weights = mult[i:i+16]
        total += int(np.dot(weights,pop[W].prod(axis=0,dtype=np.int64).sum(1)))
    return n*total


def test(N,s,pairs):
    byR, byZero = defaultdict(set), defaultdict(set)
    size = 0
    for g,h in pairs:
        G,H = group(g,s),group(h,s)
        for q in tables(G,H,s):
            d = defects(G,H,q,s)
            E = (G[0][:,None,:,None]+H[0][None,:,None,:]+q[:,None,None,:]).reshape(N,N)
            r = rectangles(E,s)
            z = count0(G,H,q,s)
            if N==4:
                # A direct check without column symmetries.
                raw = 0
                for choices in product(range(s),repeat=N-1):
                    D = (E+np.array((0,)+choices))%s
                    raw += int(np.prod([s-len(set(row)) for row in D]))
                assert raw==z
            assert 0<=z<=s**(2*N-1)
            byR[r].add(d)
            byZero[z].add(d)
            size += 1
            print(N,s,g,h,q[1:,1:].ravel().tolist(),r,d,z)
    mixed = sum(len(A)>1 for A in byZero.values())
    print('N,s,representatives,rectangle counts,mixed counts,zero counts,mixed zero counts')
    print(N,s,size,len(byR),sum(len(A)>1 for A in byR.values()),len(byZero),mixed,flush=True)
    assert mixed==0
    if (N,s)==(12,6):
        assert byR[756]=={(40,40),(44,44)}


def main():
    # Up to transpose. Products with a trivial factor are already covered.
    # Split abelian groups arise at q=0. For a cyclic group of order mn
    # write row i+m*a, column b+n*j to obtain q[i,b]=s*i*b/(mn).
    for s in (4,8,12):
        test(4,s,[((2,),(2,))])
    for s in (6,12):
        test(6,s,[((3,),(2,))])
    for s in (4,8):
        test(8,s,[((4,),(2,)),((2,2),(2,))])
    for s in (6,9):
        test(9,s,[((3,),(3,))])
    test(12,6,[((6,),(2,)),((2,2),(3,))])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    main()
