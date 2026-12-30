"""Count generic defect by direct orbit exponents and by the formula."""
from collections import Counter
from itertools import product
from math import gcd,lcm

def defects(mod):
    # Compare unrestrained, symmetric and quarter-turn tables by exact counts.
    G=list(product(*(range(n) for n in mod)))
    neg=lambda x:tuple(-i % n for i,n in zip(x,mod))
    add=lambda x,y:tuple((i+j)%n for i,j,n in zip(x,y,mod))
    order=lambda x:lcm(*(n//gcd(i,n) for i,n in zip(x,mod)))
    def label(x,y):
        return ((x,y),min((x,y),(y,x)),min((x,y),(neg(y),x),
                                          (neg(x),neg(y)),(y,neg(x))))
    labels={(x,y):label(x,y) for x in G for y in G}
    counts=[0]*3
    base=0
    for r,t in product(G,repeat=2):
        if gcd(order(r),order(t))==1:
            base+=len(G)**2//(order(r)*order(t))
        seen=set()
        for cell in labels:
            if cell in seen: continue
            x,y=cell
            E=[Counter() for _ in counts]
            while (x,y) not in seen:
                seen.add((x,y))
                X,Y=add(x,neg(r)),add(y,t)
                for c,d in (((x,y),2),((X,y),-1),((x,Y),-1)):
                    for k,L in enumerate(labels[c]): E[k][L]+=d
                x,y=X,Y
            for k,e in enumerate(E): counts[k]+=int(not any(e.values()))
    assert counts[:2]==[base,base]

    doubles=set(add(x,x) for x in G)
    h=sum(2%order(x)==0 for x in G)
    early=sum(h*h//(1 if r in doubles and t in doubles else 2)
              for r,t in product(G,repeat=2)
              if gcd(order(r),order(t))==2 and (r in doubles or t in doubles))
    c2=sum(order(r)==2 for r in doubles)
    c4=sum(order(r)==4 for r in doubles)
    fives=sum(order(r)==5 for r in G)
    predicted=base+early+h*c2+2*h*c4+4*h*fives
    assert counts[2]==predicted,(mod,counts,predicted)
    print("G =",mod,"generic defects [free, symmetric, quarter-turn]",counts)


if __name__=="__main__":
    for m in ((2,),(3,),(4,),(5,),(6,),(2,2),(3,3),(7,),(9,),(11,),(15,),(5,5),(25,),
              (8,),(10,),(12,),(2,4),(2,8),(4,4),(16,),(18,),(20,),(24,),(2,2,2),(3,4)):
        defects(m)
