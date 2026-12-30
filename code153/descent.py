"""Independent weighted cycles and Galois path tests. Python 3.10+."""
from itertools import product
from math import gcd

def space(p,k):
    return list(product(range(p),repeat=k))

def add(x,r,a,p):
    return tuple((i+a*j)%p for i,j in zip(x,r))

def counts(p,k,h,l,s,q,rational=True):
    points=list(product(space(p,k),space(h,l)))
    table={(i,b):q(i,b)%s for i,b in points}
    units=[(u,pow(u,-1,s)) for u in range(1,s) if gcd(s,u)==1] if rational else []
    d=dq=0
    for r,t in points:
        def step(x,a):
            i,b=x
            j,c=add(i,r,-a,p),add(b,t,a,h)
            return (j,c),(table[x]+table[j,c]-table[j,b]-table[i,c])%s
        unseen=set(points)
        while unseen:
            v=next(iter(unseen))
            path=[]
            weights=[]
            while v in unseen:
                unseen.remove(v)
                path.append(v)
                v,e=step(v,1)
                weights.append(e)
            assert v==path[0]
            if sum(weights)%s:
                continue
            d+=1
            def compatible():
                for j,x in enumerate(path):
                    for u,a in units:
                        y,e=step(x,a)
                        a0=a%len(path)
                        assert y==path[(j+a0)%len(path)]
                        if (sum((weights*2)[j:j+a0])-u*e)%s:
                            return False
                return True
            if rational and compatible():
                dq+=1
    return (d,dq) if rational else d

def squares(i):
    return sum(u*u for u in i)

def dot(i,j):
    return sum(u*v for u,v in zip(i,j))

def endpoint(witness,choose):
    pts=list(product(space(3,2),repeat=2))
    total=0
    for i,a in pts:
        e=[(dot(i,j)+dot(a,b)+squares(i)*squares(b)+witness(j,b))%3 for j,b in pts]
        total+=choose(e.count(t) for t in range(3))
    return total

def check(order,result,expected):
    assert result==expected,(order,result,expected)
    print(order,result)

check(6,counts(2,1,3,1,12,lambda i,b:3*i[0]*(b[0]==1)),(15,13))
check(9,counts(3,1,3,1,12,lambda i,b:3*(i==b and any(i))),(23,21))
for p in (5,7):
    check(p*p,counts(p,1,p,1,p,lambda i,b:squares(i)*squares(b)),
          (p**3+p*p-p,3*p*p-2*p))
check(72,counts(2,3,3,2,6*9**7,lambda i,b:0 if not any(i) else
                (3*b[0]+b[1])*9**(4*i[0]+2*i[1]+i[2]-1),False),1188)
assert 72*16==1152<1188
check(81,counts(3,2,3,2,3,lambda i,b:squares(i)*squares(b)),(513,513))
check('row extrema',(endpoint(lambda j,b:j[0]*j[1]+(1-j[1]**2)*squares(b),min),
                     endpoint(lambda j,b:-dot(j,b),max)),(1701,2673))
for p in (3,5,7,11,13):
    def q(i,b):
        return sum(x*x*pow(y,p-1,p) for x,y in zip(i,b))%p
    n=p**4
    z=sum(q(i,b)==0 for i,b in product(space(p,2),repeat=2))
    d=n+(z-1)*(n//p)
    lower=(n*n-(p-1)*n*p*p)//p
    assert z*p*p<=(2*p-1)*n and d<lower
    if p==3:
        assert counts(p,2,p,2,p,q)==(d,d)
    if p==5:
        assert counts(p,2,p,2,p,q,False)==d
    print('level',p,'order',n,'Z',z,'defect',d,'lower bound for ones',lower)
