from itertools import product
from collections import Counter
p=5
basis=list(product(range(2,p),repeat=2))
tests=list(product(range(1,p),range(1,p),range(p)))
M=[]
for r,t,c in tests:
 m=-t*pow(r,-1,p)%p
 def L(a,b,c):return sum(pow(i,a,p)*pow((m*i+c)%p,b,p) for i in range(p))%p
 M.append([(2*L(a,b,c)-L(a,b,c+t)-L(a,b,c-t))%p for a,b in basis])
A=[x[:] for x in M]; rank=0; piv=[]
for j in range(len(basis)):
 k=next((i for i in range(rank,len(A)) if A[i][j]),None)
 if k is None:continue
 A[rank],A[k]=A[k],A[rank]
 inv=pow(A[rank][j],-1,p); A[rank]=[v*inv%p for v in A[rank]]
 for i in range(len(A)):
  if i!=rank:
   z=A[i][j]; A[i]=[(x-z*y)%p for x,y in zip(A[i],A[rank])]
 rank+=1;piv.append(j)
print("rank",rank,"pivot monomials",[basis[j] for j in piv],"tests",len(M))
# image enumerated by independent original columns only, counts inflated by kernel.
C=Counter()
for x in product(range(p),repeat=rank):
 z=sum(sum(M[i][j]*v for j,v in zip(piv,x))%p==0 for i in range(len(M)))
 C[3*p*p-2*p+z]+=p**(len(basis)-rank)
print(sorted(C.items()))
assert sum(C.values())==p**len(basis)
