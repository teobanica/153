"""Exact separation for order 25 at level 5. Only integers, Python 3.10+ and NumPy."""
from pathlib import Path
import numpy as np
n=5**9
u=(np.arange(n,dtype=np.int32)[:,None]//(5**np.arange(9,dtype=np.int32))%5).astype(np.int16)
x=np.arange(5)
v=np.array([x**i%5 for i in range(3)])
w=np.kron(v,v)
cs=u@w.astype(np.int16)%5
weights=(cs!=0).sum(1)
W=np.array([x**i%5 for i in range(2,5)])
X=np.kron(W,W)
# map physical polyn q -> action quotient via pairing

perm=[(a*x+b)%5 for a in range(1,5) for b in range(5)]
trans=np.concatenate([np.stack([np.add.outer(5*i,j).flatten() for i in perm for j in perm]),np.stack([np.add.outer(5*i,j).T.flatten() for i in perm for j in perm])])
def getrep(X,V):
 d=V@X.T%5;M=np.eye(9,dtype=int)
 for j in range(9):
  k=j+np.where(d[j:,j]%5)[0][0]
  for v in (d,M):v[[j,k]]=v[[k,j]]
  t=pow(int(d[j,j]),-1,5)
  for v in (M,d):v[j]=v[j]*t%5
  s=d[:,j].copy();s[j]=0
  for v in (M,d):v[:]=(v-s[:,None]*v[j])%5
 return V.T@M.T%5
def orbits(XX,VV):
 d=getrep(XX,VV)
 done=np.full(n,-1,dtype=np.int32);reps=[];sizes=[];yy=5**np.arange(9)
 for i in range(n):
  if done[i]>=0:continue
  coeff=(((u[i]@XX)%5)[trans]@d)%5
  ids=np.unique(np.concatenate([(coeff*j%5)@yy for j in (1,2,3,4)]))
  assert done[ids].max()==-1 and ids[0]==i
  done[ids]=len(reps);reps.append(i);sizes.append(len(ids))
 return np.array(reps),np.array(sizes),done
qr,qs,qi=orbits(X,w);print('table orbits',len(qr))
cr,cc,ci=orbits(w,X);print('dual orbits',len(cr))
print(np.bincount(weights[cr]),flush=True)
from itertools import combinations_with_replacement as multi
from math import factorial as fac,prod
from collections import Counter,defaultdict
from functools import lru_cache as memo
def splits(a):
 for i in range(1<<(len(a)-1)):
  yield (a[:1]+tuple(x for j,x in enumerate(a[1:]) if i>>j&1),
         tuple(x for j,x in enumerate(a[1:]) if not(i>>j&1)))
@memo(None)
def cumul(a):
 if sum(a)%5:return 0
 return 1-sum(cumul(b) for b,c in splits(a) if c)
@memo(None)
def local(a):
 if not a:return 1
 return sum(5*cumul(tuple(sorted(x for x,y in b)))*local(c)
            for b,c in splits(a) if sum(x*y for x,y in b)%5==0)
# Independent check of every local correlation used in the coefficient sum.
# For zero total coefficient fix R_0=0 and enumerate 5^4 assignments.
# For unbalanced lists the correlation vanishes by a uniform shift.
vectors=np.arange(625,dtype=np.int64)[:,None]//(5**np.arange(4))%5
vectors=np.column_stack((np.zeros(625,dtype=np.int64),vectors))
factors={}
for prime in (61,65521):
 root=next(v for v in range(2,prime) if pow(v,5,prime)==1)
 trace=np.array([pow(root,j,prime) for j in range(5)],dtype=np.int64)
 factors[prime]={(z,y):trace[(z*(vectors+y*np.arange(5)))%5].sum(axis=1)%prime
                 for z in range(1,5) for y in range(5)}
assert 61*65521>2*5**9
@memo(None)
def checked(a):
 v=local(a)
 assert len(a)<=9 and abs(v)<=5**len(a)
 if sum(z for z,y in a)%5:assert v==0
 else:
  for prime,table in factors.items():
   acc=np.ones(625,dtype=np.int64)
   for pair in a:acc=(acc*table[pair])%prime
   assert (int(acc.sum())-625*v)%prime==0
 return v
options=[[] for _ in range(5)]
for n in range(1,6):
 for b in multi(range(1,5),n):
  c=sum(b)%5
  if n>int(c!=0):options[c].append((n-int(c!=0),b,prod(fac(a) for a in Counter(b).values())))
def get(C,W,K):
 A=[(x,) if x else () for x in map(int,C)]
 out=[0]*(K+1)
 def expand(start,k,den):
  t=fac(k)//den
  for r in range(5):
   t*=checked(tuple((x,j) for j in range(5) for x in A[5*r+j]))
   if not t:break
   t*=checked(tuple((x,j) for j in range(5) for x in A[5*j+r]))
   if not t:break
  out[k]+=t
  if k==K:return
  for i in range(start,25):
   a=A[i]
   for d,b,m in options[C[i]]:
    if k+d>K:break
    A[i]=b
    expand(i+1,k+d,den*m)
   A[i]=a
 expand(0,W,1)
 return out

assert len(qr)==len(cr)==816 and sum(qs)==5**9 and sum(cc)==5**9
assert np.array_equal(w@X.T%5,np.eye(9,dtype=int)[::-1])
U=u[qr].astype(np.int32)
K=16
L=np.zeros((len(qr),K+1),dtype=object)
idx=np.argsort(ci)
m=np.cumsum(np.r_[0,cc])
data=[]
for j,h in enumerate(cr):
 W=int(weights[h])
 if not 9<=W<=K:continue
 ids=idx[m[j]:m[j+1]]
 zeros=((U[:,::-1]@u[ids].T)%5==0).sum(1)
 assert np.all(zeros%4==0)
 F=(zeros*5-len(ids))//4
 if W==9:
  # The unique weight-nine orbit can be read at degree nine.
  # All its later terms cancel between tables tied at degree nine.
  L[:,9]=F
  data.append([int(h),1,0,0,0,0,0])
  continue
 C=u[h]@w%5
 ans=get(C,W,K)
 data.append([int(h),0]+[int(z%65521) for z in ans[12:17]])
 for k in range(W,K+1):L[:,k]+=F.astype(object)*ans[k]
print('dual orbits retained',len(data))
rows=''.join(' '.join(map(str,z))+chr(10) for z in data)
target=Path(__file__).resolve().with_name('spectra.txt')
if target.is_file():assert target.read_text()==rows
else:target.write_text(rows)
M=(u[qr]@X%5).reshape(-1,5,5)
J=np.zeros(len(qr),dtype=int)
dg=np.full(len(qr),65,dtype=int)
for a in range(1,5):
 for b in range(5):
  B=M[:,:,(a*np.arange(5)+b)%5]
  V=np.array([np.arange(5)**i%5 for i in range(3)])
  C=V@B@V.T
  J+=((C+C.swapaxes(1,2))%5==0).all((1,2))
  for r in range(1,5):
   i=np.arange(5);j=(i+r)%5
   dg+=((B[:,i,i]+B[:,j,j]-B[:,i,j]-B[:,j,i]).sum(1)%5==0)

d=dg
Q=65+4*J
print('ordinary histogram',[(v,int(qs[d==v].sum())) for v in sorted(set(map(int,d)))])
rational = [(v,int(qs[Q==v].sum())) for v in sorted(set(map(int,Q)))]
assert rational == [(65,1950844),(69,2080),(73,200),(145,1)]
print('rational histogram',rational)
print('last degree, classes, mixed ordinary, mixed rational, modular classes')
for k,counts in zip((9,12,13,14,15,16),((34,28,5),(485,117,1),(764,15,0),(784,11,0),(813,0,0),(816,0,0))):
 DD=defaultdict(list)
 for i,v in enumerate(L):DD[tuple(v[:k+1])].append(i)
 triple=(len(DD),*[sum(len(set(x[g]))>1 for g in DD.values()) for x in (d,Q)])
 mod=len(set(tuple(v[:k+1]%65521) for v in L))
 print(k,*triple,mod)
 assert triple==counts and mod==triple[0]
 for typ,z in [('ordinary',d),('rational',Q)]:
  bad=next((g for g in DD.values() if len(set(z[g]))>1),None)
  if bad and ((typ=='ordinary' and k==14) or (typ=='rational' and k==12)):
   a=bad[0];b=next(v for v in bad if z[v]!=z[a])
   print(typ,'witness',int(qr[a]),int(qr[b]),int(z[a]),int(z[b]))
 if k==15:
  print('unresolved orbits',[[int(qr[i]) for i in g] for g in DD.values() if len(g)>1])
print('direct local checks',checked.cache_info().currsize)
print('exact separation passed')
