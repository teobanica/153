from itertools import product, combinations
from functools import lru_cache as mem
def run(p):
 @mem(None)
 def split(x,n):
  return [v for v in product(range(1,p),repeat=n) if sum(v)%p==x]
 @mem(None)
 def local(T):
  t=[x for a in T for x in a]
  pairs=sum((x+y)%p==0 for x,y in combinations(t,2))
  if len(t)==4:return 1-pairs//2
  extra=sum((x+y)%p==0 for a in T for x,y in combinations(a,2))
  return 1-pairs+p*extra
 def get(s,t):
  C=[i*j%p for i in (1,s,p-1-s) for j in (1,t,p-1-t)]
  T=[(c,) for c in C]
  def f(i,j,v,w):
   T[i]=v;T[j]=w
   r=1
   for u in set([i//3*3,j//3*3]):r*=local(tuple(sorted(T[u:u+3])))
   for u in set([i%3,j%3]):r*=local(tuple(sorted(T[u::3])))
   T[i]=(C[i],);T[j]=(C[j],)
   return r
  a=sum(f(i,i,v,v) for i in range(9) for v in split(C[i],2))
  b=sum(f(i,i,v,v) for i in range(9) for v in split(C[i],3))
  cs=[sum(f(i,j,v,w) for i,j in combinations(range(9),2) if (0 if i//3==j//3 else 1 if i%3==j%3 else 2)==mode for v in split(C[i],2) for w in split(C[j],2)) for mode in range(3)]
  return a,b,*cs
 base=None
 for t in range(1,p-1):
  ans=list(map(sum,zip(*(get(s,t) for s in range(1,p-1)))))
  if base is None:base=ans[:2]
  assert base==ans[:2] and predicted(p,t)==ans[2:]
 print('direct',p,'degree ten and one triple split',*base)

def predicted(p,b):
 n=p-2
 d=18*n*(p-6)**2+144*(p-6)+72
 r=9*((p-6)*(n*n-8*n+4)+4*(n-6))
 c=9*((p-10)*(p-4)**2+4*(p-4))
 ap=b in (1,p-2,(p-1)//2)
 eq=(b*b+b+1)%p==0
 return [r+24*ap,c+24*ap,d+48*ap+72*eq]

def four(p,a):
 v=-pow(a,-1,p)%p
 total=0
 for c,d in combinations(range(2,p),2):
  z=((1+v)*d-v)*pow(c-d,-1,p)%p
  w=(-1-v-z)%p
  if z and w:
   assert (v+z*c+w*d)%p==0 and (1+a*v)%p==0
   total+=1-sum((1+i)%p==0 for i in (v,z,w))
 return 2*total

from pathlib import Path
if not __debug__: raise SystemExit("Enable assertions")
for p in [5,7,11,13]:run(p)
print('p tuples minimum progression order_three_or_zero four_minus_one four_two')
rows=[]
for p in (5,7,11,13,17,19,23,29,31,37,43,53,61,73,83,97):
 stats=[sum(predicted(p,b)) for b in range(1,p-1)]
 u,v=four(p,-1),four(p,2)
 assert v-u==2
 row=[p,(p-2)**4,min(stats),stats[0],stats[0]-24 if p%3==1 else 0,u,v]
 rows.append(row)
 print(*row)
device=[list(map(int,line.split()[:7])) for line in
 Path(__file__).with_name('splits_gpu.txt').read_text().splitlines()
 if line and line[0].isdigit()]
assert device==rows
print('checked tuples',sum(r[1] for r in rows))
