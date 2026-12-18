"""Independent rational arithmetic checks for the finite analogues in this package.
These are regression checks of mathematical statements, not Lean elaboration.
"""
from fractions import Fraction as Q
from itertools import product
import random
import json
from functools import lru_cache

rng = random.Random(127)
counts = dict(cohort_alias=0, loss_order=0, renewal_budget=0,
              loss_recursion=0, free_nonnegative=0, moments=0,
              finite_error=0, cost_envelope=0)

# General calendars, with expiry alignment; signed cash and positive discounted
# kernels, including row sums above one. Exact rationals throughout.
for _ in range(160):
    N = rng.randrange(1, 8)
    L = rng.randrange(1, 5)
    size = 3
    p = [[[Q(rng.randrange(0, 9), 10) for j in range(size)]
          for i in range(size)] for n in range(N)]
    c = [[Q(rng.randrange(-8, 9), 3) for i in range(size)] for n in range(N)]
    k = [[Q(rng.randrange(0, 9), 3) for i in range(size)] for n in range(N)]
    kr = [[Q(rng.randrange(0, 9), 3) for i in range(size)] for n in range(N)]
    stop = [rng.choice([True, False]) for n in range(N)]
    enter = [stop[n] and all(stop[u] for u in range(n+L,N,L)) for n in range(N)]
    def prop(n, i, f):
        return sum((p[n][i][j]*f(j) for j in range(size)), Q(0))
    def sv(n, x):
        return max(0,x) if stop[n] else x
    @lru_cache(None)
    def a(n,i):
        return Q(0) if n==N else sv(n,c[n][i]+prop(n,i,lambda j:a(n+1,j)))
    @lru_cache(None)
    def v(n,r,i):
        if n==N: return Q(0)
        if r==0: return max(0,sv(n,c[n][i]+prop(n,i,lambda j:v(n+1,L-1,j)))-kr[n][i])
        return sv(n,c[n][i]+prop(n,i,lambda j:v(n+1,r-1,j)))
    @lru_cache(None)
    def b(n,r,i):
        if n==N: return Q(0)
        if r==0: return kr[n][i]+prop(n,i,lambda j:b(n+1,L-1,j))
        return prop(n,i,lambda j:b(n+1,r-1,j))
    @lru_cache(None)
    def f(n,i):
        if n==N: return Q(0)
        w=prop(n,i,lambda j:f(n+1,j))
        return max(v(n,L,i)-k[n][i],w) if enter[n] else w
    for n,r,i in product(range(N+1),range(N+L+1),range(size)):
        if r>=N-n:
            assert a(n,i)==v(n,r,i)
            counts['cohort_alias']+=1
        if not all(stop[u] for u in range(n+r,N,L)): continue
        loss=a(n,i)-v(n,r,i)
        assert loss>=0
        counts['loss_order']+=1
        assert loss<=b(n,r,i)
        counts['renewal_budget']+=1
        if n<N:
            if r==0:
                expected=min(a(n,i),kr[n][i]+a(n,i)-v(n,L,i))
            else:
                z=prop(n,i,lambda j:a(n+1,j)-v(n+1,r-1,j))
                expected=min(a(n,i),z) if stop[n] else z
            assert loss==expected
            counts['loss_recursion']+=1
    for n,i in product(range(N+1),range(size)):
        assert f(n,i)>=0
        counts['free_nonnegative']+=1

# Construct independent two-point multiplier; reconstruct moments exactly.
for _ in range(300):
    n=rng.randrange(1,8)
    U=[rng.randrange(1,8) for j in range(n)]
    U=[Q(u,sum(U)) for u in U]
    v=[Q(j,2) for j in range(n)]
    m=[Q(rng.randrange(1,9),3) for j in range(n)]
    M=sum(u*x for u,x in zip(U,m))
    B=sum(u*x*x for u,x in zip(U,m))
    S=B+Q(rng.randrange(0,10),3)
    bar=sum(u*w for u,w in zip(U,v))
    C=sum(u*(w-bar)*x for u,w,x in zip(U,v,m))
    prob=B/S
    X=[x*S/B for x in m]
    assert 0<=prob<=1
    assert sum(u*prob*x for u,x in zip(U,X))==M
    assert sum(u*prob*x*x for u,x in zip(U,X))==S
    assert sum(u*(w-bar)*prob*x for u,w,x in zip(U,v,X))==C
    counts['moments']+=1

for _ in range(300):
    gains=[Q(rng.randrange(0,12),8) for j in range(rng.randrange(0,9))]
    eta=[Q(rng.randrange(0,5),4) for j in gains]
    terminal=Q(rng.randrange(0,5),3)
    bound=terminal
    for a,b in reversed(list(zip(gains,eta))): bound=b+a*bound
    prod=Q(1); rs=Q(0)
    for a,b in zip(gains,eta):
        rs+=prod*b
        prod*=a
    assert bound==terminal*prod+rs
    counts['finite_error']+=1

for _ in range(300):
    scores=[(Q(rng.randrange(-9,10),3),Q(rng.randrange(0,9),3)) for i in range(8)]
    x=Q(rng.randrange(0,8),3); y=x+Q(rng.randrange(0,8),3); a=Q(rng.randrange(0,11),10)
    def env(t): return max([Q(0)]+[p*t-b for p,b in scores])
    assert env(x)<=env(y)
    assert env(a*x+(1-a)*y)<=a*env(x)+(1-a)*env(y)
    counts['cost_envelope']+=1
print(json.dumps(counts,indent=2))
