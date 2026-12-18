"""Rolling Bellman, with expiry aliases and optional reachable-cohort pruning.
Backend handles immutable values; policies are emitted through a callback.
No approximation to the finite-grid decision problem. No full history by default.
"""
import numpy as np

class RAM:
    def __init__(self,P,shapes): self.P=P;self.shapes=shapes;self.calls=0
    def zero(self,n): return np.zeros(self.shapes[n])
    def propagate(self,n,f): self.calls+=1;return self.P(n,f)
    def op(self,n,fn,*args): return fn(*args)
    def release(self,x): pass
    def read(self,x): return x


def rolling(B,N,life,K,KR,source,renewal=True,dates=None,observer=None,policy=None,reachable=False,forced=True):
    """source(n) owns its returned value. observer only valid during callback.
    reachable=True computes F from initially uninstalled, plus A and optionally I.
    Ages d<life-n are unreachable at time n for an initially uninstalled agent.
    """
    assert N>0 and life>0 and len(K)==len(KR)==N and min(K)>0 and min(KR)>=0
    dates=set(range(N)) if dates is None else set(dates)
    assert dates<=set(range(N))
    z=B.zero(N);q={'A':z,'F':z,'I':z,'J':{0:z}}; peak=0;rows=[]
    def jget(q,n,d):
        if n==N or (d>0 and d>=N-n):return q['A']
        return q['J'][d]
    def unique(q):return {id(x):x for x in [q['A'],q['F'],q['I'],*q['J'].values()] if x is not None}
    for n in range(N-1,-1,-1):
        c=source(n);pa=B.propagate(n,q['A']); ac=B.op(n,lambda x,y:x+y,c,pa);B.release(pa)
        a=B.op(n,lambda x:np.maximum(x,0),ac)
        if forced:
            pi=B.propagate(n,q['I']);i=B.op(n,lambda x,y:x+y,c,pi);B.release(pi)
        else:i=None
        js={}; low=max(1,life-n) if reachable else 1
        for d in range(low,min(life,N-n-1)+1):
            pj=B.propagate(n,jget(q,n+1,d-1)); cont=B.op(n,lambda x,y:x+y,c,pj);B.release(pj)
            js[d]=B.op(n,lambda x:np.maximum(x,0),cont)
            if policy:policy(n,'operate',d,cont,lambda x:x>0)
            B.release(cont)
        if policy and low<=life and max(low,N-n)<=life:policy(n,'operate_alias',max(low,N-n),ac,lambda x:x>0)
        B.release(ac)
        fresh=a if life>=N-n else js[life]
        if not reachable or n>=life:
            js[0]=B.op(n,lambda x:np.maximum(x-KR[n],0),fresh) if renewal else B.zero(n)
            if policy:policy(n,'renew',0,fresh,lambda x:(x>KR[n]) if renewal else np.zeros(x.shape,bool))
        wait=B.propagate(n,q['F'])
        if policy:policy(n,'buy',0,(fresh,wait),lambda x,y:(x-K[n]>y) if n in dates else np.zeros(x.shape,bool))
        f=B.op(n,lambda x,y:np.maximum(x-K[n],y),fresh,wait) if n in dates else wait
        if f is not wait:B.release(wait)
        B.release(c)
        curr={'A':a,'F':f,'I':i,'J':js}; count=len(unique(curr));peak=max(peak,count+len(unique(q)))
        rows.append((n,count,len(js),B.calls))
        if observer:observer(n,curr,jget)
        for x in unique(q).values():B.release(x)
        q=curr
    return q,dict(calls=B.calls,peak_two_layer_values=peak,layers=rows)

def diagonal_one_renewal(B,N,life,K,KR,source,renewal=True,dates=None,observer=None,policy=None):
    """Low-storage diagonal sweep, N<=2*life, initially uninstalled.
    Exact F at every date/state; does not return all installed cohorts.
    The A cursor for late fresh purchases doubles as expiry boundary cursor,
    after restarting at terminal once. Optional packed policy archive.
    """
    if not (0<N<=2*life):raise ValueError('diagonal algorithm requires at most one renewal')
    dates=set(range(N)) if dates is None else set(dates)
    f=B.zero(N);a=B.zero(N);cursor=N
    def advance_a(target,emit=False):
        nonlocal a,cursor
        while cursor>target:
            k=cursor-1;c=source(k);p=B.propagate(k,a);B.release(a)
            if emit and policy:policy(k,'operate_alias',max(1,life-k,N-k),(c,p),lambda x,y:x+y>0)
            a=B.op(k,lambda x,y:np.maximum(x+y,0),c,p);B.release(c);B.release(p);cursor=k
    for n in range(N-1,-1,-1):
        u=n+life
        if u>=N:
            advance_a(n,True);fresh=a
        else:
            if cursor<u:
                B.release(a);a=B.zero(N);cursor=N
            advance_a(u)
            j=B.op(u,lambda x:np.maximum(x-KR[u],0),a) if renewal else B.zero(u)
            if policy:policy(u,'renew',0,a,lambda x:(x>KR[u]) if renewal else np.zeros(x.shape,bool))
            for k in range(u-1,n-1,-1):
                c=source(k);p=B.propagate(k,j);B.release(j)
                if policy:policy(k,'operate',u-k,(c,p),lambda x,y:x+y>0)
                j=B.op(k,lambda x,y:np.maximum(x+y,0),c,p);B.release(c);B.release(p)
            fresh=j
        w=B.propagate(n,f);B.release(f)
        if policy:policy(n,'buy',0,(fresh,w),lambda x,y:(x-K[n]>y) if n in dates else np.zeros(x.shape,bool))
        f=B.op(n,lambda x,y:np.maximum(x-K[n],y),fresh,w) if n in dates else w
        if f is not w:B.release(w)
        if observer:observer(n,f,fresh)
        if u<N:B.release(fresh)
    B.release(a)
    return f
