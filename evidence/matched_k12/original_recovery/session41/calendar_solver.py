"""Exact reachable absolute expiry scheduling with distinct decision calendars."""
import numpy as np

def expiries(N,life,buy,renewal=True):
    out=set()
    for t in buy:
        u=t+life
        while u<N:
            out.add(u)
            if not renewal: break
            u+=life
    return out

def solve_calendar(B,N,life,K,KR,source,buy=None,abandon=None,renewal=True,policy=None,observer=None):
    assert N>0 and life>0 and min(K)>0 and min(KR)>=0
    buy=set(range(N)) if buy is None else set(buy); abandon=set(range(N)) if abandon is None else set(abandon)
    assert buy|abandon <= set(range(N))
    # Starts include possible renewals, but only actual installation dates start initial cohorts.
    ex=expiries(N,life,buy,renewal)
    q={}; a=B.zero(N); f=B.zero(N)
    def emit(n,k,d,args,fn):
        if policy: policy(n,k,d,args,fn)
    for n in range(N-1,-1,-1):
        c=source(n); pa=B.propagate(n,a); ac=B.op(n,lambda x,y:x+y,c,pa);B.release(pa);B.release(a)
        op=(lambda x:x>0) if n in abandon else (lambda x:np.ones(x.shape,bool))
        trunc=(lambda x:np.maximum(x,0)) if n in abandon else None
        emit(n,'alias',N,ac,op)
        a=B.op(n,trunc,ac) if trunc else ac
        if a is not ac:B.release(ac)
        js={}
        for u in sorted(ex):
            if not (u-life<=n<u):continue
            p=B.propagate(n,q[u]); cont=B.op(n,lambda x,y:x+y,c,p);B.release(p)
            emit(n,'operate',u,cont,op)
            js[u]=B.op(n,trunc,cont) if trunc else cont
            if js[u] is not cont:B.release(cont)
        fresh=a if n+life>=N else js.get(n+life)
        if n in ex:
            if renewal:
                assert fresh is not None
                emit(n,'renew',n,fresh,lambda x:x>KR[n]);js[n]=B.op(n,lambda x:np.maximum(x-KR[n],0),fresh)
            else:js[n]=B.zero(n);emit(n,'renew',n,js[n],lambda x:np.zeros(x.shape,bool))
        wait=B.propagate(n,f); B.release(f)
        if n in buy:
            assert fresh is not None
            emit(n,'buy',n,(fresh,wait),lambda x,y:x-K[n]>y)
            f=B.op(n,lambda x,y:np.maximum(x-K[n],y),fresh,wait);B.release(wait)
        else:f=wait
        if observer:observer(n,f,a,js)
        for v in q.values():B.release(v)
        q=js;B.release(c)
    B.release(a)
    for v in q.values():B.release(v)
    return f

def reference(P,shapes,C,K,KR,life,buy,abandon,renewal=True):
    """Independent full-age recursion; no expiry reachability pruning."""
    N=len(C);z=np.zeros(shapes[N]); F=z; A=z;J=[z]*(life+1);hist=[None]*N
    for n in reversed(range(N)):
        p=C[n]+P(n,A);A=np.maximum(p,0) if n in abandon else p
        op={};new=[None]
        for d in range(1,life+1):
            x=C[n]+P(n,J[d-1]);op[d]=x>0 if n in abandon else np.ones(x.shape,bool);new.append(np.maximum(x,0) if n in abandon else x)
        renew=(new[life]>KR[n]) if renewal else np.zeros(shapes[n],bool);new[0]=np.maximum(new[life]-KR[n],0) if renewal else np.zeros(shapes[n]);J=new
        w=P(n,F);b=(J[life]-K[n]>w) if n in buy else np.zeros(shapes[n],bool);F=np.where(b,J[life]-K[n],w)
        hist[n]=(F,A,J,b,renew,op)
    return hist

def diagonal_calendar(B,N,life,K,KR,source,buy=None,abandon=None,renewal=True,policy=None,observer=None):
    """One-renewal diagonal calendar, initially uninstalled. F only.
    Alias policies emitted on A sweep; repeated callback for same date allowed.
    """
    if not 0<N<=2*life:raise ValueError('at most one renewal')
    buy=set(range(N)) if buy is None else set(buy);abandon=set(range(N)) if abandon is None else set(abandon)
    assert buy|abandon <= set(range(N)) and min(K)>0 and min(KR)>=0
    a=B.zero(N);f=B.zero(N);cursor=N
    def emit(n,k,d,args,fn):
        if policy:policy(n,k,d,args,fn)
    def operate(n,cont,k,d):
        emit(n,k,d,cont,(lambda x:x>0) if n in abandon else (lambda x:np.ones(x.shape,bool)))
        if n not in abandon:return cont
        v=B.op(n,lambda x:np.maximum(x,0),cont);B.release(cont);return v
    def step(n,v,k,d):
        c=source(n);p=B.propagate(n,v);B.release(v);cont=B.op(n,lambda x,y:x+y,c,p);B.release(p);B.release(c);return operate(n,cont,k,d)
    def advance(target):
        nonlocal a,cursor
        if cursor<target:B.release(a);a=B.zero(N);cursor=N
        while cursor>target:
            n=cursor-1;a=step(n,a,'alias',N);cursor=n
    for n in reversed(range(N)):
        w=B.propagate(n,f);B.release(f)
        if n not in buy:
            f=w
        else:
            u=n+life
            if u>=N:
                advance(n);j=a
            else:
                if renewal:
                    advance(u);emit(u,'renew',u,a,lambda x:x>KR[u]);j=B.op(u,lambda x:np.maximum(x-KR[u],0),a)
                else:
                    j=B.zero(u);emit(u,'renew',u,j,lambda x:np.zeros(x.shape,bool))
                for k in reversed(range(n,u)):j=step(k,j,'operate',u)
            emit(n,'buy',n,(j,w),lambda x,y:x-K[n]>y);f=B.op(n,lambda x,y:np.maximum(x-K[n],y),j,w);B.release(w)
            if u<N:B.release(j)
        if observer:observer(n,f)
    B.release(a);return f
