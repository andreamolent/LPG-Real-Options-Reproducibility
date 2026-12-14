"""Independent exhaustive contingent-policy enumeration on a non-recombining tree.
Every feasible action, then Cartesian product of child policies; no max recursion.
"""
from bellman import solve,audit,evaluate_forward
from itertools import product
import numpy as np, csv
from pathlib import Path
from scipy.integrate import quad
OUT=Path(__file__).parent

def exhaustive(n,s,status,d,N,life,prob,disc,c,K,KR,renewal,dates):
    if n==N:return [0.]
    if status=='dead':return [0.]
    # Transition action (cost now, immediate operation?, child status, remaining life).
    if status=='wait':
        actions=[(0,False,'wait',0)]
        if n in dates:actions.append((K[n],True,'active',life-1))
    elif status=='active' and d==0:
        actions=[(0,False,'dead',0)]
        if renewal:actions.append((KR[n],True,'active',life-1))
    elif status=='active':actions=[(0,False,'dead',0),(0,True,'active',d-1)]
    elif status=='free':actions=[(0,False,'dead',0),(0,True,'free',0)]
    elif status=='forced':actions=[(0,True,'forced',0)]
    else:raise ValueError(status)
    values=[]
    for cost,op,mode,dd in actions:
        children=[exhaustive(n+1,j,mode,dd,N,life,prob,disc,c,K,KR,renewal,dates) for j in range(len(prob[n][s]))]
        weights=prob[n][s]*disc[n][s]
        for choice in product(*children):values.append(-cost+(c[n][s] if op else 0)+weights@choice)
    return values


def run():
    rng=np.random.default_rng(3901);rows=[]
    for case in range(12):
        N=3 if case<10 else 4;size=2 if case<10 else 1;life=[1,2,3,5][case%4];renewal=case%3!=0;dates=set(range(N)) if case%2 else {0,2};dates&=set(range(N));
        prob=[rng.dirichlet(np.ones(size),size=size) for _ in range(N)];disc=[rng.uniform(.92,1.08,(size,size)) for _ in range(N)];D=[a*b for a,b in zip(prob,disc)]; C=[rng.uniform(-2,5,size) for _ in range(N)];K=np.full(N,1.);KR=np.full(N,0. if case%4==0 else .7)
        # Deterministic special: multiple actual renewals, expiry at terminal and ties.
        if case==10:life=1;renewal=True;C=[np.full(size,3.) for _ in range(N)];dates=set(range(N))
        if case==11:life=2;renewal=True;C=[np.full(size,0.) for _ in range(N)];KR[:]=0
        P=lambda n,f:D[n]@f;shape=[(size,)]*(N+1);sol=solve(P,shape,C,K,KR,life,renewal,np.maximum(C,0),np.maximum(-np.array(C),0),dates)
        err=0.;count=0;policies=0
        for n in range(N+1):
            for s in range(size):
                layer=sol[n]
                for status,d,target in [('forced',0,layer.I),('free',0,layer.A),('wait',0,layer.F)]+[('active',d,layer.J[d]) for d in range(life+1)]:
                    vals=exhaustive(n,s,status,d,N,life,prob,disc,C,K,KR,renewal,dates);count+=1;policies+=len(vals);err=max(err,abs(max(vals)-target[s]))
        root=np.zeros(size);root[0]=1;val,stats=evaluate_forward(sol,lambda n,m:m@D[n],C,K,KR,life,root,lambda n,m:m@prob[n]);a=audit(sol,renewal);row=dict(case=case,N=N,life=life,renewal=renewal,comparisons=count,policies=policies,enumeration_error=err,replay_error=abs(val-sol[0].F[0]),audit=max(a.values()),**stats);print(row,flush=True);rows.append(row)
        assert err<1e-10 and row['replay_error']<1e-10 and row['audit']<1e-10 and stats['mass_error']<1e-10
        if case==10:assert stats['renew']>2.99
        if case==11:assert not sol[0].buy.any() and not sol[0].renew.any()
    # Direct deterministic counterexample from foundations: all future state updates identity.
    for p in [.5,1.5,3,6]:
        C=[np.array([quad(lambda t:max(p*2**t-2**(1.5*t)+.1,0),n,n+1)[0]]) for n in range(3)]
        l=solve(lambda n,f:f,[(1,)]*4,C,[.3]*3,[4.]*3,2,gross=C,maintenance=[np.zeros(1)]*3)
        c0,c1,c2=[c.item() for c in C];expected=c0+c1+max(c2-4,0)-.3-max(0,c1+c2-.3,c2-.3)
        assert abs(l[0].gap.item()-expected)<1e-10;print('disconnected',p,l[0].gap.item(),expected)
    with (OUT/'tiny39.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
