"""Finite-grid Bellman on any positive discounted one-step operator.
Expiry is remaining life d=0 BEFORE renewal; d>=1 active. No reinstallation.
Cash source is common to all operating modes. Wait/abandon on ties.
"""
import numpy as np
from dataclasses import dataclass

@dataclass
class Layer:
    I: np.ndarray
    A: np.ndarray
    F: np.ndarray
    J: dict
    L: np.ndarray
    R: dict
    buy: np.ndarray
    renew: np.ndarray
    operate: dict
    gap: np.ndarray
    H: np.ndarray
    B: dict
    G: np.ndarray


def solve(P, shapes, C, K, KR, life, renewal=True, gross=None, maintenance=None, dates=None):
    N=len(C); assert isinstance(life,int) and life>0 and len(shapes)==N+1
    assert len(K)==len(KR)==N and min(K)>0 and min(KR)>=0
    dates=set(range(N)) if dates is None else set(dates)
    assert dates<=set(range(N))
    z=np.zeros(shapes[N]); b=z.astype(bool)
    layers=[None]*N+[Layer(z,z,z,{d:z for d in range(life+1)},z,{d:z for d in range(life+1)},b,b,{d:b for d in range(1,life+1)},z,z,{d:z for d in range(life+1)},z)]
    for n in range(N-1,-1,-1):
        q=layers[n+1]; c=C[n]; zero=np.zeros(shapes[n]); I=c+P(n,q.I); A=np.maximum(c+P(n,q.A),0); L=np.maximum(-I,P(n,q.L));
        H=zero if maintenance is None else maintenance[n]+P(n,q.H)
        G=zero if gross is None else gross[n]+P(n,q.G)
        J={}; R={}; operate={}; B={}
        # For d>=remaining horizon no renewal is due, use same A exactly.
        for d in range(1,life+1):
            if d>=N-n:
                cont=c+P(n,q.A); J[d]=A; R[d]=zero; B[d]=zero
            else:
                cont=c+P(n,q.J[d-1]); J[d]=np.maximum(cont,0)
                R[d]=np.minimum(A,P(n,q.R[d-1])); B[d]=P(n,q.B[d-1])
            operate[d]=cont>0
        due=J[life]-KR[n]; renew=(due>0) if renewal else zero.astype(bool)
        J[0]=np.maximum(due,0) if renewal else zero
        R[0]=np.minimum(A,KR[n]+R[life]) if renewal else A
        B[0]=KR[n]+B[life] if renewal else G # B only used as scheduled-cost bound if renewal enabled
        wait=P(n,q.F); gap=J[life]-K[n]-wait
        buy=(gap>0) if n in dates else zero.astype(bool)
        F=np.where(buy,J[life]-K[n],wait)
        layers[n]=Layer(I,A,F,J,L,R,buy,renew,operate,gap,H,B,G)
    return layers


def audit(layers, renewal=True, spatial=False):
    """Positive deviations from algebraic identities/inequalities; no convexity claim."""
    out={}
    def record(key,v):out[key]=max(out.get(key,0.),float(np.max(v,initial=0.)))
    for s in layers:
        record('L_identity',abs(s.A-s.I-s.L)); record('L_negative',-s.L);record('L_upper',s.L-s.H)
        record('F_negative',-s.F);record('F_upper',s.F-s.G);record('A_upper',s.A-s.G)
        for d,j in s.J.items():
            record('R_identity',abs(s.A-j-s.R[d])); record('J_negative',-j);record('R_negative',-s.R[d]);
            if renewal:record('R_upper',s.R[d]-s.B[d])
        if spatial:
            for f in [s.I,s.A,s.F,*s.J.values(),*s.R.values(),-s.L]:
                record('price_monotonicity',-np.diff(f,axis=-2));record('price_monotonicity',np.diff(f,axis=-1))
    return out


def evaluate_forward(layers, forward, C, K, KR, life, root, prob_forward=None):
    """Independently replay saved policy with discounted state masses.
    For counts use undiscounted probability operator, separate from value.
    No probability pruning; mass errors from floating convolution are measured.
    """
    N=len(C); wait=root.copy(); act={d:np.zeros_like(root) for d in range(life)}
    pw=root.copy(); pa={d:np.zeros_like(root) for d in range(life)}
    value=0.; counts=dict(install=0.,renew=0.,abandon=0.,never=0.,active_terminal=0.,mass_error=0.,negative_mass=0.)
    for n in range(N):
        s=layers[n]; buy=wait*s.buy; renew=act[0]*s.renew; value-=K[n]*buy.sum()+KR[n]*renew.sum(); wait=wait-buy
        fresh=buy+renew
        flows={d:act[d]*s.operate[d] for d in range(1,life)}; flows[life]=fresh*s.operate[life]
        value+=sum(float(np.sum(m*C[n])) for m in flows.values())
        wait=forward(n,wait);act={d-1:forward(n,m) for d,m in flows.items()}
        if prob_forward is not None:
            pb=pw*s.buy;pr=pa[0]*s.renew;pw=pw-pb
            f={d:pa[d]*s.operate[d] for d in range(1,life)};f[life]=(pb+pr)*s.operate[life]
            counts['install']+=pb.sum();counts['renew']+=pr.sum()
            counts['abandon']+=float(sum(m.sum() for m in pa.values())+pb.sum()-sum(m.sum() for m in f.values()))
            pw=prob_forward(n,pw);pa={d-1:prob_forward(n,m) for d,m in f.items()}
            counts['mass_error']=max(counts['mass_error'],abs(1-pw.sum()-sum(m.sum() for m in pa.values())-counts['abandon']))
            counts['negative_mass']=max(counts['negative_mass'],float(-pw[pw<0].sum()),max(float(-m[m<0].sum()) for m in pa.values()))
    if prob_forward is not None:
        counts['never']=pw.sum();counts['active_terminal']=sum(m.sum() for m in pa.values())
    return value,counts
