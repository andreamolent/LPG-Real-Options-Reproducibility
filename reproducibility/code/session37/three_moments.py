"""Positive row moment matching, with feasibility checks and optional grid correction."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for d in ['session29','session30','session35']:
    sys.path.insert(0,str(ROOT/d))
import numpy as np
from scipy.optimize import brentq
from integral_rules import moments,bridge_safe,bridge_moments
from projected import group
from hybrid import ProjectedEnergy
from forward_class import ClassForward
from engine import Energy30

def minnorm(w,z,M,C):
    """Minimum E[m^2] over m>=0, E[m]=M, Cov(m,Z)=C.
    Inputs positive normalized weights. Return None if support constraint fails."""
    mean=w@z; x=z-mean
    if C<0: x=-x; C=-C
    var=w@(x*x); tol=32*np.finfo(float).eps*max(1.,abs(z).max())
    if C==0: return np.full_like(z,M)
    if var<=0: return None
    t=C/M
    if t>x.max()+tol: return None
    if t>=x.max()-tol:
        m=(x>=x.max()-tol).astype(float);return m*M/(w@m)
    b=M+C*x/var
    if b.min()>=0: return b
    # KKT m=const*(x-lambda)^+; ratio increases continuously to max(x).
    def fun(l):
        y=np.maximum(x-l,0); return (w@(x*y))/(w@y)-t
    l=brentq(fun,-M*var/C,np.nextafter(x.max(),-np.inf),xtol=1e-14,rtol=1e-14)
    y=np.maximum(x-l,0);return y*M/(w@y)

def solve_row(w,z,M,S,C,bridge):
    """Find feasible covariance nearest C along segment from zero; preserve bridge shape if possible."""
    # normalized variables make second-moment test scale-independent
    v=S/M**2; c=C/M; b=bridge/M
    base=minnorm(w,z,1.,c); feasible=base is not None and w@(base*base)<=v+1e-12
    if not feasible:
        lo,hi=0.,1.;base=np.ones_like(z)
        for _ in range(60):
            mid=(lo+hi)/2; y=minnorm(w,z,1.,mid*c)
            if y is not None and w@(y*y)<=v: lo=mid;base=y
            else: hi=mid
    # orthogonal projection of bridge-base onto null of E and Cov
    x=z-w@z; var=w@(x*x); d=b-base; d-=w@d
    if var>0:d-=x*(w@(x*d))/var
    neg=d<0; t=1.
    if np.any(neg):t=min(t,float(np.min(-base[neg]/d[neg])))
    t=max(0.,t); a=w@(d*d); b2=2*(w@(base*d)); budget=max(0.,v-w@(base*base))
    if a>0 and a*t*t+b2*t>budget:
        # minimum-norm baseline implies b2 >=0 on feasible directions
        t=min(t,2*budget/(np.sqrt(b2*b2+4*a*budget)+b2) if b2>=0 and budget>0 else ((-b2+np.sqrt(b2*b2+4*a*budget))/(2*a)))
    m=np.maximum(base+t*d,0)*M
    return m,feasible,t,float(w@((z-w@z)*m))

def positive_rule(v,g,U,I,p,h,target='continuous',residual='row'):
    M,S=moments(v,p,h); old,_=bridge_safe(v,g,U,I,p,h)
    B=sum(u*i for i,u in old); Q=sum(u*i*i for i,u in old)
    b=np.divide(B,U,out=np.zeros_like(U),where=U>0)
    rawU,J1,J2=bridge_moments(v,g,p,h)
    Cproj=J1@g-M*(rawU@g)
    from hybrid import integral_coeffs
    _,_,cv,c0=integral_coeffs(p.kappa,p.xi,h); C=np.asarray(v)*cv+c0
    targetC=C if target=='continuous' else Cproj
    means=np.zeros_like(U); feasible=[]; blend=[]; attained=[]
    for i,w in enumerate(U):
        mask=w>0; mass=w[mask].sum(); ww=w[mask]/mass
        m,ok,t,c=solve_row(ww,g[mask],M[i]/mass,S[i]/mass,targetC[i]/mass,b[i,mask]);means[i,mask]=m;feasible.append(ok);blend.append(t);attained.append(c*mass)
    base=np.sum(U*means**2,axis=1); missing=np.maximum(0,S-base)
    # allocate residual proportional to squared branch means: bounded relative dispersion
    if residual=='row':
        r=np.divide(missing,base,out=np.zeros_like(base),where=base>0)[:,None]
    elif residual=='bridge':
        sec=np.divide(Q,U,out=np.zeros_like(U),where=U>0)
        rel=np.maximum(0,np.divide(sec,b*b,out=np.zeros_like(U),where=b>0)-1)
        vbase=np.sum(U*means**2*rel,axis=1)
        r=rel*np.divide(missing,vbase,out=np.zeros_like(vbase),where=vbase>0)[:,None]
        r=np.where((vbase==0)[:,None],np.divide(missing,base,out=np.zeros_like(base),where=base>0)[:,None],r)
    else: raise ValueError(residual)
    a=np.minimum(.5,np.sqrt(r)); beta=np.divide(r,a,out=np.zeros_like(r),where=a>0); prob=np.divide(a,a+beta,out=np.zeros_like(a),where=a+beta>0)
    rules=[(means*(1-a),U*(1-prob)),(means*(1+beta),U*prob)]
    return rules,means,dict(feasible=np.array(feasible),blend=np.array(blend),attained=np.array(attained),continuous=C,projected=Cproj,raw_mean=J1.sum(1),raw_second=J2.sum(1))

def collect(rules,grid):
    gs={}
    for I,U in rules:
        if not np.any(U>0): continue
        for v,A in group(U,I,grid):gs[v]=gs[v]+A if v in gs else A
    return gs

def correct_group(U,means,rules,grid,S):
    """Mix full grouped cubature with minimum-second-moment grid law per row.
    Both laws retain every endpoint probability and conditional mean."""
    full=collect(rules,grid); low=collect([(means,U)],grid)
    def second(gs):return sum(i*i*np.asarray(A.sum(1)).ravel() for i,A in gs.items())
    hi,lo=second(full),second(low)
    frac=np.clip(np.divide(S-lo,hi-lo,out=np.zeros_like(S),where=hi>lo),0,1)
    gs={}
    for i in sorted(full.keys()|low.keys()):
        A=full[i].multiply(frac[:,None]) if i in full else None
        if i in low:
            B=low[i].multiply((1-frac)[:,None]);A=B if A is None else A+B
        A=A.tocsr();A.eliminate_zeros()
        if A.nnz: gs[i]=A
    return sorted(gs.items()),dict(min_second=lo,full_second=hi,group_feasible=(lo<=S+1e-12)&(hi>=S-1e-12),fraction=frac)

class Energy37(ClassForward):
    def __init__(self,p,N,h,v0=1.,K=96,vmax=48.,L=64,prune=1e-10,target='continuous',correct=True,residual='row'):
        ProjectedEnergy.__init__(self,p,N,h,v0,K,vmax,L,prune)
        self.rule='three_moments'; self.cubatures=[];self.diagnostics=[];self.means=[];self.group_diag=[]
        for v,(U,I,d) in zip(([v0],self.g),(self.root,self.regular)):
            rs,m,diag=positive_rule(v,self.g,U,I,p,h,target,residual);self.cubatures.append(rs);self.means.append(m);self.diagnostics.append(diag)
        imax=max(float(I[U>0].max()) for rs in self.cubatures for I,U in rs if np.any(U>0))
        self.igrid=imax*np.linspace(0,1,L+1)**2;self.groups=[]
        for v,(U,_,_),m,rs in zip(([v0],self.g),(self.root,self.regular),self.means,self.cubatures):
            _,S=moments(v,p,h);gs,diag=correct_group(U,m,rs,self.igrid,S);self.group_diag.append(diag);self.groups.append(gs if correct else sorted(collect(rs,self.igrid).items()))
