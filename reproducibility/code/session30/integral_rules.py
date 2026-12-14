"""Positive row-moment cubature and exact Feynman-Kac projected kernel.
All times in years. Independent tilted kernel has no pruning.
"""
import numpy as np
from scipy.integrate import quad
from scipy.stats import ncx2
from functools import lru_cache

@lru_cache(None)
def second_coeffs(k,xi,h):
    B=lambda t:-np.expm1(-k*t)/k
    A=lambda t:xi**2/k*np.exp(-k*t)*(-np.expm1(-k*t))
    D=lambda t:xi**2/(2*k)*(-np.expm1(-k*t))**2
    return tuple(2*quad(lambda s: f(s)*B(h-s),0,h,epsabs=1e-18)[0] for f in (A,D))

def moments(v,p,h):
    v=np.asarray(v); M=v*(-np.expm1(-p.kappa*h))/p.kappa + (h+np.expm1(-p.kappa*h)/p.kappa)
    a,b=second_coeffs(p.kappa,p.xi,h)
    return M, M*M+a*v+b

def row_rule(v,U,I,p,h):
    M,S=moments(v,p,h); base=np.sum(U*I**2,axis=1)
    r=np.maximum(0,(S-base)/np.maximum(base,1e-300)); r=r[:,None]
    # lower point strictly positive when mean is positive; high point and weights
    # chosen so multiplier mean=1, variance=r. Use symmetric points for small r.
    a=np.minimum(.5,np.sqrt(r)); b=np.divide(r,a,out=np.zeros_like(r),where=a>0)
    prob=np.divide(a,a+b,out=np.zeros_like(a),where=a+b>0)
    return [(I*(1-a),U*(1-prob)),(I*(1+b),U*prob)], S-base

def tilted(v,g,p,h,q):
    """E[exp(q I) stochastic-rounded endpoint indicator] for real q<k²/(2xi²).
    q may be row-specific. Exact in real arithmetic before endpoint cap.
    """
    v=np.asarray(v)[:,None]; q=np.broadcast_to(q,(len(v),))[:,None]
    k=p.kappa; xi=p.xi; d=np.sqrt(k*k-2*xi*xi*q); assert np.all(d>0)
    r=2*q/(k+d); s=xi*xi*(-np.expm1(-d*h))/(4*d); df=4*k/(xi*xi); lam=v*np.exp(-d*h)/s
    H=1+2*s*r; assert np.all(H>0)
    logZ=r*(v+k*h)-df/2*np.log1p(2*s*r)-r*s*lam/H
    s=s/H; lam=lam/H; x=g[None,:]/s
    def intervals(df):
        c=ncx2.cdf(x,df,lam); sf=ncx2.sf(x,df,lam)
        return np.maximum(0,np.where(c[:,:-1]>.5,sf[:,:-1]-sf[:,1:],c[:,1:]-c[:,:-1])),sf[:,-1]
    m,t=intervals(df); m2,_=intervals(df+2); m4,_=intervals(df+4)
    first=s*(df*m2+lam*m4); R=np.clip((first-g[:-1]*m)/np.diff(g),0,m)
    A=np.zeros((len(v),len(g))); A[:,:-1]+=m-R; A[:,1:]+=R; A[:,-1]+=t
    return A*np.exp(logZ)

def bridge_moments(v,g,p,h,eps=.002):
    """One-sided fourth-order derivative of exact tilted kernel, scaled per row.
    Returns unnormalized first/second joint moments, not exact numerical values.
    """
    M,_=moments(v,p,h); scale=np.maximum(M,1e-16); mats=np.stack([tilted(v,g,p,h,-j*eps/scale) for j in range(6)])
    # 5th order first and 4th order second derivative at zero (nodes 0..5)
    x=np.arange(6,dtype=float); A=np.array([x**j for j in range(6)]); f=np.zeros(6); f[1]=1; w=np.linalg.solve(A,f); f[:]=0; f[2]=2; z=np.linalg.solve(A,f)
    # subtract zero matrix to reduce cancellation (weights sum to zero)
    delta=mats-mats[0]; J1=-np.tensordot(w,delta,axes=1)*scale[:,None]/eps; J2=np.tensordot(z,delta,axes=1)*(scale[:,None]/eps)**2
    return mats[0],J1,J2

def bridge_rule(v,g,p,h,eps=.002):
    U,J1,J2=bridge_moments(v,g,p,h,eps); M,S=moments(v,p,h)
    # Tiny joint probabilities may have unreliable derivatives. A nonnegative
    # safeguard is explicit, measured in row moment diagnostics; no pruning.
    mean=np.divide(J1,U,out=np.zeros_like(U),where=U>0); sec=np.divide(J2,U,out=np.zeros_like(U),where=U>0)
    bad=(mean<=0)|(sec<mean**2)|~np.isfinite(sec)|~np.isfinite(mean)
    # For unreliable edges use the exact row mean (never an unreported drop).
    mean=np.where(bad,M[:,None],mean); sec=np.where(bad,mean**2,sec)
    r=np.maximum(0,np.divide(sec,mean**2,out=np.zeros_like(sec),where=mean>0)-1)
    a=np.minimum(.5,np.sqrt(r)); b=np.divide(r,a,out=np.zeros_like(r),where=a>0); prob=np.divide(a,a+b,out=np.zeros_like(a),where=a+b>0)
    return U,[(mean*(1-a),U*(1-prob)),(mean*(1+b),U*prob)],dict(bad_mass=np.sum(U*bad,axis=1),raw_mean_error=J1.sum(1)-M,raw_second_error=J2.sum(1)-S,raw_mixed=J1@g)

def bridge_safe(v,g,U,I,p,h,eps=.002,cutoff=1e-12):
    """Bridge moment estimates on significant branches, with positive row correction.
    Uses the caller's (possibly pruned) transition U. Tail fallback is explicit.
    No claim of exact conditional moments on safeguarded branches.
    """
    U0,J1,J2=bridge_moments(v,g,p,h,eps); M,S=moments(v,p,h)
    mean=np.divide(J1,U0,out=np.zeros_like(U0),where=U0>cutoff); sec=np.divide(J2,U0,out=np.zeros_like(U0),where=U0>cutoff)
    valid=(U0>cutoff)&(mean>0)&(sec>=mean**2)&np.isfinite(sec)&np.isfinite(mean)
    var=np.where(valid,np.maximum(0,sec-mean**2),0.); mean=np.where(valid,mean,I)
    raw_mean=np.sum(U*mean,axis=1); scale=M/raw_mean; mean*=scale[:,None]; var*=scale[:,None]**2
    base=np.sum(U*mean**2,axis=1); shrink=np.minimum(1,np.sqrt(np.maximum(0,S-M*M)/np.maximum(base-M*M,1e-300)))
    mean=M[:,None]+shrink[:,None]*(mean-M[:,None]); base=np.sum(U*mean**2,axis=1)
    missing=np.maximum(0,S-base); vs=np.sum(U*var,axis=1); fac=np.divide(missing,vs,out=np.zeros_like(vs),where=vs>0)
    var*=fac[:,None]; var=np.where((vs==0)[:,None],missing[:,None]*mean**2/np.maximum(base[:,None],1e-300),var)
    r=np.divide(var,mean**2,out=np.zeros_like(var),where=mean>0)
    a=np.minimum(.5,np.sqrt(r)); b=np.divide(r,a,out=np.zeros_like(r),where=a>0); prob=np.divide(a,a+b,out=np.zeros_like(a),where=a+b>0)
    rs=[(mean*(1-a),U*(1-prob)),(mean*(1+b),U*prob)]
    diag=dict(bad_mass=np.sum(U*~valid,axis=1),raw_mean_error=raw_mean-M,raw_second_error=J2.sum(1)-S,raw_mixed=J1@g,corrected_mixed=np.sum(U*mean*g,axis=1),scale=scale,shrink=shrink,variance_scale=fac)
    return rs,diag
