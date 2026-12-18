"""Bounded OU alternative, same moments and discounted bridge as historical RateTree.
No clipping of probabilities: a wider bracket inside the grid supplies variance.
The finite cap is a numerical choice, not a physical bound or natural closure.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from functools import lru_cache
from math import floor,ceil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'session29'))
from hybrid import Factor,rate_cov,discount_curve

class CompactOU:
    def __init__(self,f,cap_sd):
        assert f.kind=='OU' and f.theta==0 and f.kappa>0
        self.f=f; self.J=ceil(cap_sd*f.sigma/np.sqrt(2*f.kappa)/f.step)
    @lru_cache(None)
    def transition(self,x):
        f=self.f; J=self.J; m,s2=f.moments(x); l=floor(f.index(m));u=ceil(f.index(m))
        assert -J<=l<=u<=J
        def var(i,j):return max(0.,(m-f.node(i))*(f.node(j)-m))
        def pair(i,j):
            if i==j:return {i:1.}
            p=(m-f.node(i))/(f.node(j)-f.node(i));return {i:1-p,j:p}
        v0=var(l,u);tol=1e-12*s2
        if v0>s2+tol:raise ValueError('grid too coarse')
        if abs(v0-s2)<=tol:return pair(l,u)
        L,U=l,u
        while var(L,U)<s2:
            cand=[]
            if U<J:cand.append((L,U+1))
            if L>-J:cand.append((L-1,U))
            if not cand:raise ValueError('cap too narrow for conditional variance')
            ok=[a for a in cand if var(*a)>=s2]
            L,U=min(ok,key=lambda a:f.node(a[1])-f.node(a[0])) if ok else max(cand,key=lambda a:var(*a))
        w=(s2-v0)/(var(L,U)-v0);d={}
        for weight,dist in [(1-w,pair(l,u)),(w,pair(L,U))]:
            for k,p in dist.items():d[k]=d.get(k,0)+weight*p
        assert min(d.values())>=0
        return {k:p for k,p in d.items() if p>0}

class SparseRate:
    """RateTree-compatible H,U,D,prices; sparse contractions, same curve fitting."""
    def __init__(self,N,h,cap_sd=None,curve=None,k=.01568,sigma=.00761):
        self.h=h;self.k=k;self.sigma=sigma;self.f=Factor('OU',0.,k,0.,sigma,h)
        self.compact=CompactOU(self.f,cap_sd) if cap_sd is not None else None
        trans=self.compact.transition if self.compact else lru_cache(None)(self.f.transition)
        C=rate_cov(h,k,sigma);B=-np.expm1(-k*h)/k; a=np.exp(-k*h);beta=C[0,1]/C[0,0];res=C[1,1]-beta*C[0,1]
        self.target=discount_curve(curve or ((N*h,.03),),np.arange(N+1)*h)
        self.H=[{None:0.}];self.U=[];self.D=[];self.shift=[];self.prices=[1.];self.raw_local_error=0.;self.local=np.zeros(3);self.closure=None;self.boundary_mass=0.;self.boundary_discounted=0.;self.q=np.ones(1);marg=np.ones(1);cache={}
        for n in range(N):
            keys=tuple(self.H[-1]);data=cache.get(keys)
            if data is None:
                rows=[trans(x) for x in self.H[-1].values()]; dst=sorted({j for d in rows for j in d});ix={j:i for i,j in enumerate(dst)};z=np.array(list(self.H[-1].values()));zn=np.array([self.f.node(j) for j in dst]);ii=[];jj=[];pp=[]
                for i,d in enumerate(rows):
                    for j,p in d.items():ii.append(i);jj.append(ix[j]);pp.append(p)
                ii=np.array(ii);jj=np.array(jj);pp=np.array(pp);shape=(len(z),len(zn));U=csr_matrix((pp,(ii,jj)),shape=shape)
                raw=csr_matrix((pp*np.exp(-B*z[ii]-beta*(zn[jj]-a*z[ii])+.5*res),(ii,jj)),shape=shape)
                m=a*z;s2=C[0,0]; self.local=np.maximum(self.local,[abs(np.asarray(U.sum(1)).ravel()-1).max(),abs(U@zn-m).max(),abs(U@(zn**2)-2*m*(U@zn)+m*m-s2).max()]);self.raw_local_error=max(self.raw_local_error,abs(np.asarray(raw.sum(1)).ravel()/np.exp(-B*z+.5*C[1,1])-1).max())
                data=(dst,zn,U,raw);cache[keys]=data
            dst,zn,U,raw=data
            if self.closure is None and tuple(dst)==keys:self.closure=n
            s=np.log((self.q@raw).sum()/self.target[n+1])/h;D=raw*np.exp(-s*h);self.q=self.q@D;marg=marg@U
            if self.compact:
                mask=abs(np.array(dst))==self.compact.J;self.boundary_mass=max(self.boundary_mass,marg[mask].sum());self.boundary_discounted=max(self.boundary_discounted,self.q[mask].sum())
            self.H.append(dict(zip(dst,zn)));self.U.append(U);self.D.append(D);self.shift.append(s);self.prices.append(self.q.sum())
        self.curve_error=abs(np.array(self.prices)-self.target).max();self.marg=marg
    def terminal(self,eta,discount=True):return float((self.q if discount else self.marg)@np.exp(eta*np.array(list(self.H[-1].values()))))

class SparseHybrid:
    """Exactly the product contraction of Hybrid.apply, with sparse rate block."""
    def __init__(self,energy,rate):self.energy=energy;self.rate=rate
    def apply(self,n,f,discount=True):
        D=self.rate.D[n] if discount else self.rate.U[n];v,z,nx,ny=f.shape
        mixed=(D@f.transpose(1,0,2,3).reshape(z,-1)).reshape(D.shape[0],v,nx,ny)
        return np.stack([self.energy.backward(n,a) for a in mixed],axis=1)
    def source(self,n,g0,g1):return .5*self.energy.h*(g0+self.apply(n,g1))
