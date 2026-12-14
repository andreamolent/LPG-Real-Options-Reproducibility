"""Positive tree--Gaussian PDE semigroup for asymmetric Heston.
Reuse historical Factor lattice, Arrow-Debreu curve fitting principle and
level interpolation. No artificial CIR upper cap; no stopping yet.
"""
from pathlib import Path
import sys
from dataclasses import dataclass
from collections import defaultdict
from functools import lru_cache
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import quad
from numba import njit
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'original/GPL_revisione'))
from mean_reverting_tree import Factor
from rate_curve import discount_curve

@dataclass(frozen=True)
class Params:
    a:float; b:float; c:float; rho:float; kappa:float; xi:float
    mux:float=0.; muy:float=0.

def lattice(kind,x,k,theta,sigma,h,N,spacing=1.):
    if sigma==0:
        H=[{0:theta+(x-theta)*np.exp(-k*h*n)} for n in range(N+1)]
        return H,[{0:{0:1.}} for n in range(N)]
    return Factor(kind,x,k,theta,sigma,h,spacing).build(N)

def matrices(H,tr):
    out=[]
    for n,T in enumerate(tr):
        ix={k:i for i,k in enumerate(H[n+1])}; A=np.zeros((len(H[n]),len(ix)))
        for i,k in enumerate(H[n]):
            for j,w in T[k].items(): A[i,ix[j]]=w
        out.append(A)
    return out

def rate_cov(t,k,sigma):
    f=lambda s: np.exp(-k*s)
    g=lambda s: -np.expm1(-k*s)/k if k else s
    return sigma*sigma*np.array([[quad(lambda s:f(s)**2,0,t)[0],quad(lambda s:f(s)*g(s),0,t)[0]],[quad(lambda s:f(s)*g(s),0,t)[0],quad(lambda s:g(s)**2,0,t)[0]]])

class RateTree:
    def __init__(self,N,h,k=.01568,sigma=.00761,curve=None,mode='bridge'):
        self.h=h; self.k=k; self.sigma=sigma; self.mode=mode
        self.H,self.tr=lattice('OU',0.,k,0.,sigma,h,N); self.U=matrices(self.H,self.tr)
        self.target=discount_curve(curve or ((N*h,.03),),np.arange(N+1)*h)
        C=rate_cov(h,k,sigma); B=-np.expm1(-k*h)/k if k else h; a=np.exp(-k*h)
        beta=C[0,1]/C[0,0] if C[0,0]>0 else 0.; residual=C[1,1]-beta*C[0,1]
        if residual < -1e-14: raise ArithmeticError('negative conditional variance')
        self.D=[]; self.shift=[]; self.raw_local_error=0.; q=np.ones(1); self.prices=[1.]
        for n,U in enumerate(self.U):
            z=np.array(list(self.H[n].values())); zn=np.array(list(self.H[n+1].values()))
            if mode=='bridge':
                raw=U*np.exp(-B*z[:,None]-beta*(zn[None,:]-a*z[:,None])+.5*residual)
                oracle=np.exp(-B*z+.5*C[1,1]); self.raw_local_error=max(self.raw_local_error,float(np.max(abs(raw.sum(1)/oracle-1))))
            elif mode=='left': raw=U*np.exp(-h*z[:,None])
            else: raise ValueError(mode)
            s=np.log((q@raw).sum()/self.target[n+1])/h
            D=raw*np.exp(-s*h); self.D.append(D); self.shift.append(s); q=q@D; self.prices.append(q.sum())
        self.curve_error=float(np.max(abs(np.array(self.prices)-self.target)))
    def terminal(self,eta,discount=True):
        q=np.ones(1)
        for D in self.D if discount else self.U:q=q@D
        return float(q@np.exp(eta*np.array(list(self.H[-1].values()))))

@lru_cache(None)
def integral_coeffs(k,xi,h):
    q=np.exp(-k*h); ell=-np.expm1(-k*h)
    cv=quad(lambda s:np.exp(-k*(h-s))*xi*xi/k*np.exp(-k*s)*(-np.expm1(-k*s)),0,h,epsabs=1e-16)[0]
    c0=quad(lambda s:np.exp(-k*(h-s))*xi*xi/(2*k)*(-np.expm1(-k*s))**2,0,h,epsabs=1e-16)[0]
    return q,ell,cv,c0

def integrated(v,vn,h,rule,p=None):
    if rule=='left':return h*v
    if rule=='trap':return .5*h*(v+vn)
    if rule=='affine':
        q,ell,cv,c0=integral_coeffs(p.kappa,p.xi,h)
        mean=q*v+ell; var=p.xi*p.xi/p.kappa*(v*q*ell+.5*ell*ell)
        m=h+(v-1)*ell/p.kappa
        beta=(v*cv+c0)/var if var>0 else 0.
        intercept=m-beta*mean
        if intercept < -1e-13:raise ArithmeticError('negative affine integral intercept')
        return max(0.,intercept)+beta*vn
    raise ValueError(rule)

def covariance(p,I,h):
    return np.array([[p.a*p.a*I+p.b*p.b*h,p.rho*p.a*p.c*I],[p.rho*p.a*p.c*I,p.c*p.c*I]])

def level_offset(delta,dx):
    j=int(np.floor(delta/dx)); w=np.expm1(delta-j*dx)/np.expm1(dx)
    if w < -1e-12 or w>1+1e-12:raise ArithmeticError('interpolation weight')
    return ((j,1-w),(j+1,w))

def stencil(p,I,h,dx,dy,order):
    C=covariance(p,I,h); sx=np.sqrt(C[0,0]); beta=C[1,0]/sx if sx>0 else 0.; resid=C[1,1]-beta*beta
    if resid < -1e-12:raise ArithmeticError('covariance not PSD')
    sy=np.sqrt(max(0.,resid)); z,w=hermgauss(order); z=z*np.sqrt(2); w=w/np.sqrt(np.pi); out=defaultdict(float)
    for i,wi in zip(z,w):
        for j,wj in zip(z,w):
            for ix,wx in level_offset(p.mux*h+sx*i,dx):
                for iy,wy in level_offset(p.muy*h+beta*i+sy*j,dy):out[ix,iy]+=wi*wj*wx*wy
    d=np.array(list(out),dtype=np.int64); pr=np.array(list(out.values())); mask=pr!=0; d=d[mask]; pr=pr[mask]
    if pr.min()<0 or abs(pr.sum()-1)>2e-13:raise ArithmeticError('invalid stencil')
    return d,pr

@njit
def push(a,b,d,w):
    nx,ny=a.shape
    for k in range(len(w)):
        ix,iy=d[k]; c=w[k]
        for i in range(nx):
            ii=min(nx-1,max(0,i+ix))
            for j in range(ny):
                jj=min(ny-1,max(0,j+iy)); b[ii,jj]+=c*a[i,j]

@njit
def pull(a,b,d,w):
    nx,ny=a.shape
    for k in range(len(w)):
        ix,iy=d[k]; c=w[k]
        for i in range(nx):
            ii=min(nx-1,max(0,i+ix))
            for j in range(ny):
                jj=min(ny-1,max(0,j+iy)); b[i,j]+=c*a[ii,jj]

class EnergyTree:
    def __init__(self,p,N,h,v0=1.,spacing=1.,rule='trap'):
        self.p=p;self.N=N;self.h=h;self.rule=rule;self.v0=v0;self.spacing=spacing
        self.H,self.tr=lattice('CIR',v0,p.kappa,1.,p.xi,h,N,spacing); self.U=matrices(self.H,self.tr);self.edges=[]
        for n,U in enumerate(self.U):
            v=list(self.H[n].values()); vn=list(self.H[n+1].values())
            self.edges.append([(i,j,U[i,j],integrated(v[i],vn[j],h,rule,p)) for i,j in zip(*np.nonzero(U))])
    def transforms(self,u,w,z):
        p=self.p; q=.5*(u*u*p.a*p.a+2*u*w*p.rho*p.a*p.c+w*w*p.c*p.c)
        fac=np.exp(self.h*(u*p.mux+w*p.muy+.5*u*u*p.b*p.b)); a=np.ones(1)
        for n,edges in enumerate(self.edges):
            b=np.zeros(len(self.H[n+1]))
            for i,j,prob,I in edges:b[j]+=a[i]*prob*np.exp(q*I)*fac
            a=b
        return float(a@np.exp(z*np.array(list(self.H[-1].values()))))
    def prepare(self,dx,dy,order):
        self.stencils=[]; cache={}
        for edges in self.edges:
            layer=[]
            for i,j,prob,I in edges:
                if I not in cache:cache[I]=stencil(self.p,I,self.h,dx,dy,order)
                d,w=cache[I]; layer.append((i,j,d,prob*w))
            self.stencils.append(layer)
        self.cache_size=len(cache)
    def forward(self,n,a):
        b=np.zeros((len(self.H[n+1]),*a.shape[1:]))
        for i,j,d,w in self.stencils[n]:push(a[i],b[j],d,w)
        return b
    def backward(self,n,a):
        b=np.zeros((len(self.H[n]),*a.shape[1:]))
        for i,j,d,w in self.stencils[n]:pull(a[j],b[i],d,w)
        return b

class Hybrid:
    def __init__(self,energy,rate):self.energy=energy;self.rate=rate
    def apply(self,n,f,discount=True):
        """f has shape [V_next, Z_next, X, Y]. Discount propagated WITH Z_next."""
        D=self.rate.D[n] if discount else self.rate.U[n]
        mixed=np.einsum('ij,vjxy->vixy',D,f,optimize=True)
        return np.stack([self.energy.backward(n,mixed[:,i]) for i in range(D.shape[0])],axis=1)
    def source(self,n,g0,g1):
        return .5*self.energy.h*(g0+self.apply(n,g1))

# Session 29: same branch-conditioned Gaussian operator, shared stencils by
# mean-preserving interpolation of the branch integral. No new physical cap.
from scipy.signal import fftconvolve


def _fold_axis(a,n,lo,axis):
    # Full convolution index j corresponds to output j+lo; clip to [0,n-1].
    a=np.moveaxis(a,axis,-1); start=-lo; stop=start+n
    b=a[...,start:stop].copy(); b[...,0]+=a[...,:start].sum(axis=-1); b[...,-1]+=a[...,stop:].sum(axis=-1)
    return np.moveaxis(b,-1,axis)


def _kernel(d,w):
    lo=np.minimum(d.min(axis=0),0); hi=np.maximum(d.max(axis=0),0)
    k=np.zeros(tuple(hi-lo+1)); k[d[:,0]-lo[0],d[:,1]-lo[1]]=w
    return k,lo,hi


def _forward_batch(a,k,lo,diagnostics=None):
    z=fftconvolve(a,k[None,:,:],axes=(-2,-1),mode='full')
    if diagnostics is not None:
        sx,sy=-lo; nx,ny=a.shape[-2:]; diagnostics.append(float(max(0.,z.sum()-z[:,sx:sx+nx,sy:sy+ny].sum())))
    return _fold_axis(_fold_axis(z,a.shape[-2],lo[0],-2),a.shape[-1],lo[1],-1)


def _backward_batch(a,k,lo,hi):
    z=np.pad(a,((0,0),(-lo[0],hi[0]),(-lo[1],hi[1])),mode='edge')
    return fftconvolve(z,k[None,::-1,::-1],axes=(-2,-1),mode='valid')


class ProjectedEnergy(EnergyTree):
    def __init__(self,p,N,h,v0=1.,K=96,vmax=48.,L=32,prune=1e-10):
        from projected import project,group
        self.p=p;self.N=N;self.h=h;self.v0=v0;self.rule='corrected_affine';self.K=K;self.vmax=vmax;self.L=L
        self.g=vmax*np.linspace(0,1,K+1)**4
        self.H=[{0:v0}]+[dict(enumerate(self.g))]*N
        self.root=project([v0],self.g,p,h,prune);self.regular=project(self.g,self.g,p,h,prune)
        imax=max(self.root[1].max(),self.regular[1].max()); self.igrid=imax*np.linspace(0,1,L+1)**2
        self.groups=[group(*x[:2],self.igrid) for x in [self.root,self.regular]]
        self.fft_negative=0.; self.outside_mass=0.
    def prepare(self,dx,dy,order,method="gh",alias_tol=1e-14):
        cache={};self.layers=[]; self.stencil_diagnostics=[]; self.method=method
        for groups in self.groups:
            layer=[]
            for I,U in groups:
                if I not in cache:
                    if method=='gh':cache[I]=_kernel(*stencil(self.p,I,self.h,dx,dy,order))
                    elif method=='ctmc':
                        from ctmc_stencil import kernel
                        k,lo,hi,diag=kernel(self.p,I,self.h,dx,dy,tol=alias_tol);cache[I]=(k,lo,hi);self.stencil_diagnostics.append(diag)
                    else:raise ValueError(method)
                active=np.unique(U.indices); A=U[:,active].tocsr(); layer.append((A,active,*cache[I]))
            self.layers.append(layer)
        self.cache_size=len(cache)
    def forward(self,n,a):
        b=np.zeros((len(self.g),*a.shape[1:]));flat=a.reshape(len(a),-1); outside=[]
        for A,ix,k,lo,hi in self.layers[int(n>0)]:
            mix=(A.T@flat).reshape(len(ix),*a.shape[1:]); b[ix]+=_forward_batch(mix,k,lo,outside)
        # FFT is an acceleration of positive finite stencil; only roundoff allowed.
        self.outside_mass+=sum(outside)
        self.fft_negative=max(self.fft_negative,float(max(0.,-b.min())))
        if b.min()<-1e-10*max(1.,abs(b).max()):raise ArithmeticError('material FFT negativity')
        return b
    def backward(self,n,a):
        b=np.zeros((1 if n==0 else len(self.g),*a.shape[1:]));flat=b.reshape(len(b),-1)
        for A,ix,k,lo,hi in self.layers[int(n>0)]:
            conv=_backward_batch(a[ix],k,lo,hi);flat+=A@conv.reshape(len(ix),-1)
        return b
    def transforms(self,u,w,z,grouped=True):
        p=self.p;q=.5*(u*u*p.a*p.a+2*u*w*p.rho*p.a*p.c+w*w*p.c*p.c)
        fac=np.exp(self.h*(u*p.mux+w*p.muy+.5*u*u*p.b*p.b));a=np.ones(1)
        for n in range(self.N):
            if grouped:
                a=sum((a@A)*np.exp(q*I)*fac for I,A in self.groups[int(n>0)])
            else:
                U,I,_=[self.root,self.regular][int(n>0)];a=a@(U*np.exp(q*I)*fac)
        return float(a@np.exp(z*self.g))
