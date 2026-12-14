"""Periodic Fourier propagation of the SAME grouped energy kernel.
CTMC is positive on the torus in exact arithmetic. Gaussian spectral is
not generally positive on a discrete mesh: diagnostic only. No clipping.
Frequency batches bound memory; one payoff evaluation per time step.
"""
from pathlib import Path
import sys,time
import numpy as np
from scipy.fft import fftfreq,fft2
from numpy.polynomial.legendre import leggauss
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'session30'))
from engine import Energy30
from checks import P,param,oracle
from benchmarks import AP,AG,p0,g0,tax,inflation
from ctmc_stencil import rates

def multiplier(p,I,h,fx,fy,dx,method):
    if method=='gaussian':
        x=fx/dx;y=fy/dx
        return np.exp(1j*h*(p.mux*x+p.muy*y)-.5*((p.a*p.a*I+p.b*p.b*h)*x*x+2*p.rho*p.a*p.c*I*x*y+p.c*p.c*I*y*y))
    moves,lam,*_=rates(p,I,h,dx,dx)
    return np.exp(sum(l*np.expm1(1j*(i*fx+j*fy)) for (i,j),l in zip(moves,lam)))

def payoff(x,t,dx,order):
    a=AP*p0*np.exp(inflation*t); b=AG*g0*np.exp(inflation*t)
    f=a*np.exp(x[:,None])-b*np.exp(x[None,:])+tax
    if order==0:return np.maximum(-f,0)
    z,w=leggauss(order);z*=dx/2;w/=2
    return sum(wi*wj*np.maximum(b*np.exp(x[None,:]+j)-a*np.exp(x[:,None]+i)-tax,0) for i,wi in zip(z,w) for j,wj in zip(z,w))

def run(E,nx,dx,method,batch=192):
    start=time.perf_counter();N=E.N;h=E.h;p=E.p; freq=2*np.pi*fftfreq(nx); fx,fy=np.meshgrid(freq,freq,indexing='ij');fx=fx.ravel();fy=fy.ravel()
    x=np.fft.fftfreq(nx)*nx*dx
    phi=np.empty((N+1,nx*nx),complex);phi[0]=1
    iv=[]; U=[]
    for gs in E.groups:
        iv.append(np.array([I for I,A in gs]));U.append(np.stack([A.toarray().ravel() for I,A in gs]).astype(complex))
    m=len(E.g)
    for i in range(0,nx*nx,batch):
        j=min(i+batch,nx*nx); f=fx[i:j];g=fy[i:j]
        a=(np.stack([multiplier(p,I,h,f,g,dx,method) for I in iv[0]],axis=1)@U[0]).reshape(j-i,1,m)
        phi[1,i:j]=a.sum(axis=2)[:,0]
        A=(np.stack([multiplier(p,I,h,f,g,dx,method) for I in iv[1]],axis=1)@U[1]).reshape(j-i,m,m)
        for n in range(2,N+1):
            a=a@A;phi[n,i:j]=a.sum(axis=2)[:,0]
    pv=np.zeros(4);prev=None;neg=border=masserr=imag=0.;edge=abs(x)>dx*(nx//2-2)
    for n in range(N+1):
        t=n*h; cc=fft2(phi[n].reshape(nx,nx))/nx**2; a=cc.real
        imag=max(imag,abs(cc.imag).max());neg=max(neg,-a[a<0].sum());masserr=max(masserr,abs(a.sum()-1));border=max(border,abs(a[edge,:]).sum()+abs(a[~edge,:][:,edge]).sum())
        f=np.exp(inflation*t)*(AP*p0*np.exp(x[:,None])-AG*g0*np.exp(x[None,:]))+tax
        vals=np.exp(-.03*t)*np.array([np.sum(a*f),*[np.sum(a*payoff(x,t,dx,k)) for k in [0,4,8]]])
        if prev is not None:pv+=h*(vals+prev)/2
        prev=vals
    return dict(method=method,N=N,K=E.K,L=E.L,T=N*h,v0=E.v0,rule=E.rule,nx=nx,dx=dx,halfwidth=dx*(nx//2),signed=pv[0],negative=pv[1],cell4=pv[2],cell8=pv[3],negative_mass=neg,border=border,masserr=masserr,imag=imag,seconds=time.perf_counter()-start,work_MiB=(batch*m*m*16+phi.nbytes+sum(u.nbytes for u in U))/2**20)
