"""Positive finite-difference semigroup for the SAME conditional Gaussian PDE.
Symmetric diagonal jumps + axial jumps, with exponential-moment fitting.
No claim of bibliographic novelty. Finite periodic increment FFT only; the
state transition still uses the clipped-domain convolution in hybrid.py.
"""
import numpy as np
from scipy.fft import fftfreq,ifft2,next_fast_len
from scipy.optimize import minimize_scalar


def rates(p,I,h,dx,dy):
    xx=p.a*p.a*I+p.b*p.b*h; yy=p.c*p.c*I; xy=p.rho*p.a*p.c*I
    d=abs(xy)/(dx*dy); s=1 if xy>=0 else -1
    ax=xx/dx**2-d; ay=yy/dy**2-d
    if min(ax,ay)<-1e-12:raise ValueError('diagonal stencil not monotone at this aspect ratio')
    ax=max(ax,0);ay=max(ay,0)
    def axis(tot,delta,C,mu):
        target=mu*h+.5*C; sym=(tot+d)*2*np.sinh(delta/2)**2
        dif=(target-sym)/np.sinh(delta)
        if abs(dif)<=tot:
            return .5*(tot+dif),.5*(tot-dif),0.
        # If necessary add an independent one-sided drift to symmetric diffusion.
        # Preserves exponential moment; extra log variance is O(delta*|drift|).
        rem=target-sym; add=rem/np.expm1(np.copysign(delta,rem))
        return .5*tot+(add if rem>0 else 0),.5*tot+(add if rem<0 else 0),add*delta**2
    xp,xm,ex=axis(ax,dx,xx,p.mux); yp,ym,ey=axis(ay,dy,yy,p.muy)
    moves=np.array([[1,0],[-1,0],[0,1],[0,-1],[1,s],[-1,-s]],dtype=int)
    lam=np.array([xp,xm,yp,ym,.5*d,.5*d]); assert lam.min()>=0
    return moves,lam,ex,ey


def tail_bound(lplus,lminus,m):
    """P(|D|>m) <= sum of two Chernoff bounds for Skellam marginal."""
    def one(a,b):
        # E exp(t D)= exp(a(expm1(t))+b(expm1(-t))). Optimize.
        if a==0:return 0.
        if m<=a-b:return 1.
        # root of a e^t - b e^-t=m; positive t.
        z=(m+np.sqrt(m*m+4*a*b))/(2*a); t=np.log(z)
        return np.exp(min(0.,a*np.expm1(t)+b*np.expm1(-t)-m*t))
    return min(1.,one(lplus,lminus)+one(lminus,lplus))


def kernel(p,I,h,dx,dy,tol=1e-14):
    moves,lam,ex,ey=rates(p,I,h,dx,dy)
    widths=[]; bounds=[]
    for axis in [0,1]:
        lp=lam[moves[:,axis]==1].sum();lm=lam[moves[:,axis]==-1].sum()
        m=max(1,int(np.ceil(abs(lp-lm)+8*np.sqrt(lp+lm)+4)))
        while tail_bound(lp,lm,m)>tol/2:m=int(1.3*m)+1
        n=next_fast_len(2*m+1); widths.append(n);bounds.append(tail_bound(lp,lm,(n-1)//2))
    nx,ny=widths; fx=2*np.pi*fftfreq(nx);fy=2*np.pi*fftfreq(ny)
    expo=np.zeros((nx,ny),dtype=complex)
    for (i,j),l in zip(moves,lam):
        if l:expo+=l*np.expm1(-1j*(i*fx[:,None]+j*fy[None,:]))
    k=np.fft.fftshift(ifft2(np.exp(expo)).real); neg=max(0.,-k.min()); assert neg<1e-12
    k=np.maximum(k,0.); correction=abs(k.sum()-1); k/=k.sum()
    lo=-np.array([nx//2,ny//2]);hi=lo+np.array(k.shape)-1
    return k,lo,hi,dict(alias_bound=sum(bounds),roundoff=neg,mass_correction=correction,extra_var_X=ex,extra_var_Y=ey)
