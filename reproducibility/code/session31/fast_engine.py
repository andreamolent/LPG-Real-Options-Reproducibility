"""Same clipped CTMC operator as session29/30, with common FFT padding.
Linearity permits one forward FFT and one inverse FFT per state, not per group.
No periodic boundary for the physical state; FFT padding implements linear convolution.
"""
from spectral import *
from scipy.fft import rfft2,irfft2,next_fast_len
from hybrid import _fold_axis

class FastEnergy(Energy30):
    def prepare(self,dx,dy,order,method='ctmc',alias_tol=1e-14):
        super().prepare(dx,dy,order,method,alias_tol);self.plans={}
    def plan(self,n,nx,ny):
        key=(int(n>0),nx,ny)
        if key in self.plans:return self.plans[key]
        lay=self.layers[key[0]];lo=np.min([a[3] for a in lay],axis=0);hi=np.max([a[4] for a in lay],axis=0)
        full=np.array([nx,ny])+hi-lo; shape=tuple(next_fast_len(int(s),real=True) for s in full); ks=[]
        for A,ix,k,l,u in lay:
            a=np.zeros(shape);i,j=l-lo;a[i:i+k.shape[0],j:j+k.shape[1]]=k
            ks.append((A,ix,rfft2(a)))
        result=(lo,hi,full,shape,ks);self.plans[key]=result;return result
    def forward(self,n,a):
        nx,ny=a.shape[-2:];lo,hi,full,shape,ks=self.plan(n,nx,ny); f=rfft2(a,s=shape,axes=(-2,-1));out=np.zeros((len(self.g),*f.shape[1:]),complex);ff=f.reshape(len(a),-1)
        for A,ix,k in ks:
            mix=(A.T@ff).reshape(len(ix),*f.shape[1:]);out[ix]+=mix*k
        z=irfft2(out,s=shape,axes=(-2,-1))[...,:full[0],:full[1]];sx,sy=-lo
        self.outside_mass+=float(max(0.,z.sum()-z[:,sx:sx+nx,sy:sy+ny].sum()))
        b=_fold_axis(_fold_axis(z,nx,lo[0],-2),ny,lo[1],-1);self.fft_negative=max(self.fft_negative,float(max(0.,-b.min())))
        if b.min()<-1e-10*max(1.,abs(b).max()):raise ArithmeticError('material FFT negativity')
        return b
    def backward(self,n,a):
        nx,ny=a.shape[-2:];lo,hi,full,shape,ks=self.plan(n,nx,ny)
        ap=np.pad(a,((0,0),(-lo[0],hi[0]),(-lo[1],hi[1])),mode='edge');f=rfft2(ap,s=shape,axes=(-2,-1));out=np.zeros((1 if n==0 else len(self.g),f.shape[1]*f.shape[2]),complex)
        for A,ix,k in ks:
            out+=A@(f[ix]*k.conj()).reshape(len(ix),-1)
        return irfft2(out.reshape(len(out),*f.shape[1:]),s=shape,axes=(-2,-1))[...,:nx,:ny].copy()
