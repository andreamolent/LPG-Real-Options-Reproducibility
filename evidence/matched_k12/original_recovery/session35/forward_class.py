"""Support-class forward propagation, exact adjoint of RowBlockedEnergy backward.
Avoids a single padded FFT over every CIR state and support.
"""
from disk_engine import *
from stream_engine import RowBlockedEnergy
from fast_engine import rfft2,irfft2
from hybrid import _fold_axis

class ClassForward(RowBlockedEnergy):
    def forward(self,n,a):
        nx,ny=a.shape[-2:];b=np.zeros((len(self.g),nx,ny))
        for lo,hi,shape,active,ks in self.blockplan(n,nx,ny):
            rows=np.unique(np.concatenate([g[3] for g in ks]));f=rfft2(a[rows],s=shape,axes=(-2,-1));ff=f.reshape(len(rows),-1)
            out=np.zeros((len(active),*f.shape[1:]),complex)
            for A,ix,k,r in ks:
                mix=(A.T@ff[np.searchsorted(rows,r)]).reshape(len(ix),*f.shape[1:]);mix*=k;out[ix]+=mix;del mix
            del ff,f
            full=np.array([nx,ny])+hi-lo
            z=irfft2(out,s=shape,axes=(-2,-1))[...,:full[0],:full[1]];del out
            sx,sy=-lo
            self.outside_mass+=float(max(0.,z.sum()-z[:,sx:sx+nx,sy:sy+ny].sum()))
            b[active]+=_fold_axis(_fold_axis(z,nx,lo[0],-2),ny,lo[1],-1)
            del z
        self.fft_negative=max(self.fft_negative,float(max(0.,-b.min())))
        if b.min()<-1e-10*max(1.,abs(b).max()):raise ArithmeticError('material FFT negativity')
        return b
