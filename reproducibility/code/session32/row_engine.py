"""Restrict sparse contractions to active source rows inside each support class."""
from blocked_engine import *
class RowBlockedEnergy(BlockedEnergy):
    def blockplan(self,n,nx,ny):
        key=(int(n>0),nx,ny)
        if key in self.blockplans:return self.blockplans[key]
        plans=super().blockplan(n,nx,ny);new=[]
        for lo,hi,shape,active,ks in plans:
            entries=[]
            for A,ix,k in ks:
                rows=np.flatnonzero(np.diff(A.indptr));entries.append((A[rows],ix,k,rows))
            new.append((lo,hi,shape,active,entries))
        self.blockplans[key]=new;return new
    def cache_bytes(self):
        return sum(k.nbytes for ps in self.blockplans.values() for _,_,_,_,ks in ps for A,ix,k,rows in ks)
    def backward(self,n,a):
        nx,ny=a.shape[-2:];tx,ty=self.tile or (nx,ny);m=1 if n==0 else len(self.g)
        b=np.zeros((m,nx,ny));self.work=0
        for i in range(0,nx,tx):
            for j in range(0,ny,ty):
                bx=min(tx,nx-i);by=min(ty,ny-j)
                for lo,hi,shape,active,ks in self.blockplan(n,bx,by):
                    x=np.clip(np.arange(i+lo[0],i+bx+hi[0]),0,nx-1);y=np.clip(np.arange(j+lo[1],j+by+hi[1]),0,ny-1)
                    ap=a[np.ix_(active,x,y)];f=rfft2(ap,s=shape,axes=(-2,-1));del ap
                    out=np.zeros((m,f.shape[1]*f.shape[2]),complex)
                    for A,ix,k,rows in ks:
                        tmp=(f[ix]*k.conj()).reshape(len(ix),-1);mixed=A@tmp;out[rows]+=mixed
                        self.work=max(self.work,f.nbytes+out.nbytes+tmp.nbytes+2*mixed.nbytes);del tmp,mixed
                    z=irfft2(out.reshape(m,*f.shape[1:]),s=shape,axes=(-2,-1));self.work=max(self.work,f.nbytes+out.nbytes+z.nbytes)
                    b[:,i:i+bx,j:j+by]+=z[...,:bx,:by]
        return b
