"""Support partition and spatial tiles, exact clipped backward operator."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'session31'))
from fast_engine import FastEnergy,Energy30,np,rfft2,irfft2,next_fast_len
class BlockedEnergy(FastEnergy):
    def configure(self,ratio=1.35,tile=None):
        if ratio<=1:raise ValueError('ratio must exceed one')
        self.ratio=ratio;self.tile=tile;self.blockplans={};self.work=0
    def prepare(self,*args,**kwargs):
        super().prepare(*args,**kwargs);self.configure()
    def blockplan(self,n,nx,ny):
        key=(int(n>0),nx,ny)
        if key in self.blockplans:return self.blockplans[key]
        classes={}
        for A,ix,k,l,u in self.layers[key[0]]:
            q=tuple(np.floor(np.log(1+(u-l)/np.array([nx,ny]))/np.log(self.ratio)).astype(int))
            classes.setdefault(q,[]).append((A,ix,k,l,u))
        plans=[]
        for lay in classes.values():
            lo=np.min([a[3] for a in lay],axis=0);hi=np.max([a[4] for a in lay],axis=0)
            shape=tuple(next_fast_len(int(s),real=True) for s in np.array([nx,ny])+hi-lo)
            active=np.unique(np.concatenate([a[1] for a in lay]));ks=[]
            for A,ix,k,l,u in lay:
                z=np.zeros(shape);i,j=l-lo;z[i:i+k.shape[0],j:j+k.shape[1]]=k
                ks.append((A,np.searchsorted(active,ix),rfft2(z)))
            plans.append((lo,hi,shape,active,ks))
        self.blockplans[key]=plans;return plans
    def cache_bytes(self):
        return sum(k.nbytes for ps in self.blockplans.values() for _,_,_,_,ks in ps for A,ix,k in ks)
    def forward(self,n,a):return Energy30.forward(self,n,a)
    def backward(self,n,a):
        nx,ny=a.shape[-2:];tx,ty=self.tile or (nx,ny);m=1 if n==0 else len(self.g)
        b=np.zeros((m,nx,ny));self.work=0
        for i in range(0,nx,tx):
            for j in range(0,ny,ty):
                bx=min(tx,nx-i);by=min(ty,ny-j)
                for lo,hi,shape,active,ks in self.blockplan(n,bx,by):
                    # Halo from global input; clipping ONLY at global edges.
                    x=np.clip(np.arange(i+lo[0],i+bx+hi[0]),0,nx-1);y=np.clip(np.arange(j+lo[1],j+by+hi[1]),0,ny-1)
                    ap=a[np.ix_(active,x,y)];f=rfft2(ap,s=shape,axes=(-2,-1));del ap
                    out=np.zeros((m,f.shape[1]*f.shape[2]),complex)
                    for A,ix,k in ks:
                        tmp=(f[ix]*k.conj()).reshape(len(ix),-1);mixed=A@tmp;out+=mixed
                        self.work=max(self.work,f.nbytes+out.nbytes+tmp.nbytes+mixed.nbytes);del tmp,mixed
                    z=irfft2(out.reshape(m,*f.shape[1:]),s=shape,axes=(-2,-1));self.work=max(self.work,f.nbytes+out.nbytes+z.nbytes)
                    b[:,i:i+bx,j:j+by]+=z[...,:bx,:by]
        return b
