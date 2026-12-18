"""Rate-first streaming of the same clipped product operator. No approximation."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for d in ('session32','session33'):sys.path.insert(0,str(ROOT/d))
from compact_rate import SparseRate, SparseHybrid, rate_cov
from row_engine import RowBlockedEnergy

class StreamingHybrid(SparseHybrid):
    def apply(self,n,f,discount=True,out=None):
        """Public layout [V,Z,X,Y]; allocate output once; no full mixed tensor.
        Optional out can be a writable memmap (must not alias f)."""
        D=self.rate.D[n] if discount else self.rate.U[n]
        v,z,nx,ny=f.shape
        if z!=D.shape[1]:raise ValueError('incompatible rate width')
        shape=(1 if n==0 else len(self.energy.g),D.shape[0],nx,ny)
        if out is None:out=np.empty(shape,dtype=np.float64)
        if out.shape!=shape or np.may_share_memory(out,f):raise ValueError('bad or aliased output')
        a=np.empty((v,nx,ny));scratch=np.empty_like(a)
        for i in range(D.shape[0]):
            a.fill(0.)
            for k in range(D.indptr[i],D.indptr[i+1]):
                np.multiply(f[:,D.indices[k]],D.data[k],out=scratch);a+=scratch
            out[:,i]=self.energy.backward(n,a)
        return out
