"""Rate-first binary float64 storage, bounded explicit scratch, same product operator.
File layout [Z,V,X,Y], C order, native float64. No mmap; OS page cache separate.
Exclusive output creation avoids aliasing and accidental overwrite.
"""
from pathlib import Path
import sys,os
import numpy as np
from collections import OrderedDict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'session34'))
from stream_engine import StreamingHybrid

def read_slice(f,j,a):
    f.seek(j*a.nbytes)
    if f.readinto(memoryview(a).cast('B'))!=a.nbytes:raise IOError('short input slice')

def write_slice(f,a):
    a=np.ascontiguousarray(a,dtype=np.float64)
    if f.write(memoryview(a).cast('B'))!=a.nbytes:raise IOError('short output slice')

class DiskHybrid(StreamingHybrid):
    def apply_file(self,n,src,dst,nx,ny,discount=True,cache_slices=0):
        src,dst=Path(src),Path(dst)
        D=self.rate.D[n] if discount else self.rate.U[n]
        v=len(self.energy.g); m=1 if n==0 else v
        shape=(D.shape[1],v,nx,ny); outshape=(D.shape[0],m,nx,ny)
        if src.stat().st_size!=8*np.prod(shape):raise ValueError('input size mismatch')
        if cache_slices<0:raise ValueError("negative cache size")
        a=np.empty(shape[1:]);s=np.empty_like(a);cache=OrderedDict();self.read_count=0
        # xb is atomic and refuses alias, hardlink, existing output.
        with src.open('rb',buffering=0) as fi, dst.open('xb',buffering=0) as fo:
            try:
                for i in range(D.shape[0]):
                    a.fill(0.)
                    for k in range(D.indptr[i],D.indptr[i+1]):
                        j=int(D.indices[k]);w=D.data[k]
                        if not cache_slices:
                            read_slice(fi,j,s);self.read_count+=1;s*=w
                        else:
                            if j not in cache:
                                if len(cache)>=cache_slices:_,data=cache.popitem(last=False)
                                else:data=np.empty_like(a)
                                read_slice(fi,j,data);self.read_count+=1;cache[j]=data
                            cache.move_to_end(j);np.multiply(cache[j],w,out=s)
                        a+=s
                    write_slice(fo,self.energy.backward(n,a))
                fo.flush();os.fsync(fo.fileno())
                if fo.tell()!=8*np.prod(outshape):raise IOError('wrong output size')
            except BaseException:
                dst.unlink(missing_ok=True);raise
        return outshape
