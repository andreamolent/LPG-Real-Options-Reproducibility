"""Local fallback for Boost overflow; Poisson mixture of central chi-squares.
No global scipy patch; callers explicitly replace their module-level ncx2 reference.
"""
import numpy as np
from scipy.stats import ncx2 as boost, poisson
from scipy.special import gammainc,gammaincc
from functools import lru_cache

@lru_cache(maxsize=4096)
def weights(lam):
    m=lam/2
    lo=max(0,int(poisson.ppf(1e-17,m))) if m else 0
    hi=int(poisson.isf(1e-15,m)) if m else 0
    # isf can suffer loss of significance, extend conservatively
    hi=max(hi,int(np.ceil(m+12*np.sqrt(m+1)+30)))
    j=np.arange(lo,hi+1); w=poisson.pmf(j,m)
    # normalized mixture; omitted Poisson mass bounded separately
    tail=(poisson.cdf(lo-1,m) if lo else 0.)+poisson.sf(hi,m)
    return j,w/w.sum(),tail

def mixture(x,df,lam,sf=False):
    j,w,tail=weights(float(lam)); f=gammaincc if sf else gammainc
    return float(w@f(df/2+j,x/2)),float(tail)

class StableNCX2:
    def __init__(self):self.fallback=[]
    def _eval(self,x,df,lam,sf):
        x,d,l=np.broadcast_arrays(x,df,lam); shape=x.shape;x=x.ravel();d=d.ravel();l=l.ravel();o=np.empty_like(x,dtype=float);fn=boost.sf if sf else boost.cdf
        def rec(a,b):
            try:
                y=fn(x[a:b],d[a:b],l[a:b]);
                if not np.all(np.isfinite(y)):raise ArithmeticError('nonfinite Boost output')
                o[a:b]=y
            except (ArithmeticError,RuntimeError):
                if b-a>1:
                    m=(a+b)//2;rec(a,m);rec(m,b)
                else:
                    o[a],tail=mixture(x[a],d[a],l[a],sf);self.fallback.append((x[a],d[a],l[a],sf,o[a],tail))
        rec(0,len(x));return o.reshape(shape)
    def sf(self,x,df,lam):return self._eval(x,df,lam,True)
    def cdf(self,x,df,lam):return self._eval(x,df,lam,False)
