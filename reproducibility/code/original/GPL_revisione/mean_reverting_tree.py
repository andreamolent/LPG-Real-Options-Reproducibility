"""Adaptive recombining lattices for CIR and OU. Research prototype.
No imposed upper cap: only nodes reached with positive probability are retained.
A mixture of two bracketing distributions matches exact conditional moments.
"""
from dataclasses import dataclass
import numpy as np
from math import exp, expm1, sqrt, floor, ceil

@dataclass(frozen=True)
class Factor:
    kind: str
    initial: float
    kappa: float
    theta: float
    sigma: float
    h: float
    spacing: float = 1.0

    @property
    def step(self):
        return self.spacing*self.sigma*sqrt(self.h)/(2 if self.kind=='CIR' else 1)

    def node(self,j):
        z=j*self.step
        return z*z if self.kind=='CIR' else self.theta+z

    def index(self,x):
        return (sqrt(max(0,x)) if self.kind=='CIR' else x-self.theta)/self.step

    def moments(self,x,t=None):
        a=self.kappa; q=exp(-a*self.h); b=-expm1(-a*self.h)
        m=q*x+b*self.theta
        if self.kind=='CIR':
            s2=self.sigma**2/a*(x*q*b+self.theta*b*b/2)
        else:
            s2=self.sigma**2*(-expm1(-2*a*self.h))/(2*a)
        return m,s2

    def transition(self,x):
        m,s2=self.moments(x)
        j=self.index(m); l=floor(j); u=ceil(j)
        if self.kind=='CIR': l=max(0,l)
        # Guard against roundoff in inverse mapping.
        while self.node(l)>m and (self.kind!='CIR' or l>0): l-=1
        while self.node(u)<m: u+=1
        def var(lo,hi): return max(0.,(m-self.node(lo))*(self.node(hi)-m))
        def pair(lo,hi):
            if lo==hi: return {lo:1.}
            low,high=self.node(lo),self.node(hi)
            p=(m-low)/(high-low)
            return {lo:1-p,hi:p}
        v0=var(l,u); tol=1e-12*max(s2,1e-30)
        if v0>s2+tol:
            raise ValueError('Grid too coarse for conditional variance; reduce spacing')
        if abs(v0-s2)<=tol: return pair(l,u)
        # Find the closest wider bracket on either side, avoiding gratuitous
        # extreme branches. At zero the lower CIR boundary is respected.
        L,U=l,u
        for _ in range(10000):
            candidates=[(L,U+1)]
            if self.kind!='CIR' or L>0: candidates.append((L-1,U))
            # First choose a bracket sufficient to match variance; otherwise
            # expand toward the largest achievable variance per local step.
            sufficient=[p for p in candidates if var(*p)>=s2]
            if sufficient:
                L,U=min(sufficient,key=lambda p: self.node(p[1])-self.node(p[0])); break
            L,U=max(candidates,key=lambda p: var(*p))
        else: raise RuntimeError('Failed to bracket variance')
        v1=var(L,U); w=(s2-v0)/(v1-v0)
        if not 0<=w<=1: raise ArithmeticError('Invalid mixture')
        out={}
        for weight,dist in [(1-w,pair(l,u)),(w,pair(L,U))]:
            for k,p in dist.items(): out[k]=out.get(k,0.)+weight*p
        return {k:p for k,p in out.items() if p>0}

    def build(self,N):
        levels=[{None:self.initial}]; transitions=[]
        for n in range(N):
            tr={k:self.transition(x) for k,x in levels[-1].items()}
            next_keys=sorted({j for d in tr.values() for j,p in d.items() if p>0})
            levels.append({j:self.node(j) for j in next_keys}); transitions.append(tr)
        return levels,transitions


def test(f,N):
    levels,tr=f.build(N); dist={None:1.}; err=np.zeros(3)
    for n,trans in enumerate(tr):
        nxt={j:0. for j in levels[n+1]}
        for k,d in trans.items():
            x=levels[n][k]; m,v=f.moments(x)
            z=np.array([f.node(j) for j in d]); p=np.array(list(d.values()))
            err=np.maximum(err,[abs(p.sum()-1),abs(p@z-m),abs(p@((z-m)**2)-v)])
            assert np.min(p)>=0 and abs(p.sum()-1)<1e-12
            for j,w in d.items(): nxt[j]+=dist[k]*w
        dist=nxt
    z=np.array([levels[-1][j] for j in dist]); p=np.array(list(dist.values()))
    ff=Factor(f.kind,f.initial,f.kappa,f.theta,f.sigma,N*f.h,f.spacing)
    m,v=ff.moments(f.initial); approx=p@z; av=p@((z-approx)**2)
    counts=[len(l) for l in levels]
    print(f'{f.kind}: steps={N}, dt={f.h:g}; widths at 0, 1, 5, 10, 18 years: '+str([counts[min(N,round(t/f.h))] for t in (0,1,5,10,18)]))
    print('  peak width:',max(counts),'last width:',counts[-1], 'last change step:',max([0]+[i for i in range(1,len(counts)) if counts[i]!=counts[i-1]]))
    print('  max local errors (mass, mean, variance):',err)
    print('  final mean/variance errors:',abs(approx-m),abs(av-v))
    return counts

if __name__=='__main__':
    for h in [0.1,0.05]:
        N=round(18/h)
        cv=test(Factor('CIR',.04,2,.04,.3,h),N)
        ou=test(Factor('OU',.02,.5,.03,.01,h),N)
        print('  joint peak nodes:',max(a*b for a,b in zip(cv,ou)), 'full triangular terminal nodes:',(N+1)**2)
