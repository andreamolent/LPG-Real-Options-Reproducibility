"""Small-grid four-dimensional Bellman and independent forward policy audit."""
from pathlib import Path
import sys,time,csv
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).parent
for folder in ('session37','session34','session38'):sys.path.insert(0,str(ROOT/folder))
from three_moments import Energy37
from stable_ncx2 import StableNCX2
import projected,integral_rules
stable=StableNCX2();projected.ncx2=stable;integral_rules.ncx2=stable
from stream_engine import StreamingHybrid,SparseRate
from checks import P,param
from benchmarks import AP,AG,p0,g0,tax,inflation
from bellman import solve,audit,evaluate_forward
import numpy as np


def run(phase,v0,N=5,life=2,nx=9,dx=.15):
    start=time.perf_counter();h=1/12;Kgrid=12;Lgrid=24;E=Energy37(param(P.iloc[phase]),N,h,v0,Kgrid,48,Lgrid,residual='bridge');E.prepare(dx,dx,5);R=SparseRate(N,h,6);H=StreamingHybrid(E,R)
    shapes=[(len(E.H[n]),len(R.H[n]),nx,nx) for n in range(N+1)];x=(np.arange(nx)-nx//2)*dx;K=np.full(N,100.);KR=np.full(N,45.);maint=550.
    raw=[np.broadcast_to(np.exp(inflation*n*h)*(AP*p0*np.exp(x[:,None])-AG*g0*np.exp(x[None,:]))+tax,shapes[n]) for n in range(N+1)]
    def source(seq):return [H.source(n,seq[n],seq[n+1]) for n in range(N)]
    g=source([np.maximum(q,0) for q in raw]);m=source([np.full(s,maint) for s in shapes]);negative=source([np.maximum(-q,0) for q in raw]);C=[a-b for a,b in zip(g,m)];fixed=[a-b for a,b in zip(C,negative)]
    root=np.zeros(shapes[0]);ix=(0,0,nx//2,nx//2);root[ix]=1.
    def fwd(n,a,discount=True):
        b=np.stack([E.forward(n,a[:,i]) for i in range(a.shape[1])],axis=1);D=R.D[n] if discount else R.U[n];return np.einsum('ij,vixy->vjxy',D.toarray(),b,optimize=True)
    def fwd_pv(sources):
        a=root.copy();v=0.
        for n in range(N):v+=float(np.sum(a*sources[n]));a=fwd(n,a)
        return v
    base=solve(H.apply,shapes,C,K,KR,life,True,g,m);no=solve(H.apply,shapes,C,K,KR,life,False,g,m);zero=solve(H.apply,shapes,C,K,np.zeros(N),life,True,g,m);long=solve(H.apply,shapes,C,K,KR,N,True,g,m);lpg=solve(H.apply,shapes,fixed,K,KR,life,True,g,[a+b for a,b in zip(m,negative)]);restricted=solve(H.apply,shapes,C,K,KR,life,True,g,m,{0})
    rows=[];switch_bound=[np.zeros(shapes[N])]*(N+1)
    for n in range(N-1,-1,-1):switch_bound[n]=negative[n]+H.apply(n,switch_bound[n+1])
    for name,layers,cost,flows,allow in [('flex',base,KR,C,True),('no_renew',no,KR,C,False),('free_renew',zero,np.zeros(N),C,True),('long_life',long,KR,C,True),('fixed_lpg',lpg,KR,fixed,True),('install_t0_only',restricted,KR,C,True)]:
        ell=N if name=='long_life' else life;val,stats=evaluate_forward(layers,fwd,flows,K,cost,ell,root,lambda n,a:fwd(n,a,False));a=audit(layers,allow,True);s=layers[0];row=dict(phase=phase,v0=v0,N=N,life=ell,nx=nx,dx=dx,scenario=name,value=s.F[ix],immediate=s.J[ell][ix]-K[0],wait=s.J[ell][ix]-K[0]-s.gap[ix],gap=s.gap[ix],forced=s.I[ix],installed=s.A[ix],forward=val,policy_error=abs(val-s.F[ix]),forced_error=abs(fwd_pv(flows)-s.I[ix]),**stats,**a);rows.append(row)
        assert max(a.values())<1e-8,(name,a)
        assert row['policy_error']<1e-8 and row['forced_error']<1e-8 and stats['mass_error']<1e-10 and stats['negative_mass']<1e-10
        assert stats['install']<=1+1e-10 and stats['renew']<=((N-1)//ell)*stats['install']+1e-10
    err=dict(no_renew=max(float((b.F-a.F).max()) for a,b in zip(base,no)),free_renew=max(float((a.F-b.F).max()) for a,b in zip(base,zero)),free_vs_long=max(float(abs(a.F-b.F).max()) for a,b in zip(zero,long)),restricted=max(float((b.F-a.F).max()) for a,b in zip(base,restricted)),switch_lower=0.,switch_upper=0.)
    for n,(a,b) in enumerate(zip(base,lpg)):
        for x,y in [(a.F,b.F),(a.A,b.A),(a.I,b.I)]+[(a.J[d],b.J[d]) for d in a.J]:
            err['switch_lower']=max(err['switch_lower'],float((y-x).max()));err['switch_upper']=max(err['switch_upper'],float((x-y-switch_bound[n]).max()))
    assert max(err.values())<1e-8,err
    for row in rows:row.update(switch_bound_root=switch_bound[0][ix],seconds=time.perf_counter()-start)
    print('case',phase,v0,'root',[(r['scenario'],r['value'],r['renew']) for r in rows], 'checks',err,flush=True)
    return rows,dict(phase=phase,v0=v0,**err)

if __name__=='__main__':
    rows=[];checks=[]
    for phase in [0,1]:
        for v in [0.,1e-5,1.]:
            a,b=run(phase,v);rows+=a;checks.append(b)
            for name,data in [('hybrid39.csv',rows),('restrictions39.csv',checks)]:
                fields=list(dict.fromkeys(k for row in data for k in row))
                with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
