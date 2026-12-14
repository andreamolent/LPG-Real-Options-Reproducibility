#!/usr/bin/env python3
"""GPL88: independent nested information-relaxation bounds under law C.
Read-only access to the fine F0 no-expiry values (years 10--19).
No Bellman solve; separate forced first operation from immediate cessation.
"""
import argparse, hashlib, json, itertools, time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.interpolate import PchipInterpolator
from scipy.integrate import quad

EP, EG, VAT = .67290, .14727, 1.22
FINE_SHA = '983f4fc5d580e343a73286d8120c8062d9aa5927b12ab85ce83eb493e4386b95'
RESULT_SHA = 'd80a51e2989d88c8fd74c55960175d78873aa93fc14ee5d7ebdf0cc7501086e9'
PARAM = np.array([.1728391845761939,.09902883545233403,.12371133589567004,.16451022168822405,6.5591226931710365,6.498964698120302])
CURVE_SHA = '4b822266dc23aab5c26bab67660309ca4f464abe4241a71a072811d92d87b3c6'
KRATE, SIGMA = .01568, .00761
# Fixed before seeing the new results. Primary bound uses J=128.
M=4096
INNER=(32,128)
BATCH=128  # outer states per vectorised inner batch
CASES=(('renewal_critical',1.425,.8,16/27,0.,88001),
       ('active_mixed_cell',1.18,.8,16/27,0.,88002))
START=10
END=20

def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_header(path):
    """Only GPLC0001 header and state grids, not transition/FFT operators."""
    with open(path, 'rb') as f:
        require(f.read(8)==b'GPLC0001', 'Bad model magic')
        def rd(n, typ):
            a = np.fromfile(f, dtype=typ, count=int(n))
            require(len(a)==n, 'Truncated model header')
            return a
        N, life, nx, nv, interval, renew = map(int, rd(6,'<i4'))
        h, dx, p0, g0, infl, ap, ag, tx = rd(8,'<f8')
        km=rd(N,'<f8'); K=rd(N+1,'<f8'); KR=rd(N+1,'<f8')
        m0=rd(N,'<f8'); m1=rd(N,'<f8'); x=rd(nx,'<f8')
        V=[]; Z=[]
        for n in range(N+1):
            a,b=rd(2,'<i4')
            V.append(rd(a,'<f8')); Z.append(rd(b,'<f8'))
    require(N==120 and life==60 and interval==6 and renew==1, 'Expected annual T20 case')
    require(nx in (73,145) and nv==(nx-1)//3+1, 'Unexpected price/CIR grid')
    require(np.isclose(h,1/6) and np.isclose(dx,7.2/(nx-1)), 'Wrong time/space step')
    require(np.allclose(x,np.linspace(-3.6,3.6,nx),atol=1e-12,rtol=0), 'Wrong price grid')
    require(np.allclose([p0,g0,infl],[.98211,.49563,.02],atol=1e-12,rtol=0), 'Wrong anchors')
    require(np.all(km==7500) and np.allclose(K,1800*np.exp(infl*np.arange(N+1)*h))
            and np.allclose(KR,700*np.exp(infl*np.arange(N+1)*h)), 'Wrong central53 costs/mileage')
    require(np.allclose(m0,125*np.exp(infl*np.arange(N)*h))
            and np.allclose(m1,125*np.exp(infl*np.arange(1,N+1)*h)), 'Wrong maintenance')
    return dict(N=N,life=life,nx=nx,nv=nv,h=h,x=x,V=V,Z=Z,p0=p0,g0=g0,infl=infl,KR=KR,K=K,km=km,ap=ap,ag=ag,tx=tx)


def sha(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def inputs(case,source):
    m=read_header(case/'model.bin')
    meta=json.loads((case/'model.bin.json').read_text())
    expected=dict(T=20,phase=0,steps=6,calendar=1,nx=145,Kcir=48,L=64,
                  km=7500,scenario='central53',age_profile=False,no_renew=False,v0=1,vmax=48)
    require(all(meta.get(k)==v for k,v in expected.items()),'Unexpected production metadata')
    require(meta['sha256']==FINE_SHA and m['nx']==145,'Wrong fine model')
    require(np.allclose([m['ap'],m['ag'],m['tx']],
        [.95*7*VAT/100,.95*8.5*VAT/100,.95*VAT*(7*EP-8.5*EG)/100],rtol=0,atol=1e-14),'Wrong economics')
    require(sha(case/'result.mat')==RESULT_SHA,'Result differs from verified production output')
    r=loadmat(case/'result.mat',simplify_cells=True)
    require(r['modelSHA']==FINE_SHA and not r['R']['paused'] and int(r['R']['calls'])==780,'Invalid saved result')
    pfile=source/'session26/params_recent.csv'; cfile=source/'session13/initial_curve.csv'
    p=np.genfromtxt(pfile,delimiter=',',names=True,dtype=None,encoding='utf-8')
    row=p[p['phase']==0]; require(len(row)==1,'Expected one F0 row')
    pars=np.array([row[k][0] for k in ('a','b','c','rho','kappa','xi')])
    require(np.allclose(pars,PARAM,rtol=0,atol=1e-14),'F0 parameters mismatch')
    c=np.genfromtxt(cfile,delimiter=',',names=True,dtype=None,encoding='utf-8')
    curve=np.column_stack([c['years'],c['zero_cc_decimal']]).astype('<f8')
    digest=hashlib.sha256(curve.tobytes()).hexdigest()
    require(digest==CURVE_SHA,'Curve mismatch; stop rather than substitute a curve')
    print('CONFIG',json.dumps(expected,sort_keys=True),'modelSHA_metadata',meta['sha256'],'resultSHA',RESULT_SHA,'curveSHA_numeric',digest,flush=True)
    print('PARAMETERS',*pars,'rate',KRATE,SIGMA,flush=True)
    return m,pars,curve,r['R']


def rate_cov(t):
    f=lambda s:np.exp(-KRATE*s)
    g=lambda s:-np.expm1(-KRATE*s)/KRATE
    return SIGMA**2*np.array([[quad(lambda s:f(s)**2,0,t)[0],quad(lambda s:f(s)*g(s),0,t)[0]],
        [quad(lambda s:f(s)*g(s),0,t)[0],quad(lambda s:g(s)**2,0,t)[0]]])


def rate_shift(curve,times):
    # Integrated deterministic rate shift from t=0, Z_0=0.
    logdf=PchipInterpolator(np.r_[0.,curve[:,0]],np.r_[0.,-curve[:,0]*curve[:,1]],extrapolate=False)(times)
    return -logdf+.5*np.array([rate_cov(t)[1,1] for t in times])


def xy(m,p,g,t):
    require(p/VAT>EP and g/VAT>EG,'Price below tax floor')
    return np.log([(p/VAT-EP)/m['p0'],(g/VAT-EG)/m['g0']])-m['infl']*t


def reward(m,t,x,y):
    # Same nominal excises and flow convention as production buildSource.
    return m['km'][0]*np.maximum(np.exp(m['infl']*t)*(m['ap']*m['p0']*np.exp(x)-m['ag']*m['g0']*np.exp(y))+m['tx'],0.)-125.*np.exp(m['infl']*t)


def grid_interp(A,grids,s):
    # States (V,Z,X,Y); disk layout (Z,V,X,Y). Clip to available grid.
    lower=[]; upper=[]; frac=[]; outside=np.zeros((len(s),4),dtype=bool)
    for k,g in enumerate(grids):
        order=np.argsort(g); g=np.asarray(g)[order]
        require(len(g)>0 and np.all(np.diff(g)>0),'Invalid grid axis')
        u=s[:,k]; outside[:,k]=(u<g[0])|(u>g[-1]); u=np.clip(u,g[0],g[-1])
        if len(g)==1:
            lower.append(np.full(len(s),order[0])); upper.append(lower[-1]); frac.append(np.zeros(len(s))); continue
        j=np.clip(np.searchsorted(g,u,side='right'),1,len(g)-1); w=(u-g[j-1])/(g[j]-g[j-1])
        lower.append(order[j-1]); upper.append(order[j]); frac.append(w)
    out=np.zeros(len(s)); lo=np.full(len(s),np.inf); hi=np.full(len(s),-np.inf)
    for bits in itertools.product((0,1),repeat=4):
        ix=[(upper if b else lower)[k] for k,b in enumerate(bits)]
        w=np.prod([(frac[k] if b else 1-frac[k]) for k,b in enumerate(bits)],axis=0)
        nz=w>0
        if not nz.any():continue
        u=np.asarray(A[ix[1][nz],ix[0][nz],ix[2][nz],ix[3][nz]],dtype=float)
        require(np.isfinite(u).all() and np.min(u)>=0.,'Nonfinite or negative active checkpoint')
        out[nz]+=w[nz]*u; lo[nz]=np.minimum(lo[nz],u); hi[nz]=np.maximum(hi[nz],u)
    require(np.isfinite(lo).all() and np.isfinite(hi).all(),'Missing interpolation corner')
    return out,lo,hi,outside


class Checkpoints:
    def __init__(self,case,m,r):
        self.m=m; self.arr={}
        for year in range(10,20):
            n=6*year; folder=case/'checkpoints'/f'date_{n:04d}'; meta=folder/'meta.mat'; data=folder/'A.bin'
            require((folder/'READY').is_file() and meta.is_file() and data.is_file(),f'Missing checkpoint {year}')
            sm=loadmat(meta,simplify_cells=True)
            require(int(sm['n'])==n and int(sm['cursor'])==n and not bool(sm['aZero']),f'Wrong alias checkpoint {year}')
            shape=(len(m['Z'][n]),len(m['V'][n]),m['nx'],m['nx'])
            require(data.stat().st_size==8*np.prod(shape),f'Wrong checkpoint byte size {year}')
            self.arr[year]=np.memmap(data,dtype='<f8',mode='r',shape=shape)
        ren=r['renewal']; n=60
        iv=np.argmin(abs(m['V'][n]-float(ren['v']))); iz=np.argmin(abs(m['Z'][n]-float(ren['z'])))
        require(abs(m['V'][n][iv]-float(ren['v']))<1e-12 and abs(m['Z'][n][iz]-float(ren['z']))<1e-12,'Wrong renewal slice state')
        err=np.max(abs(self.arr[10][iz,iv].T-m['KR'][n]-ren['gap']))
        require(err<1e-8,'Checkpoint disagrees with saved renewal slice')
        print('CHECKPOINTS',len(self.arr),'renewal_slice_error',err,flush=True)
        for p,g,v,z,expected in [(1.425,.8,16/27,0.,835.55877056),(1.18,.8,16/27,0.,40.23231424)]:
            s=np.array([[v,z,*xy(m,p,g,10)]])
            u,lo,hi,oo=self.query(10,s)
            require(abs(u[0]-expected)<1e-6 and not oo.any(),'Checkpoint query differs from session 85')
            print('CHECKPOINT_QUERY',p,g,v,z,u[0],lo[0],hi[0],flush=True)
    def query(self,year,s):
        m=self.m; n=6*year
        return grid_interp(self.arr[year],(m['V'][n],m['Z'][n],m['x'],m['x']),s)


class LawC:
    """Annual transition and LOCAL discounted operating reward.
    Exact CIR endpoints, trapezoidal I on 256/year, Gaussian prices and
    exact OU/integral at 16/year, trapezoidal discounted rewards at 16/year.
    Same marginal law as C256_F16 in bias86.py, with arbitrary initial state.
    """
    def __init__(self,m,pars,curve):
        self.m=m
        self.a,self.b,self.c,self.rho,kappa,xi=pars
        self.dt=1/256; self.h=1/16
        self.decay=np.exp(-kappa*self.dt)
        self.scale=xi**2*(-np.expm1(-kappa*self.dt))/(4*kappa)
        self.df=4*kappa/xi**2
        self.rates=rate_shift(curve,np.arange(END*16+1)/16)
        require(np.isfinite(self.rates).all(),'Invalid rate shift')
        self.B=-np.expm1(-KRATE*self.h)/KRATE
        self.dr=np.exp(-KRATE*self.h)
        self.L=np.linalg.cholesky(rate_cov(self.h))
    @staticmethod
    def streams(seed):
        return tuple(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    def block(self,s,year,streams):
        require(START<=year<END,'Year outside checkpoint experiment')
        v,z,x,y=np.asarray(s,dtype=float).T.copy()
        require(np.all(v>=0) and np.isfinite(s).all(),'Invalid starting state')
        rV,rE,rZ=streams
        n=len(s); d=np.ones(n); r=np.zeros(n)
        g=reward(self.m,year,x,y)
        for k in range(16):
            I=np.zeros(n)
            for j in range(16):
                vn=self.scale*rV.noncentral_chisquare(self.df,v*self.decay/self.scale)
                I+=.5*self.dt*(v+vn); v=vn
            u,w,jj=rE.standard_normal((3,n)); su=np.sqrt(I)*u; sw=np.sqrt(I)*w
            x+=self.a*su+self.b*np.sqrt(self.h)*jj
            y+=self.c*(self.rho*su+np.sqrt(1-self.rho**2)*sw)
            noise=self.L@rZ.standard_normal((2,n))
            integral=self.B*z+noise[1]; z=self.dr*z+noise[0]
            idx=16*year+k+1
            dn=d*np.exp(-(self.rates[idx]-self.rates[idx-1])-integral)
            gn=reward(self.m,idx/16,x,y)
            r+=.5*self.h*(d*g+dn*gn); d=dn; g=gn
        sn=np.column_stack([v,z,x,y])
        require(np.isfinite(sn).all() and np.isfinite(r).all() and np.isfinite(d).all() and np.all(d>0),'Invalid path block')
        return sn,d,r


def second_moment_check(law):
    # Exact transform of the trapezoidal CIR integral over ten years.
    # q >= 2*a^2 and 2*c^2 controls second price moments; the independent
    # Gaussian idiosyncratic and rate components have all exp moments.
    q=2*max(law.a**2,law.c**2); N=(END-START)*256
    b=q*law.dt/2; log_pref=0.; min_denom=1.
    for k in range(N-1,-1,-1):
        den=1-2*law.scale*b
        require(den>0,'Second-moment CIR transform not finite')
        min_denom=min(min_denom,den)
        log_pref-=.5*law.df*np.log(den)
        b=law.decay*b/den+q*law.dt*(.5 if k==0 else 1.)
    require(np.isfinite([b,log_pref]).all(),'Invalid transform recursion')
    print('SECOND_MOMENT_CHECK','q',q,'min_denominator',min_denom,'log_prefactor',log_pref,'v_coefficient',b,flush=True)


def outer_paths(law,s0,seed,count):
    states=np.empty((END-START+1,count,4)); states[0]=s0
    d=np.empty((END-START,count)); r=np.empty_like(d)
    streams=law.streams([seed,0])
    for k,year in enumerate(range(START,END)):
        states[k+1],d[k],r[k]=law.block(states[k],year,streams)
    D=np.vstack([np.ones(count),np.cumprod(d,axis=0)])
    require(np.isfinite(D).all() and np.all(D>0),'Invalid cumulative discount')
    return states,d,r,D


def successor(cp,year,s):
    if year==END:
        return np.zeros(len(s)),np.zeros((len(s),4),dtype=bool)
    u,lo,hi,out=cp.query(year,s)
    return u,out


def nested_means(law,cp,s,year,seed,inner,batch):
    """Independent draws conditional on each outer state; prefixes share draws.
    A separate RNG stream from outer paths for every year. Each row has its
    own inner paths, not a common draw reused across outer replications.
    """
    J=max(inner); count=len(s)
    means=np.empty((len(inner),count)); outside=np.zeros(4,dtype=np.int64)
    streams=law.streams([seed,1,year])
    for first in range(0,count,batch):
        last=min(count,first+batch); b=last-first
        si,di,ri=law.block(np.repeat(s[first:last],J,axis=0),year,streams)
        u,oo=successor(cp,year+1,si)
        outside+=oo.sum(axis=0)
        draws=(ri+di*u).reshape(b,J)
        for q,j in enumerate(inner):
            means[q,first:last]=draws[:,:j].mean(axis=1)
    require(np.isfinite(means).all(),'Invalid conditional average')
    return means,outside


def policy_stop(cp,states):
    """Fixed forced-first policy, then continue iff interpolated A > 0.
    At deterministic start the optional first action is separately chosen
    using the saved grid (renewal: A-KR; active: A).
    """
    count=states.shape[1]; N=len(states)-1
    stop=np.full(count,N,dtype=int); alive=np.ones(count,dtype=bool)
    queries=0; mixed=0; outside=np.zeros(4,dtype=np.int64)
    for k in range(1,N):
        idx=np.flatnonzero(alive)
        if not len(idx): break
        u,lo,hi,oo=cp.query(START+k,states[k,idx])
        queries+=len(idx); mixed+=np.count_nonzero((lo==0)&(hi>0)); outside+=oo.sum(axis=0)
        quit_idx=idx[u<=0]; stop[quit_idx]=k; alive[quit_idx]=False
    return stop,queries,mixed,outside


def evaluate(r,d,D,values,means,stop,cost):
    """All output in start-date EUR; first operation mandatory.
    Penalty: local R + d*A_next - mean(R + d*A_next | state).
    Enumerate all permitted cessation dates and independently check a reverse
    recursion. A path's maximum dominates the penalized fixed policy path.
    """
    N,count=r.shape; idx=np.arange(count)
    require(np.all((1<=stop)&(stop<=N)),'Infeasible forced-first policy')
    penalty=r+d*values-means
    local=r-penalty
    cumulative=np.vstack([np.zeros(count),np.cumsum(D[:-1]*local,axis=0)])
    raw=-cost+np.vstack([np.zeros(count),np.cumsum(D[:-1]*r,axis=0)])[stop,idx]
    lower=-cost+cumulative[stop,idx]
    upper=-cost+np.max(cumulative[1:],axis=0)
    # Independent DP in local rather than globally discounted units.
    z=np.zeros(count)
    for k in range(N-1,0,-1):
        z=np.maximum(0.,local[k]+d[k]*z)
    reverse=-cost+local[0]+d[0]*z
    err=float(np.max(abs(reverse-upper)))
    require(np.allclose(reverse,upper,rtol=1e-12,atol=1e-8),'Relaxed enumeration mismatch')
    require(np.min(upper-lower)>=-1e-8,'Pathwise dominance failure')
    return raw,lower,upper,err


def stat(x):
    mu=float(np.mean(x)); se=float(np.std(x,ddof=1)/np.sqrt(len(x)))
    return mu,se,mu-1.96*se,mu+1.96*se


def run_case(m,law,cp,case,count=M,inner=INNER,batch=BATCH):
    name,p,g,v,z,seed=case
    cost=float(m['KR'][START*6]) if name=='renewal_critical' else 0.
    s0=np.array([v,z,*xy(m,p,g,START)])
    initial,_,_,oo=cp.query(START,s0[None,:]); require(not oo.any(),'Initial state outside grid')
    margin=float(initial[0]-cost)
    print('CASE',name,'start',START,'P G V Z',p,g,v,z,'seed',seed,'cost',cost,'grid_margin',margin,flush=True)
    s,d,r,D=outer_paths(law,s0,seed,count)
    stop,queries,mixed,policy_out=policy_stop(cp,s)
    print('FIXED_POLICY','forced_first',True,'optional_action','operate_or_renew' if margin>0 else 'retire',
          'retire_before_T',np.mean(stop<END-START),'mean_stop_year',np.mean(START+stop),
          'queries',queries,'mixed',mixed,'outside_counts',*policy_out,flush=True)
    vals=np.empty_like(r); means=np.empty((len(inner),*r.shape))
    starttime=time.perf_counter(); outeroutside=np.zeros(4,dtype=np.int64); inneroutside=np.zeros(4,dtype=np.int64)
    for k,year in enumerate(range(START,END)):
        vals[k],oo=successor(cp,year+1,s[k+1]); outeroutside+=oo.sum(axis=0)
        means[:,k],ii=nested_means(law,cp,s[k],year,seed,inner,batch); inneroutside+=ii
        print('YEAR',name,year,'elapsed_seconds',round(time.perf_counter()-starttime,2),flush=True)
    print('PENALTY_QUERIES',name,'outer',count*(END-START-1),'inner',count*max(inner)*(END-START-1),
          'outer_outside',*outeroutside,'inner_outside',*inneroutside,flush=True)
    results=[]
    for q,j in enumerate(inner):
        raw,L,U,err=evaluate(r,d,D,vals,means[q],stop,cost)
        gap=U-L; l,lse,_,_=stat(L); u,use,_,_=stat(U)
        lo=l-1.96*lse; hi=u+1.96*use
        # 2 one-sided 97.5% limits give nominal asymptotic 95% enclosure
        # for the forced optimum. The optional optimum is max(0,forced).
        print('BOUNDS',name,'J',j,'raw_mean_se_ci',*stat(raw),'primal_cv_mean_se_ci',*stat(L),
              'dual_mean_se_ci',*stat(U),'paired_gap_mean_se_ci',*stat(gap),
              'cv_minus_raw_mean_se_ci',*stat(L-raw),'forced_enclosure95',lo,hi,
              'optional_enclosure95',max(0.,lo),max(0.,hi),
              'decision','operate_or_renew' if lo>0 else 'retire' if hi<0 else 'unresolved',
              'enum_error',err,'min_path_gap',gap.min(),flush=True)
        # Optional-policy value itself is L if grid chooses operate, else 0.
        opt_l=L if margin>0 else np.zeros_like(L)
        print('OPTIONAL_FIXED_POLICY',name,'J',j,'mean_se_ci',*stat(opt_l),flush=True)
        results.append((L,U))
    if len(inner)>1:
        print('NESTING_DIAGNOSTIC',name,'J_small_large',inner[0],inner[-1],
              'dual_large_minus_small_mean_se_ci',*stat(results[-1][1]-results[0][1]),flush=True)
    print('END_CASE',name,flush=True)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path); parser.add_argument('source',type=Path)
    parser.add_argument('--state',choices=[c[0] for c in CASES],required=True)
    a=parser.parse_args()
    t=time.perf_counter(); m,pars,curve,r=inputs(a.case,a.source); cp=Checkpoints(a.case,m,r)
    law=LawC(m,pars,curve)
    second_moment_check(law)
    print('PROTOCOL88','law','C256_F16','outer',M,'inner',INNER,'batch',BATCH,'numpy',np.__version__,flush=True)
    run_case(m,law,cp,next(c for c in CASES if c[0]==a.state))
    print('END_DUAL88',a.state,'elapsed',round(time.perf_counter()-t,2),flush=True)

if __name__=='__main__': main()
