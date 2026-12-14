#!/usr/bin/env python3
"""GPL86: paired fixed-policy simulation-law comparison, read-only.
No solver/propagator, no training or changes to checkpoints.
Production fine no-expiry values are used only for years 10--19.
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
LEVELS = ('C64_F4','C256_F4','C256_F16')
# Actual evaluation size and seeds fixed before observing results.
M=8192
CASES = [('root_install_restricted',0,VAT*(.98211+EP),VAT*(.49563+EG),1.,0.,86001),
         ('forced_renewal_critical',10,1.425,.8,16/27,0.,86002),
         ('active_mixed_cell',10,1.18,.8,16/27,0.,86003)]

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
    require(sha(case/'result.mat')==RESULT_SHA,'Result differs from session 85')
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


def simulate(m,pars,curve,start,p,g,v0,z0,seed,count):
    """Three correct marginal laws, coupled on exact common CIR endpoints.
    C64_F4: coarse CIR trapezoids; quarter-year Gaussian increments/flows.
    C256_F4 and C256_F16: fine CIR trapezoids, identical states at common dates,
    distinct flow quadrature. No policy-dependent random draws.
    All flows discounted to the conditional starting date.
    """
    a,b,c,rho,kappa,xi=pars; nyr=20-start
    dt=1/256; hf=1/16; hc=1/4
    decay=np.exp(-kappa*dt); scale=xi**2*(-np.expm1(-kappa*dt))/(4*kappa); df=4*kappa/xi**2
    rates=rate_shift(curve,start+np.arange(nyr*16+1)/16)
    B=-np.expm1(-KRATE*hf)/KRATE; dr=np.exp(-KRATE*hf); L=np.linalg.cholesky(rate_cov(hf))
    rV,rE,rZ=(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    v=np.full(count,v0); z=np.full(count,z0); d=np.ones(count)
    xx,yy=xy(m,p,g,start); x=np.full(count,xx); y=np.full(count,yy); xc=x.copy(); yc=y.copy()
    states=np.empty((2,nyr+1,count,4)); discs=np.empty((nyr+1,count)); flows=np.zeros((3,nyr,count))
    states[:,0]=np.column_stack([v,z,x,y]); discs[0]=1.
    gf=reward(m,start,x,y); gc=gf.copy(); gq=gf.copy(); dq=d.copy()
    for yr in range(nyr):
        for q in range(4):
            # In each quarter accumulate the fine Gaussian shocks, then rescale
            # by sqrt(I_coarse/I_fine). Conditional on the CIR skeleton, each
            # rescaled shock is standard Gaussian times sqrt(I_coarse).
            Ic=np.zeros(count); If=np.zeros(count); U=np.zeros(count); W=np.zeros(count); J=np.zeros(count)
            last=v.copy()
            for k in range(4):
                I=np.zeros(count)
                for j in range(16):
                    vn=scale*rV.noncentral_chisquare(df,v*decay/scale)
                    I+=.5*dt*(v+vn); v=vn
                    if (j+1)%4==0:
                        Ic+=2*dt*(last+v); last=v.copy()
                u,w,jj=rE.standard_normal((3,count)); su=np.sqrt(I)*u; sw=np.sqrt(I)*w; sj=np.sqrt(hf)*jj
                U+=su; W+=sw; J+=sj; If+=I
                x+=a*su+b*sj; y+=c*(rho*su+np.sqrt(1-rho*rho)*sw)
                noise=L@rZ.standard_normal((2,count)); integral=B*z+noise[1]; z=dr*z+noise[0]
                idx=yr*16+q*4+k+1; t=start+idx/16
                dn=d*np.exp(-(rates[idx]-rates[idx-1])-integral)
                gn=reward(m,t,x,y); flows[2,yr]+=.5*hf*(d*gf+dn*gn); d=dn; gf=gn
            require(np.all(If>0),'Zero fine integrated variance in quarter')
            ratio=np.sqrt(Ic/If); xc+=a*ratio*U+b*J; yc+=c*ratio*(rho*U+np.sqrt(1-rho*rho)*W)
            cn=reward(m,t,xc,yc)
            flows[0,yr]+=.5*hc*(dq*gc+d*cn); flows[1,yr]+=.5*hc*(dq*gq+d*gf)
            dq=d.copy(); gc=cn; gq=gf.copy()
        states[0,yr+1]=np.column_stack([v,z,xc,yc]); states[1,yr+1]=np.column_stack([v,z,x,y]); discs[yr+1]=d
    require(np.isfinite(states).all() and np.isfinite(flows).all() and np.isfinite(discs).all() and np.all(discs>0),'Invalid simulated path')
    require(np.array_equal(states[0,:,:,0:2],states[1,:,:,0:2]),'CIR/rate coupling failure')
    return states,discs,flows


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


def replay(m,cp,name,start,states,discs,flows):
    count=states.shape[2]; nyr=20-start
    pv=np.zeros((3,count)); alive=np.ones((3,count),dtype=bool)
    actions=np.zeros((3,nyr,count),dtype=np.int8) # 0 stopped, 1 operate, 2 renew, 3 retire now
    outside=np.zeros((3,4),int); queried=np.zeros(3,int); mixed=np.zeros(3,int)
    renew=np.zeros((3,count),bool); stop=np.full((3,count),20,int)
    if name=='root_install_restricted':pv-=m['K'][0]
    for k in range(nyr):
        year=start+k
        # Query each energy law once; fine-F4 and fine-F16 have the SAME decision states.
        values={}
        if year>=10 and not (name=='forced_renewal_critical' and year==10):
            for statelevel,levels in ((0,(0,)),(1,(1,2))):
                mask=np.logical_or.reduce(alive[list(levels)],axis=0)
                u=np.zeros(count); lo=u.copy(); hi=u.copy(); oo=np.zeros((count,4),bool)
                if mask.any():u[mask],lo[mask],hi[mask],oo[mask]=cp.query(year,states[statelevel,k,mask])
                values[statelevel]=(u,lo,hi,oo)
        for lev in range(3):
            mask=alive[lev].copy(); d=discs[k]; do_renew=np.zeros(count,bool)
            if year<10:
                operate=mask # forced initial decade: deliberately restricted policy
            elif name=='forced_renewal_critical' and year==10:
                operate=mask; do_renew=mask
            else:
                u,lo,hi,oo=values[int(lev>0)]
                queried[lev]+=mask.sum(); outside[lev]+=oo[mask].sum(axis=0)
                mixed[lev]+=np.count_nonzero(mask&(lo==0)&(hi>0))
                if name=='root_install_restricted' and year==10:
                    operate=mask&(u>m['KR'][year*6]); do_renew=operate
                else:operate=mask&(u>0.)
            quit_now=mask&~operate; alive[lev]=operate; stop[lev,quit_now]=year
            actions[lev,k,quit_now]=3; actions[lev,k,operate]=1; actions[lev,k,do_renew]=2
            renew[lev]|=do_renew; pv[lev]-=d*m['KR'][year*6]*do_renew; pv[lev]+=flows[lev,k]*operate
    require(np.array_equal(actions[1],actions[2]),'Fine flow-only comparison changed policy decisions')
    require(np.array_equal(renew[1],renew[2]) and np.array_equal(stop[1],stop[2]),'Fine flow-only replay mismatch')
    require(np.isfinite(pv).all(),'Nonfinite policy payoffs')
    return pv,actions,renew,stop,outside,queried,mixed


def stats(x):
    mu=float(np.mean(x)); se=float(np.std(x,ddof=1)/np.sqrt(x.size));return mu,se,mu-1.96*se,mu+1.96*se


def report(name,output):
    pv,actions,renew,stop,outside,queried,mixed=output
    for i,lev in enumerate(LEVELS):
        mu,se,lo,hi=stats(pv[i]); den=max(1,int(queried[i]))
        print('LEVEL',name,lev,'mean_se_ci',*(f'{x:.8f}' for x in (mu,se,lo,hi)),
              'renew_rate',renew[i].mean(),'retire_before_T',np.mean(stop[i]<20),'mean_stop_year',stop[i].mean(),
              'policy_queries',queried[i],'outside_V_Z_X_Y',*(outside[i]/den),'mixed_fraction',mixed[i]/den,flush=True)
    for i,j in ((0,1),(1,2),(0,2)):
        mu,se,lo,hi=stats(pv[j]-pv[i]); flip=np.any(actions[i]!=actions[j],axis=0)
        print('PAIR',name,LEVELS[i],LEVELS[j],'fine_minus_coarse_mean_se_ci',*(f'{x:.8f}' for x in (mu,se,lo,hi)),
              'any_action_disagreement',flip.mean(),'renew_disagreement',np.mean(renew[i]!=renew[j]),
              'cessation_year_disagreement',np.mean(stop[i]!=stop[j]),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('case',type=Path); parser.add_argument('source',type=Path); a=parser.parse_args()
    t=time.perf_counter(); m,pars,curve,r=inputs(a.case,a.source); cp=Checkpoints(a.case,m,r)
    print('PROTOCOL fixed policies; time-conditional values; no exact-law bound; M',M,flush=True)
    for name,start,p,g,v,z,seed in CASES:
        print('START_CASE',name,start,p,g,v,z,'seed',seed,flush=True)
        s,d,f=simulate(m,pars,curve,start,p,g,v,z,seed,M)
        report(name,replay(m,cp,name,start,s,d,f)); print('END_CASE',name,'elapsed',round(time.perf_counter()-t,2),flush=True)
    print('END_BIAS86_READ_ONLY',flush=True)

if __name__=='__main__':main()
