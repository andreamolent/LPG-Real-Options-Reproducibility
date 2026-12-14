import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from scipy.optimize import minimize_scalar, brentq
from scipy.stats import chi2
from datetime import datetime

TENORS=['1W','1M','3M','6M','9M']+[f'{i}Y' for i in [1,2,3,4,5,6,7,8,9,10,12,15,18,20,25,30]]
TIMES=np.array([7/365,1/12,1/4,1/2,3/4]+[1,2,3,4,5,6,7,8,9,10,12,15,18,20,25,30],float)
COMMON=[t for t in TENORS if t!='18Y']

def read_series(w,sheet):
    s=w[sheet]; s.reset_dimensions(); rows=list(s.values); out={}; audit=[]
    for i in range(0,len(rows[3]),4):
        name=rows[3][i]
        if name is None: continue
        d=[]; v=[]; bad=0
        for row in rows[6:]:
            a,b=(list(row[i:i+2])+[None,None])[:2]
            if isinstance(a,datetime) and isinstance(b,(float,int)) and np.isfinite(b): d.append(a); v.append(b)
            elif a is not None or b is not None: bad+=1
        x=pd.Series(v,index=pd.DatetimeIndex(d),name=name,dtype=float)
        assert not x.index.has_duplicates
        audit.append(dict(sheet=sheet,name=name,n=len(x),first=str(x.index.min().date()),last=str(x.index.max().date()),bad=bad))
        out[name]=x.sort_index()
    return pd.concat(out,axis=1).sort_index(),audit

def boot(q,t,accrual=365/360):
    # Idealized spot-start, no payment delay, annual coupons, ACT/360 approximated.
    q=np.atleast_2d(q); logd=np.zeros((len(q),len(t)+1)); nodes=np.r_[0,t]
    for j,T in enumerate(t,1):
        dates=np.array([T]) if T<=1 else np.arange(1,int(T)+1,dtype=float)
        assert dates[-1]==T
        alpha=np.diff(np.r_[0,dates])*accrual
        left=np.searchsorted(nodes[:j+1],dates,side='right')-1; left=np.minimum(left,j-1)
        weight=(dates-nodes[left])/(nodes[left+1]-nodes[left])
        def residual(x):
            nxt=np.column_stack([logd[:,:j],x]); df=np.exp(nxt[:,left]*(1-weight)+nxt[:,left+1]*weight)
            return q[:,j-1]*(df@alpha)+df[:,-1]-1
        lo=np.full(len(q),-10.); hi=np.full(len(q),5.)
        assert np.all(residual(lo)<0) and np.all(residual(hi)>0)
        for _ in range(55):
            mid=(lo+hi)/2; neg=residual(mid)<0; lo=np.where(neg,mid,lo); hi=np.where(neg,hi,mid)
        logd[:,j]=(lo+hi)/2
        assert np.max(np.abs(residual(logd[:,j])))<1e-12
    return -logd[:,1:]/t, np.exp(logd[:,1:])

def weekly(p):
    x=p.copy(); x['_date']=x.index; x=x.groupby(x.index.to_period('W-FRI')).last(); return x.set_index('_date')

def loading(k,t): return -np.expm1(-k*t)/(k*t)

def ou_fit(x,dt):
    # Conditional Gaussian exact transition with profiled long-run mean and sigma.
    def fit(k):
        a=np.exp(-k*dt); b=-np.expm1(-k*dt); v=-np.expm1(-2*k*dt)/(2*k)
        y=x[1:]-a*x[:-1]; mu=np.sum(b*y/v)/np.sum(b*b/v)
        sig2=np.mean((y-b*mu)**2/v)
        nll=.5*np.sum(np.log(2*np.pi*sig2*v)+(y-b*mu)**2/(sig2*v))
        return nll,mu,np.sqrt(sig2)
    sol=minimize_scalar(lambda k:fit(k)[0],bounds=(1e-5,10),method='bounded',options={'xatol':1e-10})
    k=sol.x; nll,mu,sig=fit(k); cut=nll+chi2.ppf(.95,1)/2
    f=lambda a:fit(a)[0]-cut
    low=brentq(f,1e-5,k) if f(1e-5)>0 else 0.
    high=brentq(f,k,10) if f(10)>0 else None
    a=np.exp(-k*dt); z=(x[1:]-a*x[:-1]-(1-a)*mu)/(sig*np.sqrt(-np.expm1(-2*k*dt)/(2*k)))
    return dict(kP=k,sigmaP=sig,mean=mu,kP_profile95=[low,high],innovation_lag1=float(np.corrcoef(z[:-1],z[1:])[0,1]),innovation_excess_kurtosis=float(np.mean((z-z.mean())**4)/np.var(z)**2-3))

def analyse(p,t,frequency):
    if frequency=='weekly': p=weekly(p)
    z=p.to_numpy(); dt=np.diff(p.index.values).astype('timedelta64[D]').astype(float)/365.25
    d=np.diff(z,axis=0)/np.sqrt(dt[:,None]); cov=np.cov(d,rowvar=False)
    ev,V=np.linalg.eigh(cov); ev=ev[::-1]; pc=V[:,-1]; pc*=np.sign(pc.sum()); shares=ev/ev.sum()
    def loss(k):
        b=loading(k,t); b/=np.linalg.norm(b); return 1-(pc@b)**2
    opt=minimize_scalar(loss,bounds=(1e-5,5),method='bounded'); k=opt.x; b=loading(k,t)
    x=(z-z.mean(axis=0))@b/(b@b)
    dx=np.diff(x)/np.sqrt(dt)
    # Orthogonal projection variance in annualized short-rate units.
    sigma=float(np.std(dx,ddof=1)); pred=sigma**2*np.outer(b,b)
    fixed={}
    for k0 in [.01,.05,.1,.2,.7]:
        b0=loading(k0,t); x0=(z-z.mean(axis=0))@b0/(b0@b0); sig0=float(np.std(np.diff(x0)/np.sqrt(dt),ddof=1)); fixed[str(k0)]={"sigma":sig0,"cov_relative_error":float(np.linalg.norm(cov-sig0**2*np.outer(b0,b0))/np.linalg.norm(cov)),**ou_fit(x0,dt)}
    def projection_fit(k0):
        b0=loading(k0,t); x0=(z-z.mean(axis=0))@b0/(b0@b0); sig0=float(np.std(np.diff(x0)/np.sqrt(dt),ddof=1)); return {"sigma_increment":sig0,"cov_relative_error":float(np.linalg.norm(cov-sig0**2*np.outer(b0,b0))/np.linalg.norm(cov)),**ou_fit(x0,dt)}
    # Heuristic self-consistent one-measure calibration, not a joint likelihood.
    def gap(k0): return projection_fit(k0)["kP"]-k0
    roots=[]
    grid=np.geomspace(.0001,5,20)
    gaps=[gap(k0) for k0 in grid]
    for a,c,ga,gc in zip(grid[:-1],grid[1:],gaps[:-1],gaps[1:]):
        if ga*gc<0:
            k0=brentq(gap,a,c,xtol=1e-7); roots.append(dict(k_common=k0,**projection_fit(k0)))
    return dict(common_fixed_points=roots,fixed_k=fixed,n=len(p),first=str(p.index[0].date()),last=str(p.index[-1].date()),frequency=frequency,pca_share=shares[:3].tolist(),k_shape=k,sigma_shape=sigma,loading_cosine=float(abs(pc@b)/np.linalg.norm(b)),pc1_loadings=pc.tolist(),hw_loadings=(b/np.linalg.norm(b)).tolist(),cov_relative_error=float(np.linalg.norm(cov-pred)/np.linalg.norm(cov)),**ou_fit(x,dt))

def main():
    a=argparse.ArgumentParser(); a.add_argument('input'); a.add_argument('--out',default='.'); args=a.parse_args(); out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
    w=openpyxl.load_workbook(args.input,data_only=True,read_only=True)
    e,ae=read_series(w,'OIS_ESTR'); o,ao=read_series(w,'OIS_EONIA'); on,an=read_series(w,'Overnight')
    audit=ae+ao+an
    E=e[COMMON].dropna()/100; O=o[COMMON].dropna()/100
    t=np.array([TIMES[TENORS.index(c)] for c in COMMON]); snap=w['OIS_snapshot']; rows=list(snap.values); q=np.array([rows[6][4*i] for i in range(len(TENORS))],float)/100
    assert np.allclose(q,e.loc['2026-12-04',TENORS].to_numpy()/100)
    z,d=boot(q,TIMES); z0,d0=boot(q,TIMES,1.)
    curve=pd.DataFrame({'tenor':TENORS,'years':TIMES,'par_decimal':q,'zero_cc_decimal':z[0],'discount_factor':d[0],'df_unit_accrual':d0[0]}); curve.to_csv(out/'initial_curve.csv',index=False,float_format='%.12g'); curve[['years','zero_cc_decimal']].rename(columns={'years':'maturity_years','zero_cc_decimal':'zero_rate_decimal'}).to_csv(out/'solver_curve.csv',index=False,float_format='%.15g')
    sets={'EONIA_pretransition':O.loc[:'2019-09-30'],'ESTR_postlaunch':E.loc['2019-10-02':],'ESTR_2022_onward':E.loc['2022-01-01':],'ESTR_2019_2021':E.loc['2019-10-02':'2021-12-31']}
    sets['stitched_sensitivity']=pd.concat([sets['EONIA_pretransition']-.00085,sets['ESTR_postlaunch']]).sort_index()
    results={}
    for name,p in sets.items():
        zz,_=boot(p.to_numpy(),t); zp=pd.DataFrame(zz,index=p.index,columns=p.columns)
        for f in ['daily','weekly']:
            r=analyse(zp,t,f); results[name+'_'+f]=r; print(name,f, json.dumps({k:v for k,v in r.items() if k not in ["fixed_k","pc1_loadings","hw_loadings"]}),flush=True)
        for f in ["weekly"]:
            for cutoff in [1,3]:
                take=t>=cutoff; results[name+f"_{f}_min{cutoff}Y"]=analyse(zp.loc[:,take],t[take],f)
    overlap=O.join(E,lsuffix='_eonia',rsuffix='_estr',how='inner'); after=overlap.loc['2019-10-02':]; spreads={c:float(np.median(after[c+'_eonia']-after[c+'_estr'])*1e4) for c in COMMON}
    result={'input_sha256':hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),'audit':audit,'snapshot_date':'2026-12-04','overlap_median_bp':spreads,'results':results,'max_df_daycount_sensitivity':float(np.max(np.abs(d-d0)))}
    (out/'rate_results.json').write_text(json.dumps(result,indent=2)); print(curve.to_string(index=False),flush=True)
if __name__=='__main__': main()
