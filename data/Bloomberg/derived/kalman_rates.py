"""Exploratory Gaussian state-space fit with static sample-centred intercepts.
Independent observation noise is a working approximation, not a structural model.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from scipy.optimize import minimize
from calibrate_rates import read_series,COMMON,TIMES,TENORS,boot,weekly,loading
from numba import njit

@njit
def scalar_ll(x,dt,k,sigma,R):
    m=0.; P=sigma*sigma/(2*k); ll=0.; innov=np.empty(len(x))
    for i in range(len(x)):
        if i:
            a=np.exp(-k*dt[i-1]); m*=a; P=a*a*P+sigma*sigma*(-np.expm1(-2*k*dt[i-1]))/(2*k)
        v=P+R; e=x[i]-m; ll+=np.log(v)+e*e/v; innov[i]=e/np.sqrt(v); m+=P/v*e; P=P*R/v
    return ll,innov

def fit(z,t,dt,common):
    n,m=z.shape
    def objective(par,extra=False):
        kP=np.exp(par[0]); kQ=kP if common else np.exp(par[1]); j=1 if common else 2
        sig=np.exp(par[j]); var=np.exp(2*par[j+1:]); b=loading(kQ,t)
        w=b/var; c=w@b; x=z@w/c; R=1/c
        # orthogonal residual likelihood plus scalar projected likelihood
        residual=z-x[:,None]*b
        ll0=n*(np.log(var).sum()+np.log(c))+np.sum(residual**2/var)
        ll,innov=scalar_ll(x,dt,kP,sig,R)
        if not extra:return .5*(ll0+ll)
        return dict(kP=kP,kQ=kQ,sigma=sig,measurement_sd_bp=(np.sqrt(var)*1e4).tolist(),nll=.5*(ll0+ll),standardized_innovation_lag1=float(np.corrcoef(innov[:-1],innov[1:])[0,1]),standardized_innovation_sd=float(np.std(innov,ddof=1)),standardized_innovation_mean=float(innov.mean()))
    starts=[]
    for k in [.03,.15,.7]:
        start=np.log([k,.007] if common else [k,.03,.007]); starts.append(np.r_[start,np.log(np.maximum(np.std(z,axis=0)*.25,.0001))])
    b=[(np.log(.0001),np.log(5))]*(1 if common else 2)+[(np.log(.0001),np.log(.2))]+[(np.log(.00001),np.log(.1))]*m
    opts=[minimize(objective,x,method='L-BFGS-B',bounds=b,options={'maxiter':600,'ftol':1e-10}) for x in starts]; best=min(opts,key=lambda x:x.fun)
    return dict(**objective(best.x,True),success=bool(best.success),message=str(best.message),start_nll=[float(x.fun) for x in opts])

def main():
    a=argparse.ArgumentParser();a.add_argument('input');a.add_argument('--out',required=True);args=a.parse_args()
    w=openpyxl.load_workbook(args.input,data_only=True,read_only=True); e,_=read_series(w,'OIS_ESTR'); o,_=read_series(w,'OIS_EONIA'); E=e[COMMON].dropna()/100; O=o[COMMON].dropna()/100
    E=E.loc['2019-10-02':]; O=O.loc[:'2019-09-30']; t=np.array([TIMES[TENORS.index(c)] for c in COMMON]); out={}
    for name,p in [('ESTR',E),('stitched_sensitivity',pd.concat([O-.00085,E]).sort_index())]:
        p=weekly(p); z,_=boot(p.to_numpy(),t); dt=np.diff(p.index.values).astype('timedelta64[D]').astype(float)/365.25
        for label,mask in [('all',t>0),('min3Y',t>=3)]:
            zz=z[:,mask]; zz=zz-zz.mean(axis=0)
            for common in [True,False]:
                k=f'{name}_{label}_{"common" if common else "separate"}'; out[k]=fit(zz,t[mask],dt,common); print(k,json.dumps(out[k]),flush=True)
    Path(args.out).write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
