"""Root action surfaces with same absolute log-price model and fiscal mapping.
Annual/other nested calendars; no claim of production convergence."""
from pathlib import Path
import sys,argparse,time,resource
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).parent
for d in ('session53','session50','session39','session40','session41'):sys.path.insert(0,str(ROOT/d))
from hybrid39 import Energy37,StreamingHybrid,SparseRate,P,param,p0,g0,inflation
from rolling import RAM
from calendar_solver import diagonal_calendar
from rate_curve import discount_curve
from calibration53 import SCENARIOS, age_mileage
from benchmarks import ep,eg,vat
import numpy as np,pandas as pd
from jump54 import JumpEnergy
from dataclasses import replace

def run(a):
 N=a.T*a.steps;life=10*a.steps;h=1/a.steps;assert a.steps%a.calendar==0
 econ=next(e for e in SCENARIOS if e.name==a.scenario);curve=tuple(pd.read_csv(ROOT/'session13/initial_curve.csv')[['years','zero_cc_decimal']].values);start=time.perf_counter()
 p=param(P.iloc[a.phase]);p=replace(p,mux=-.5*(p.a*p.a+p.b*p.b),muy=-.5*p.c*p.c) if a.level_drift else p;E=JumpEnergy(p,N,h,a.v0,a.Kcir,48,a.L,residual='bridge',jump_lam=a.jump_lam,jump_sd=a.jump_sd,jump_rule=a.jump_rule);E.prepare(a.dx,a.dx,5);R=SparseRate(N,h,6,curve=curve);H=StreamingHybrid(E,R);x=(np.arange(a.nx)-a.nx//2)*a.dx;shapes=[(len(E.H[n]),len(R.H[n]),a.nx,a.nx) for n in range(N+1)];times=np.arange(N+1)*h;K,KR,_=econ.costs_at(times,0);kk=age_mileage((times[1:]+times[:-1])/2,a.T) if a.age_profile else np.full(N,a.km)
 maint0=econ.costs_at(times[:-1],kk)[2];maint1=econ.costs_at(times[1:],kk)[2];apc,agc,tx=econ.coefficients(1.,vat,ep,eg);raw=[np.maximum(np.exp(inflation*t)*(apc*p0*np.exp(x[:,None])-agc*g0*np.exp(x[None,:]))+tx,0) for t in times];source_cache=[]
 for n in range(N):
  en=E.backward(n,np.broadcast_to(kk[n]*raw[n+1]-maint1[n],(shapes[n+1][0],a.nx,a.nx)));rr=np.asarray(R.D[n].sum(axis=1)).ravel();source_cache.append((en,rr))
 def source(n):
  en,rr=source_cache[n];return .5*h*(kk[n]*raw[n]-maint0[n]+en[:,None]*rr[None,:,None,None])
 # Save both action values BEFORE max; also active/renew at selected dates and nearest v=1/r=0 slice.
 B=RAM(H.apply,shapes);root={};other={}
 def slice_at(n,v):
  vs=np.array(list(E.H[n].values()));rs=np.array(list(R.H[n].values()));i=np.argmin(abs(vs-a.v0));j=np.argmin(abs(rs));return v[i,j].copy(),float(vs[i]),float(rs[j])
 def policy(n,k,d,args,fn):
  if n==0 and k=='buy':
   fresh,wait=args;root.update(immediate=fresh[0,0].copy()-K[0],wait=wait[0,0].copy(),active=fresh[0,0].copy())
  if n==0 and ((k=='operate' and d==life) or (k=='alias' and N<=life)):
   root['operate_raw']=args[0,0].copy()
  if a.T==20 and n==life and k=='renew' and d==life:
   g,v,r=slice_at(n,args);other.update(renew_gap=g-KR[n],renew_v=v,renew_rate_factor=r)
 dates=set(range(0,N,a.steps//a.calendar));f=diagonal_calendar(B,N,life,K,KR,source,dates,dates,policy=policy);value=f[0,0].copy();gap=root['immediate']-root['wait'];assert np.max(abs(value-np.maximum(root['immediate'],root['wait'])))<1e-8
 assert np.min(root['wait'])>=-1e-8 and np.min(value)>=-1e-8
 ix=a.nx//2;pet=(p0*np.exp(x)+ep)*(1+vat);gas=(g0*np.exp(x)+eg)*(1+vat)
 np.savez_compressed(OUT/f'region_{a.label}.npz',x=x,petrol=pet,lpg=gas,value=value,gap=gap,**root,**other)
 row=dict(jump_rule=a.jump_rule,jump_lam=a.jump_lam,jump_sd=a.jump_sd,level_drift=a.level_drift,**{f"jump_{k}":v for k,v in E.jump_diag.items()},label=a.label,T=a.T,phase=a.phase,v0=a.v0,nx=a.nx,dx=a.dx,Kcir=a.Kcir,L=a.L,steps=a.steps,calendar=a.calendar,km=a.km,age_profile=a.age_profile,scenario=a.scenario,m0=econ.m0,m1=econ.m1,mean_annual_maintenance=float(econ.annual(kk).mean()),value=value[ix,ix],immediate=root['immediate'][ix,ix],wait=root['wait'][ix,ix],gap=gap[ix,ix],calls=B.calls,seconds=time.perf_counter()-start,rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,curve_error=R.curve_error,active_petrol_violations=int(np.sum(np.diff(root['active'],axis=0)<-1e-8)),active_lpg_violations=int(np.sum(np.diff(root['active'],axis=1)>1e-8)),value_petrol_violations=int(np.sum(np.diff(value,axis=0)<-1e-8)),value_lpg_violations=int(np.sum(np.diff(value,axis=1)>1e-8)))
 pd.DataFrame([row]).to_csv(OUT/f'meta_{a.label}.csv',index=False);print(row,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--T',type=int,required=True);ap.add_argument('--phase',type=int,default=0);ap.add_argument('--nx',type=int,default=25);ap.add_argument('--dx',type=float,default=.2);ap.add_argument('--Kcir',type=int,default=12);ap.add_argument('--L',type=int,default=24);ap.add_argument('--steps',type=int,default=1);ap.add_argument('--calendar',type=int,default=1);ap.add_argument('--km',type=float,default=7500);ap.add_argument('--scenario',default='central53');ap.add_argument('--v0',type=float,default=1.);ap.add_argument('--age-profile',action='store_true');ap.add_argument('--jump-lam',type=float,default=0.);ap.add_argument('--jump-sd',type=float,default=.096);ap.add_argument('--jump-rule',choices=['level','symmetric'],default='level');ap.add_argument('--level-drift',action='store_true');ap.add_argument('--label',required=True);run(ap.parse_args())
