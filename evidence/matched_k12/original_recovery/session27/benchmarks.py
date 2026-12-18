"""Independent affine moment and conditional MC benchmarks, not a stopping solver."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp, quad
from scipy.special import ndtr, log_ndtr
from numpy.polynomial.hermite import hermgauss
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
P=pd.read_csv(ROOT/'session26/params_recent.csv')
base=pd.read_csv(ROOT/'session15/monthly_clean.csv').query("date == '2026-10-01'").iloc[0]
p0,g0=base.net_P,base.net_G
vat=.22; ep,eg=base.excise_P,base.excise_G
r0=.03; inflation=.02; mileage=15000; cp,cg=.07,.085
AP=mileage*cp*(1+vat); AG=mileage*cg*(1+vat); tax=AP*ep-AG*eg
assert tax>0

def transform(t,q,k,xi,v=1.,z=0.):
    if t==0: return np.exp(z*v)
    sol=solve_ivp(lambda s,y:[q-k*y[0]+.5*xi**2*y[0]**2,k*y[0]],(0,t),[z,0.],rtol=2e-10,atol=2e-12)
    if not sol.success: raise ValueError('moment explosion or integration failure')
    B,A=sol.y[:,-1]; return np.exp(A+B*v)

def mgf(t,q,k,xi,v=1.):
    d=np.sqrt(k*k-2*xi*xi*q)
    if d<1e-10: return transform(t,q,k,xi,v)
    den=(k+d)-(k-d)*np.exp(-d*t)
    B=2*q*(-np.expm1(-d*t))/den
    A=2*k/xi**2*(np.log(2*d/den)+(k-d)*t/2)
    return np.exp(A+B*v)

def price_moment(t,sigma,extra,k,xi,mu=0.,order=1):
    return np.exp((order*mu+.5*order**2*extra**2)*t)*mgf(t,.5*order**2*sigma**2,k,xi)

def exact_pv(T,p,muX,muY):
    return quad(lambda t:np.exp(-r0*t)*(np.exp(inflation*t)*(AP*p0*price_moment(t,p.a,p.b,p.kappa,p.xi,muX)-AG*g0*price_moment(t,p.c,0,p.kappa,p.xi,muY))+tax),0,T,epsabs=1e-7)[0]

def se(x):return np.std(x,ddof=1)/np.sqrt(len(x))

def conditional_switch(t,I,p,muX,muY,nodes):
    vx=p.a**2*I+p.b**2*t; vy=p.c**2*I; cov=p.rho*p.a*p.c*I
    mx=np.log(AP*p0)+(inflation+muX)*t; my=np.log(AG*g0)+(inflation+muY)*t
    s=np.sqrt(np.maximum(vx+vy-2*cov,1e-30)); delta=my-mx
    upper=np.exp(my+.5*vy)*ndtr((delta+vy-cov)/s)-np.exp(mx+.5*vx)*ndtr((delta+cov-vx)/s)
    gh,gw=nodes; sx=np.sqrt(vx); condvar=np.maximum(vy-cov*cov/vx,1e-30); sd=np.sqrt(condvar)
    xx=mx+sx[:,None]*gh; yy=my+(cov/sx)[:,None]*gh
    logK=np.logaddexp(xx,np.log(tax)); z=(yy-logK)/sd[:,None]
    logA=yy+.5*condvar[:,None]+log_ndtr(z+sd[:,None]); logB=logK+log_ndtr(z)
    val=(np.exp(logA)*(-np.expm1(np.minimum(logB-logA,0.))))@gw
    return val,np.maximum(upper,0.)

def experiment(p,steps,n,seed):
    rng=np.random.default_rng(seed); dt=1/steps; v=np.ones(n); I=np.zeros(n); T=18; expk=np.exp(-p.kappa*dt); scale=p.xi**2*(-np.expm1(-p.kappa*dt))/(4*p.kappa); df=4*p.kappa/p.xi**2
    gh,gw=hermgauss(24); nodes=(np.sqrt(2)*gh,gw/np.sqrt(np.pi)); gh64,gw64=hermgauss(64); nodes64=(np.sqrt(2)*gh64,gw64/np.sqrt(np.pi))
    scenarios={'zero_log':(0.,0.),'zero_mean_local_at_V1':(-.5*(p.a**2+p.b**2),-.5*p.c**2)}
    pv={s:np.zeros(n) for s in scenarios}; sw={s:np.zeros(n) for s in scenarios}; ub={s:np.zeros(n) for s in scenarios}; prev={s:None for s in scenarios}; rows=[]; moments=[]; quadcheck=[]
    for i in range(1,T*steps+1):
        vn=scale*rng.noncentral_chisquare(df,v*expk/scale); I+=.5*dt*(v+vn); v=vn
        # cash-flow integration at monthly points
        if i%(steps//12):continue
        t=i*dt
        for name,(mx,my) in scenarios.items():
            signed=np.exp(-r0*t)*(np.exp(inflation*t)*(AP*p0*np.exp(mx*t+.5*(p.a**2*I+p.b**2*t))-AG*g0*np.exp(my*t+.5*p.c**2*I))+tax)
            s,u=conditional_switch(t,I,p,mx,my,nodes); s*=np.exp(-r0*t); u*=np.exp(-r0*t)
            old=(np.full(n,AP*p0-AG*g0+tax),np.zeros(n),np.zeros(n)) if i==steps//12 else prev[name]
            for arr,new,prior in zip((pv[name],sw[name],ub[name]),(signed,s,u),old):arr+=(new+prior)/24
            prev[name]=(signed,s,u)
            if i==T*steps and name=='zero_log':
                s64,_=conditional_switch(t,I,p,mx,my,nodes64);quadcheck.append(dict(phase=int(p.phase),steps=steps,mean_abs_diff=float(np.mean(abs(s64*np.exp(-r0*t)-s))),mean24=float(s.mean()),mean64=float((s64*np.exp(-r0*t)).mean())))
        if i in (steps,6*steps,T*steps):
            for u,w,z in [(1,0,0),(0,1,0),(2,0,0),(1,-1,0),(1,1,-.3)]:
                q=.5*(u*u*p.a**2+2*u*w*p.rho*p.a*p.c+w*w*p.c**2)
                vals=np.exp(.5*u*u*p.b**2*t+q*I+z*v); exact=np.exp(.5*u*u*p.b**2*t)*transform(t,q,p.kappa,p.xi,z=z)
                moments.append(dict(phase=int(p.phase),steps=steps,n=n,T=t,u=u,w=w,z=z,exact=exact,MC=vals.mean(),SE=se(vals),zscore=(vals.mean()-exact)/se(vals)))
            for name,(mx,my) in scenarios.items():
                rows.append(dict(phase=int(p.phase),steps=steps,n=n,T=t,scenario=name,muX=mx,muY=my,exact_signed=exact_pv(t,p,mx,my),MC_signed=pv[name].mean(),signed_SE=se(pv[name]),switch_bound=sw[name].mean(),switch_SE=se(sw[name]),taxfree_bound=ub[name].mean(),taxfree_SE=se(ub[name])))
    return rows,moments,quadcheck

if __name__=='__main__':
    rows=[]; moments=[]; checks=[]
    for p in P.itertuples():
        for q in [.5*p.a**2,2*p.a**2,.5*p.c**2,2*p.c**2,-.25]:
            for t in [1.,6.,18.]: assert abs(mgf(t,q,p.kappa,p.xi)/transform(t,q,p.kappa,p.xi)-1)<1e-8
        for nstep in [48,192]:
            rr,mm,cc=experiment(p,nstep,4000,2701+int(p.phase));rows+=rr;moments+=mm;checks+=cc
            pd.DataFrame(rows).to_csv(HERE/'cashflow_benchmarks.csv',index=False);pd.DataFrame(moments).to_csv(HERE/'moment_benchmarks.csv',index=False);pd.DataFrame(checks).to_csv(HERE/'quadrature_check.csv',index=False)
            print('completed',p.phase,nstep,flush=True)
    print(pd.DataFrame(rows).query('T==18').to_string(index=False)); print('assumptions',p0,g0,ep,eg,tax)
