#!/usr/bin/env python3
"""Full entry/cohort information-relaxation bounds under law C256_F16.
No solver. The grid policy is fixed. Conditional estimates are independently
sampled for each outer path and date. Same draw across destinations is allowed.
"""
import argparse, time
from pathlib import Path
import numpy as np
import dual88 as old
from full_bias93 import (inputs,Policy,run_bias,policy_paths,pay,xy,require,
                         END,LIFE,CASES,stats,EP,EG,VAT)

M=4096; INNER=(32,128); BATCH=128; Z4=2.241402727604947 # 4 one-sided Bonferroni, 95%


def modes(t):return [0]+list(range(max(LIFE,t+1),min(t+LIFE,END)+1))


def successors(cp,t,s,dests):
    n=len(s); out=np.zeros((len(dests),n))
    if t==END:return out,np.zeros(4,dtype=np.int64)
    q=cp.stencil(t,s); m=cp.m
    for k,e in enumerate(dests):
        if e==0:out[k]=q.eval(cp.c(t,min(t+LIFE,END)),cp.w(t),m['K'][6*t],kind='free')[0]
        elif e==t:out[k]=q.eval(cp.c(t,END),cost=m['KR'][6*t],kind='renew')[0]
        else:out[k]=q.eval(cp.c(t,e),kind='positive')[0]
    return out,q.outside.sum(axis=0)


def means(law,cp,s,t,dests,seed,inner=INNER,batch=BATCH):
    J=max(inner); count=len(s); avg=np.empty((len(inner),len(dests),count)); oo=np.zeros(4,dtype=np.int64)
    streams=law.streams([seed,1,t]); operate=(np.asarray(dests)>0)[:,None]
    for first in range(0,count,batch):
        last=min(count,first+batch); b=last-first
        si,di,ri=law.block(np.repeat(s[first:last],J,axis=0),t,streams)
        V,out=successors(cp,t+1,si,dests); oo+=out
        H=(operate*ri[None,:]+di[None,:]*V).reshape(len(dests),b,J)
        for k,j in enumerate(inner):avg[k,:,first:last]=H[:,:,:j].mean(axis=-1)
    require(np.isfinite(avg).all(),'Invalid conditional average')
    return avg,oo


def dp_relaxed(local,d,m):
    """Independent backward recursion in local units, force initial I or W."""
    N,count=d.shape; require(N==END,'Horizon mismatch'); future={e:np.zeros(count) for e in modes(END-1)}
    K,KR=m['K'],m['KR']
    for t in range(N-1,-1,-1):
        branch={e:local[t,e]+d[t]*future[e] for e in modes(t)}
        e=min(t+LIFE,END); I=branch[e]-K[6*t]; W=branch[0]
        if t==0:return I,W
        now={0:np.maximum(I,W)}
        for u in modes(t)[1:]:now[u]=np.maximum(0.,branch[u])
        if t>=LIFE:now[t]=np.maximum(0.,branch[END]-KR[6*t])
        future=now
    raise AssertionError('No initial date')


def enumerate_relaxed(local,D,m):
    """Independent explicit enumeration, in initial-date money.
    For fixed install year i: stop after >=1 interval, or renew at expiry e
    and stop after >=1 more interval. Also enumerate never installing.
    No re-entry; one renewal max for T=2*life.
    """
    N=END; count=D.shape[1]; require(N==2*LIFE,'Enumeration valid only for T=2life')
    wait_prefix=np.vstack([np.zeros(count),np.cumsum(D[:-1]*local[:,0],axis=0)])
    wait=wait_prefix[-1].copy(); install=np.full(count,-np.inf)
    for i in range(N):
        e=min(i+LIFE,N)
        base=wait_prefix[i]-D[i]*m['K'][6*i]
        flow=np.cumsum(D[i:e]*local[i:e,e],axis=0)
        best=base+flow.max(axis=0)
        if e<N:
            after=base+flow[-1]-D[e]*m['KR'][6*e]
            renewed=after+np.cumsum(D[e:N]*local[e:N,N],axis=0).max(axis=0)
            best=np.maximum(best,renewed)
        if i==0:install=best
        else:wait=np.maximum(wait,best)
    return install,wait


def replay_cv(path,local,D,r):
    count=r.shape[1]; dest=path['dest']; cost=path['costs']; idx=np.arange(count)
    raw=pay(path,D,D[:-1]*r)
    cv=np.zeros(count)
    for t in range(END):
        valid=dest[t]>=0; e=dest[t,valid]; v=local[t,e,idx[valid]]
        require(np.isfinite(v).all(),'Infeasible path in relaxation')
        cv[valid]+=D[t,valid]*(v-cost[t,valid])
    return raw,cv


def report_bounds(name,j,li,ui,lw,uw,rawi,raww,grid_choice,err):
    for label,L,U,raw in [('install',li,ui,rawi),('wait',lw,uw,raww)]:
        gap=U-L; require(np.min(gap)>=-1e-8,'Pathwise dominance failure')
        print('BOUNDS',name,'J',j,label,'raw_mean_se_ci',*stats(raw),'primal_cv_mean_se_ci',*stats(L),'dual_mean_se_ci',*stats(U),'paired_gap_mean_se_ci',*stats(gap),'cv_minus_raw_mean_se_ci',*stats(L-raw),'enclosure95',stats(L)[2],stats(U)[3],'min_path_gap',gap.min(),flush=True)
    lower_gap=li-uw; upper_gap=ui-lw
    lo=stats(lower_gap)[2]; hi=stats(upper_gap)[3]
    # Four one-sided confidence limits, union bound, per state (not across states).
    l=max(stats(a)[0]-Z4*stats(a)[1] for a in (li,lw)); u=max(stats(a)[0]+Z4*stats(a)[1] for a in (ui,uw))
    decision='install' if lo>0 else 'wait' if hi<0 else 'unresolved'
    print('DECISION',name,'J',j,'lower_gap_mean_se_ci',*stats(lower_gap),'upper_gap_mean_se_ci',*stats(upper_gap),'margin_enclosure95',lo,hi,'decision',decision,'grid_choice',grid_choice,'optimum_enclosure95_bonferroni4',l,u,'enum_error',err,flush=True)
    chosen=li if grid_choice=='install' else lw
    print('OPTIONAL_FIXED_POLICY',name,'J',j,'mean_se_ci',*stats(chosen),flush=True)


def run_dual(m,pars,curve,cp):
    old.START=0; law=old.LawC(m,pars,curve); old.second_moment_check(law)
    print('PROTOCOL93_DUAL','outer',M,'inner',INNER,'batch',BATCH,'law','C256_F16',flush=True)
    for idx,(name,P,G,_) in enumerate(CASES):
        seed=93101+idx; t0=time.perf_counter(); s0=np.array([1.,0.,*xy(m,P,G,0)])
        q=cp.stencil(0,s0[None,:]); a=q.eval(cp.c(0,10),kind='positive')[0][0]; w=q.eval(cp.w(0))[0][0]; grid_i=a-m['K'][0]; grid_w=w
        grid_choice='install' if grid_i>grid_w else 'wait'
        print('START_DUAL_CASE',name,'seed',seed,'grid_I_W_gap',grid_i,grid_w,grid_i-grid_w,flush=True)
        s,d,r,D=old.outer_paths(law,s0,seed,M)
        pi=policy_paths(m,cp,s,'force_install'); pw=policy_paths(m,cp,s,'force_wait')
        # Unused slots NaN, to expose invalid mode access.
        local=np.full((len(INNER),END,END+1,M),np.nan); outer_oo=np.zeros(4,dtype=np.int64); inner_oo=outer_oo.copy()
        for t in range(END):
            ds=modes(t); V,oo=successors(cp,t+1,s[t+1],ds); outer_oo+=oo
            avg,oo=means(law,cp,s[t],t,ds,seed,inner=INNER,batch=BATCH); inner_oo+=oo
            for k,e in enumerate(ds):
                local[:,t,e]=avg[:,k]-d[t]*V[k] # R-H cancels, cost handled separately
            print('DUAL_YEAR',name,t,'destinations',len(ds),'elapsed_seconds',round(time.perf_counter()-t0,2),flush=True)
        print('PENALTY_QUERIES',name,'outer_state_queries',M*(END-1),'inner_state_queries',M*max(INNER)*(END-1),'outer_outside',*outer_oo,'inner_outside',*inner_oo,flush=True)
        allres=[]
        for q,j in enumerate(INNER):
            ui,uw=dp_relaxed(local[q],d,m); ai,aw=enumerate_relaxed(local[q],D,m)
            err=max(np.max(abs(ai-ui)),np.max(abs(aw-uw))); require(np.allclose(ai,ui,rtol=1e-12,atol=1e-8) and np.allclose(aw,uw,rtol=1e-12,atol=1e-8),'Enumeration mismatch')
            rawi,li=replay_cv(pi,local[q],D,r); raww,lw=replay_cv(pw,local[q],D,r)
            report_bounds(name,j,li,ui,lw,uw,rawi,raww,grid_choice,err); allres.append((ui,uw))
        for label,k in [('install',0),('wait',1)]:print('NESTING_DIAGNOSTIC',name,label,'J128_minus_J32',*stats(allres[1][k]-allres[0][k]),flush=True)
        print('END_DUAL_CASE',name,'elapsed_seconds',round(time.perf_counter()-t0,2),flush=True)
    print('END_FULL_DUAL93',flush=True)


def run_replica(fine,source):
    old.START=10; m,pars,curve,r=old.inputs(fine,source); cp=old.Checkpoints(fine,m,r); law=old.LawC(m,pars,curve); old.second_moment_check(law)
    print('REPLICA93','same clipped policy as 88/89','M',8192,'J',INNER,'seed',93201,flush=True)
    old.run_case(m,law,cp,('active_mixed_cell',1.18,.8,16/27,0.,93201),count=8192,inner=INNER,batch=BATCH)
    print('END_REPLICA93',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('case',type=Path); p.add_argument('source',type=Path); p.add_argument('fine',type=Path); p.add_argument('--stage',choices=('all','entry','bias','dual','replica'),default='all'); a=p.parse_args()
    t0=time.perf_counter()
    if a.stage!='replica':
        m,pars,curve=inputs(a.case,a.source); cp=Policy(m,a.case/'policy')
        if a.stage in ('all','entry','bias'):run_bias(m,pars,curve,cp)
        if a.stage in ('all','entry','dual'):run_dual(m,pars,curve,cp)
        del cp
    if a.stage in ('all','replica'):run_replica(a.fine,a.source)
    print('END_VALIDATION93',a.stage,'elapsed_seconds',round(time.perf_counter()-t0,2),flush=True)

if __name__=='__main__':main()
