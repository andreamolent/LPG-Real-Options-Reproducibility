#!/usr/bin/env python3
"""One direct-replay diagnostic of the replicated CV/raw discrepancy.
No nesting, no Bellman calls, no changes to saved policies. Fixed seeds/counts.
"""
import argparse, time
from pathlib import Path
import numpy as np
import dual88 as old
import bias86 as b86

N_BATCH=16
BATCH=8192
FIRST_SEED=94001
CV93=34.17045126877711
CV93_SE=.42891132742779403
RAW93=47.94311270706653
RAW93_SE=5.0505731060751655

def require(c,msg):
    if not c: raise RuntimeError(msg)

def raw_replay(law,cp,s0,seed,count):
    states,d,r,D=old.outer_paths(law,s0,seed,count)
    stop,queries,mixed,outside=old.policy_stop(cp,states)
    raw=np.vstack([np.zeros(count),np.cumsum(D[:-1]*r,axis=0)])[stop,np.arange(count)]
    require(np.isfinite(raw).all(),'Invalid raw payoff')
    return raw,states,D,r,stop,queries,mixed,outside

def check_same_paths(m,pars,curve,cp,law,s0):
    # Recreate the direct (unpenalized) part of replica93. No inner draws.
    raw,s,D,r,stop,*_=raw_replay(law,cp,s0,93201,8192)
    stat=old.stat(raw)
    print('REPRODUCED_RAW93',*stat,flush=True)
    require(abs(stat[0]-RAW93)<1e-7 and abs(stat[1]-RAW93_SE)<1e-7,
            'Raw93 did not reproduce; investigate environment before inference')
    ss,DD,ff=b86.simulate(m,pars,curve,10,1.18,.8,16/27,0.,93201,8192)
    require(np.allclose(ss[1],s,rtol=1e-12,atol=1e-12),'Annual/coupled state mismatch')
    require(np.allclose(DD,D,rtol=1e-12,atol=1e-12),'Discount mismatch')
    require(np.allclose(ff[2],D[:-1]*r,rtol=1e-11,atol=1e-8),'Discounted flow mismatch')
    pv,actions,renew,st,*_=b86.replay(m,cp,'active_mixed_cell',10,ss,DD,ff)
    require(np.array_equal(st[2],10+stop),'Stopping policy mismatch')
    require(np.allclose(pv[2],raw,rtol=1e-11,atol=1e-8),'Raw payoff mismatch')
    print('MATCH86_88_REAL', 'max_state',np.max(abs(ss[1]-s)), 'max_discount',np.max(abs(DD-D)),
          'max_flow',np.max(abs(ff[2]-D[:-1]*r)), 'max_payoff',np.max(abs(pv[2]-raw)),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('fine',type=Path); p.add_argument('source',type=Path); a=p.parse_args()
    t0=time.perf_counter(); old.START=10
    m,pars,curve,res=old.inputs(a.fine,a.source); cp=old.Checkpoints(a.fine,m,res); law=old.LawC(m,pars,curve)
    s0=np.array([16/27,0.,*old.xy(m,1.18,.8,10)])
    v,*_=cp.query(10,s0[None,:]); require(v[0]>0,'Forced first differs from grid policy at this state')
    print('PROTOCOL94 raw-only',N_BATCH*BATCH,'batches',N_BATCH,'size',BATCH,'seeds',FIRST_SEED,FIRST_SEED+N_BATCH-1,flush=True)
    check_same_paths(m,pars,curve,cp,law,s0)
    allraw=[]; stopall=[]; totalq=0; totalmixed=0; oo=np.zeros(4,dtype=np.int64)
    for i in range(N_BATCH):
        seed=FIRST_SEED+i
        raw,_,_,_,stop,q,mix,out=raw_replay(law,cp,s0,seed,BATCH)
        allraw.append(raw); stopall.append(stop); totalq+=q; totalmixed+=mix; oo+=out
        print('BATCH94',i+1,seed,*old.stat(raw),'mean_stop_year',np.mean(stop+10),'elapsed',round(time.perf_counter()-t0,2),flush=True)
    raw=np.concatenate(allraw); stops=np.concatenate(stopall); mu,se,lo,hi=old.stat(raw)
    require(len(raw)==N_BATCH*BATCH,'Wrong sample size')
    delta=mu-CV93; dse=np.hypot(se,CV93_SE)
    # Primary cross-run contrast: independent new raw vs session93 CV J=128.
    print('RAW94',mu,se,lo,hi,'n',len(raw),'mean_stop_year',np.mean(stops+10),'retire_rate',np.mean(stops<10),
          'queries',totalq,'mixed',totalmixed,'outside',*oo,flush=True)
    print('RAW94_MINUS_CV93',delta,dse,delta-1.96*dse,delta+1.96*dse,
          'z',delta/dse,flush=True)
    print('TAIL94','min_q01_median_q99_max',*np.quantile(raw,[0,.01,.5,.99,1]),
          'batch_means_sd_over_sqrtB',np.std([x.mean() for x in allraw],ddof=1)/np.sqrt(N_BATCH),flush=True)
    print('END_RAW94',round(time.perf_counter()-t0,2),flush=True)

if __name__=='__main__':main()
