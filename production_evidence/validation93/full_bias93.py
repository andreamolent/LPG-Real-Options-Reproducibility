#!/usr/bin/env python3
"""Full entry/cohort fixed-policy replay under the coupled laws of GPL86.
Read-only verified capture90; no new solver calls. All money at time zero.
"""
import argparse, itertools, json, time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from bias86 import (read_header, sha, xy, simulate, stats, require, PARAM,
                    CURVE_SHA, EP, EG, VAT, LEVELS, hashlib)

MODEL_SHA='5459a7a003f8a868a405b0a2f2d9733aa5f94dca50a79f6660fc7d43f6fb5bde'
RESULT_SHA='9ef90efc8100732be1e347951b950f52e5fabf8de681bec4f5b651bf55cc399b'
CENTER=np.array([6101.107680319405,5748.568537262511,6101.107680319405,352.5391430568934])
M=8192; END=20; LIFE=10
CASES=(('root',VAT*(.98211+EP),VAT*(.49563+EG),93001),('wait',1.50,.80,93002))
RULES=('grid','force_install','force_wait')
# Mode 0 = free; -1 = retired; positive mode = absolute expiry (20 = alias).
# Action 0 = retired already; 1 = wait; 2 = install; 3 = operate;
# 4 = renew; 5 = retire now. A positive destination means operate this year.


def expected_files(m):
    files={}
    for t in range(END):
        n=6*t; size=8*m['nx']**2*len(m['V'][n])*len(m['Z'][n])
        files[f'W_{n:03d}.bin']=size
        for e in range(max(LIFE,t+1),min(t+LIFE,END)+1):
            files[f'C_{n:03d}_{6*e:03d}.bin']=size
    require(len(files)==130,'Wrong policy inventory')
    return files


def inputs(case,source):
    require((case/'READY').is_file(),'No verified capture90 READY marker')
    m=read_header(case/'model.bin'); meta=json.loads((case/'model.bin.json').read_text())
    expected=dict(T=20,phase=0,steps=6,calendar=1,nx=73,Kcir=24,L=64,
                  km=7500,scenario='central53',age_profile=False,no_renew=False,v0=1,vmax=48)
    require(all(meta.get(k)==v for k,v in expected.items()) and m['nx']==73,'Wrong metadata')
    require(meta['sha256']==MODEL_SHA and sha(case/'model.bin')==MODEL_SHA,'Wrong model digest')
    require(np.allclose([m['ap'],m['ag'],m['tx']],
        [.95*7*VAT/100,.95*8.5*VAT/100,.95*VAT*(7*EP-8.5*EG)/100],rtol=0,atol=1e-14),'Wrong economics')
    require(sha(case/'result.mat')==RESULT_SHA,'Wrong result digest')
    r=loadmat(case/'result.mat',simplify_cells=True); R=r['R']
    require(r['modelSHA']==MODEL_SHA and not R['paused'] and int(R['calls'])==780 and int(R['snapshotHits'])==10,'Wrong saved solve')
    require(np.max(abs(np.asarray(R['center'])-CENTER))<1e-8,'Root mismatch')
    manifest=json.loads((case/'manifest.json').read_text()); files=expected_files(m)
    require(manifest['modelSHA']==MODEL_SHA and manifest['resultSHA']==RESULT_SHA and manifest['files']==130 and manifest['bytes']==17245795064,'Wrong capture manifest')
    require(sum(files.values())==manifest['bytes'] and json.loads((case/'inventory.json').read_text())==files,'Inventory mismatch')
    require({p.name for p in (case/'policy').iterdir()}==set(files)==set(manifest['policySHA256']),'Missing/extra files')
    for i,(name,size) in enumerate(sorted(files.items()),1):
        p=case/'policy'/name
        require(p.stat().st_size==size and sha(p)==manifest['policySHA256'][name],f'Capture corruption {name}')
        if i%20==0 or i==len(files):print('HASH_CHECK',i,len(files),flush=True)
    p=np.genfromtxt(source/'session26/params_recent.csv',delimiter=',',names=True,dtype=None,encoding='utf-8'); row=p[p['phase']==0]
    require(len(row)==1,'Expected one F0 row')
    pars=np.array([row[k][0] for k in ('a','b','c','rho','kappa','xi')]); require(np.allclose(pars,PARAM,rtol=0,atol=1e-14),'F0 mismatch')
    c=np.genfromtxt(source/'session13/initial_curve.csv',delimiter=',',names=True,dtype=None,encoding='utf-8'); curve=np.column_stack([c['years'],c['zero_cc_decimal']]).astype('<f8')
    require(hashlib.sha256(curve.tobytes()).hexdigest()==CURVE_SHA,'Curve mismatch')
    print('CONFIG',json.dumps(expected,sort_keys=True),'modelSHA',MODEL_SHA,'resultSHA',RESULT_SHA,'manifestSHA',sha(case/'manifest.json'),'curveSHA_numeric',CURVE_SHA,flush=True)
    print('ROOT',*CENTER,'CAPTURE_BYTES',manifest['bytes'],flush=True)
    return m,pars,curve


class Stencil:
    """Clipped multilinear interpolation; preserve native file axis order.
    Raw C and positive part at the NODES are distinct interpolants.
    """
    def __init__(self,grids,s):
        self.outside=np.zeros((len(s),4),bool); lower=[]; upper=[]; frac=[]
        require(np.isfinite(s).all(),'Nonfinite query')
        for k,g in enumerate(grids):
            order=np.argsort(g); g=np.asarray(g)[order]
            require(len(g)>0 and np.all(np.diff(g)>0),'Invalid axis')
            u=s[:,k]; self.outside[:,k]=(u<g[0])|(u>g[-1]); u=np.clip(u,g[0],g[-1])
            if len(g)==1:
                lower.append(np.full(len(s),order[0])); upper.append(lower[-1]); frac.append(np.zeros(len(s))); continue
            j=np.clip(np.searchsorted(g,u,side='right'),1,len(g)-1); w=(u-g[j-1])/(g[j]-g[j-1]); lower.append(order[j-1]); upper.append(order[j]); frac.append(w)
        self.parts=[]; total=np.zeros(len(s))
        for bits in itertools.product((0,1),repeat=4):
            ix=[(upper if b else lower)[k] for k,b in enumerate(bits)]
            w=np.prod([(frac[k] if b else 1-frac[k]) for k,b in enumerate(bits)],axis=0); mask=w>0
            if mask.any():
                self.parts.append((mask,(ix[1][mask],ix[0][mask],ix[2][mask],ix[3][mask]),w[mask])); total[mask]+=w[mask]
        require(np.allclose(total,1.,atol=1e-14,rtol=0),'Invalid interpolation weights')
    def eval(self,A,B=None,cost=0.,kind='signed'):
        out=np.zeros(len(self.outside)); lo=np.full(len(out),np.inf); hi=np.full(len(out),-np.inf)
        for mask,ix,w in self.parts:
            raw=np.asarray(A[ix],dtype=float); require(np.isfinite(raw).all(),'Nonfinite policy node')
            lo[mask]=np.minimum(lo[mask],raw); hi[mask]=np.maximum(hi[mask],raw)
            if kind=='signed': v=raw
            elif kind=='positive': v=np.maximum(raw,0.)
            elif kind=='renew': v=np.maximum(np.maximum(raw,0.)-cost,0.)
            elif kind=='free':
                wait=np.asarray(B[ix],dtype=float); require(np.isfinite(wait).all(),'Nonfinite wait node'); v=np.maximum(wait,np.maximum(raw,0.)-cost)
            else: raise ValueError('Unknown interpolation kind')
            out[mask]+=w*v
        return out,lo,hi


class Policy:
    def __init__(self,m,folder):
        self.m=m; self.arr={}
        for name,size in expected_files(m).items():
            t=int(name.split('_')[1].split('.')[0])//6; n=6*t; shape=(len(m['Z'][n]),len(m['V'][n]),m['nx'],m['nx'])
            self.arr[name]=np.memmap(folder/name,dtype='<f8',mode='r',shape=shape)
    def stencil(self,t,s):
        n=6*t; m=self.m; return Stencil((m['V'][n],m['Z'][n],m['x'],m['x']),s)
    def c(self,t,e):return self.arr[f'C_{6*t:03d}_{6*e:03d}.bin']
    def w(self,t):return self.arr[f'W_{6*t:03d}.bin']
    def gap(self,t,mode,s):
        q=self.stencil(t,s); m=self.m
        if mode==0:
            a,lo,hi=q.eval(self.c(t,min(t+LIFE,END)),kind='positive'); w,_,_=q.eval(self.w(t)); g=a-m['K'][6*t]-w
        elif mode==t:
            a,lo,hi=q.eval(self.c(t,END),kind='positive'); g=a-m['KR'][6*t]
        else:
            require(t<mode<=END,'Invalid active mode'); g,lo,hi=q.eval(self.c(t,mode))
        return g,q.outside,(lo<=0)&(hi>0)
    def value(self,t,mode,s):
        # For later dual code: interpolate nodal Bellman values, not max of interpolants.
        if t==END:return np.zeros(len(s))
        q=self.stencil(t,s); m=self.m
        if mode==0:return q.eval(self.c(t,min(t+LIFE,END)),self.w(t),m['K'][6*t],kind='free')[0]
        if mode==t:return q.eval(self.c(t,END),cost=m['KR'][6*t],kind='renew')[0]
        return q.eval(self.c(t,mode),kind='positive')[0]


def policy_paths(m,cp,s,rule):
    count=s.shape[1]; require(rule in RULES and s.shape==(END+1,count,4),'Wrong replay inputs')
    mode=np.zeros(count,dtype=int); actions=np.zeros((END,count),np.int8); dest=np.zeros((END,count),np.int8); costs=np.zeros((END,count));
    query=np.zeros(3,int); mixed=np.zeros(3,int); outside=np.zeros((3,4),int)
    for t in range(END):
        new=mode.copy()
        for md in np.unique(mode):
            if md==-1:continue
            ix=np.flatnonzero(mode==md); cat=0 if md==0 else 1 if md==t else 2
            if t==0 and rule!='grid': yes=np.full(len(ix),rule=='force_install')
            else:
                gap,oo,mi=cp.gap(t,int(md),s[t,ix]); yes=gap>0.; query[cat]+=len(ix); mixed[cat]+=mi.sum(); outside[cat]+=oo.sum(axis=0)
            a,b=ix[yes],ix[~yes]
            if md==0:
                new[a]=min(t+LIFE,END); costs[t,a]=m['K'][6*t]; actions[t,a]=2; actions[t,b]=1
            elif md==t:
                new[a]=END; costs[t,a]=m['KR'][6*t]; actions[t,a]=4; new[b]=-1; actions[t,b]=5
            else:
                actions[t,a]=3; new[b]=-1; actions[t,b]=5
        dest[t]=new; mode=new
    require(np.all((dest>0)==np.isin(actions,(2,3,4))) and np.all((actions==1)==(dest==0)),'Operating/action mismatch')
    require(np.all((actions==2).sum(axis=0)<=1) and np.all((actions==4).sum(axis=0)<=1) and np.all((actions==5).sum(axis=0)<=1),'Infeasible policy history')
    return dict(actions=actions,dest=dest,costs=costs,query=query,mixed=mixed,outside=outside)


def pay(path,D,flow):
    return np.sum(flow*(path['dest']>0)-D[:-1]*path['costs'],axis=0)


def event_year(actions,code):
    return np.min(np.where(actions==code,np.arange(END)[:,None],END),axis=0)


def report(name,rule,paths,values):
    for lev,p,v in zip(LEVELS,paths,values):
        a=p['actions']; it=event_year(a,2); rt=event_year(a,4); st=event_year(a,5)
        print('LEVEL',name,rule,lev,'mean_se_ci',*stats(v),'install_rate',np.mean(it<END),'mean_install_year_given_install',np.mean(it[it<END]) if np.any(it<END) else None,'renew_rate',np.mean(rt<END),'retire_rate',np.mean(st<END),'query_free_expiry_active',p['query'].tolist(),'mixed_counts',p['mixed'].tolist(),'outside_counts_VZXY',p['outside'].tolist(),flush=True)
    for i,j in ((0,1),(1,2),(0,2)):
        a,b=paths[i]['actions'],paths[j]['actions']
        print('PAIR',name,rule,LEVELS[i],LEVELS[j],'fine_minus_coarse_mean_se_ci',*stats(values[j]-values[i]),'any_action_disagreement',np.any(a!=b,axis=0).mean(),'installation_year_disagreement',np.mean(event_year(a,2)!=event_year(b,2)),'renewal_year_disagreement',np.mean(event_year(a,4)!=event_year(b,4)),'cessation_year_disagreement',np.mean(event_year(a,5)!=event_year(b,5)),flush=True)


def run_bias(m,pars,curve,cp):
    start=time.perf_counter()
    s0=np.array([[1.,0.,*xy(m,CASES[0][1],CASES[0][2],0)]]); q=cp.stencil(0,s0)
    c=q.eval(cp.c(0,10),kind='positive')[0][0]; w=q.eval(cp.w(0))[0][0]; i=c-m['K'][0]; vals=[i,w,max(i,w),i-w]
    require(np.max(abs(np.array(vals)-CENTER))<1e-6 and not q.outside.any(),'Root replay mismatch')
    print('ROOT_POLICY_CHECK',*vals,flush=True)
    # Compare intermediate and already reported fine critical states, without a new solve.
    for name,p0 in [('renewal_critical',1.425),('active_mixed_cell',1.18)]:
        ss=np.array([[16/27,0.,*xy(m,p0,.8,10)]]); q=cp.stencil(10,ss); C=cp.c(10,20)
        signed=q.eval(C)[0][0]; clipped=q.eval(C,kind='positive')[0][0]
        print('TARGETED_INTERMEDIATE',name,'signed',signed,'clipped',clipped,'renew_gap',clipped-m['KR'][60],'outside',q.outside.any(),flush=True)
    print('PROTOCOL93 M',M,'fixed_policy',RULES,'laws',LEVELS,'numpy',np.__version__,flush=True)
    for name,P,G,seed in CASES:
        ss=np.array([[1.,0.,*xy(m,P,G,0)]]); gap,oo,_=cp.gap(0,0,ss); require(not oo.any(),'Root outside domain')
        print('START_CASE',name,P,G,seed,'grid_gap',gap[0],flush=True)
        s,D,f=simulate(m,pars,curve,0,P,G,1.,0.,seed,M)
        all_values={}; all_paths={}
        for rule in RULES:
            coarse=policy_paths(m,cp,s[0],rule); fine=policy_paths(m,cp,s[1],rule); paths=[coarse,fine,fine]
            vals=np.stack([pay(paths[j],D,f[j]) for j in range(3)]); require(np.isfinite(vals).all(),'Invalid payoffs')
            report(name,rule,paths,vals); all_values[rule]=vals; all_paths[rule]=paths
        chosen='force_install' if gap[0]>0 else 'force_wait'
        require(np.array_equal(all_values['grid'],all_values[chosen]),'Unforced vs forced-grid replay differs')
        for j,lev in enumerate(LEVELS):
            print('BRANCH_FIXED_POLICY_GAP',name,lev,'install_minus_wait_mean_se_ci',*stats(all_values['force_install'][j]-all_values['force_wait'][j]),flush=True)
        print('END_CASE',name,'elapsed_seconds',round(time.perf_counter()-start,2),flush=True)
    print('END_FULL_BIAS93',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('case',type=Path); p.add_argument('source',type=Path); a=p.parse_args()
    m,pars,curve=inputs(a.case,a.source); cp=Policy(m,a.case/'policy'); run_bias(m,pars,curve,cp)

if __name__=='__main__':main()
