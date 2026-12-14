"""Read-only extraction of four conditional entry regions from GPL capture90."""
import json, os
from pathlib import Path
import numpy as np
from bias86 import read_header, sha, xy, require, EP, EG, VAT
from full_bias93 import Stencil, MODEL_SHA, RESULT_SHA, expected_files, CENTER

YEARS=(0,5,10,19)
P_LIMIT=(1.0,2.6)
G_LIMIT=(0.6,1.0)
MANIFEST_SHA='9e1a7e15dd296a4e74ef404250de380940b8ab4ce4dc33ec5cd3173466a0a416'


def knots(axis,lo,hi):
    require(axis[0]<=lo<hi<=axis[-1], 'Requested rectangle outside price grid')
    return np.unique(np.r_[lo,axis[(axis>lo)&(axis<hi)],hi])


def slice_gap(m,t,C,W,x,y):
    n=6*t
    X,Y=np.meshgrid(x,y,indexing='xy')
    s=np.column_stack([np.ones(X.size),np.zeros(X.size),X.ravel(),Y.ravel()])
    q=Stencil((m['V'][n],m['Z'][n],m['x'],m['x']),s)
    require(not q.outside.any(),'State outside grid: refusing clipping')
    A=q.eval(C,kind='positive')[0]
    w=q.eval(W)[0]
    return (A-m['K'][n]-w).reshape(X.shape)


def main():
    work=Path(os.environ.get('WORKDIR') or '/gpfs/workdir/'+os.environ['USER'])/'GPL/ruche73'
    case=work/'policy90/t20_p0_q6_n73_k24_l64'
    require((case/'READY').is_file(),'Capture90 not verified')
    require(sha(case/'manifest.json')==MANIFEST_SHA,'Unexpected manifest')
    manifest=json.loads((case/'manifest.json').read_text())
    require(manifest['modelSHA']==MODEL_SHA and manifest['resultSHA']==RESULT_SHA,'Unexpected provenance')
    require(sha(case/'model.bin')==MODEL_SHA,'Model hash mismatch')
    m=read_header(case/'model.bin'); require(m['nx']==73,'Not intermediate grid')
    inventory=expected_files(m)
    panels=[]
    for t in YEARS:
        n=6*t; e=6*min(t+10,20)
        names=(f'C_{n:03d}_{e:03d}.bin',f'W_{n:03d}.bin')
        arrays=[]
        for name in names:
            p=case/'policy'/name
            require(p.stat().st_size==inventory[name] and sha(p)==manifest['policySHA256'][name], 'Corrupt policy file '+name)
            arrays.append(np.memmap(p,mode='r',dtype='<f8',shape=(len(m['Z'][n]),len(m['V'][n]),m['nx'],m['nx'])))
        C,W=arrays
        if t==0:
            root=slice_gap(m,t,C,W,np.array([0.]),np.array([0.]))[0,0]
            a,b=xy(m,1.5,.8,t)
            alt=slice_gap(m,t,C,W,np.array([a]),np.array([b]))[0,0]
            require(abs(root-CENTER[3])<1e-8 and abs(alt+447.7985150279387)<1e-8,'Initial checks failed')
            print('CHECK98 initial_gap',root,'alternate_gap',alt,flush=True)
        low=xy(m,P_LIMIT[0],G_LIMIT[0],t); high=xy(m,P_LIMIT[1],G_LIMIT[1],t)
        x=knots(m['x'],low[0],high[0]); y=knots(m['x'],low[1],high[1])
        gap=slice_gap(m,t,C,W,x,y)
        require(np.isfinite(gap).all(),'Nonfinite margin')
        if t==19:
            # Waiting from the last decision date has zero continuation value.
            require(np.max(np.abs(W))<1e-8,'Last-date waiting value not zero')
        panels.append(dict(t=t,expiry=e//6,log_x=x.tolist(),log_y=y.tolist(),gap=gap.tolist()))
        print('CHECK98 year',t,'shape',gap.shape,'min',float(gap.min()),'max',float(gap.max()),flush=True)
    print('BEGIN_REGIONS98')
    print('META98',json.dumps(dict(modelSHA=MODEL_SHA,resultSHA=RESULT_SHA,manifestSHA=MANIFEST_SHA,phase=0,T=20,km=7500,v=1,z=0,p0=m['p0'],g0=m['g0'],infl=m['infl'],EP=EP,EG=EG,VAT=VAT,P_LIMIT=P_LIMIT,G_LIMIT=G_LIMIT,axis_order='gap[y,x]'),separators=(',',':')))
    for panel in panels: print('PANEL98',json.dumps(panel,separators=(',',':')))
    print('END_REGIONS98',flush=True)

if __name__=='__main__': main()
