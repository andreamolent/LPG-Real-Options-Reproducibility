#!/usr/bin/env python3
"""Read-only targeted inspection of existing GPL production outputs.
No solver, simulation, operator generation, checkpoint modification or writes.
Usage on Ruche: python check_policy84.py "$GPL_CASE"
For a local archived intermediate case, supply --model/--result/--checkpoints/--surface.
"""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
from scipy.io import loadmat
from scipy.interpolate import RegularGridInterpolator

FINE_SHA = '983f4fc5d580e343a73286d8120c8062d9aa5927b12ab85ce83eb493e4386b95'
EP, EG, VAT = .67290, .14727, 1.22
PILOT_V = 16/27  # 0.5925925925925926, fixed physical state, not a node index
ROOT_POINTS = [(1.3,1.2),(1.425,.8),(1.5,.8),(1.675,.8),(1.685,.8),
               (1.695,.8),(1.8,.8),(2.1,.8),(2.6,.5),(1.9276,.8467)]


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
    return dict(N=N,life=life,nx=nx,nv=nv,h=h,x=x,V=V,Z=Z,p0=p0,g0=g0,infl=infl,KR=KR)


def xy(m,p,g,t):
    require(p/VAT>EP and g/VAT>EG, 'Price below excise floor')
    return np.log([(p/VAT-EP)/m['p0'],(g/VAT-EG)/m['g0']])-m['infl']*t


def brackets(grid, value):
    """Linear interpolation, preserve original file-axis indexing; no extrapolation."""
    order=np.argsort(grid); a=np.asarray(grid)[order]
    require(np.all(np.diff(a)>0), 'Duplicate axis nodes')
    require(a[0]-1e-12<=value<=a[-1]+1e-12, 'State outside grid')
    j=int(np.searchsorted(a,value))
    for k in (min(j,len(a)-1), max(j-1,0)):
        if abs(a[k]-value)<=1e-12:
            return [(int(order[k]),1.)]
    require(0<j<len(a), 'State outside grid')
    w=(value-a[j-1])/(a[j]-a[j-1])
    return [(int(order[j-1]),1-w),(int(order[j]),w)]


def interp_active(A, m, n, p, g, v, z):
    x,y=xy(m,p,g,n*m['h'])
    ans=0.; nodes=[]
    for iz,wz in brackets(m['Z'][n],z):
        for iv,wv in brackets(m['V'][n],v):
            for ix,wx in brackets(m['x'],x):
                for iy,wy in brackets(m['x'],y):
                    # Disk order is Y fastest, then X, V, Z. C-shaped view is Z,V,X,Y.
                    u=float(A[iz,iv,ix,iy]); nodes.append(u)
                    ans+=wz*wv*wx*wy*u
    require(np.all(np.isfinite(nodes)) and min(nodes)>=-1e-9, 'Invalid active values')
    return ans,min(nodes),max(nodes)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=Path); p.add_argument('--model',type=Path)
    p.add_argument('--result',type=Path); p.add_argument('--checkpoints',type=Path)
    p.add_argument('--surface',type=Path); a=p.parse_args()
    case=a.case; model=a.model or case/'model.bin'; result=a.result or case/'result.mat'
    ck=a.checkpoints or case/'checkpoints'; surface=a.surface or case/'surface.csv'
    meta=json.loads(Path(str(model)+'.json').read_text()); m=read_header(model)
    expected=dict(T=20,phase=0,steps=6,calendar=1,nx=m['nx'],Kcir=m['nv']-1,L=64,
                  km=7500,scenario='central53',age_profile=False,no_renew=False,v0=1,vmax=48)
    require(all(meta.get(k)==v for k,v in expected.items()),'Unexpected production metadata')
    if m['nx']==145: require(meta['sha256']==FINE_SHA,'Unexpected Ruche model digest in metadata')
    print('CONFIG',json.dumps(expected,sort_keys=True),'modelSHA_metadata',meta['sha256'])
    print('NOTE: model digest taken from recorded metadata; large operator file not rehashed.')
    print('RESULT_SHA256',sha(result))
    d=loadmat(result,simplify_cells=True); R=d['R']
    require(d['modelSHA']==meta['sha256'] and not R['paused'],'Result/model mismatch or paused run')
    require(int(R['calls'])==780 and int(R['snapshotHits'])==10,'Unexpected recursion counters')
    print('ROOT',*np.asarray(R['center']).ravel())
    # Cross-check complete saved price surfaces, but evaluate only the targeted states.
    df=np.genfromtxt(surface,delimiter=',',names=True)
    df=df[np.lexsort((df['j'],df['i']))]; n=m['nx']; idx=np.arange(n)
    require(len(df)==n*n and np.array_equal(df['i'],np.repeat(idx,n)) and
            np.array_equal(df['j'],np.tile(idx,n)), 'Incomplete surface')
    require(np.allclose(df['x'],np.repeat(m['x'],n),atol=1e-12,rtol=0) and
            np.allclose(df['y'],np.tile(m['x'],n),atol=1e-12,rtol=0),'Surface coordinate mismatch')
    S={k:df[k].reshape(n,n) for k in ('immediate','wait','value','gap')}
    require(all(np.all(np.isfinite(v)) for v in S.values()),'Nonfinite root surfaces')
    require(max(np.max(abs(S[k]-np.asarray(R['root'][k]).T)) for k in S)<1e-8,'MAT/CSV mismatch')
    require(np.max(abs(np.array([S[k][n//2,n//2] for k in ('immediate','wait','value','gap')])-np.asarray(R['center']).ravel()))<1e-8,'Root center mismatch')
    require(np.max(abs(S['value']-np.maximum(S['immediate'],S['wait'])))<1e-8 and
            np.max(abs(S['gap']-(S['immediate']-S['wait'])))<1e-8,'Root Bellman identity mismatch')
    f={k:RegularGridInterpolator((m['x'],m['x']),S[k],bounds_error=True) for k in ('immediate','wait')}
    print('INSTALL,P,G,I,W,gap,decision')
    for P,G in ROOT_POINTS+[(VAT*(m['p0']+EP),VAT*(m['g0']+EG))]:
        I,W=(float(f[k](xy(m,P,G,0)).item()) for k in ('immediate','wait'))
        print(f'INSTALL,{P:.8f},{G:.8f},{I:.8f},{W:.8f},{I-W:.8f},{"install" if I>W else "wait"}')
    # The saved renewal slice is useful even if annual checkpoints were removed.
    ren=R['renewal']; require(int(ren['date'])==60,'Wrong renewal date')
    gap=np.asarray(ren['gap']); require(gap.shape==(n,n) and np.isfinite(gap).all(),'Invalid renewal slice')
    print('SAVED_RENEWAL_SLICE,date,V,Z,KR,min_gap,max_gap',60,float(ren['v']),float(ren['z']),m['KR'][60],gap.min(),gap.max())
    fs=RegularGridInterpolator((m['x'],m['x']),gap.T,bounds_error=True)
    for P in [1.15,1.18,1.4,1.425,1.45,1.5,2.0]:
        val=float(fs(xy(m,P,.8,10)).item())
        print(f'SAVED_RENEWAL,{P:.3f},0.8,{val:.8f},{"renew" if val>0 else "retire"}')
    # A at n>=life with cursor=n is the no-expiry active value after max(0,C).
    # The raw signed forced-continuation C is NOT stored. Do not invent it.
    print('ACTIVE,date_year,P,G,V,Z,A,corner_min,corner_max,renew_gap,renew_decision,active_status,raw_sign_inference')
    for date in (60,90,114):
        c=ck/f'date_{date:04d}'; mf=c/'meta.mat'; af=c/'A.bin'
        if not ((c/'READY').is_file() and mf.is_file()):
            print('MISSING_CHECKPOINT',date); continue
        sm=loadmat(mf,simplify_cells=True)
        if int(sm['n'])!=date or int(sm['cursor'])!=date or bool(sm['aZero']) or not af.is_file():
            print('UNUSABLE_ACTIVE_CHECKPOINT',date,'cursor',sm.get('cursor'),'aZero',sm.get('aZero')); continue
        shape=(len(m['Z'][date]),len(m['V'][date]),n,n)
        require(af.stat().st_size==8*np.prod(shape),'Checkpoint byte count mismatch')
        A=np.memmap(af,dtype='<f8',mode='r',shape=shape)
        if date==60:
            iv=int(np.argmin(abs(m['V'][date]-float(ren['v'])))); iz=int(np.argmin(abs(m['Z'][date]-float(ren['z']))))
            require(abs(m['V'][date][iv]-float(ren['v']))<1e-12 and abs(m['Z'][date][iz]-float(ren['z']))<1e-12,'Saved slice state mismatch')
            error=np.max(abs(A[iz,iv].T-m['KR'][date]-gap))
            require(error<1e-8,'Checkpoint vs saved renewal slice mismatch')
            print('RENEWAL_SLICE_CHECK',f'{error:.12g}')
        points=[(P,.8,PILOT_V,0.) for P in (1.15,1.18,1.4,1.425,1.45,1.5,2.)]
        if date==60:
            points += [(1.425,.8,v,z) for v,z in [(1.,0.),(2.,0.),(1.,-.02),(1.,.02)]]
        for P,G,v,z in points:
            try: u,lo,hi=interp_active(A,m,date,P,G,v,z)
            except ValueError as exc:
                if str(exc) != 'State outside grid': raise
                print('ACTIVE_SKIPPED',date,P,G,v,z,str(exc)); continue
            rg=u-m['KR'][date]
            # A=0 is a zero plateau/tie; it does not identify a strictly negative raw C.
            inference=('all_positive' if lo>0 else 'all_zero' if hi==0 and lo==0 else 'mixed_or_roundoff')
            print(f'ACTIVE,{date*m["h"]:.0f},{P:.3f},{G:.3f},{v:.9f},{z:.5f},{u:.8f},{lo:.8f},{hi:.8f},{rg:.8f},{"renew" if rg>0 else "retire"},{"positive_clipped_value" if u>0 else "zero_clipped_value"},{inference}')
        del A
    print('END_READ_ONLY_POLICY84')

if __name__=='__main__': main()
