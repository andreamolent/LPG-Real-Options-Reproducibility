#!/usr/bin/env python3
import argparse, csv, hashlib, json, os, shutil, struct, subprocess
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.interpolate import RegularGridInterpolator
from forward77 import read_model, forward

CODE=Path(__file__).resolve().parent
BASE_SHA='5459a7a003f8a868a405b0a2f2d9733aa5f94dca50a79f6660fc7d43f6fb5bde'
RESULT_SHA='9ef90efc8100732be1e347951b950f52e5fabf8de681bec4f5b651bf55cc399b'
P0=.98211; G0=.49563; EP=.67290; EG=.14727; VAT=1.22

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hash_old(f)
def hash_old(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def scenario(T,km=7500,K=1800,KR=700,renew=True,name=None):
    return dict(id=name or f't{T}_km{km}',T=T,km=km,K=K,KR=KR,renew=renew)
CASES=[scenario(T,km) for T in (10,20) for km in (5000,7500,10000,15000,20000)] + [scenario(20,K=k,name=f't20_K{k}') for k in (1400,2400)]+[scenario(20,KR=k,name=f't20_KR{k}') for k in (500,900)]+[scenario(20,renew=False,name='t20_no_renew')]
REUSE='t20_km7500'; JOBS=[c for c in CASES if c['id']!=REUSE]

def header(p):
    with open(p,'rb') as f:
        req(f.read(8)==b'GPLC0001','magic')
        N,life,nx,nv,q,renew=struct.unpack('<6i',f.read(24)); h,dx,p0,g0,pi,ap,ag,tx=struct.unpack('<8d',f.read(64))
        def rd(n):
            a=np.fromfile(f,'<f8',n); req(a.size==n,'short header'); return a
        km,K,KR,m0,m1,x=rd(N),rd(N+1),rd(N+1),rd(N),rd(N),rd(nx)
        off=f.tell()
    req((N,life,nx,nv,q)==(N,60,73,25,6) and N in (60,120),'grid')
    req(np.allclose([h,dx,p0,g0,pi,ap,ag,tx],[1/6,.1,P0,G0,.02,.95*7*VAT/100,.95*8.5*VAT/100,.95*VAT*(7*EP-8.5*EG)/100],rtol=0,atol=1e-12),'price/econ convention')
    req(np.allclose(x,np.linspace(-3.6,3.6,73),rtol=0,atol=1e-12),'axis')
    return dict(N=N,life=life,nx=nx,nv=nv,q=q,renew=renew,h=h,pi=pi,ap=ap,ag=ag,tx=tx,km=km,K=K,KR=KR,m0=m0,m1=m1,x=x,off=off)
def check(p,c):
    h=header(p); t=np.arange(h['N']+1)*h['h']; F=np.exp(h['pi']*t); m=50+.01*c['km']
    req(h['N']==6*c['T'] and h['renew']==int(c['renew']),'horizon/renewal')
    for a,b in [(h['km'],c['km']),(h['K'],c['K']*F),(h['KR'],c['KR']*F),(h['m0'],m*F[:-1]),(h['m1'],m*F[1:])]: req(np.allclose(a,b,rtol=0,atol=1e-10),'cost vectors')
    return h

def basecheck(p,T):
    m=json.loads(Path(str(p)+'.json').read_text()); want=dict(T=T,phase=0,steps=6,calendar=1,nx=73,dx=.1,Kcir=24,L=64,v0=1,vmax=48,km=7500,scenario='central53',age_profile=False,no_renew=False)
    req(all(m.get(k)==v for k,v in want.items()),'base metadata'); req(sha(p)==m['sha256'],'base digest'); check(p,scenario(T)); return m

def patch(base,dst,c):
    h=check(base,scenario(c['T'])); N=h['N']; t=np.arange(N+1)*h['h']; F=np.exp(h['pi']*t); m=50+.01*c['km']
    with open(base,'rb') as s,open(dst,'xb') as f:
        prefix=bytearray(s.read(96)); struct.pack_into('<i',prefix,28,int(c['renew'])); f.write(prefix)
        for a in [np.full(N,c['km']),c['K']*F,c['KR']*F,m*F[:-1],m*F[1:]]: f.write(np.asarray(a,'<f8').tobytes())
        s.seek(96+8*(5*N+2)); shutil.copyfileobj(s,f,1<<20)
    check(dst,c)
    # Every byte from price axis onward must match the source (operators unchanged).
    off=96+8*(5*N+2)
    with open(base,'rb') as a,open(dst,'rb') as b:
        a.seek(off); b.seek(off)
        while True:
            x=a.read(1<<20); y=b.read(1<<20); req(x==y,'operator bytes changed')
            if not x:break
    return sha(dst)

def writecsv(p,rows):
    req(len(rows)>0,'empty CSV')
    with open(p,'w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def surface(r,folder):
    a=r['root']; x=np.asarray(a['x']).ravel(); I=np.asarray(a['immediate']); W=np.asarray(a['wait']); V=np.asarray(a['value']); gap=np.asarray(a['gap'])
    req(I.shape==W.shape==V.shape==gap.shape==(73,73) and np.isfinite([I,W,V,gap]).all(),'surface shape')
    req(np.max(abs(V-np.maximum(I,W)))<1e-8 and np.max(abs(gap-I+W))<1e-8,'Bellman surface identity')
    req(np.max(abs(np.array([I[36,36],W[36,36],V[36,36],gap[36,36]])-r['center']))<1e-8,'root identity')
    rows=[dict(i=i,j=j,x=x[i],y=x[j],immediate=I[j,i],wait=W[j,i],value=V[j,i],gap=gap[j,i]) for i in range(73) for j in range(73)]
    writecsv(folder/'surface.csv',rows)
    # Along a fixed LPG price, the margin is piecewise linear in log petrol price.
    sections=[]; roots=[]
    def scan(mat,mode,v,z):
        it=RegularGridInterpolator((x,x),mat,bounds_error=True)
        for G in (.6,.7,.8,.9,1.):
            yy=np.log((G/VAT-EG)/G0); lo=np.log((1.0/VAT-EP)/P0); hi=np.log((2.6/VAT-EP)/P0)
            xx=np.unique(np.r_[lo,x[(x>lo)&(x<hi)],hi]); gg=it(np.c_[np.full(len(xx),yy),xx]); pp=VAT*(P0*np.exp(xx)+EP)
            for k,(p,g) in enumerate(zip(pp,gg)): sections.append(dict(mode=mode,v=v,z=z,G=G,P=p,gap=g))
            rr=[]; flats=0
            for k in range(len(xx)-1):
                if gg[k]==0 and gg[k+1]==0:flats+=1
                elif gg[k]==0:rr.append(xx[k])
                elif gg[k+1]==0:rr.append(xx[k+1])
                elif gg[k]*gg[k+1]<0:rr.append(xx[k]-gg[k]*(xx[k+1]-xx[k])/(gg[k+1]-gg[k]))
            rr=np.unique(np.round(rr,14)); roots.append(dict(mode=mode,v=v,z=z,G=G,roots=len(rr),flat_segments=flats,root_prices=';'.join(f'{VAT*(P0*np.exp(t)+EP):.10f}' for t in rr),gap_low=gg[0],gap_high=gg[-1]))
    scan(gap,'entry',1,0)
    a=r.get('renewal');
    if isinstance(a,dict):scan(np.asarray(a['gap']),'renewal_year10',float(a['v']),float(a['z']))
    writecsv(folder/'sections.csv',sections);writecsv(folder/'crossings.csv',roots)

def flows(p,out):
    h=header(p); meta,N,nx,nv,dt,x,p0,g0,inf,disc,plans=read_model(p); a=np.zeros((1,nx,nx));a[0,nx//2,nx//2]=1
    rows=[]
    for n in range(N+1):
        t=n*dt; f=np.exp(inf*t)*(h['ap']*p0*np.exp(x[:,None])-h['ag']*g0*np.exp(x[None,:]))+h['tx']
        req(abs(a.sum()-1)<1e-7 and a.min()>-1e-10,'forward probability mass')
        rows.append(dict(t=t,discount=disc[n],gross_per_km=float(np.sum(a*np.maximum(f,0))),deterministic_per_km=max(0,float(f[nx//2,nx//2])),mass=float(a.sum()),minmass=float(a.min())))
        if n<N:a=forward(a,plans[int(n>0)],nx,nv,2)
    writecsv(out,rows)

def prepare(source,work):
    base=work.parent/'policy90/t20_p0_q6_n73_k24_l64'; req((base/'READY').is_file(),'capture not ready')
    p=base/'model.bin'; m=basecheck(p,20); req(m['sha256']==BASE_SHA and sha(base/'result.mat')==RESULT_SHA,'session90 digest')
    free=shutil.disk_usage(work).free; print('SPACE96 filesystem_free_GiB',free/2**30,'base_model_GiB',p.stat().st_size/2**30,'NOTE: not personal quota',flush=True)
    req(free>=(8*2**30+4*p.stat().st_size),'insufficient filesystem space for concurrent cases')
    p10=work/'base10.bin'; subprocess.run(['python',str(source/'session57/c_solver/export_model.py'),'--T','10','--phase','0','--steps','6','--calendar','1','--nx','73','--dx','0.1','--Kcir','24','--L','64','--output',str(p10)],cwd=source,check=True);basecheck(p10,10)
    for T,b in ((10,p10),(20,p)):flows(b,work/f'flows{T}.csv')
    d=work/REUSE; d.mkdir(); r=loadmat(base/'result.mat',simplify_cells=True)['R']; surface(r,d)
    (d/'stats.json').write_text(json.dumps(dict(center=list(map(float,r['center'])),modelSHA=BASE_SHA,resultSHA=RESULT_SHA,calls=int(r['calls']),seconds=float(r['seconds']),snapshotHits=int(r['snapshotHits']),reused=True)))
    (d/'READY').write_text('verified reused session90\n'); (work/'PREPARED').write_text('ready\n')
    print('PREPARED96',flush=True)

def make(work,idx):
    req((work/'PREPARED').is_file(),'not prepared'); c=JOBS[idx]; d=work/c['id']; d.mkdir(); (d/'scratch').mkdir()
    b=work/'base10.bin' if c['T']==10 else work.parent/'policy90/t20_p0_q6_n73_k24_l64/model.bin'; basecheck(b,c['T'])
    p=d/'model.bin'; digest=patch(b,p,c); (d/'case.json').write_text(json.dumps(c|dict(modelSHA=digest,baseSHA=sha(b))))
    print(d)

def finish(d):
    c=json.loads((d/'case.json').read_text()); p=d/'model.bin'; req(sha(p)==c['modelSHA'],'patched digest'); check(p,c)
    r=loadmat(d/'result.mat',simplify_cells=True)['R']; req(not r['paused'] and int(r['calls'])==(120 if c['T']==10 else 780),'calls')
    req(int(r['snapshotHits'])==(10 if c['T']==20 and c['renew'] else 0),'snapshot hits')
    surface(r,d); (d/'stats.json').write_text(json.dumps(dict(center=list(map(float,r['center'])),modelSHA=c['modelSHA'],resultSHA=sha(d/'result.mat'),calls=int(r['calls']),seconds=float(r['seconds']),snapshotHits=int(r['snapshotHits']),reused=False)))
    p.unlink()  # only this case's derived, reproducible model; never delete the original
    (d/'READY').write_text('complete\n'); print('CASE96',c['id'],r['center'],flush=True)

def benchmark(c,flow):
    T=c['T']; end=T if c['renew'] else min(T,10); f=flow[flow['t']<=end+1e-10]; t=f['t']; D=f['discount']; infl=np.exp(.02*t); m=50+.01*c['km']; cost=c['K']
    if T>10 and c['renew']:cost+=c['KR']*np.exp(.2)*D[np.argmin(abs(t-10))]
    return tuple(float(np.trapz(D*(c['km']*f[k]-m*infl),t)-cost) for k in ('gross_per_km','deterministic_per_km'))

def aggregate(work):
    flows={T:np.genfromtxt(work/f'flows{T}.csv',delimiter=',',names=True) for T in (10,20)}; rows=[]
    for c in CASES:
        d=work/c['id'];req((d/'READY').is_file(),f'missing {d}');s=json.loads((d/'stats.json').read_text()); I,W,V,g=s['center']; fixed,det=benchmark(c,flows[c['T']]);
        if not (V+1e-7>=max(0,I) and max(0,I)+1e-6>=max(0,fixed)): print('REVIEW_NESTED96',c['id'],V,I,fixed,flush=True)
        # Additional off-centre price state, using separate interpolation of the actions.
        a=np.genfromtxt(d/'surface.csv',delimiter=',',names=True); x=np.unique(a['x']); xy=np.array([[np.log((.8/VAT-EG)/G0),np.log((1.5/VAT-EP)/P0)]])
        def query(k):return float(RegularGridInterpolator((x,x),a[k].reshape(73,73).T)(xy)[0])
        i2,w2=query('immediate'),query('wait');v2=max(i2,w2)
        rows.append(c|dict(immediate=I,wait=W,value=V,gap=g,decision='install' if g>0 else 'wait',fixed_schedule=fixed,deterministic_real_price_schedule=det,operation_renewal_flex=max(0,I)-max(0,fixed),entry_timing_flex=V-max(0,I),total_flex=V-max(0,fixed),alt_immediate=i2,alt_wait=w2,alt_value=v2,alt_gap=i2-w2,alt_entry_timing_flex=v2-max(0,i2),seconds=s['seconds'],reused=s['reused']))
    # Economic identities, not convergence gates. Compare nested/monotone cases at reference state.
    by={r['id']:r for r in rows}
    for T in (10,20):
        vals=[by[f't{T}_km{k}']['value'] for k in (5000,7500,10000,15000,20000)];print('MILEAGE_DIAGNOSTIC',T,np.diff(vals).tolist(),flush=True)
    root=by[REUSE]['value'];print('COST_DIAGNOSTICS',dict(install=by['t20_K1400']['value']>=root-1e-6 and root>=by['t20_K2400']['value']-1e-6,renew=by['t20_KR500']['value']>=root-1e-6 and root>=by['t20_KR900']['value']-1e-6,renewal_option=root>=by['t20_no_renew']['value']-1e-6),flush=True)
    arch=np.genfromtxt(CODE/'roots72.csv',delimiter=',',names=True); r10=arch[(arch['T']==10)&(arch['phase']==0)][0]; z=by['t10_km7500']; print('ARCHIVED_BASE10_DIFF', {k:z[k]-float(r10[k]) for k in ('immediate','wait','value','gap')},flush=True)
    writecsv(work/'summary96.csv',rows)
    for r in rows:print('ECON96',json.dumps(r),flush=True)
    for c in CASES:
        with open(work/c['id']/'crossings.csv') as f:
            for r in csv.DictReader(f):print('CROSS96',c['id'],json.dumps(r),flush=True)
    print('ARCHIVED_F1_ROOTS72 (not new production runs)');print((CODE/'roots72.csv').read_text());print('END_ECON96_ALL',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','make','finish','aggregate']);p.add_argument('path',type=Path);p.add_argument('--source',type=Path);p.add_argument('--idx',type=int);a=p.parse_args()
    if a.stage=='prepare':prepare(a.source,a.path)
    elif a.stage=='make':make(a.path,a.idx)
    elif a.stage=='finish':finish(a.path)
    else:aggregate(a.path)
