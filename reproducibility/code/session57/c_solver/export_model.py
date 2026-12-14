#!/usr/bin/env python3
"""Export existing calibrated Three-bridge and HW operator, not a recalibration.
Binary GPLC0001, little-endian 32-bit signed ints and binary64. No pickle.
Use Python once to prepare the numerical operators; C performs all DP.
"""
from pathlib import Path
import sys,argparse,struct,json,time,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
for d in ('session53','session39'):sys.path.insert(0,str(ROOT/d))
from hybrid39 import Energy37,SparseRate,P,param,p0,g0,inflation
from calibration53 import SCENARIOS,age_mileage
from benchmarks import ep,eg,vat

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def c_budget(N,life,interval,renew,sizes):
    live=peak=calls=0
    def allocate(n):
        nonlocal live,peak
        live+=sizes[n];peak=max(peak,live)
    def release(n):
        nonlocal live
        live-=sizes[n]
    def prop(n):
        nonlocal calls
        allocate(n);release(n+1);calls+=1
    allocate(N);allocate(N);cursor=N
    def advance(target):
        nonlocal cursor
        if cursor<target:release(cursor);allocate(N);cursor=N
        while cursor>target:cursor-=1;prop(cursor)
    for n in range(N-1,-1,-1):
        prop(n)
        if n%interval:continue
        u=n+life
        if u>=N:advance(n)
        else:
            if renew:advance(u)
            allocate(u)
            for k in range(u-1,n-1,-1):prop(k)
            release(n)
    release(cursor);release(0);assert live==0
    return peak,calls

def export(a):
    start=time.perf_counter(); N=a.T*a.steps; life=10*a.steps
    if not (0<N<=2*life and a.steps%a.calendar==0 and a.nx>=3 and a.nx%2==1):raise ValueError('unsupported horizon/calendar/grid')
    econ=next(e for e in SCENARIOS if e.name==a.scenario)
    curve=tuple(pd.read_csv(ROOT/'session13/initial_curve.csv')[['years','zero_cc_decimal']].values)
    h=1/a.steps; E=Energy37(param(P.iloc[a.phase]),N,h,a.v0,a.Kcir,a.vmax,a.L,residual='bridge'); E.prepare(a.dx,a.dx,5)
    R=SparseRate(N,h,6,curve=curve); x=(np.arange(a.nx)-a.nx//2)*a.dx
    t=np.arange(N+1)*h; k=age_mileage((t[1:]+t[:-1])/2,a.T) if a.age_profile else np.full(N,a.km)
    ap,ag,tx=econ.coefficients(1.,vat,ep,eg)
    K,KR,_=econ.costs_at(t,0); _,_,m0=econ.costs_at(t[:-1],k);_,_,m1=econ.costs_at(t[1:],k)
    fft_base=0;fft_per_thread=0
    output=Path(a.output); output.parent.mkdir(parents=True,exist_ok=True)
    # No cached dense 4-D matrix; export support classes, sparse weights and FFTs.
    temp=output.with_suffix(output.suffix+'.tmp')
    with temp.open('xb') as f:
        def ints(*v):f.write(np.asarray(v,dtype='<i4').tobytes())
        def doubles(*v):f.write(np.asarray(v,dtype='<f8').tobytes())
        f.write(b'GPLC0001'); ints(N,life,a.nx,len(E.g),a.steps//a.calendar,int(not a.no_renew)); doubles(h,a.dx,p0,g0,inflation,ap,ag,tx)
        doubles(*k);doubles(*K);doubles(*KR);doubles(*m0);doubles(*m1);doubles(*x)
        for n in range(N+1):
            v=np.array(list(E.H[n].values())); z=np.array(list(R.H[n].values()));ints(len(v),len(z));doubles(*v);doubles(*z)
        for D in R.D:
            ints(D.nnz);ints(*D.indptr);ints(*D.indices);doubles(*D.data)
        for n in (0,1):
            ps=E.blockplan(n,a.nx,a.nx);ints(len(ps))
            for lo,hi,shape,active,ks in ps:
                ints(*lo,*hi,*shape,len(active),len(ks));ints(*active)
                nf=int(shape[0])*(int(shape[1])//2+1); npad=int(shape[0])*int(shape[1]); m=1 if n==0 else len(E.g)
                fft_base+=16*nf*(len(active)+m+max(len(q[1]) for q in ks)+len(ks));fft_per_thread+=8*npad
                for A,ix,ker,rows in ks:
                    ints(len(ix),len(rows),A.nnz);ints(*ix);ints(*rows);ints(*A.indptr);ints(*A.indices);doubles(*A.data)
                    f.write(np.asarray(ker.conj(),dtype='<c16').tobytes(order='C'))
    temp.replace(output)
    if a.probe_reference:
        v=np.arange(len(E.g))[:,None,None];i=np.arange(a.nx)[None,:,None];j=np.arange(a.nx)[None,None,:]
        v=np.ascontiguousarray(1.+.01*v+np.sin(.13*i)+np.cos(.17*j))
        with open(a.probe_reference,'xb') as f:
            for n in (0,1):f.write(np.asarray(E.backward(n,v),dtype='<f8').tobytes())
    sizes=[len(E.H[n])*len(R.H[n])*a.nx*a.nx*8 for n in range(N+1)];peak,calls=c_budget(N,life,a.steps//a.calendar,not a.no_renew,sizes)
    meta=vars(a)|dict(estimated_peak_value_bytes=peak,propagations=calls,curve_error=float(R.curve_error),seconds=time.perf_counter()-start,bytes=output.stat().st_size,sha256=sha256(output),fft_base_bytes=fft_base,fft_scratch_per_thread_bytes=fft_per_thread,largest_rate_width=max(map(len,R.H)),max_value_bytes=max(len(E.H[n])*len(R.H[n])*a.nx*a.nx*8 for n in range(N+1)),format='GPLC0001',provenance='session53/regions53.py; session37 Three-bridge; session13 curve; session26 Heston K24')
    output.with_suffix(output.suffix+'.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--T',type=int,required=True);p.add_argument('--phase',type=int,choices=[0,1],default=0);p.add_argument('--steps',type=int,default=1);p.add_argument('--calendar',type=int,default=1);p.add_argument('--nx',type=int,default=25);p.add_argument('--dx',type=float,default=.2);p.add_argument('--Kcir',type=int,default=12);p.add_argument('--L',type=int,default=24);p.add_argument('--v0',type=float,default=1);p.add_argument('--vmax',type=float,default=48);p.add_argument('--km',type=float,default=7500);p.add_argument('--scenario',default='central53');p.add_argument('--age-profile',action='store_true');p.add_argument('--no-renew',action='store_true');p.add_argument('--probe-reference');p.add_argument('--output',required=True);export(p.parse_args())
