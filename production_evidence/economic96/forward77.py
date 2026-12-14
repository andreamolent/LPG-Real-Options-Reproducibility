"""Forward forced-payoff diagnostic on existing GPLC0001 model, same stencil as solver."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.fft import rfft2,irfft2
from scipy.sparse import csr_matrix
from scipy.integrate import trapezoid

def fold(a,n,lo,axis):
    a=np.moveaxis(a,axis,-1); i=-lo; j=i+n
    b=a[...,i:j].copy(); b[...,0]+=a[...,:i].sum(-1); b[...,-1]+=a[...,j:].sum(-1)
    return np.moveaxis(b,-1,axis)

def read_model(path):
    meta=json.loads(Path(str(path)+'.json').read_text()); assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
    with path.open('rb') as f:
        def read(n,d):
            a=np.fromfile(f,d,count=int(n)); assert len(a)==n; return a
        def ints(n):return read(n,'<i4')
        def dbl(n):return read(n,'<f8')
        assert f.read(8)==b'GPLC0001'
        N,life,nx,nv,interval,renew=map(int,ints(6)); h,dx,p0,g0,inf,ap,ag,tx=dbl(8)
        dbl(N); dbl(N+1); dbl(N+1); dbl(N); dbl(N); x=dbl(nx)
        shapes=[]
        for n in range(N+1):
            v,z=map(int,ints(2)); shapes.append((v,z)); dbl(v); dbl(z)
        disc=[1.]; q=np.ones(1)
        for n in range(N):
            nn=int(ints(1)[0]); ptr=ints(shapes[n][1]+1); ix=ints(nn); data=dbl(nn); D=csr_matrix((data,ix,ptr),shape=(shapes[n][1],shapes[n+1][1])); q=D.T@q; disc.append(q.sum())
        plans=[]
        for n in range(2):
            layers=[]
            for i in range(int(ints(1)[0])):
                lx,ly,hx,hy,sx,sy,na,ng=map(int,ints(8)); active=ints(na); ks=[]
                for j in range(ng):
                    ni,nr,nn=map(int,ints(3)); dest=ints(ni); rows=ints(nr); ptr=ints(nr+1); col=ints(nn); val=dbl(nn); A=csr_matrix((val,col,ptr),shape=(nr,ni)); ker=read(sx*(sy//2+1),'<c16').reshape(sx,sy//2+1).conj(); ks.append((A,dest,rows,ker))
                layers.append(((lx,ly),(hx,hy),(sx,sy),active,ks))
            plans.append(layers)
        assert f.read(1)==b''
    return meta,N,nx,nv,h,x,p0,g0,inf,np.array(disc),plans

def forward(a,plans,nx,nv,workers):
    b=np.zeros((nv,nx,nx))
    for lo,hi,shape,active,ks in plans:
        rows=np.unique(np.concatenate([g[2] for g in ks])); f=rfft2(a[rows],s=shape,axes=(-2,-1),workers=workers); ff=f.reshape(len(rows),-1)
        out=np.zeros((len(active),*f.shape[1:]),complex)
        for A,ix,r,k in ks:
            mix=(A.T@ff[np.searchsorted(rows,r)]).reshape(len(ix),*f.shape[1:]); mix*=k; out[ix]+=mix
        z=irfft2(out,s=shape,axes=(-2,-1),workers=workers)[...,:nx+hi[0]-lo[0],:nx+hi[1]-lo[1]]
        b[active]+=fold(fold(z,nx,lo[0],-2),nx,lo[1],-1)
    return b

def main():
    p=argparse.ArgumentParser(); p.add_argument('model',type=Path); p.add_argument('--reference',type=Path,required=True); p.add_argument('--base',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--workers',type=int,default=2); args=p.parse_args()
    meta,N,nx,nv,h,x,p0,g0,inf,disc,plans=read_model(args.model); start=time.perf_counter(); phase=meta['phase']; steps=meta['steps']; assert meta['v0']==1 and steps==6
    base=pd.read_csv(args.base).query("date == '2026-10-01'").iloc[0]; AP=15000*.07*1.22; AG=15000*.085*1.22; tax=AP*base.excise_P-AG*base.excise_G
    assert abs(p0-base.net_P)<1e-12 and abs(g0-base.net_G)<1e-12
    ref=pd.read_csv(args.reference); a=np.zeros((1,nx,nx)); a[0,nx//2,nx//2]=1.; masserr=0.; minmass=0.; rows=[]; summary=[]
    for n in range(N+1):
        t=n*h; f=np.exp(inf*t)*(AP*p0*np.exp(x[:,None])-AG*g0*np.exp(x[None,:]))+tax
        masserr=max(masserr,abs(a.sum()-1)); minmass=min(minmass,float(a.min())); assert masserr<1e-7 and minmass>-1e-10
        rows.append(dict(t=t,signed=float(np.sum(a*f)),negative=float(np.sum(a*np.maximum(-f,0))),mass=float(a.sum()),minmass=float(a.min()),discount=float(disc[n])))
        if n in (10*steps,20*steps):
            df=pd.DataFrame(rows); df.to_csv(args.out.with_suffix('.flows.csv'),index=False)
            for name,D in [('flat3',np.exp(-.03*df.t)),('archive_2026_12_04',df.discount)]:
                r=ref.query('phase==@phase and steps==@steps and km==15000 and T==@t and curve==@name').iloc[0]
                for name2,refname,tol in [('signed','signed',.0002),('negative','switch',.01)]:
                    val=trapezoid(df[name2]*D,df.t); ex=r[refname]; ae=abs(val-ex); re=ae/abs(ex)
                    summary.append(dict(phase=phase,T=t,curve=name,payoff=name2,nx=nx,nv=nv,steps=steps,PV=val,reference=ex,abs_error=ae,rel_error=re,pass_gate=bool(re<=tol and (name2!='negative' or ae<=3)),mass_error=masserr,minmass=minmass,seconds=time.perf_counter()-start,sha256=meta['sha256']))
            pd.DataFrame(summary).to_csv(args.out,index=False); print(pd.DataFrame(summary).tail(4).to_string(index=False),flush=True)
        if n==N:break
        a=forward(a,plans[int(n>0)],nx,nv,args.workers)
        if n%10==0:print('step',n+1,'seconds',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
