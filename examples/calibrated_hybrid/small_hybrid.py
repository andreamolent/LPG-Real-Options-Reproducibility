#!/usr/bin/env python3
"""Independent annual-grid hybrid reference; not the archived production implementation."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ.get('GPL_THREADS','2')
os.environ['OMP_NUM_THREADS']=os.environ.get('GPL_THREADS','2')
os.environ['MKL_NUM_THREADS']=os.environ.get('GPL_THREADS','2')
import argparse, hashlib, json, math, time, sys
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.stats import ncx2, poisson

ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'inputs.json').read_text())
CURVE=np.loadtxt(ROOT/'initial_curve.csv',delimiter=',',skiprows=1,dtype='<f8')
assert hashlib.sha256(CURVE.tobytes()).hexdigest()==P['curve_sha256']
a,b,c,rho,k,xi=(P[key] for key in ('a','b','c','rho','kappa','xi'))
kr,sig=P['kappa_r'],P['sigma_r']

def B(k,t): return -np.expm1(-k*t)/k

def projected(v,g,eta=0.):
    # Tilted CIR endpoint law from Supplement K, followed by stochastic projection.
    d=math.sqrt(k*k-2*xi*xi*eta); r=2*eta/(k+d)
    s=xi*xi*B(d,1)/4; df=4*k/(xi*xi); lam=v*np.exp(-d)/s; J=1+2*s*r
    Z=np.exp(r*(v+k)-df/2*np.log(J)-r*s*lam/J)
    s,lam=s/J,lam/J
    u=g/s; F=[ncx2.cdf(u,df+j,lam) for j in (0,2,4)]
    p=np.diff(F[0]); m=s*(df*np.diff(F[1])+lam*np.diff(F[2]))
    right=np.clip((m-g[:-1]*p)/np.diff(g),0,p)
    out=np.r_[p-right,0.]+np.r_[0.,right]; out[-1]+=ncx2.sf(u[-1],df,lam)
    return Z*out/out.sum()

def targets(v):
    def var(s):
        q=np.exp(-k*s); return xi*xi/k*(v*q*(1-q)+.5*(1-q)**2)
    M=1+(v-1)*B(k,1)
    S=M*M+2*quad(lambda s:B(k,1-s)*var(s),0,1)[0]
    C=quad(lambda s:np.exp(-k*(1-s))*var(s),0,1)[0]
    return M,S,C

def positive_affine(w,d,M,C):
    active=w>0
    for _ in range(len(w)):
        u=w[active]; x=d[active]; A=np.array([[u.sum(),u@x],[u@x,u@(x*x)]])
        if np.linalg.det(A)<=1e-26:return None
        coeff=np.linalg.solve(A,[M,C]); m=coeff[0]+coeff[1]*d
        new=active & (m>=0)
        if np.array_equal(new,active):return np.where(active,m,0.)
        active=new
    return None

def row(v,g):
    w=projected(v,g); M,S,C=targets(v); d=g-w@g
    # Minimum-norm feasible conditional mean. Report any mixed-moment shrinkage.
    def feasible(f):
        m=positive_affine(w,d,M,C*f)
        return m if m is not None and w@(m*m)<=S*(1+1e-12) else None
    f=1.; m=feasible(f)
    if m is None:
        lo,hi=0.,1.; m=np.full(len(g),M)
        for _ in range(50):
            md=(lo+hi)/2; mm=feasible(md)
            if mm is None:hi=md
            else:lo=md;m=mm
        f=lo
    # One-sided derivatives of the endpoint-tilted transform, as in Supplement K.
    js=np.arange(6,dtype=float); V=js[None,:]**np.arange(6)[:,None]
    e1=np.zeros(6); e1[1]=1; e2=np.zeros(6); e2[2]=2
    eps=.002/M; tilted=np.array([projected(v,g,-j*eps)-w for j in js])
    q1=-(np.linalg.solve(V,e1)@tilted)/eps
    q2=(np.linalg.solve(V,e2)@tilted)/(eps*eps)
    reliable=(w>1e-12)&(q1>0)&(q2*w>=q1*q1)
    prelim=m.copy(); second=prelim**2
    prelim[reliable]=q1[reliable]/w[reliable];second[reliable]=q2[reliable]/w[reliable]
    # Preserve the bridge shape as far as the two linear constraints, positivity,
    # and the second-moment budget allow.
    delta=prelim-m; delta-=w@delta; d2=w@(d*d)
    if d2>0:delta-=d*(w@(d*delta))/d2
    neg=(delta<0)&(w>0)
    cap=min(1.,float(np.min(-m[neg]/delta[neg])) if np.any(neg) else 1.)
    cap=max(0.,cap)
    if w@((m+cap*delta)**2)>S:
        lo,hi=0.,cap
        for _ in range(50):
            md=(lo+hi)/2
            if w@((m+md*delta)**2)<=S:lo=md
            else:hi=md
        cap=lo
    m=np.maximum(0,m+cap*delta); m[w==0]=0
    R=max(0.,S-w@(m*m)); rel=np.zeros_like(w)
    good=(prelim>0);rel[good]=np.maximum(second[good]/prelim[good]**2-1,0)
    den=w@(m*m*rel)
    rr=R*rel/den if den>1e-20 else np.full(len(g),R/(w@(m*m)))
    # Bridge-shaped two-point residual rule with nonnegative conditional support.
    points=[]
    for j in np.flatnonzero(w):
        rj=rr[j]
        if rj<=1e-16 or m[j]==0:points.append((j,m[j],w[j]));continue
        al=min(.5,math.sqrt(rj));be=rj/al
        points.extend([(j,m[j]*(1-al),w[j]*be/(al+be)),(j,m[j]*(1+be),w[j]*al/(al+be))])
    return w,m,points,(M,S,C,f)

def group(g,ki):
    rows=[row(float(v),g) for v in np.r_[1.,g]]
    imax=max(i for _,_,pts,_ in rows for _,i,w in pts if w>0)
    nodes=imax*(np.arange(ki+1)/ki)**2
    A=np.zeros((len(nodes),len(rows),len(g))); diagnostics=[]
    def distribute(pts):
        a=np.zeros((len(nodes),len(g)))
        for j,i,w in pts:
            if w==0:continue
            l=min(len(nodes)-2,max(0,int(np.searchsorted(nodes,i,side='right')-1)))
            f=np.clip((i-nodes[l])/(nodes[l+1]-nodes[l]),0,1)
            a[l,j]+=w*(1-f);a[l+1,j]+=w*f
        return a
    for n,(w,m,pts,(M,S,C,f)) in enumerate(rows):
        lo=distribute([(j,m[j],w[j]) for j in range(len(w))]);hi=distribute(pts)
        qlo=(nodes**2)@lo.sum(1);qhi=(nodes**2)@hi.sum(1)
        lam=np.clip((S-qlo)/(qhi-qlo),0,1) if qhi>qlo else 0.
        A[:,n,:]=(1-lam)*lo+lam*hi
        m1=nodes@A[:,n,:];m2=(nodes**2)@A[:,n,:].sum(1)
        diagnostics.append(dict(mean_error=float(abs(m1.sum()-M)/M),second_error=float(abs(m2-S)/S),cov_error=float(abs(m1@(g-w@g)-C)),cov_fraction=f,mass_error=float(np.max(abs(A[:,n,:].sum(0)-w)))))
    return nodes,A,diagnostics

def price_matrix(I,nx,dx):
    xx=a*a*I+b*b; yy=c*c*I; xy=rho*a*c*I
    d=abs(xy)/dx**2; rates=[]; moves=[]
    for cc,uv,axis in [(xx,xx/dx**2-d,(1,0)),(yy,yy/dx**2-d,(0,1))]:
        assert uv>=-1e-12; uv=max(0,uv)
        res=cc/2-2*(uv+d)*np.sinh(dx/2)**2;delta=res/np.sinh(dx)
        if abs(delta)<=uv: rp,rm=(uv+delta)/2,(uv-delta)/2
        else:
            rp=rm=uv/2
            if res>0:rp+=res/np.expm1(dx)
            else:rm+=res/np.expm1(-dx)
        rates.extend([rp,rm]);moves.extend([axis,tuple(-u for u in axis)])
    sign=1 if xy>=0 else -1;rates.extend([d/2,d/2]);moves.extend([(1,sign),(-1,-sign)])
    tot=sum(rates)
    H=max(2,int(poisson.isf(1e-14,tot))+1) if tot>0 else 2
    n=2*H+1; theta=2*np.pi*np.fft.fftfreq(n)
    exponent=np.zeros((n,n),dtype=complex)
    for rate,(i,j) in zip(rates,moves):exponent+=rate*np.expm1(-1j*(i*theta[:,None]+j*theta[None,:]))
    raw=np.fft.fftshift(np.fft.ifft2(np.exp(exponent)).real); neg=max(0.,-float(raw.min()))
    kernel=np.maximum(raw,0);kernel/=kernel.sum()
    u=np.arange(-H,H+1);Q=np.zeros((nx*nx,nx*nx))
    # Verify both exponential first moments before boundary clipping.
    moment_err=max(abs((np.exp(dx*u)[:,None]*kernel).sum()/np.exp(xx/2)-1),abs((np.exp(dx*u)[None,:]*kernel).sum()/np.exp(yy/2)-1))
    for i in range(nx):
        for j in range(nx):
            ix=np.clip(i+u,0,nx-1);iy=np.clip(j+u,0,nx-1)
            dest=nx*ix[:,None]+iy[None,:]
            Q[i*nx+j]=np.bincount(dest.ravel(),weights=kernel.ravel(),minlength=nx*nx)
    return Q,neg,float(moment_err)

def energy(nx,dx,kv,ki):
    g=48*(np.arange(kv+1)/kv)**4; nodes,A,diag=group(g,ki)
    E=np.zeros(((kv+2)*nx*nx,(kv+1)*nx*nx)); err=merr=0.
    for n,I in enumerate(nodes):
        if not A[n].any():continue
        Q,neg,moment=price_matrix(I,nx,dx);err=max(err,neg);merr=max(merr,moment)
        E+=np.kron(A[n],Q)
    mass=float(np.max(abs(E.sum(1)-1)));assert mass<1e-10 and E.min()>=0
    return E[:nx*nx],E[nx*nx:],dict(row_mass_error=mass,negative_fft_roundoff=err,fft_exponential_moment_error=merr,mean_error=max(r['mean_error'] for r in diag),second_error=max(r['second_error'] for r in diag),cov_error=max(r['cov_error'] for r in diag),min_cov_fraction=min(r['cov_fraction'] for r in diag),endpoint_mass_error=max(r['mass_error'] for r in diag),rows=diag)

def rate(N):
    step=sig;J=int(np.ceil(6*sig/np.sqrt(2*kr)/step));z=step*np.arange(-J,J+1);m=np.exp(-kr)*z
    var=sig*sig*B(2*kr,1);U=np.zeros((len(z),len(z)))
    for i,mu in enumerate(m):
        l=max(0,int(np.searchsorted(z,mu,side='right')-1));u=min(len(z)-1,l+1)
        def v(l,u):return max(0,(mu-z[l])*(z[u]-mu))
        def add(l,u,w):
            if l==u:U[i,l]+=w;return
            f=np.clip((mu-z[l])/(z[u]-z[l]),0,1);U[i,l]+=w*(1-f);U[i,u]+=w*f
        v0=v(l,u);assert v0<=var+1e-14
        L,H=l,u
        while v(L,H)<var:
            opt=[]
            if L>0:opt.append((L-1,H))
            if H<len(z)-1:opt.append((L,H+1))
            ok=[p for p in opt if v(*p)>=var]
            L,H=min(ok,key=lambda p:p[1]-p[0]) if ok else max(opt,key=lambda p:v(*p))
        w=(var-v0)/(v(L,H)-v0) if v(L,H)>v0 else 0.
        add(l,u,1-w);add(L,H,w)
    cov=sig**2*quad(lambda s:np.exp(-kr*s)*B(kr,s),0,1)[0];varI=sig**2*quad(lambda s:B(kr,s)**2,0,1)[0]
    beta=cov/var;raw=U*np.exp(-B(kr,1)*z[:,None]-beta*(z[None,:]-m[:,None])+.5*(varI-cov*beta))
    target=np.exp(PchipInterpolator(np.r_[0.,CURVE[:,0]],np.r_[0.,-CURVE[:,0]*CURVE[:,1]])(np.arange(N+1)))
    w=np.zeros(len(z));w[J]=1.;D=[];err=0.
    for t in range(N):
        W=raw*(target[t+1]/(w@raw).sum());D.append(W);w=w@W;err=max(err,abs(w.sum()-target[t+1]))
    info=dict(curve_error=float(err),mean_error=float(np.max(abs(U@z-m))),variance_error=float(np.max(abs(U@(z*z)-m*m-var))),mass_error=float(np.max(abs(U.sum(1)-1))),rate_nodes=len(z))
    assert max(info[k] for k in ('curve_error','mean_error','variance_error','mass_error'))<1e-10
    return D,J,info

def solve(T,E0,E,nx,dx,cost,keep=False):
    life=P['life'];D,iz,rd=rate(T);nz=D[0].shape[0]; nprice=nx*nx; nv=E.shape[0]//nprice
    x=dx*(np.arange(nx)-nx//2); inf=np.exp(P['inflation']*np.arange(T+1)); km=P['km']
    grossP=P['vat_factor']*(inf[:,None,None]*P['p0']*np.exp(x[None,:,None])+P['excise_petrol'])
    grossG=P['vat_factor']*(inf[:,None,None]*P['g0']*np.exp(x[None,None,:])+P['excise_lpg'])
    flows=np.maximum((1-P['petrol_share'])*km/100*(P['cp']*grossP-P['cg']*grossG),0)-inf[:,None,None]*(P['maintenance_fixed']+P['maintenance_per_km']*km)
    def mat(n):return E0 if n==0 else E
    def back(n,f):return (mat(n)@f)@D[n].T
    def fwd(n,f):return (mat(n).T@f)@D[n]
    def reward(n):return np.broadcast_to(np.tile(flows[n].ravel(),1 if n==0 else nv)[:,None],(mat(n).shape[0],nz))
    zeros=np.zeros((E.shape[0],nz));F=A=zeros;J={}; saved={};r=(nx//2)*nx+nx//2,iz
    max_expiry_loss_violation=0.
    for n in range(T-1,-1,-1):
        R=.5*(reward(n)+back(n,np.broadcast_to(np.tile(flows[n+1].ravel(),nv)[:,None],zeros.shape)))
        ca=R+back(n,A);A=np.maximum(ca,0)
        new={};pol={}
        for u,j in J.items():
            if u>n+life:continue
            cj=R+back(n,j);new[u]=np.maximum(cj,0);pol[u]=cj>0
        fresh=new[n+life] if n+life<T else A
        wait=back(n,F);I=fresh-P['installation']*inf[n];buy=I>wait;F=np.maximum(I,wait)
        if n>=life:
            if cost is None: new[n]=np.zeros_like(A);renew=np.zeros_like(A,dtype=bool)
            else:
                val=fresh-cost*inf[n];new[n]=np.maximum(val,0);renew=val>0
        else:renew=None
        if keep:saved[n]=(R,buy,ca>0,pol,renew)
        for j in new.values():max_expiry_loss_violation=max(max_expiry_loss_violation,float(np.max(j-A)))
        J=new
        if n==0:value,immediate,wait0=float(F[r]),float(I[r]),float(wait[r])
    assert max_expiry_loss_violation<1e-7
    out=dict(T=T,renewal_cost=cost,value=value,immediate=immediate,wait=wait0,gap=immediate-wait0,decision='install' if immediate>wait0 else 'wait',max_expiry_dominance_violation=max_expiry_loss_violation,rate=rd)
    if not keep:return out
    # Forward policy replay via transpose, independently accounting for rewards/costs.
    w=np.zeros_like(F);w[r]=1.;active={};pv=0.;entry_pv=renew_pv=0.
    for n in range(T):
        R,buy,cont,pol,renew=saved[n]
        mass=w*buy;w=w-mass;entry_pv+=mass.sum()*P['installation']*inf[n]
        u=min(n+life,T);active[u]=active.get(u,0)+mass
        if n in active:
            mass=active.pop(n)*renew
            renew_pv+=mass.sum()*cost*inf[n] if cost is not None else 0.
            active[min(n+life,T)]=active.get(min(n+life,T),0)+mass
        for u in list(active):active[u]*=cont if u>=T else pol[u]
        for u,mass in active.items():pv+=float(np.sum(mass*R))
        w=fwd(n,w);active={u:fwd(n,mass) for u,mass in active.items()}
    forward=float(pv-entry_pv-renew_pv);err=abs(forward-value);assert err<1e-7,(forward,value)
    out.update(forward=forward,forward_error=err,entry_cost_pv=float(entry_pv),renewal_cost_pv=float(renew_pv),operating_pv=float(pv))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=ROOT/'result.json');ap.add_argument('--nx',type=int,default=11);ap.add_argument('--kv',type=int,default=12);ap.add_argument('--ki',type=int,default=48);args=ap.parse_args()
    assert args.nx%2==1 and args.nx>=3 and args.kv>=2 and args.ki>=2
    start=time.perf_counter();dx=7.2/(args.nx-1)
    E0,E,diag=energy(args.nx,dx,args.kv,args.ki)
    print('Energy diagnostics:',{k:v for k,v in diag.items() if k!='rows'},flush=True)
    results=[]
    for T in (10,20):
        for cost in (700.,None,0.):
            v=solve(T,E0,E,args.nx,dx,cost,keep=cost==700.);results.append(v)
            print(T,cost,{k:round(v[k],8) for k in ('value','immediate','wait','gap')},flush=True)
        a0,b0,c0=results[-3:];assert b0['value']<=a0['value']+1e-8 and a0['value']<=c0['value']+1e-8
        if T==10:assert max(abs(a0['value']-b0['value']),abs(a0['value']-c0['value']))<1e-8
    out=dict(implementation='independent annual-grid hybrid with bridge-shaped three-moment cubature; not archived production code',grid=dict(nx=args.nx,kv=args.kv,ki=args.ki,q=1,dx=dx),curve_sha256=P['curve_sha256'],energy=diag,cases=results,seconds=time.perf_counter()-start,python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__)
    args.out.write_text(json.dumps(out,indent=2)+'\n');print('PASS: forward replay, curve fit, positivity, nested renewal choices; seconds',out['seconds'],flush=True)
if __name__=='__main__':main()
