import sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ncx2
from hybrid import *
sys.path.append(str(ROOT/'session27'))
from benchmarks import transform,mgf
OUT=Path(__file__).parent
P=pd.read_csv(ROOT/'session26/params_recent.csv')
M=[(0,0,0,0),(1,0,0,0),(0,1,0,0),(1,-1,0,2),(1,1,-.3,-2),(2,0,0,1),(0,0,-1.,0),(0,0,0.,20)]
def param(r):return Params(r.a,r.b,r.c,r.rho,r.kappa,r.xi)
def oracle(p,t,v,u,w,z):
    q=.5*(u*u*p.a*p.a+2*u*w*p.rho*p.a*p.c+w*w*p.c*p.c)
    return np.exp((u*p.mux+w*p.muy+.5*u*u*p.b*p.b)*t)*transform(t,q,p.kappa,p.xi,v,z)
def save(name,rows):pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)

def main():
    rows=[]; diag=[]; ident=[]; tic=time.perf_counter()
    for r in P.itertuples():
        p=param(r)
        for N,K,L,prune in [(12,64,24,1e-10),(24,128,48,1e-10),(48,256,96,1e-10),(48,128,48,1e-10),(24,128,48,0),(24,128,48,1e-6)]:
            rate=RateTree(N,1/N); C=rate_cov(1,rate.k,rate.sigma)
            for v in [0.,1e-5,1.]:
                E=ProjectedEnergy(p,N,1/N,v,K,48,L,prune); a=np.ones(1); loss=tail=removed=ce=me=ve=0.
                for n in range(N):
                    U,I,d=[E.root,E.regular][int(n>0)]; loss+=a@d['loss']; tail+=a@d['tail']; removed+=a@d['pruned']; ce+=a@abs(d['I_cov_error']); me+=a@abs(d['I_mean_error']); ve+=a@abs(d['var_error']); a=a@U
                sc=p.xi**2*(-np.expm1(-p.kappa))/(4*p.kappa); F=ncx2.cdf(E.g/sc,4*p.kappa/p.xi**2,v*np.exp(-p.kappa)/sc); cum=np.cumsum(a)
                diag.append(dict(phase=r.phase,N=N,K=K,L=L,prune=prune,v0=v,KS=max(abs(cum-F).max(),abs(cum-a-F).max()),zero=a[0],mass=a.sum(),mean=a@E.g,mean_exact=1+(v-1)*np.exp(-p.kappa),tail_events=tail,mean_loss=loss,pruned_events=removed,weighted_I_cov_error=ce,weighted_I_mean_error=me,weighted_V_var_error=ve,nnz=E.regular[0].size-np.count_nonzero(E.regular[0]==0),dense=E.regular[0].size,groups=len(E.groups[1])))
                for u,w,z,eta in M:
                    ex=oracle(p,1,v,u,w,z)*np.exp(-.03+.5*eta*eta*C[0,0]-eta*C[0,1]); val=E.transforms(u,w,z)*rate.terminal(eta); un=E.transforms(u,w,z,False)*rate.terminal(eta)
                    rows.append(dict(phase=r.phase,N=N,K=K,L=L,prune=prune,v0=v,u=u,w=w,z=z,eta=eta,exact=ex,grouped=val,ungrouped=un,rel=val/ex-1,grouping_rel=val/un-1))
                if N==12 and v==0:
                    E.prepare(.075,.075,5); rng=np.random.default_rng(29); a=rng.random((1,21,19)); b=rng.random((K+1,21,19)); f=E.forward(0,a); q=E.backward(0,b)
                    brute=np.zeros_like(f)
                    for I,A in E.groups[0]:
                        d,w=stencil(p,I,E.h,.075,.075,5)
                        for i,j in zip(*A.nonzero()):push(a[i],brute[j],d,w*A[i,j])
                    H=Hybrid(E,rate); rr=rng.random((K+1,len(rate.H[1]),21,19)); val=H.apply(0,rr); fwd=np.einsum('vxy,j,vjxy->',f,rate.D[0][0],rr); target=rate.prices[1]
                    ident.append(dict(phase=r.phase,adjoint=abs(np.sum(f*b)-np.sum(a*q)),direct_fft=np.max(abs(f-brute)),mass=abs(f.sum()-a.sum()),min=f.min(),unit=np.max(abs(E.backward(0,np.ones_like(b))-1)),full4D=abs(np.sum(a[0]*val[0,0])-fwd),discount=np.max(abs(H.apply(0,np.ones_like(rr))-target))))
            print('scalar',r.phase,N,K,L,prune,'elapsed',time.perf_counter()-tic,flush=True);save('transforms',rows);save('cir_diagnostics',diag);save('identities',ident)
if __name__=='__main__':main()
