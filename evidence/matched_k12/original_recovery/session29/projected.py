"""Sparse CIR endpoint projection and nonnegative moment-corrected integral."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import ncx2
from hybrid import integral_coeffs


def project(v,g,p,h,prune=0.):
    v=np.asarray(v); s=p.xi**2*(-np.expm1(-p.kappa*h))/(4*p.kappa); df=4*p.kappa/p.xi**2
    lam=v[:,None]*np.exp(-p.kappa*h)/s; x=g[None,:]/s
    def intervals(d):
        c=ncx2.cdf(x,d,lam); sf=1-c
        xx,ll=np.broadcast_arrays(x,lam); mask=c>.5
        sf[mask]=ncx2.sf(xx[mask],d,ll[mask])
        return np.where(c[:,:-1]>.5,sf[:,:-1]-sf[:,1:],c[:,1:]-c[:,:-1]),sf[:,-1]
    m,t=intervals(df); m2,t2=intervals(df+2); m4,t4=intervals(df+4)
    corr=max(0.,-m.min(),-m2.min(),-m4.min()); assert corr<1e-10
    m=np.maximum(m,0); m2=np.maximum(m2,0); m4=np.maximum(m4,0)
    first=s*(df*m2+lam*m4); loss=s*(df*t2+lam[:,0]*t4)-g[-1]*t
    r=(first-g[:-1]*m)/np.diff(g); l=m-r
    corr=max(corr,-r.min(),-l.min()); assert corr<1e-10
    r=np.clip(r,0,m); l=m-r
    U=np.zeros((len(v),len(g))); U[:,:-1]+=l; U[:,1:]+=r; U[:,-1]+=t
    removed=np.zeros(len(v)); varchange=np.zeros(len(v))
    if prune:
        for i,row in enumerate(U):
            mask=(row>0)&(row<prune); mass=row[mask].sum(); removed[i]=mass
            if mass==0: continue
            avg=row[mask]@g[mask]/mass; old2=row[mask]@(g[mask]**2); row[mask]=0
            j=np.clip(np.searchsorted(g,avg)-1,0,len(g)-2); w=np.clip((avg-g[j])/(g[j+1]-g[j]),0,1)
            row[j]+=mass*(1-w); row[j+1]+=mass*w
            varchange[i]=mass*((1-w)*g[j]**2+w*g[j+1]**2)-old2
    assert U.min()>=0 and np.max(abs(U.sum(1)-1))<2e-12
    q,ell,cv,c0=integral_coeffs(p.kappa,p.xi,h)
    m=U@g; var=np.sum(U*(g[None,:]-m[:,None])**2,axis=1); M=h+(v-1)*ell/p.kappa; C=v*cv+c0
    beta=np.divide(C,var,out=np.zeros_like(C),where=var>0); upper=np.divide(M,m,out=np.zeros_like(M),where=m>0)
    beta=np.minimum(beta,upper); alpha=M-beta*m
    assert alpha.min()>-1e-12 and beta.min()>=0
    I=np.maximum(alpha,0)[:,None]+beta[:,None]*g
    diagnostics=dict(tail=t,loss=loss,pruned=removed,prune_variance_change=varchange,mean_error=m-(q*v+ell),var_error=var-p.xi**2/p.kappa*(v*q*ell+.5*ell**2),I_mean_error=np.sum(U*I,axis=1)-M,I_cov_error=beta*var-C,I_cov_exact=C,roundoff=corr)
    return U,I,diagnostics


def group(U,I,igrid):
    i,j=np.nonzero(U); vals=I[i,j]; assert vals.max()<=igrid[-1]*(1+1e-12)
    k=np.clip(np.searchsorted(igrid,vals)-1,0,len(igrid)-2); w=np.clip((vals-igrid[k])/(igrid[k+1]-igrid[k]),0,1)
    groups=[]
    for z,iv in enumerate(igrid):
        a=(k==z)&(w<1); b=(k+1==z)&(w>0)
        ii=np.r_[i[a],i[b]]; jj=np.r_[j[a],j[b]]; pp=np.r_[U[i[a],j[a]]*(1-w[a]),U[i[b],j[b]]*w[b]]
        if len(pp):groups.append((iv,csr_matrix((pp,(ii,jj)),shape=U.shape)))
    return groups
