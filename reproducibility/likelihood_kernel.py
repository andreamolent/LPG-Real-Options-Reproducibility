"""Source-preserving likelihood kernel: functions copied verbatim from session24/leverage.py and session26/full_corr.py.
Only imports/global definitions adapted to avoid historical exploratory pipeline side effects.
Original files are retained in reference/source. No re-optimization.
"""
import numpy as np
from scipy.stats import gamma,ncx2
from scipy.special import expit,ndtri,ndtr
from numpy.polynomial.legendre import leggauss
from numba import njit
h=7/365.25; T=2*h
Q,W=leggauss(8); Q=(Q+1)/2; W=W/2
@njit(cache=True)
def forward(y,gaps,trans,kernel,mean,iv,norm):
 k=len(trans[0]); p=np.ones(k)/k; scores=np.empty(len(y))
 for t in range(len(y)):
  if t>0 and gaps[t]>1: p=p@trans[gaps[t]-1]
  post=np.zeros(k)
  for i in range(k):
   for j in range(k):
    for l in range(k):
     x=y[t,0]-mean[i,j,l,0]; z=y[t,1]-mean[i,j,l,1]; a,b,c=iv[i,j,l]
     post[l]+=p[i]*kernel[i,j,l]*norm[i,j,l]*np.exp(-.5*(a*x*x+b*x*z+c*z*z))
  ll=max(post.sum(),1e-300);p=post/ll;scores[t]=-np.log(ll)
 return scores


def unpack(p,model):
 sx,sy=np.exp(p[:2]); r=np.tanh(p[2]); k,shape=np.exp(p[3:5]); z=expit(p[5]) if model!='SV' else 1.
 a,b,c=sx*np.sqrt(z),sx*np.sqrt(1-z),sy
 # Brownian rows WX,WY,WI,B in common independent basis. Sequential partial correlations.
 L=np.eye(4); L[1,:2]=[r,np.sqrt(1-r*r)]
 if model=='Full':
  x,y=np.tanh(p[6:8]);L[2,:3]=[x,np.sqrt(1-x*x)*y,np.sqrt((1-x*x)*(1-y*y))];u,v,w=np.tanh(p[8:11])
 elif model=='AllL':u,v,w=np.tanh(p[6:9])
 elif model=='PL':u,v=np.tanh(p[6:8]);w=0.
 elif model=='IL':u=v=0.;w=np.tanh(p[6])
 else:u=v=w=0.
 L[3]=[u,np.sqrt(1-u*u)*v,np.sqrt((1-u*u)*(1-v*v))*w,np.sqrt((1-u*u)*(1-v*v)*(1-w*w))]
 return a,b,c,k,shape,L@L.T


def evaluate(p,model,K,y,gaps):
 a,b,c,k,shape,R=unpack(p,model); e=gamma.ppf(np.linspace(0,1,K+1),shape,scale=1/shape);v=gamma.ppf((np.arange(K)+.5)/K,shape,scale=1/shape)
 def cdf(dt):
  u=np.exp(-k*dt);fac=(1-u)/(2*shape);F=ncx2.cdf(e[None,:]/fac,2*shape,v[:,None]*u/fac);F[:,0]=0.;F[:,-1]=1.;return F
 def tr(dt):
  P=np.diff(cdf(dt),axis=1);return P/P.sum(axis=1,keepdims=True)
 F=cdf(h); H=np.diff(F,axis=1); H/=H.sum(axis=1,keepdims=True); trans=np.array([np.eye(K)]+[tr(T*g) for g in range(1,int(max(gaps))+1)]);kernel=H[:,:,None]*H[None,:,:]
 # truncated normal first and second moments for rank interval; negligible cells clipped
 z=ndtri(np.clip(F,1e-15,1-1e-15)); pdf=np.exp(-.5*z*z)/np.sqrt(2*np.pi);pdf[:,0]=pdf[:,-1]=0.;zp=z*pdf
 pr=np.maximum(H,1e-15); mz=np.clip((pdf[:,:-1]-pdf[:,1:])/pr,-8,8); vz=np.clip(1+(zp[:,:-1]-zp[:,1:])/pr-mz*mz,0,1)
 # piecewise linear V paths and triangular weight w.  A0 is integral w^2 over pair.
 vv=(1-Q)*v[:,None,None]+Q*v[None,:,None]; root=np.sqrt(vv); A0=T/3
 def half(weight):
  A=h*np.sum(W*weight**2*vv,axis=-1); C=h*np.sum(W*weight**2*root,axis=-1); U=h*np.sum(W*weight**2)
  H1=np.sqrt(h)*np.sum(W*weight*root,axis=-1); H0=np.sqrt(h)*np.sum(W*weight)
  cov=np.stack([a*a*A+b*b*U+2*a*b*R[0,2]*C, a*c*R[0,1]*A+b*c*R[1,2]*C,c*c*A],axis=-1)
  L=np.stack([a*R[0,3]*H1+b*R[2,3]*H0,c*R[1,3]*H1],axis=-1)
  cov-= (1-vz)[...,None]*np.stack([L[...,0]**2,L[...,0]*L[...,1],L[...,1]**2],axis=-1)
  return mz[...,None]*L,cov
 m1,c1=half(Q);m2,c2=half(1-Q);mean=(m1[:,:,None,:]+m2[None,:,:,:])/np.sqrt(A0);cov=(c1[:,:,None,:]+c2[None,:,:,:])/A0
 aa,bb,cc=np.moveaxis(cov,-1,0);det=aa*cc-bb*bb
 if not np.all(np.isfinite(det)) or np.any(det<=0):return np.full(len(y),1e9)
 iv=np.stack([cc/det,-2*bb/det,aa/det],axis=-1);norm=1/(2*np.pi*np.sqrt(det))
 return forward(y,gaps,trans,kernel,mean,iv,norm)

