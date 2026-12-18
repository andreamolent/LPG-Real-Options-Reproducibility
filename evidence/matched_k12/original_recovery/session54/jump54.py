"""Independent, centred compound-Poisson log LPG jumps; scenario, not re-fit.
The jump stencil is convolved with the diffusion increment before clipping.
Normal mixture integrals preserve E exp(jump) to truncation/FP error.
"""
import numpy as np
from scipy.special import ndtr
from scipy.stats import poisson
from hybrid39 import Energy37

def jump_weights(lam,sigma,h,dy,tol=1e-14):
 if lam==0 or sigma==0:return np.ones(1),0,dict(tail=0.,exp_rel=0.,log_mean=0.,log_second=0.,variance_ratio=1.)
 nu=lam*h;nmax=int(poisson.isf(tol,nu));assert nmax>=1
 jmax=int(np.ceil(11*sigma*np.sqrt(nmax)/dy))+1;j=np.arange(-jmax,jmax+1);w=np.zeros(len(j));w[jmax]=np.exp(-nu)
 lo=j[:-1]*dy;hi=lo+dy
 def prob(a,b):return np.where(a>0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a))
 for n in range(1,nmax+1):
  var=n*sigma*sigma;s=np.sqrt(var);a=prob(lo/s,hi/s);b=np.exp(.5*var-lo)*prob((lo-var)/s,(hi-var)/s);right=(b-a)/np.expm1(dy);left=a-right
  assert min(left.min(),right.min())>-1e-13
  p=poisson.pmf(n,nu);w[:-1]+=p*np.maximum(left,0);w[1:]+=p*np.maximum(right,0)
 mass=w.sum();assert abs(mass-1)<1e-12;w/=mass;ex=float(w@np.exp(j*dy));target=np.exp(nu*np.expm1(.5*sigma*sigma));mean=float(w@(j*dy));second=float(w@((j*dy)**2));assert abs(ex/target-1)<1e-10
 return w,-jmax,dict(tail=float(poisson.sf(nmax,nu)),mass_loss=1-mass,exp_rel=ex/target-1,log_mean=mean,log_second=second,variance_ratio=(second-mean*mean)/(nu*sigma*sigma))

def symmetric_weights(lam,sigma,h,dy,tol=1e-14):
 """Squared-magnitude rounding then rescale nonzero mass to fit exponential mean.
 Symmetric, preserves zero log mean; second log moment is slightly reduced.
 """
 if lam==0 or sigma==0:return jump_weights(lam,sigma,h,dy,tol)
 nu=lam*h;nmax=int(poisson.isf(tol,nu));jmax=int(np.ceil(11*sigma*np.sqrt(nmax)/dy))+1;j=np.arange(jmax+1);lo=j[:-1]*dy;hi=lo+dy;mag=np.zeros(jmax+1);mag[0]=np.exp(-nu)
 for n in range(1,nmax+1):
  var=n*sigma*sigma;s=np.sqrt(var);a=lo/s;b=hi/s;pa=np.exp(-a*a/2)/np.sqrt(2*np.pi);pb=np.exp(-b*b/2)/np.sqrt(2*np.pi);m=2*(ndtr(-a)-ndtr(-b));m2=var*(m+2*(a*pa-b*pb));right=(m2-lo*lo*m)/(hi*hi-lo*lo);left=m-right
  assert min(right.min(),left.min())>-1e-13
  p=poisson.pmf(n,nu);mag[:-1]+=p*np.maximum(left,0);mag[1:]+=p*np.maximum(right,0)
 mass=mag.sum();assert abs(mass-1)<1e-12;mag/=mass
 exact_excess=np.expm1(nu*np.expm1(.5*sigma*sigma));excess=mag@(2*np.sinh(j*dy/2)**2);scale=exact_excess/excess
 assert 0<scale<=1+1e-9,scale
 mag[1:]*=scale;mag[0]=1-mag[1:].sum();w=np.r_[mag[:0:-1]/2,mag[0],mag[1:]/2];idx=np.arange(-jmax,jmax+1);assert min(w)>=0 and abs(w.sum()-1)<1e-12
 exp_rel=float(w@np.exp(idx*dy)/np.exp(nu*np.expm1(.5*sigma*sigma))-1);second=float(mag@((j*dy)**2));assert abs(exp_rel)<1e-10
 return w,-jmax,dict(tail=float(poisson.sf(nmax,nu)),mass_loss=1-mass,exp_rel=exp_rel,log_mean=float(w@(idx*dy)),log_second=second,variance_ratio=second/(nu*sigma*sigma),scale=float(scale))

class JumpEnergy(Energy37):
 def __init__(self,*args,jump_lam=0.,jump_sd=.096,jump_rule="level",**kwargs):
  super().__init__(*args,**kwargs);self.jump_lam=jump_lam;self.jump_sd=jump_sd;self.jump_rule=jump_rule
 def prepare(self,dx,dy,order,*args,**kwargs):
  super().prepare(dx,dy,order,*args,**kwargs);w,jlo,self.jump_diag=(symmetric_weights if self.jump_rule=="symmetric" else jump_weights)(self.jump_lam,self.jump_sd,self.h,dy)
  if len(w)==1:return
  new=[];cache={}
  for layers in self.layers:
   layer=[]
   for A,ix,k,lo,hi in layers:
    if id(k) not in cache:
     v=np.apply_along_axis(lambda row:np.convolve(row,w),1,k);l=lo+np.array([0,jlo]);u=l+np.array(v.shape)-1;assert abs(v.sum()-1)<1e-12 and v.min()>=0;cache[id(k)]=(v,l,u)
    layer.append((A,ix,*cache[id(k)]))
   new.append(layer)
  self.layers=new
