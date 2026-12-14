"""Matched grid screen, Gaussian-rank coupling for CIR transition and Brownian increment.
CIR marginal transitions exact from representative nodes; Brownian rank coupling and
piecewise linear V bridge approximate, not exact joint continuous-time likelihood.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'session25'))
from floor import observations, h,T, gamma,ncx2,np,pd,minimize,expit,forward,spec
from scipy.special import ndtri,ndtr
from numpy.polynomial.legendre import leggauss
Q,W=leggauss(8); Q=(Q+1)/2; W=W/2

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

def run(phase,K,mode,wide):
 dates,week,Y=observations(phase,True);rows=[];pred=[]
 windows=[(2023,2027),(2023,2026)] if mode=='recent' else [(2015,2022),(2020,2023)]
 old=pd.read_csv(ROOT/'session25'/f'floor_{phase}_{12 if mode=="recent" else 10}_{mode}.csv')
 mods=['SV','P','PL','IL','AllL','Full']; extra={'SV':0,'P':0,'PL':2,'IL':1,'AllL':3,'Full':5}
 for st,en in windows:
  ix=(dates>=str(st))&(dates<str(en));raw=Y[ix];scale=np.sqrt(np.mean(raw**2,axis=0));y=raw/scale;gaps=np.r_[0,np.diff(week[ix])].astype(np.int64);n=len(y);fits={}
  for model in mods:
   m='SV' if model=='SV' else 'P'; q=old[(old.start==st)&(old.end==en)&(old.model==m)];x=np.fromstring(q.iloc[0].params,sep=';');bd=spec('SV')[-1];
   if wide:bd[4]=(np.log(.08),np.log(60));bd[3]=(np.log(.15),np.log(100))
   if model!='SV':bd += [(-7,7)];x=fits.get('P',x)
   x=np.r_[x,np.zeros(extra[model])];bd += [(-1.7,1.7)]*extra[model]
   if model=='AllL':x[6:8]=fits['PL'][6:8];x[8]=fits['IL'][6]
   if model=='Full':x[8:]=fits['AllL'][6:]
   def loss(p):return evaluate(p,model,K,y,gaps).sum()
   starts=[x]
   if model in ['P','Full'] and K<=12:
    rng=np.random.default_rng(42+phase);starts.append(np.clip(x+rng.normal(0,.35,len(x)),np.array(bd)[:,0]+.001,np.array(bd)[:,1]-.001))
   oo=[minimize(loss,s,bounds=bd,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-8,'gtol':3e-4}) for s in starts];o=min(oo,key=lambda r:r.fun);p=o.x;fits[model]=p
   a,b,c,k,shape,R=unpack(p,model);ll=o.fun+n*np.log(scale).sum();row=dict(phase=phase,K=K,wide=wide,start=st,end=en,model=model,n=n,npar=len(p),nll=ll,bic=2*ll+len(p)*np.log(n),success=o.success,iterations=o.nit,bound=any(min(abs(t-l),abs(t-u))<1e-3 for t,(l,u) in zip(p,bd)),shape=shape,kappa=k,rXY=R[0,1],rXI=R[0,2],rYI=R[1,2],rXB=R[0,3],rYB=R[1,3],rIB=R[2,3],min_eig=np.linalg.eigvalsh(R).min(),params=';'.join(map(str,p)),scale_P=scale[0],scale_G=scale[1]);rows.append(row);print(row,flush=True)
   if mode=='pred':
    it=dates>=str(st);z=evaluate(p,model,K,Y[it]/scale,np.r_[0,np.diff(week[it])].astype(np.int64))+np.log(scale).sum()
    for dt,s in zip(dates[it][n:],z[n:]):pred.append(dict(phase=phase,K=K,wide=wide,start=st,end=en,model=model,date=str(dt.date()),nll=s))
   tag=f'{phase}_{K}_{mode}_{int(wide)}';pd.DataFrame(rows).to_csv(OUT/f'fits_{tag}.csv',index=False);pd.DataFrame(pred).to_csv(OUT/f'pred_{tag}.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],bool(int(sys.argv[4])))
