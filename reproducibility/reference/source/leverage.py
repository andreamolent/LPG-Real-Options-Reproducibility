"""Exploratory paired log-average likelihood with path-coupled CIR leverage.
Two linear half-week segments (each one week), conditional bridge Gaussian approximation.
Not exact likelihood; see report. Same law for nested models.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'session22'))
from bates_screen import observations,h,T, gamma,ncx2,np,pd,minimize,njit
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

def evaluate(p,K,y,gaps):
 a,b=np.exp(p[:2]);rho=np.tanh(p[2]);kap,shape=np.exp(p[3:5]);xi=np.sqrt(2*kap/shape)
 l1=np.tanh(p[5]) if len(p)>5 else 0.; l2=rho*l1+np.sqrt((1-rho*rho)*(1-l1*l1))*(np.tanh(p[6]) if len(p)>6 else 0.)
 if len(p)==6: l1=l2=np.tanh(p[5])*np.sqrt((1+rho)/2)
 e=gamma.ppf(np.linspace(0,1,K+1),shape,scale=1/shape);v=gamma.ppf((np.arange(K)+.5)/K,shape,scale=1/shape)
 def tr(dt):
  u=np.exp(-kap*dt);fac=(1-u)/(2*shape);A=np.diff(ncx2.cdf(e[None,:]/fac,2*shape,v[:,None]*u/fac),axis=1);return A/A.sum(axis=1,keepdims=True)
 H=tr(h); trans=np.array([np.eye(K)]+[tr(T*g) for g in range(1,int(max(gaps))+1)]);kernel=H[:,:,None]*H[None,:,:]
 s,m,f=v[:,None,None],v[None,:,None],v[None,None,:];A=h*(s+6*m+f)/12; C=h*(s+2*m+f)/24 # bridge residual integral, constant V exact
 D=h*(s+4*m+f)/6; L=((f-s)/2-kap*(h-D))/xi; A0=T/3
 ell=np.array([a*l1,b*l2]); mean=L[:,:,:,None]*ell/np.sqrt(A0)
 base=np.array([a*a,rho*a*b,b*b]); lev=np.array([ell[0]**2,ell.prod(),ell[1]**2]); cov=(A[:,:,:,None]*base-(A-C)[:,:,:,None]*lev)/A0
 aa,bb,cc=np.moveaxis(cov,-1,0);det=aa*cc-bb*bb;iv=np.stack([cc/det,-2*bb/det,aa/det],axis=-1);norm=1/(2*np.pi*np.sqrt(det))
 return forward(y,gaps,trans,kernel,mean,iv,norm)

def run(phase,K):
 dates,week,Y=observations(phase,True);rows=[];pred=[]
 prev=pd.read_csv(ROOT/'session22'/f'fits_{phase}_10_1_main.csv');bd=[(-3,1.3),(-3,1.3),(-2.2,2.2),(np.log(.3),np.log(50)),(np.log(.35),np.log(60))]
 for st,en in [(2023,2027),(2005,2022),(2015,2027),(2005,2027),(2020,2027)]:
  mask=(dates>=str(st))&(dates<str(en));raw=Y[mask];scale=np.sqrt(np.mean(raw**2,axis=0));y=raw/scale;gaps=np.r_[0,np.diff(week[mask])].astype(np.int64);n=len(y)
  x=np.array([-.3,-.3,.4,np.log(5),np.log(2)]);q=prev[(prev.start==st)&(prev.end==en)&(prev.model=='SV')];
  if len(q):x=np.array([float(z) for z in q.iloc[0].params.split(';')])
  for model in ['SV','SVL']:
   bounds=bd+([(-1.7,1.7)]*2 if model=='SVL' else []);starts=[x] if model=='SV' else [np.r_[x,0.,0.],np.r_[x,.25,-.25]]
   def loss(p):return evaluate(p,K,y,gaps).sum()
   os=[minimize(loss,z,bounds=bounds,method='L-BFGS-B',options={'maxiter':90,'ftol':1e-7,'gtol':3e-4}) for z in starts];o=min(os,key=lambda r:r.fun);p=o.x
   if model=='SV':x=p
   rho=np.tanh(p[2]);l1=np.tanh(p[5]) if len(p)>5 else 0.;l2=rho*l1+np.sqrt((1-rho*rho)*(1-l1*l1))*(np.tanh(p[6]) if len(p)>6 else 0.);ll=o.fun+n*np.log(scale).sum();row=dict(phase=phase,K=K,start=st,end=en,model=model,n=n,nll=ll,bic=2*ll+len(p)*np.log(n),rho=rho,lev_P=l1,lev_G=l2,success=o.success,bound=any(min(abs(t-l),abs(t-u))<1e-3 for t,(l,u) in zip(p,bounds)),params=';'.join(map(str,p)),scale_P=scale[0],scale_G=scale[1]);rows.append(row);print(row,flush=True)
   if en==2022:
    mask=dates>=str(st);z=evaluate(p,K,Y[mask]/scale,np.r_[0,np.diff(week[mask])].astype(np.int64))+np.log(scale).sum()
    for dt,s in zip(dates[mask][n:],z[n:]):pred.append(dict(phase=phase,K=K,model=model,date=str(dt.date()),nll=s))
   pd.DataFrame(rows).to_csv(OUT/f'fits_{phase}_{K}.csv',index=False);pd.DataFrame(pred).to_csv(OUT/f'pred_{phase}_{K}.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
