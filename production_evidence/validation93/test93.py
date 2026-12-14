import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm
import full_bias93 as b
import full_dual93 as u

rng=np.random.default_rng(42)
# Actual disk orientation: Z,V,X,Y. Nonmonotone native V/Z; singleton root tested separately.
g=[np.array([2.,0.,1.]),np.array([.02,-.02]),np.array([-2.,0.,2.]),np.array([-2.,0.,2.])]
A=rng.normal(size=(2,3,3,3)); W=rng.uniform(size=A.shape); s=rng.uniform([-1,-.03,-3,-3],[3,.03,3,3],size=(100,4))
q=b.Stencil(g,s); clipped=np.clip(s,[x.min() for x in g],[x.max() for x in g]); order=[np.argsort(x) for x in g]
def oracle(arr):
    arr=arr.transpose(1,0,2,3)[np.ix_(*order)]
    return RegularGridInterpolator(tuple(x[o] for x,o in zip(g,order)),arr)(clipped)
for kind,arr in [('signed',A),('positive',np.maximum(A,0)),('renew',np.maximum(A-.2,0)),('free',np.maximum(W,np.maximum(A,0)-.2))]:
    np.testing.assert_allclose(q.eval(A,W,.2,kind)[0],oracle(arr),atol=1e-14)
q=b.Stencil([np.array([1.]),np.array([0.]),g[2],g[3]],np.array([[1.,0.,0.,0.]])); assert q.eval(A[:1,:1])[0][0]==A[0,0,1,1]
# Expected capture schedule independent cohort enumeration.
m=dict(nx=3,V=[np.arange(2)]*121,Z=[np.arange(3)]*121,K=np.full(121,1.),KR=np.full(121,.4))
files=b.expected_files(m); independent={f'W_{6*t:03d}.bin' for t in range(20)}
for i in range(10):
    for t in range(i,i+10):independent.add(f'C_{6*t:03d}_{6*(i+10):03d}.bin')
for t in range(10,20):independent.add(f'C_{6*t:03d}_120.bin')
assert set(files)==independent and len(files)==130
# Random relaxed rewards: explicit enumeration, recursive optimizer, feasible policy.
N=20; M=137; d=rng.uniform(.9,1.1,(N,M)); D=np.vstack([np.ones(M),np.cumprod(d,axis=0)])
local=np.full((N,N+1,M),np.nan)
for t in range(N):
    local[t,u.modes(t)]=rng.normal(size=(len(u.modes(t)),M))
I,W=u.dp_relaxed(local,d,m); ii,ww=u.enumerate_relaxed(local,D,m)
np.testing.assert_allclose(I,ii,atol=1e-12); np.testing.assert_allclose(W,ww,atol=1e-12)
class Fake:
    def gap(self,t,md,s):
        # Group 0: install then renew, group 1: wait until 11 then operate,
        # group 2: never install, group 3: install then retire at year 3.
        z=s[:,0].astype(int)%4
        if md==0:v=np.where((z==0)|(z==3)|((z==1)&(t>=11)),1.,-1.)
        elif md==t:v=np.ones(len(z))
        else:v=np.where((z==3)&(t>=3),-1.,1.)
        return v,np.zeros((len(z),4),bool),np.zeros(len(z),bool)
s=np.zeros((N+1,M,4)); s[:,:,0]=np.arange(M)[None,:]
p=b.policy_paths(m,Fake(),s,'grid'); a=p['actions']; assert a[0,0]==2 and a[10,0]==4 and np.all(a[11:,0]==3)
assert np.all(a[:11,1]==1) and a[11,1]==2 and np.all(a[12:,1]==3)
assert np.all(a[:,2]==1) and a[3,3]==5 and np.all(a[4:,3]==0)
r=rng.normal(size=(N,M))
for name,U in [('force_install',I),('force_wait',W)]:
    p=b.policy_paths(m,Fake(),s,name); raw,cv=u.replay_cv(p,local,D,r); assert np.min(U-cv)>-1e-10
# Deterministic all-zero rewards, free never entry is optimal; forced entry costs 1.
for t in range(N):local[t,u.modes(t)]=0.
I,W=u.dp_relaxed(local,d,m); assert np.allclose(I,-1) and np.allclose(W,0)
# Known all-positive no discount, all operating net 2/year. Entry at zero forced.
d[:]=1.;D[:]=1.
for t in range(N):
    local[t,0]=0.; local[t,u.modes(t)[1:]]=2.
I,W=u.dp_relaxed(local,d,m); assert np.allclose(I,40-1-.4) and np.allclose(W,38-1-.4)
assert abs(u.Z4-norm.ppf(1-.05/4))<1e-12
print('PASS: interpolation signed/clipped/renew/free, native axes, singleton root, 130-file inventory, replay mode histories, pathwise dominance, enumeration and known deterministic cases, simultaneous interval coefficient.')
# Verify reference law C annual blocks against the unchanged coupled simulator,
# over the full horizon and with the same seed. No policy/economic estimates.
import bias86 as oldb
import dual88 as oldd
from pathlib import Path
import tempfile
curvepath=Path(__file__).with_name('initial_curve_test.csv')
if curvepath.exists():
    z=np.genfromtxt(curvepath,delimiter=',',names=True,dtype=None,encoding='utf-8'); curve=np.column_stack([z['years'],z['zero_cc_decimal']]).astype('<f8')
    assert oldb.hashlib.sha256(curve.tobytes()).hexdigest()==oldb.CURVE_SHA
    m2=dict(p0=.98211,g0=.49563,infl=.02,ap=.95*7*1.22/100,ag=.95*8.5*1.22/100,tx=.95*1.22*(7*.67290-8.5*.14727)/100,km=np.full(120,7500.))
    p=oldb.VAT*(m2['p0']+oldb.EP); g=oldb.VAT*(m2['g0']+oldb.EG); seed=12345; count=12
    s,D,f=oldb.simulate(m2,oldb.PARAM,curve,0,p,g,1.,0.,seed,count)
    oldd.START=0; law=oldd.LawC(m2,oldb.PARAM,curve); oldd.second_moment_check(law)
    st=s[1,0].copy(); d0=np.ones(count); streams=law.streams(seed)
    for t in range(20):
        st,d,r=law.block(st,t,streams); np.testing.assert_allclose(st,s[1,t+1],rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(d0*r,f[2,t],rtol=1e-12,atol=1e-9); d0*=d; np.testing.assert_allclose(d0,D[t+1],rtol=1e-13,atol=1e-13)
    print('PASS: 20-year simulator C annual block vs paired simulator, all state and discount dates, and discounted flows; 20-year moment check.')
# Exercise actual memmaps, successor interpolation and nested averaging with
# deterministic mocked transitions (mean must be exact for all inner sizes).
with tempfile.TemporaryDirectory() as folder:
    m3=dict(nx=3,x=np.array([-1.,0.,1.]),V=[np.array([1.,2.])]*121,Z=[np.array([-.02,0.,.02])]*121,K=np.full(121,1.),KR=np.full(121,.4))
    for name in b.expected_files(m3):
        val=.3 if name.startswith('W') else 2.
        np.full((3,2,3,3),val,dtype='<f8').tofile(Path(folder)/name)
    cp=b.Policy(m3,Path(folder)); s=np.tile([1.5,0.,0.,0.],(7,1))
    class MockLaw:
        @staticmethod
        def streams(seed):return None
        def block(self,s,t,streams):return s.copy(),np.full(len(s),.9),np.full(len(s),3.)
    ds=u.modes(9); succ,oo=u.successors(cp,10,s,ds); assert not oo.any()
    for j,e in enumerate(ds):np.testing.assert_allclose(succ[j],1. if e==0 else 1.6 if e==10 else 2.)
    avg,oo=u.means(MockLaw(),cp,s,9,ds,123,inner=(2,4),batch=3)
    np.testing.assert_allclose(avg,np.broadcast_to((.9*succ+3*(np.asarray(ds)>0)[:,None])[None,:,:],avg.shape))
    avg,oo=u.means(MockLaw(),cp,s,19,u.modes(19),123,inner=(2,4),batch=3)
    np.testing.assert_allclose(avg[:,0],0.); np.testing.assert_allclose(avg[:,1],3.)
    print('PASS: actual synthetic memmaps, expiry/free/active and terminal successor values, nested batch means.')
