from pathlib import Path
import zipfile,io,json,hashlib
import numpy as np,pandas as pd
from scipy.io import loadmat
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parent.parent; OUT=Path(__file__).resolve().parent
source=OUT/'GPL_risultati_PC_sessione70(1).zip'; z=zipfile.ZipFile(source if source.exists() else ROOT/source.name); pack=zipfile.ZipFile(ROOT/'GPL_PC_sessione70.zip'); old=zipfile.ZipFile(ROOT/'GPL_risultati_PC_sessione68.zip'); hist=zipfile.ZipFile(ROOT/'GPL_progetto_completo_ripartenza_sessione67.zip')
assert z.testzip() is None
base=pd.read_csv(io.BytesIO(hist.read('session15/monthly_clean.csv'))).query("date == '2026-10-01'").iloc[0]
P=np.linspace(1.3,2.6,261); G=np.linspace(.5,1.2,141); PP,GG=np.meshgrid(P,G,indexing='ij')
def coords(p,g):return np.stack(np.broadcast_arrays(np.log((np.asarray(p)/1.22-base.excise_P)/base.net_P),np.log((np.asarray(g)/1.22-base.excise_G)/base.net_G)),axis=-1)
pts=coords(PP,GG); fields=['immediate','wait','value','gap']
def mat(archive,name):return loadmat(io.BytesIO(archive.read(name+'.mat')),simplify_cells=True)
def surface(archive,label):
 d=mat(archive,label); R=d['R']; assert not R['paused']; n=int(d['meta']['nx']); a=pd.read_csv(io.BytesIO(archive.read(label+'.csv'))).sort_values(['i','j']); assert len(a)==n*n and not a.duplicated(['i','j']).any(); assert np.isfinite(a.select_dtypes('number')).all().all(); x=a.x.unique(); assert len(x)==n and np.allclose(x,a.y.unique(),atol=1e-14,rtol=0); s={k:a[k].values.reshape(n,n) for k in fields}; s['x']=x
 assert np.max(abs(s['value']-np.maximum(s['immediate'],s['wait'])))<1e-8; assert np.max(abs(s['gap']-s['immediate']+s['wait']))<1e-8
 assert all(np.max(abs(s[k]-R['root'][k].T))<1e-8 for k in fields); assert np.max(abs(np.array([s[k][n//2,n//2] for k in fields])-R['center']))<1e-8
 return d,s
def it(s,k):return RegularGridInterpolator((s['x'],s['x']),s[k],bounds_error=True)
def section(s,g):
 fun=it(s,'gap'); v=fun(coords(P,g)); ii=np.flatnonzero(v[1:]*v[:-1]<0); return sorted([brentq(lambda p:float(fun(coords(p,g)).item()),P[i],P[i+1],xtol=1e-12) for i in ii]+list(P[v==0]))

arch68=zipfile.ZipFile(ROOT/'GPL_aggiornamento_sessione68.zip')
prior=zipfile.ZipFile(ROOT/'GPL_risultati_PC_sessione70.zip')
assert all(z.read(n)==prior.read(n) for n in prior.namelist())
rows=[]; comps=[]
for T in (10,20):
 for phase in (0,1):
  label=f't{T}_p{phase}_q6_n73_k24_l64'; d,b=surface(z,label); R=d['R']; m=d['meta']; pm=json.loads(pack.read('models/'+label+'.bin.json')); assert d['modelSHA']==pm['sha256']==hashlib.sha256(pack.read('models/'+label+'.bin')).hexdigest(); assert all(m[k]==pm[k] for k in ['T','phase','steps','calendar','nx','dx','Kcir','L','v0','vmax','km','scenario']); assert R['options']['threads']==4 and label+'.complete' in z.namelist() and 'PASS '+label in z.read('run_'+label+'.log').decode(); assert R['calls']==(120 if T==10 else 780)
  rows.append(dict(T=T,phase=phase,**dict(zip(fields,R['center'])),seconds=R['seconds'],calls=R['calls'],energyCalls=R['energyCalls'],ram_GiB=R['peakRamBytes']/2**30,disk_GiB=R['peakDiskBytes']/2**30,checkpoint_written_GiB=R['checkpointBytes']/2**30,snapshotHits=R['snapshotHits']))
  label0=f't{T}_p{phase}_q6_n37_k24_l24'
  if T==20: _,a=surface(z,label0)
  else:
   df=pd.read_csv(io.BytesIO(arch68.read('session68/'+label0+'.csv'))).sort_values(['i','j']); assert len(df)==37**2 and not df.duplicated(['i','j']).any(); a={k:df[k].values.reshape(37,37) for k in fields}; a['x']=df.x.unique(); assert np.max(abs(a['value']-np.maximum(a['immediate'],a['wait'])))<1e-8; assert np.max(abs(a['gap']-a['immediate']+a['wait']))<1e-8
  A,B=it(a,'gap')(pts),it(b,'gap')(pts); va=np.maximum(it(a,'immediate')(pts),it(a,'wait')(pts)); vb=np.maximum(it(b,'immediate')(pts),it(b,'wait')(pts)); flip=(A>0)!=(B>0); sh=[abs(rb[0]-ra[0]) for g in G if len(ra:=section(a,g))==len(rb:=section(b,g))==1]; comps.append(dict(T=T,phase=phase,coarse_value=a['value'][18,18],fine_value=b['value'][36,36],root_change=b['value'][36,36]-a['value'][18,18],flips=int(flip.sum()),sign_disagreement=flip.mean(),max_gap_change=np.max(abs(B-A)),mean_abs_value_change=np.mean(abs(vb-va)),max_value_change=np.max(abs(vb-va)),flip_both_abs_gt20=int(np.sum(flip&(abs(A)>20)&(abs(B)>20))),common_unique_sections=len(sh),max_boundary_shift=max(sh),threshold_coarse=section(a,.8)[0],threshold_fine=section(b,.8)[0]))
for name, data in [('roots',rows),('comparison',comps)]:
 df=pd.DataFrame(data); df.to_csv(OUT/(name+'72.csv'),index=False); print(df.to_string(index=False))
print('total seconds',sum(r['seconds'] for r in rows))
