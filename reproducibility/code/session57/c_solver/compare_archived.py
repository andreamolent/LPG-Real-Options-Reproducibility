#!/usr/bin/env python3
"""Translation regression only: load archived output, never refit or solve Python DP."""
from pathlib import Path
import numpy as np,pandas as pd,re
HERE=Path(__file__).parent;R=HERE.parents[1]
checks=[]
for T in (10,20):
 for P in (0,1):
  for mode in ('ram','disk') if P==0 else ('ram',):
   name=f't{T}_p{P}_{mode}';ref=R/f'session53/region_central_t{T}_p{P}.npz';checks.append((name,ref,HERE/f'root_{name}.csv',HERE/f'test_{name}.log'))
checks.append(('sem',R/'session54/region_calendar_t10_s2_c2.npz',HERE/'root_sem.csv',HERE/'test_sem.log'))
for name,ref,cf,log in [('ann2',R/'session54/region_calendar_t10_s2_c1.npz',HERE/'root_ann2.csv',HERE/'test_ann2.log'),('renew',R/'session53/region_central_t20_p0.npz',HERE/'root_renew.csv',HERE/'test_renew.log')]:
 if cf.exists() and 'DONE' in log.read_text():checks.append((name,ref,cf,log))
rows=[]
for name,ref,cf,log in checks:
 z=np.load(ref); c=pd.read_csv(cf);row=dict(name=name,reference=str(ref.relative_to(R)),points=len(c))
 for k in ('value','immediate','wait','gap'):
  a=c[k].to_numpy();b=z[k].ravel();assert a.shape==b.shape
  e=np.max(abs(a-b));rel=np.max(abs(a-b)/np.maximum(1,abs(b)));row[k+'_max_abs']=e;row[k+'_max_scaled']=rel
  assert np.allclose(a,b,rtol=1e-12,atol=1e-7),(name,k,e,rel)
 a=c.gap.to_numpy();b=z['gap'].ravel();row['material_sign_disagreement']=np.count_nonzero(((a>0)!=(b>0))&(np.maximum(abs(a),abs(b))>1e-7));assert row['material_sign_disagreement']==0
 d=re.search(r'DONE calls=(\d+) seconds=([0-9.]+) peak_value_bytes=(\d+) read_bytes=(\d+) write_bytes=(\d+) rss_KiB=(\d+)',log.read_text());assert d
 row.update(dict(zip(('calls','seconds','peak_value_bytes','read_bytes','write_bytes','rss_KiB'),map(float,d.groups()))));i=len(c)//2;row['center_value']=float(c.value.iloc[i]);rows.append(row)
 if name=='renew':
  rr=pd.read_csv(HERE/'renew_at10.csv');e=float(np.max(abs(rr.renew_gap.to_numpy()-z['renew_gap'].ravel())));assert np.allclose(rr.renew_gap,z['renew_gap'].ravel(),rtol=1e-12,atol=1e-7);assert abs(rr.v.iloc[0]-float(z['renew_v']))<1e-12 and abs(rr.z.iloc[0]-float(z['renew_rate_factor']))<1e-12;row['renew_max_abs']=e
pd.DataFrame(rows).to_csv(HERE/'comparisons57.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
