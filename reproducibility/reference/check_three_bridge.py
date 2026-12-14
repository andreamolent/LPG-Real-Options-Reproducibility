"""Reconstruct root and regular grouped Three-bridge rows from original dossier.
Usage: python check_three_bridge.py EXTRACTED_DOSSIER_ROOT OUTPUT_CSV
Before running, stage tables/session26/params_recent.csv and
tables/session15/monthly_clean.csv in sources/session26 and sources/session15,
respectively (these are imported by the historical modules).
No FFT or Bellman solve is performed.
"""
from pathlib import Path
import sys, csv, hashlib
import numpy as np
import pandas as pd
root=Path(sys.argv[1]).resolve(); out=Path(sys.argv[2])
for d in ('session37','session38','session29','session30','session35'):
    sys.path.insert(0,str(root/'sources'/d))
from three_moments import Energy37,moments
from hybrid import Params
from stable_ncx2 import StableNCX2
import projected,integral_rules
stable=StableNCX2(); projected.ncx2=stable; integral_rules.ncx2=stable
params=root/'tables/session26/params_recent.csv'
rows=[]
for r in pd.read_csv(params).itertuples():
    p=Params(r.a,r.b,r.c,r.rho,r.kappa,r.xi)
    for K in (24,48):
        E=Energy37(p,120,1/6,1.,K,48.,64,1e-10,residual='bridge')
        for label,v,(U,_,d),gs,diag,gd in zip(('root','regular'),([1.],E.g),(E.root,E.regular),E.groups,E.diagnostics,E.group_diag):
            v=np.asarray(v); M,S=moments(v,p,E.h)
            mass=sum(A for _,A in gs).toarray(); J=sum(i*A for i,A in gs).toarray(); Q=sum(i*i*A for i,A in gs).toarray()
            cov=J@E.g-J.sum(1)*(U@E.g)
            for k,vi in enumerate(v):
                rows.append(dict(phase=r.phase,K=K,block=label,row=k,v=vi,feasible=bool(diag['feasible'][k]),group_feasible=bool(gd['group_feasible'][k]),mean_rel=abs(J.sum(1)[k]/M[k]-1),second_rel=abs(Q.sum(1)[k]/S[k]-1),cov_abs=abs(cov[k]-d['I_cov_exact'][k]),endpoint_mass_abs=np.max(abs(mass[k]-U[k]))))
        print(r.phase,K,'done',flush=True)
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(pd.DataFrame(rows).groupby(['phase','K']).agg(n=('row','size'),cov_feasible=('feasible','sum'),group_feasible=('group_feasible','sum'),mean_rel=('mean_rel','max'),second_rel=('second_rel','max'),cov_abs=('cov_abs','max'),endpoint_mass_abs=('endpoint_mass_abs','max')).to_string())
print('fallback calls:',len(stable.fallback))
for path in [params,root/'sources/session37/three_moments.py',root/'sources/session29/projected.py',root/'sources/session30/integral_rules.py',root/'sources/session38/stable_ncx2.py']:
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path.relative_to(root))
