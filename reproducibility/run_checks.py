"""Lightweight source-based reproduction. No licensed rate curve, no network."""
from pathlib import Path
import sys, json, os
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent; C=R/'code'; O=R/'output'; O.mkdir(exist_ok=True)
for sub in ['session15','session39','session21']:
 sys.path.insert(0,str(C/sub))
from calibrate_full import load
w,m=load(R/'data/MASE'); out={}
for name,df in [('weekly',w),('monthly',m)]:
 old=pd.read_csv(R/'reference'/f'{name}_clean.csv',parse_dates=['date']).set_index('date'); assert df.index.equals(old.index)
 error=float(np.max(np.abs(df.values-old[df.columns].values)))
 assert error<1e-12; out[name]={'rows':len(df),'first':str(df.index[0].date()),'last':str(df.index[-1].date()),'max_abs_error':error}
 # The old hybrid imports monthly_clean.csv from its source directory.
 df.to_csv(C/'session15'/f'{name}_clean.csv',index_label='date')
from fiscal_audit import correct
for name,df in [('weekly',w),('monthly',m)]:
 # Existing function expects a 2025 row for the first 2026 weekly interval.
 f,rows=correct(df,name); out['fiscal_'+name]={'changed_rows':len(rows)}
 print(name,out[name],out['fiscal_'+name],flush=True)
import tiny
tiny.OUT=O; tiny.run()
a=pd.read_csv(O/'tiny39.csv'); b=pd.read_csv(R/'reference/tiny39.csv'); assert list(a.columns)==list(b.columns)
assert a[['case','N','life','comparisons','policies']].equals(b[['case','N','life','comparisons','policies']]); out['tiny']={'cases':len(a),'comparisons':int(a.comparisons.sum()),'policies':int(a.policies.sum()),'max_enumeration_error':float(a.enumeration_error.max()),'max_replay_error':float(a.replay_error.max())}
if '--hybrid' in sys.argv:
 import hybrid39
 rows,checks=hybrid39.run(0,0.)
 a=pd.DataFrame(rows); b=pd.read_csv(R/'reference/hybrid39.csv').query('phase == 0 and v0 == 0').set_index('scenario'); a=a.set_index('scenario'); assert set(a.index)==set(b.index)
 columns=['value','immediate','wait','gap','forced','installed','forward']; err=float(np.abs(a[columns]-b.loc[a.index,columns]).to_numpy().max()); assert err<1e-7
 a.to_csv(O/'hybrid_check.csv'); out['hybrid']={'phase':0,'v0':0.,'scenarios':len(a),'max_value_error':err,'max_policy_error':float(a.policy_error.max()),'rate_curve':'flat illustrative 3%, not production Bloomberg'}
(O/'check_summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2),flush=True)
