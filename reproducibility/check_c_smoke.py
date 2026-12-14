from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).parent/'output/c_smoke'
a=np.fromfile(p/'probe_reference.bin',dtype='<f8'); b=np.fromfile(p/'probe.bin',dtype='<f8')
assert a.shape==b.shape and np.isfinite(b).all()
err=float(np.max(np.abs(a-b)));assert err<1e-8
print('PASS: C/Python energy probe, max absolute error',err)
r=pd.read_csv(p/'root.csv');print('Root rows',len(r),'columns',list(r.columns));assert len(r)==81
