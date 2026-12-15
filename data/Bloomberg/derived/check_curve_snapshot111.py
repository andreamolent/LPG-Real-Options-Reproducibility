"""Private fixed-input replay of archived curve, not a calibration or download."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import openpyxl
from calibrate_rates import read_series, TENORS, TIMES, boot

p = Path(__file__).resolve().parent
source = p.parent / 'raw' / 'GPL_download_Bloomberg_revisionato(1).xlsx'
assert hashlib.sha256(source.read_bytes()).hexdigest() == '0a8acd873092318418a0fe2794fcc30e4c29d5993495133ddec12cb59c73c676'
w = openpyxl.load_workbook(source, data_only=True, read_only=True)
try:
    history, _ = read_series(w, 'OIS_ESTR')
    s = w['OIS_snapshot']
    s.reset_dimensions()
    rows = list(s.values)
    q = np.array([rows[6][4*i] for i in range(len(TENORS))], float) / 100
    err = np.max(np.abs(q-history.loc['2026-12-04', TENORS].to_numpy()/100))
    assert len(q) == 21 and err == 0
    print('Snapshot/history matches:', len(q), 'max error:', err)
finally:
    w.close()
z, d = boot(q, TIMES)
_, d0 = boot(q, TIMES, 1.)
ref = pd.read_csv(p/'initial_curve.csv')
sol = pd.read_csv(p/'solver_curve.csv')
assert list(ref.tenor) == TENORS and len(sol) == len(q)
for name, arr in [('years', TIMES), ('par_decimal', q), ('zero_cc_decimal', z[0]), ('discount_factor', d[0]), ('df_unit_accrual', d0[0])]:
    err = float(np.max(np.abs(arr - ref[name])))
    print(name, err)
    assert err < 1e-10
err = float(np.max(np.abs(sol.zero_rate_decimal - z[0])))
assert np.max(np.abs(sol.maturity_years-TIMES)) < 1e-12 and err < 1e-12
print('Solver zero-rate maximum error:', err)
print('PASS: private curve replay; no rate parameters refitted.')
