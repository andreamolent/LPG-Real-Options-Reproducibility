#!/usr/bin/env python3
"""Run the default example in a fresh temporary directory and check reference outputs."""
from pathlib import Path
import json, math, subprocess, sys, tempfile

ROOT=Path(__file__).resolve().parent
ref=json.loads((ROOT/'reference.json').read_text())
with tempfile.TemporaryDirectory() as tmp:
    out=Path(tmp)/'result.json'
    subprocess.run([sys.executable,str(ROOT/'small_hybrid.py'),'--out',str(out)],check=True)
    actual=json.loads(out.read_text())
assert actual['grid']==ref['grid']
assert actual['curve_sha256']==ref['curve_sha256']
assert len(actual['cases'])==len(ref['cases'])==6
errors=[]
for a,b in zip(actual['cases'],ref['cases']):
    assert (a['T'],a['renewal_cost'],a['decision'])==(b['T'],b['renewal_cost'],b['decision'])
    for key in ('value','immediate','wait','gap','forward','operating_pv','entry_cost_pv','renewal_cost_pv'):
        if key in b:
            error=abs(a[key]-b[key]);errors.append(error)
            assert math.isfinite(error) and error<=1e-6,(key,error)
    if 'forward_error' in a:assert a['forward_error']<=1e-7
    assert a['max_expiry_dominance_violation']<=1e-7
    for k in ('curve_error','mean_error','variance_error','mass_error'):
        assert a['rate'][k]<=1e-10,(k,a['rate'][k])
e=actual['energy'];assert len(e['rows'])==14
for k in ('row_mass_error','mean_error','second_error','cov_error','endpoint_mass_error','negative_fft_roundoff'):
    assert e[k]<=1e-10,(k,e[k])
assert e['min_cov_fraction']>=1-1e-10
assert e['fft_exponential_moment_error']<=1e-7
# This is a fixed-grid regression and algebraic test, not a convergence test.
print('PASS: reference comparison; largest EUR difference =',max(errors))
