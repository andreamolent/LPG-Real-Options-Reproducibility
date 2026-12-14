#!/usr/bin/env python3
"""Verify/regenerate the four main economic tables from archived summaries.
Usage: python check_economic_tables.py /path/to/manuscript105.tex
No new optimisation, no recalibration. The inputs are private pending rights review.
"""
from pathlib import Path
import csv,re,sys
from decimal import Decimal
here=Path(__file__).parent
p=here.parent/'figures_replay/evidence/session96'
with (p/'summary96_from_log.csv').open() as f: rows={r['id']:r for r in csv.DictReader(f)}
with (p/'crossings96_from_log.csv').open() as f: crosses={(r['id'],r['mode'],r['G']):r for r in csv.DictReader(f)}
text=Path(sys.argv[1]).read_text()
def f(r,k,d=2):return f'{float(r[k]):,.{d}f}'
def check(label,expected):
    m=re.search(r'\\begin\{table\}(?:(?!\\end\{table\}).)*?\\label\{'+re.escape(label)+r'\}(.*?)\\end\{table\}',text,re.S)
    assert m,label
    for row in expected:
        assert row in m.group(1),(label,row)
    print('PASS',label,len(expected),'rows')
    return '\n'.join(expected)
km=[5000,7500,10000,15000,20000]; out={}
for label,cols in [('tab:mileage97',['value','wait','gap']),('tab:alternate97',['alt_immediate','alt_value','alt_entry_timing_flex'])]:
    expected=[]
    for k in km:
        expected.append('&'.join([f'{k:,}']+[f(rows[f't{T}_km{k}'],c) for T in (10,20) for c in cols])+r'\\')
    out[label]=check(label,expected)
expected=[]
for name,id in [('Installation 1,400','t20_K1400'),('Reference','t20_km7500'),('Installation 2,400','t20_K2400'),('Replacement 500','t20_KR500'),('Replacement 900','t20_KR900'),('No renewal','t20_no_renew')]:
    r=rows[id]; c=crosses[(id,'entry','0.8')]; root=f"{float(c['root_prices']):.3f}" if c['root_prices'] else '--'
    expected.append('&'.join([name]+[f(r,k) for k in ('immediate','wait','value','gap')]+[root])+r'\\')
out['tab:cost97']=check('tab:cost97',expected)
expected=[]
for name,id in [('10 years','t10_km7500'),('20 years','t20_km7500'),('20 years, no renewal','t20_no_renew')]:
    r=rows[id]; D=f"{max(0.,float(r['fixed_schedule'])):,.2f}"
    expected.append('&'.join([name,f(r,'deterministic_real_price_schedule'),D]+[f(r,k) for k in ('operation_renewal_flex','entry_timing_flex','total_flex')])+r'\\')
out['tab:flex97']=check('tab:flex97',expected)
for label,body in out.items():print('\n% '+label+'\n'+body)
