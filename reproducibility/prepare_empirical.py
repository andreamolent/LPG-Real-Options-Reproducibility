"""Prepare paired returns from an independently obtained Italy HICP CSV.
Input CSV must be normalized by the user to date,hicp_index, monthly NSA 2025=100.
This does not re-estimate the model or certify the original HICP vintage.
"""
from pathlib import Path
import argparse, sys, json
import pandas as pd, numpy as np
R=Path(__file__).resolve().parent
for folder in ('session15','session21'):
    sys.path.insert(0,str(R/'code'/folder))
from calibrate_full import load
from fiscal_audit import correct

def load_hicp(path):
    a=pd.read_csv(path,parse_dates=['date']); a['date']=a.date.dt.to_period('M').dt.to_timestamp()
    if a.date.duplicated().any(): raise ValueError('duplicate monthly HICP date')
    a['hicp_index']=pd.to_numeric(a.hicp_index,errors='raise')
    a=a.set_index('date').sort_index().hicp_index
    a=a.loc['1997-01-01':'2026-10-01']
    required=pd.date_range('1997-01-01','2026-10-01',freq='MS')
    if not a.index.equals(required) or a.isna().any() or (a<=0).any(): raise ValueError('missing or invalid month(s) in HICP input')
    if not 99.5<a.loc['2025'].mean()<100.5: raise ValueError('expected base 2025=100')
    return a/100

def main(path,out):
    H=load_hicp(path); out.mkdir(parents=True,exist_ok=True)
    w,m=load(R/'data/MASE'); panels={}; summary={}
    for freq,d in [('weekly',w),('monthly',m)]:
        d=d.loc['2000-01-01':].copy()
        if freq=='weekly':
            d=d[d.index.dayofweek==0]; d['hicp']=H.reindex(d.index.to_period('M').to_timestamp()).to_numpy()
        else: d=d.join(H.rename('hicp'),how='inner')
        d=d.dropna(subset=['hicp']); d,changes=correct(d,freq)
        z=np.log(d[['net_P','net_G']].values/d.hicp.to_numpy()[:,None]); d[['log_real_P','log_real_G']]=z
        d.to_csv(out/f'{freq}_real.csv',index_label='date'); panels[freq]=d; summary[freq]=len(d)
    d=panels['weekly']; dates=d.index; weeks=((dates-dates[0]).days//7).to_numpy(); z=d[['log_real_P','log_real_G']].to_numpy()
    for phase in (0,1):
        ix=np.flatnonzero((np.diff(weeks)==1)&(weeks[:-1]%2==phase))+1
        pairs=pd.DataFrame({'date':dates[ix], 'week_pair':(weeks[ix]-1-phase)//2,'return_P':z[ix,0]-z[ix-1,0],'return_G':z[ix,1]-z[ix-1,1]})
        pairs.to_csv(out/f'pairs_F{phase}.csv',index=False)
        summary[f'F{phase}_recent_pairs']=int((pairs.date>=pd.Timestamp('2023-01-01')).sum())
    print(json.dumps(summary,indent=2)); (out/'panel_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('hicp',type=Path);p.add_argument('--out',type=Path,default=R/'output'/'empirical');a=p.parse_args();main(a.hicp,a.out)
