"""Re-evaluate the twelve archived recent K=24 fits on a provided paired panel.
Does not re-optimize. An exact match requires the historical HICP vintage.
"""
from pathlib import Path
import argparse,json
import pandas as pd,numpy as np
from likelihood_kernel import evaluate
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('panel_dir',type=Path);p.add_argument('--out',type=Path,default=R/'output'/'likelihood_replay.csv');a=p.parse_args();rows=[]
for phase in (0,1):
    pairs=pd.read_csv(a.panel_dir/f'pairs_F{phase}.csv',parse_dates=['date']);recent=pairs[(pairs.date>='2023-01-01')&(pairs.date<'2027-01-01')];raw=recent[['return_P','return_G']].to_numpy();scale=np.sqrt(np.mean(raw**2,axis=0));gaps=np.r_[0,np.diff(recent.week_pair)].astype(np.int64);y=raw/scale;n=len(y)
    fits=pd.read_csv(R/'reference'/f'fits_{phase}_24_recent_1.csv').query('start == 2023 and end == 2027')
    assert len(fits)==6 and n==99
    for f in fits.itertuples():
        x=np.fromstring(f.params,sep=';');nll=float(evaluate(x,f.model,24,y,gaps).sum()+n*np.log(scale).sum());bic=2*nll+len(x)*np.log(n)
        rows.append(dict(phase=phase,model=f.model,n=n,nll=nll,archive_nll=f.nll,nll_difference=nll-f.nll,bic=bic,archive_bic=f.bic,bic_difference=bic-f.bic))
result=pd.DataFrame(rows);a.out.parent.mkdir(parents=True,exist_ok=True);result.to_csv(a.out,index=False);print(result.to_string(index=False));print('Maximum absolute BIC difference:',abs(result.bic_difference).max())
