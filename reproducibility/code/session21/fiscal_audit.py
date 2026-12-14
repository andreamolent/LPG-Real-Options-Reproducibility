"""Sensitivity: equal calendar-day weighting of legally applicable 2026 excises.
Not a reconstruction of actual transaction weights, no editing of source files.
MASE May 4 note and Camera dossier D26157a (dates and amounts), GPL kg->L .55.
"""
import numpy as np,pandas as pd

def correct(d,freq):
 d=d.copy(); rows=[]
 for t in d.index[d.index.year==2026]:
  if freq=='weekly': days=pd.date_range(t-pd.Timedelta(days=7),periods=7)
  else:days=pd.date_range(t,periods=t.days_in_month)
  # include final days of 2025 in Jan 5 week using archived last 2025 weekly rate
  rates=[]
  for day in days:
   if day<pd.Timestamp('2026-01-01'):
    rates.append(d.loc[:'2025-12-31',['excise_P','excise_G']].iloc[-1].to_numpy());continue
   if day<pd.Timestamp('2026-03-19') or day>=pd.Timestamp('2026-07-04'):v=[.6729,.14727]
   elif day<pd.Timestamp('2026-05-02'):v=[.4729,.09227]
   else:v=[.6229,.13352]
   rates.append(v)
  old=d.loc[t,['excise_P','excise_G']].to_numpy(float);new=np.mean(rates,axis=0);diff=old-new
  if max(abs(diff))<.00005:continue
  orig=d.loc[t,['net_P','net_G']].to_numpy(float);net=orig+diff;d.loc[t,['excise_P','excise_G']]=new;d.loc[t,['net_P','net_G']]=net;rows.append(dict(freq=freq,date=str(t.date()),old_P=old[0],new_P=new[0],old_G=old[1],new_G=new[1],net_P=orig[0],adjusted_P=net[0],net_G=orig[1],adjusted_G=net[1]))
 return d,rows
if __name__=='__main__':
 from innovation_models import data,OUT
 rows=[]
 for f in ['monthly','weekly']:rows+=correct(data(f),f)[1]
 pd.DataFrame(rows).to_csv(OUT/'fiscal_adjustments.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
