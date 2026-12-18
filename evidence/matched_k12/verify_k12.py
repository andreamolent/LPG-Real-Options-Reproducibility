import csv, re, math, hashlib, json, ast
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent/'original_recovery'; S=R/'session55'
def rows(p):
 with p.open(newline='') as f: return list(csv.DictReader(f))
hashes=0
for line in (R/'SHA256SUMS.txt').read_text().splitlines():
 h,n=line.split(maxsplit=1); assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h,n; hashes+=1
params={(int(r['phase']),r['model']):r for r in rows(S/'matched_K12_parameters55.csv')}
# Reconstruct annualization independently from documented transformed fit coordinates.
err=[]; bicerr=[]
for phase in (0,1):
 for r in rows(R/f'session26/jumpmulti_{phase}_12.csv'):
  m=r['model']; v=list(map(float,r['params'].split(';'))); a0=14/365.25/3; w=1. if m.startswith('SV') else 1/(1+math.exp(-v[5])); sig=math.exp(v[0])*float(r['scale_P'])/math.sqrt(a0); k=math.exp(v[3]); shape=math.exp(v[4]); p=params[phase,m]; expected={'a':sig*math.sqrt(w),'b':sig*math.sqrt(1-w),'c':math.exp(v[1])*float(r['scale_G'])/math.sqrt(a0),'rho':math.tanh(v[2]),'kappa':k,'shape':shape,'xi':math.sqrt(2*k/shape),'jump_lam':math.exp(v[-2])/(14/365.25) if m.endswith('J') else 0,'jump_sd':math.exp(v[-1])*float(r['scale_G']) if m.endswith('J') else 0}
  err.extend(abs(float(p[key])-val) for key,val in expected.items()); bicerr.append(abs(float(r['bic'])-(2*float(r['nll'])+int(r['npar'])*math.log(int(r['n']))))); assert abs(float(p['BIC'])-float(r['bic']))<1e-10
assert max(err)<1e-12 and max(bicerr)<1e-10
expected={'SV':(2860.96,348.50,8124.77,332.47),'P':(2326.15,360.14,6169.84,345.25),'SVJ':(2205.33,367.10,5666.68,353.51),'PJ':(2174.15,368.23,5540.52,354.80)}
checks=[]; max_gap=max_val=max_center=max_log=0
for r in rows(S/'matched_values55.csv'):
 m=r['model']; T=int(r['T']); name=f'matched_p1_{m}_t{T}'; p=params[1,m]; meta=rows(S/f'meta_{name}.csv')[0]; log=ast.literal_eval(re.sub(r'np\.float64\(([^()]*)\)',r'\1',(S/f'{name}.log').read_text().strip()));
 assert (S/f'{name}.exit').read_text().strip()=='0'; assert int(meta['T'])==T and int(meta['phase'])==1
 for k,v in {'v0':1,'nx':25,'Kcir':12,'L':24,'steps':1,'calendar':1,'km':7500,'mean_annual_maintenance':125}.items(): assert float(meta[k])==v,(name,k)
 for k,v in {'age_profile':'False','scenario':'central53','level_drift':'False','jump_rule':'symmetric'}.items(): assert meta[k]==v,(name,k)
 for k in ['jump_lam','jump_sd']: assert abs(float(meta[k])-float(p[k]))<1e-14
 with np.load(S/f'region_{name}.npz',allow_pickle=False) as z:
  assert all(z[k].shape==(25,25) for k in ['value','gap','immediate','wait']); assert abs(z['x'][12])<1e-14
  max_gap=max(max_gap,float(np.max(abs(z['gap']-(z['immediate']-z['wait']))))); max_val=max(max_val,float(np.max(abs(z['value']-np.maximum(z['immediate'],z['wait'])))))
  for k in ['value','gap','immediate','wait']:
   max_center=max(max_center,abs(float(z[k][12,12])-float(meta[k]))); max_log=max(max_log,abs(float(log[k])-float(meta[k])))
  for k in ['value','gap']:
   assert abs(float(r[k])-float(meta[k]))<1e-10
  assert tuple(round(float(r[k]),2) for k in ['value','gap'])==expected[m][(T==20)*2:(T==20)*2+2]
 checks.append({'model':m,'T':T,'value':float(r['value']),'gap':float(r['gap'])})
assert len(checks)==8 and max(max_gap,max_val,max_center,max_log)<1e-8
out={'verified_hashes':hashes,'parameter_rows':len(params),'maximum_annualization_error':max(err),'maximum_bic_arithmetic_error':max(bicerr),'runs':len(checks),'grid_points_checked':8*25*25,'max_surface_gap_identity_error':max_gap,'max_surface_value_identity_error':max_val,'max_central_metadata_error':max_center,'max_log_metadata_error':max_log,'all_16_rounded_cells_match':True,'records':checks,'scope':'Archived output verification; no valuation or likelihood optimization rerun.'}
(Path(__file__).parent/'verification_current.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
