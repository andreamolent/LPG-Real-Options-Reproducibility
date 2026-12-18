"""Read archived fits only; no optimization, no changes to historical files."""
from pathlib import Path
import csv, json, math, hashlib, zipfile
R=Path(__file__).resolve().parents[1]; O=Path(__file__).parent

def rows(name):
    with (R/name).open(newline='') as f: return list(csv.DictReader(f))
def write(name,data):
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def convert(r):
    p=[float(x) for x in r['params'].split(';')]; m=r['model']; z=1 if m.startswith('SV') else 1/(1+math.exp(-p[5])); A0=(14/365.25)/3
    a=math.exp(p[0])*math.sqrt(z)*float(r['scale_P'])/math.sqrt(A0)
    b=math.exp(p[0])*math.sqrt(1-z)*float(r['scale_P'])/math.sqrt(A0)
    c=math.exp(p[1])*float(r['scale_G'])/math.sqrt(A0); k=math.exp(p[3]); shape=math.exp(p[4]); xi=math.sqrt(2*k/shape)
    return dict(a=a,b=b,c=c,rho=math.tanh(p[2]),kappa=k,shape=shape,xi=xi)

def main():
    fits=[]; alt=[]; check=[]
    for phase in (0,1):
        src=f'session26/fits_{phase}_24_recent_1.csv'; q=[r for r in rows(src) if r['end']=='2027']; base=next(r for r in q if r['model']=='P')
        for r in q:
            fits.append(dict(phase=phase,model=r['model'],n=r['n'],BIC=r['bic'],delta_BIC=float(r['bic'])-float(base['bic']),bound=r['bound'],source=src))
        p=convert(base); ref=rows('session26/params_recent.csv')[phase]
        err=max(abs(p[k]-float(ref[k])) for k in p); assert err<1e-12,err; check.append(err)
        src=f'session26/jumpmulti_{phase}_12.csv'; q=rows(src); base=next(r for r in q if r['model']=='P')
        for r in q:
            p=convert(r); lam=float(r['lambda_per_year']); sd=float(r['jump_sd'])
            if r['model'].endswith('J'):
                pars=[float(x) for x in r['params'].split(';')]; assert abs(math.exp(pars[-2])/(14/365.25)-lam)<1e-12; assert abs(math.exp(pars[-1])*float(r['scale_G'])-sd)<1e-12
            alt.append(dict(phase=phase,model=r['model'],K_fit=12,**p,jump_lam=lam,jump_sd=sd,BIC=r['bic'],delta_BIC=float(r['bic'])-float(base['bic']),bound=r['bound'],source=src))
    write('bic_K24_55.csv',fits);write('matched_K12_parameters55.csv',alt)
    workbook=R/'dati_originali/GPL_download_Bloomberg_revisionato(1).xlsx'; expected=json.loads((R/'session13/rate_results.json').read_text())['input_sha256']; assert hashlib.sha256(workbook.read_bytes()).hexdigest()==expected
    inv=[]
    for p in sorted((R/'archivi_storici').glob('*.zip')):
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None
            for n in z.namelist():
                f=R/n; b=z.read(n); same=f.is_file() and hashlib.sha256(f.read_bytes()).digest()==hashlib.sha256(b).digest()
                relocated=R/'original'/n; moved=not same and relocated.is_file() and hashlib.sha256(relocated.read_bytes()).digest()==hashlib.sha256(b).digest()
                inv.append(dict(archive=p.name,path=n,bytes=len(b),flattened_identical=same,relocated_identical=moved,location=n if same else str(relocated.relative_to(R)) if moved else 'nested only'))
    write('historical_inventory55.csv',inv)
    print('K24 coefficients max abs error',max(check),'matched fits',len(alt),'nested entries',len(inv),'identical flattened',sum(r['flattened_identical'] for r in inv),'relocated identical',sum(r['relocated_identical'] for r in inv),'workbook hash OK'); assert all(r['flattened_identical'] or r['relocated_identical'] for r in inv)
if __name__=='__main__':main()
