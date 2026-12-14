"""Use existing rate tree and solver; no modifications to numerical operator."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import replace

def main():
    a=argparse.ArgumentParser();a.add_argument('project_root');a.add_argument('--out',default=str(Path(__file__).parent));a.add_argument('--solve',action='store_true');args=a.parse_args();out=Path(args.out)
    root=Path(args.project_root);sys.path[:0]=[str(root/'new'),str(root/'original'/'GPL_revisione'),str(root/'session12')]
    from flexible import Params,tree
    from rate_curve import load_curve_csv,discount_curve,fit_shifts,fitted_prices
    from abandonment_solver import solve,DEMO_CURVE
    curve=load_curve_csv(out/'solver_curve.csv'); df=pd.read_csv(out/'initial_curve.csv'); k=json.loads((out/'kalman_results.json').read_text()); r=json.loads((out/'rate_results.json').read_text())['results']
    m=k['ESTR_all_common']; b=r['ESTR_postlaunch_weekly']['common_fixed_points'][0]; configs={'kalman_common':(m['kP'],m['sigma']),'projection_common':(b['k_common'],b['sigmaP'])}; result={}
    for name,(kr,sr) in configs.items():
        rows=[]
        for N in [18,36,72,144]:
            p=Params(T=18,N=N,kr=kr,sr=sr,r0=0.,theta_r=0.,zero_curve=curve)
            H,th=tree(p,'OU'); shifts=fit_shifts(p,H,th); times=np.linspace(0,p.T,N+1); target=discount_curve(curve,times); got=fitted_prices(p,H,th,shifts); loglin=np.exp(np.interp(times,np.r_[0,df.years],np.r_[0,np.log(df.discount_factor)])); err=float(np.max(np.abs(got-target))); assert err<1e-12
            rows.append(dict(N=N,max_curve_error=err,first_short_rate=float(shifts[0]),last_shift=float(shifts[-1]),df18=float(got[-1]),max_pchip_loglinear_difference=float(np.max(np.abs(target-loglin)))))
        result[name]=dict(kr=kr,sr=sr,tree=rows)
        if args.solve:
            p=Params(T=18,N=18,MY=21,Ymax=1.8,zero_curve=curve,kr=kr,sr=sr,r0=0.,theta_r=0.,km=15000/4.5,jump_tol=1e-8)
            result[name]['illustrative_solver']=solve(p,MX=101,Xmax=5,gh_order=5,jump_gh_order=5,ystretch=2,cache_mb=512,backend='fused',exercise=range(18),renewal_steps=10,renewal_cost=500,abandon=True)
        print(name,json.dumps(result[name]),flush=True)
    (out/'integration_results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
