"""New valuation only, using stored matched K12 estimates (no refitting).
Run in a working copy. Pilot grid, not production convergence."""
from pathlib import Path
import sys,argparse
R=Path(__file__).resolve().parents[1]; O=Path(__file__).parent
sys.path.insert(0,str(R/'session54'))
import regions54 as reg
from hybrid import Params
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--T',type=int,required=True);p.add_argument('--phase',type=int,default=1);p.add_argument('--model',choices=['SV','P','SVJ','PJ'],required=True);p.add_argument('--nx',type=int,default=25);a=p.parse_args()
    r=pd.read_csv(O/'matched_K12_parameters55.csv').query('phase == @a.phase and model == @a.model').iloc[0]
    reg.OUT=O;reg.param=lambda _:Params(r.a,r.b,r.c,r.rho,r.kappa,r.xi)
    x=argparse.Namespace(T=a.T,steps=1,calendar=1,scenario='central53',phase=a.phase,level_drift=False,v0=1.,Kcir=12,L=24,jump_lam=r.jump_lam,jump_sd=r.jump_sd,jump_rule='symmetric',dx=4.8/(a.nx-1),nx=a.nx,age_profile=False,km=7500,label=f'matched_p{a.phase}_{a.model}_t{a.T}')
    reg.run(x)
if __name__=='__main__':main()
