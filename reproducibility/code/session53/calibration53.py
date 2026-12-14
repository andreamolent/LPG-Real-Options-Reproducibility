"""Deterministic incremental maintenance, in 2026 EUR. Not fitted coefficients."""
from pathlib import Path
import sys
from dataclasses import dataclass
import numpy as np
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'session50'))
from calibration50 import Econ, age_mileage
@dataclass(frozen=True)
class Maintenance(Econ):
    m0:float=50.
    m1:float=.01
    def annual(self,km):
        km=np.asarray(km,dtype=float)
        if np.any(~np.isfinite(km)) or np.any(km<0):raise ValueError('invalid mileage')
        return self.m0+self.m1*km
    def costs_at(self,t,km):
        f=np.exp(self.cost_infl*np.asarray(t));return self.install*f,self.renew*f,self.annual(km)*f
    def costs(self,t):
        raise ValueError('use costs_at(t,km), mileage required')
CENTRAL=Maintenance(name='central53',install=1800,renew=700)
SCENARIOS=[CENTRAL,Maintenance(name='favorable53',install=1400,renew=500,m0=25,m1=.005),Maintenance(name='adverse53',install=2400,renew=900,m0=100,m1=.015),Maintenance(name='maintenance_low53',install=1800,renew=700,m0=25,m1=.005),Maintenance(name='maintenance_high53',install=1800,renew=700,m0=100,m1=.015),Maintenance(name='legacy52',install=1800,renew=700,m0=100,m1=0)]
