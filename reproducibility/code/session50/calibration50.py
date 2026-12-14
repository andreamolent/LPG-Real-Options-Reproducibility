"""Economic scenario definitions; litres/100km, current nominal euros.
No claim these parameters are national sample estimates. Fixed exogenous mileage.
"""
from dataclasses import dataclass, replace
import numpy as np
@dataclass(frozen=True)
class Econ:
    name:str='central'; install:float=1600.; renew:float=500.; maintenance:float=100.
    petrol:float=7.; lpg:float=8.5; petrol_share:float=.05; cost_infl:float=.02
    def coefficients(self,km,vat,ep,eg):
        ap=np.asarray(km)/100*(1-self.petrol_share)*self.petrol*(1+vat)
        ag=np.asarray(km)/100*(1-self.petrol_share)*self.lpg*(1+vat)
        return ap,ag,ap*ep-ag*eg
    def costs(self,t):
        f=np.exp(self.cost_infl*np.asarray(t));return self.install*f,self.renew*f,self.maintenance*f
CENTRAL=Econ()
SCENARIOS=[CENTRAL,replace(CENTRAL,name='legacy',install=2200,maintenance=200,petrol_share=0,cost_infl=0),replace(CENTRAL,name='favorable',install=1200,renew=400,maintenance=50),replace(CENTRAL,name='adverse',install=2200,renew=650,maintenance=200),replace(CENTRAL,name='direct_sensitivity',install=2200,petrol_share=.10),replace(CENTRAL,name='efficient_WLTP_proxy',petrol=5.4,lpg=6.7),replace(CENTRAL,name='nominal_fixed',cost_infl=0),replace(CENTRAL,name='no_residual_petrol',petrol_share=0),replace(CENTRAL,name='maintenance200',maintenance=200),replace(CENTRAL,name='install2200',install=2200)]
MILEAGES=(5000,6000,7500,10000,12000,15000,20000)
def age_mileage(t,T):
    """Illustrative repeated cross-sectional petrol profile, not a cohort forecast."""
    age=20-T+np.asarray(t);return np.select([age<5,age<10,age<20],[10161.,9093.,7489.],default=7489.)
