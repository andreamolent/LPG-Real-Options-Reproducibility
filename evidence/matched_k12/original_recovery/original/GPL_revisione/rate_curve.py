"""Discrete Hull-White curve fit using Arrow-Debreu state prices.
Input: (maturity in years, continuously compounded zero rate as decimal).
No rate risk premium is assumed when using the fitted tree for physical cashflows.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

# Illustrative curve only; replace by an actual bootstrapped OIS curve.
DEMO_CURVE=((0.25,.024),(0.5,.025),(1.,.026),(2.,.027),(5.,.029),(10.,.031),(18.,.033),(20.,.0335),(30.,.034))

def load_curve_csv(path):
    data=np.loadtxt(path,delimiter=',',skiprows=1,ndmin=2)
    if data.shape[1]!=2: raise ValueError('Expected maturity_years,zero_rate_decimal')
    return tuple(map(tuple,data))

def discount_curve(curve, times):
    c=np.asarray(curve,dtype=float); t=np.asarray(times,dtype=float)
    if c.ndim!=2 or c.shape[1]!=2 or not np.isfinite(c).all() or c[0,0]<=0 or np.any(np.diff(c[:,0])<=0): raise ValueError('Invalid curve')
    if np.any(t<0) or np.any(t>c[-1,0]+1e-12): raise ValueError('Curve must cover horizon')
    return np.exp(PchipInterpolator(np.r_[0,c[:,0]],np.r_[0,-c[:,0]*c[:,1]],extrapolate=False)(np.minimum(t,c[-1,0])))

def fit_shifts(p,H,th):
    h=p.T/p.N
    if not p.zero_curve: return np.zeros(p.N)
    target=discount_curve(p.zero_curve,np.linspace(0,p.T,p.N+1))
    q={k:1. for k in H[0]}; shifts=[]
    if len(q)!=1: raise ValueError('Expected single root')
    for i in range(p.N):
        raw=sum(q[k]*np.exp(-r*h) for k,r in H[i].items())
        s=np.log(raw/target[i+1])/h; shifts.append(s)
        nxt={k:0. for k in H[i+1]}
        for k,r in H[i].items():
            d=q[k]*np.exp(-(r+s)*h)
            for l,w in th[i][k].items(): nxt[l]+=d*w
        q=nxt
    return np.asarray(shifts)

def fitted_prices(p,H,th,shifts):
    h=p.T/p.N; q={k:1. for k in H[0]}; prices=[1.]
    for i,s in enumerate(shifts):
        nxt={k:0. for k in H[i+1]}
        for k,r in H[i].items():
            for l,w in th[i][k].items(): nxt[l]+=q[k]*np.exp(-(r+s)*h)*w
        q=nxt; prices.append(sum(q.values()))
    return np.asarray(prices)
