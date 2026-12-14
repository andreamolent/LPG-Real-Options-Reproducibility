import argparse, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.optimize import minimize
from scipy.stats import kurtosis
warnings.filterwarnings('ignore',category=UserWarning)

def load(root):
    rd=lambda pattern: pd.read_csv(next(root.glob(pattern)),sep=';',decimal=',',thousands='.')
    w=rd('prezzi_carburanti_settimanali_dati_completi*'); m=rd('prezzi_carburanti_mensili*'); n=rd('prezzi_carburanti_settimanali_senza*')
    w['date']=pd.to_datetime(w.DATA_RILEVAZIONE)
    m=m[m.CODICE_MESE.between(1,12)].copy(); m['date']=pd.to_datetime(dict(year=m.ANNO,month=m.CODICE_MESE,day=1))
    def pivot(d):
        d=d[d.CODICE_PRODOTTO.isin([1,5])]; assert not d.duplicated(['date','CODICE_PRODOTTO']).any()
        p=d.pivot(index='date',columns='CODICE_PRODOTTO',values=['PREZZO','NETTO','ACCISA','IVA'])/1000
        p.columns=[{'PREZZO':'gross','NETTO':'net','ACCISA':'excise','IVA':'vat'}[a]+'_'+{1:'P',5:'G'}[b] for a,b in p.columns]
        p=p.sort_index(); p=p[(p[['gross_P','gross_G','net_P','net_G']]>0).all(axis=1)].copy()
        for k in ['P','G']:
            p['vat_rate_'+k]=p['vat_'+k]/(p['net_'+k]+p['excise_'+k]); p['fixed_'+k]=(p['net_'+k]+.0) # replaced below using latest weekly tax
        return p
    w,m=pivot(w),pivot(m)
    n=n.set_index(pd.to_datetime(n.DATA_RILEVAZIONE)); assert w.index.equals(n.index)
    assert np.allclose(w[['net_P','net_G']],n[['BENZINA','GPL']]/1000)
    for p in (w,m):
        for k in ['P','G']: p['fixed_'+k]=(p['net_'+k]+w['excise_'+k].iloc[-1])*1.22
    assert m.index.equals(pd.date_range(m.index[0],m.index[-1],freq='MS'))
    return w,m

def tests(p,kind,q,lag):
    x=np.log(p[kind+'_P']); y=np.log(p[kind+'_G']); s=y-x
    ols=sm.OLS(y,sm.add_constant(x)).fit()
    dx=x.diff(); d=pd.concat([y.rename('y'),x.rename('x')]+[dx.shift(j).rename('d'+str(j)) for j in range(-q,q+1)],axis=1).dropna()
    mod=sm.OLS(d.y,sm.add_constant(d.drop(columns='y'))).fit(cov_type='HAC',cov_kwds={'maxlags':lag})
    eg=coint(y,x,trend='c',autolag='aic'); eg_rev=coint(x,y,trend='c',autolag='aic'); jo=coint_johansen(np.column_stack([x,y]),0,1)
    def station(z):
        a=adfuller(z,autolag='AIC'); k=kpss(z,regression='c',nlags='auto'); return {'adf':a[1],'adf_lags':a[2],'kpss':k[1]}
    return {'n':len(x),'ols_beta':ols.params.iloc[1],'dols_beta':mod.params.x,'dols_ci':mod.conf_int().loc['x'].tolist(),'eg':eg[1],'eg_reverse':eg_rev[1],'johansen_trace':jo.lr1.tolist(),'johansen_crit95':jo.cvt[:,1].tolist(),'P':station(x),'G':station(y),'dP':station(x.diff().dropna()),'dG':station(y.diff().dropna()),'ratio':station(s),'ratio_mean':float(np.exp(s.mean()))}

def ou(p,kind,beta=1):
    y=np.log(p[kind+'_G'])-beta*np.log(p[kind+'_P']); y=y.to_numpy(); dt=np.diff(p.index.values).astype('timedelta64[D]').astype(float)/365.25
    def obj(par,ret=False):
        k,th,sig=np.exp(par[0]),par[1],np.exp(par[2]); a=np.exp(-k*dt); v=sig**2*(-np.expm1(-2*k*dt))/(2*k); res=(y[1:]-th-a*(y[:-1]-th))/np.sqrt(v)
        return res if ret else .5*np.sum(np.log(2*np.pi*v)+res**2)
    opt=minimize(obj,[np.log(1),y.mean(),np.log(.2)],method='L-BFGS-B',bounds=[(-8,5),(-10,10),(-9,2)])
    k,th,sig=np.exp(opt.x[0]),opt.x[1],np.exp(opt.x[2]); r=obj(opt.x,True)
    return dict(kappa=k,theta=th,sigma=sig,half_life_month=12*np.log(2)/k,acf1=np.corrcoef(r[1:],r[:-1])[0,1],lb_p=acorr_ljungbox(r,lags=[min(12,len(r)//5)],return_df=True).lb_pvalue.iloc[0],success=bool(opt.success))

def describe(p,kind):
    r=np.log(p[[kind+'_P',kind+'_G']]).diff().dropna(); dt=np.diff(p.index.values).astype('timedelta64[D]').astype(float)/365.25
    r.columns=['P','G']; r['spread']=r.G-r.P
    return {'annual_vol':(r.std()/np.sqrt(dt.mean())).to_dict(),'acf1':r.apply(lambda a:a.autocorr()).to_dict(),'excess_kurtosis':r.apply(lambda a:kurtosis(a,bias=False)).to_dict(),'corr':r.corr().to_dict()}

def forecast(p,kind):
    # Expanding-window one-step prediction for log GPL. All fits use only dates before target.
    x=np.log(p[kind+'_P']).to_numpy(); y=np.log(p[kind+'_G']).to_numpy(); start=np.searchsorted(p.index,pd.Timestamp('2019-01-01')); result=[]
    for t in range(start,len(x)):
        dx=np.diff(x[:t]); dy=np.diff(y[:t]); err=[]; beta=np.linalg.lstsq(np.c_[np.ones(t),x[:t]],y[:t],rcond=None)[0][1]
        preds={'rw':y[t-1]}
        for label,b in [('fixed',1.),('free',beta)]:
            s=y[:t]-b*x[:t]; X=np.c_[np.ones(t-2),s[1:-1],dx[:-1],dy[:-1]]
            fit=np.linalg.lstsq(X,dy[1:],rcond=None)[0]
            preds[label]=y[t-1]+np.array([1,s[-1],dx[-1],dy[-1]])@fit
        result.append(dict(date=str(p.index[t].date()),actual=y[t],**preds))
    d=pd.DataFrame(result); return {k:float(np.sqrt(np.mean((d[k]-d.actual)**2))) for k in ['rw','fixed','free']},d

def main(root,out):
    w,m=load(root); out.mkdir(exist_ok=True,parents=True)
    R={'quality':{'weekly_n':len(w),'monthly_n':len(m),'weekly_gaps_days':w.index.to_series().diff().dt.days.value_counts().sort_index().to_dict(),'weekly_first':str(w.index[0].date()),'weekly_last':str(w.index[-1].date()),'monthly_first':str(m.index[0].date()),'monthly_last':str(m.index[-1].date())},'tests':{},'ou':{},'returns':{},'forecast':{},'rolling':{}}
    for p in (w,m):
        for k in ['P','G']:
            R['quality'][('weekly' if p is w else 'monthly')+'_max_accounting_residual_'+k]=float((p['gross_'+k]-p['net_'+k]-p['excise_'+k]-p['vat_'+k]).abs().max())
    # Primary formal inference on contiguous monthly data; weekly data are irregular.
    for name,p in [('full',m),('2005+',m.loc['2005':]),('pre2012',m.loc[:'2011-12']),('2012-2021',m.loc['2012':'2021']),('2022+',m.loc['2022':])]:
        for kind in ['gross','net','fixed']:
            key=name+'_'+kind; R['tests'][key]=tests(p,kind,2,6); R['ou']['monthly_'+key]=ou(p,kind); R['returns']['monthly_'+key]=describe(p,kind)
    # Weekly exact-time OU is an auxiliary fit treating averages as point observations.
    for name,p in [('full',w),('pre2012',w.loc[:'2011']),('2012-2021',w.loc['2012':'2021']),('2022+',w.loc['2022':])]:
        for kind in ['gross','net','fixed']:
            R['ou']['weekly_'+name+'_'+kind]=ou(p,kind); R['returns']['weekly_'+name+'_'+kind]=describe(p,kind)
    for kind in ['gross','net','fixed']:
        R['forecast'][kind],d=forecast(m,kind); d.to_csv(out/('forecast_'+kind+'.csv'),index=False)
        x=np.log(m[kind+'_P']); y=np.log(m[kind+'_G']); b=x.rolling(120).cov(y)/x.rolling(120).var(); R['rolling'][kind]=dict(min=b.min(),max=b.max(),last=b.iloc[-1]);
        m['rolling_beta_'+kind]=b
    # Fiscal change: log gross increment minus log counterfactual using previous excise and previous effective VAT.
    for k in ['P','G']:
        cf=(w['net_'+k]+w['excise_'+k].shift())*(1+w['vat_rate_'+k].shift()); w['tax_effect_'+k]=np.log(w['gross_'+k]/cf)
    R['fiscal']={k:{'largest':{str(i.date()):float(v) for i,v in w['tax_effect_'+k].abs().nlargest(8).items()},'n_over_1pct':int((w['tax_effect_'+k].abs()>.01).sum())} for k in ['P','G']}
    w.to_csv(out/'weekly_clean.csv'); m.to_csv(out/'monthly_clean.csv'); (out/'results.json').write_text(json.dumps(R,indent=2,default=lambda x:float(x)))
    print(json.dumps({k:R[k] for k in ['quality','forecast','rolling','fiscal']},indent=2));
    for k,v in R['tests'].items(): print(k,v['n'], 'beta',round(v['dols_beta'],4),np.round(v['dols_ci'],4),'EG',round(v['eg'],4),'reverse',round(v['eg_reverse'],4),'ratio ADF KPSS',v['ratio'],'Johansen',np.round(v['johansen_trace'],2),np.round(v['johansen_crit95'],2))
    for k,v in R['ou'].items(): print(k, {a:round(b,5) for a,b in v.items()})
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--root',type=Path,default=Path('/mnt/data')); a.add_argument('--out',type=Path,default=Path(__file__).parent); z=a.parse_args(); main(z.root,z.out)
