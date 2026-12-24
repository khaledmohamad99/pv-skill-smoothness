# Shared: national comparison with level correction
import sys; from config import SRC,W
def national(pred,start='2025-12-12'):     # pred: dict name -> array on XA rows (every daylight hour); returns hourly national table, all columns on the same hours
    Z=pd.read_pickle(W+'oper.pkl'); Z.index.names=['reg','h']; m=(XA.date>='2025-12-01').values; A=XA[m]; reg=G.region.values[A.farm]; h=A.date+pd.to_timedelta(A.hr,'h'); R=pd.concat([(pd.Series(v[m],index=A.index)*A.cap).groupby([reg,h]).sum().rename(k) for k,v in pred.items()],axis=1); R.index.names=['reg','h']; R=R.join(Z,how='inner').reset_index(); R['date']=R.h.dt.normalize(); o=[]
    for g,d in R.groupby('reg'):
        d=d.copy(); s=d.groupby('date')[['act','op']+list(pred)].sum()
        for k in list(pred)+['op']:        # level correction from the 21 days that end two days before the target day (fully known at 18:00 the day before)
            r=(s.act.rolling(21,min_periods=7).sum()/s[k].rolling(21,min_periods=7).sum()).shift(2); d[k+'_c']=d[k]*d.date.map(r)
        o.append(d)
    R=pd.concat(o); R=R[R.date>=start].dropna(); N=R.groupby('h')[['act','op','op_c']+[k+'_c' for k in pred]].sum(); N=N[R.groupby('h').size()==4]; return R,N
def natstats(N,col,cap):
    e=N[col]-N.act; w=((N.index.normalize()-N.index.normalize().min()).days//7).values; nw=w.max()+1; s=np.bincount(w,e**2,nw); c=np.bincount(w,minlength=nw); I=np.random.default_rng(0).integers(0,nw,(2000,nw)); b=np.sqrt(s[I].sum(1)/c[I].sum(1)); return dict(RMSE_MW=np.sqrt((e**2).mean()),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5),MAE_MW=e.abs().mean(),bias_MW=e.mean(),P95_abs_error_MW=e.abs().quantile(.95),P99_abs_error_MW=e.abs().quantile(.99),nRMSE_pct_of_max=100*np.sqrt((e**2).mean())/cap,missed_energy_GWh_per_year=e.abs().sum()/1000*365/N.index.normalize().nunique())
def natgain(N,a,b):
    w=((N.index.normalize()-N.index.normalize().min()).days//7).values; nw=w.max()+1; s,r=(np.bincount(w,(N[k]-N.act)**2,nw) for k in (a,b)); I=np.random.default_rng(0).integers(0,nw,(2000,nw)); g=100*(1-np.sqrt(s[I].sum(1)/r[I].sum(1))); return 100*(1-np.sqrt(s.sum()/r.sum())),*np.percentile(g,[2.5,97.5])
