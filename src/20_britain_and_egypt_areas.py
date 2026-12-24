# Great Britain and Egypt, area averages (Table B11)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, time, pickle; from feat import *
t0=time.time(); nR=len(RUN)-1; I=RUN[:nR]; R=raw(); OUT={}
FOLD=[('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]
def build(ids,lat,lon,HR,ser,tracker):          # HR: UTC hours of the target day; forecast issued the day before after the 00 UTC run
    ix=[PT.index[(PT.id==str(d))][0] for d in ids]; L=np.asarray(HR)+24; g=geometry(np.asarray(lat),np.asarray(lon),L,nR); D={}; s0=slice(L[0]-g['h0'],L[-1]-g['h0']+1); D['cs']=g['CS'].mean(1)[...,s0]; D['zen']=g['Z'].mean(1)[...,s0]; b=poa(g,np.ones_like(D['cs']),np.full_like(D['cs'],15.),False)[0]; D['pf0']=b
    for s in 'GCIADE':
        for n,v in source(R[s],g,ix,nR,tracker=False).items(): D[f'{n}_{s}']=v
        if s in 'GCI':
            for n,v in source(R[s],g,ix,nR,step6=True,tracker=False).items(): D[f'{n}6_{s}']=v
    n,nh=len(ids),len(HR); full=pd.DatetimeIndex((I.values[:,None]+np.timedelta64(24,'h')+np.asarray(HR)[None].astype('timedelta64[h]')).ravel()); arr=lambda sh:np.moveaxis(ser.reindex(full-pd.Timedelta(hours=sh)).values.reshape(nR,nh,n).astype('float32'),2,0)
    D['y']=arr(0); y2=arr(48); D['y2']=y2; e=np.maximum(b,.03); dl=y2.sum(2)/e.sum(2); dd=pd.DataFrame(dl.T); rep=lambda x:np.repeat(np.asarray(x,'float32')[:,:,None],nh,2); D['d1']=rep(dl); D['d7']=rep(dd.rolling(7,min_periods=2).mean().values.T); D['x30']=rep(dd.rolling(30,min_periods=4).quantile(.9).values.T)
    fi,ii,hh=np.meshgrid(np.arange(n),np.arange(nR),np.arange(nh),indexing='ij'); X=pd.DataFrame({k:v.ravel() for k,v in D.items()}); X['farm']=fi.ravel(); X['i']=ii.ravel(); X['hr']=np.asarray(HR)[hh.ravel()]; X['date']=I[X.i]+pd.Timedelta(days=1); X['lat']=np.asarray(lat)[X.farm]; X['lon']=np.asarray(lon)[X.farm]
    X=X[X.cs>20].dropna(subset=['y','k_G','k_A','k_I','x30','d7']).reset_index(drop=True)
    for s in 'GCIADE': X[f'dk_{s}']=X.groupby(['farm','i'])[f'k_{s}'].transform('mean')
    return X
P=dict(n_estimators=300,learning_rate=.04,num_leaves=31,min_child_samples=200,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=1)
def test(X,name):
    y=X.y.values; date=X.date.values; te=X.date.values>=np.datetime64('2025-12-01'); loc=['pf0','hr','cs','zen','farm','d1','d7','x30','y2']; S=lambda s,z='':[f'{a}{z}_{s}' for a in ('k','lw','t','pf')]+[f'dk_{s}']; ad=['c_G','c_A','s_I','q1_I','q9_I','s_E']
    C={'No weather model':loc,'GFS':loc+S('G'),'IFS single':loc+S('C'),'IFS ens. mean':loc+S('I'),'AIFS single':loc+S('A'),'Physics models':loc+S('G')+S('C')+S('I')+['c_G','s_I','q1_I','q9_I'],'All':loc+sum([S(s) for s in 'GCIADE'],[])+ad}
    o={}
    for n,c in C.items():
        q=np.zeros(len(X)); q[~te]=np.nan
        for a,b in FOLD:
            tr=date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=2)); k=(date>=np.datetime64(a))&(date<np.datetime64(b))
            for sd in range(3): q[k]+=np.clip(lgb.LGBMRegressor(**P,random_state=sd).fit(X.loc[tr,c],y[tr],categorical_feature=['farm']).predict(X.loc[k,c]),0,1.2)/3
        o[n]=q; print(name,f'{n:18s} {100*np.sqrt(np.mean((q-y)[te]**2)):.3f}',flush=True)
    return o

o=pickle.load(open(W+'ext.pkl','rb')); nb=np.load(W+'nbx_C.npy')[:,1:]; mask=(PT.set!='AU').values
for c,HR in (('GB',list(range(3,22))),('EG',list(range(3,17)))):
    X,res=o[c]; q=PT[PT.set==c]; ix=list(q.index); g=geometry(q.lat.values,q.lon.values,np.asarray(HR)+24,nR); y=X.y.values; date=X.date.values; te=date>=np.datetime64('2025-12-01'); hh=X.hr.values-HR[0]; loc=['pf0','hr','cs','zen','farm','d1','d7','x30','y2']
    for r in (1,2,3):
        sw=np.full(nb.shape[:2]+(len(PT),),np.nan,'float32'); sw[...,mask]=nb[...,r]; f=source(dict(step=3,sw=sw,lw=R['C']['lw'],t=R['C']['t']),g,ix,nR,tracker=False); Z=X[loc].copy(); Z['k']=f['k'][X.farm.values,X.i.values,hh]; Z['pf']=f['pf'][X.farm.values,X.i.values,hh]; Z['dk']=Z.k.groupby([X.farm,X.i]).transform('mean'); v=np.zeros(len(X)); v[~te]=np.nan
        for a_,b_ in FOLD:
            tr=date<np.datetime64(pd.Timestamp(a_)-pd.Timedelta(days=2)); k=(date>=np.datetime64(a_))&(date<np.datetime64(b_))
            for sd in range(3): v[k]+=np.clip(lgb.LGBMRegressor(**P,random_state=sd).fit(Z[tr],y[tr],categorical_feature=['farm']).predict(Z[k]),0,1.2)/3
        res[f'ens|IFS {2*r+1}x{2*r+1} area']=v; print(c,r,round(100*np.sqrt(np.mean((v-y)[te]**2)),3),flush=True)
pickle.dump(o,open(W+'ext.pkl','wb')); print('DONE')
