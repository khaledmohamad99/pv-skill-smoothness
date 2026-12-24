# Great Britain and Egypt (Table B11)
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
gb=pd.read_pickle(W+'gb.pkl'); gb['y']=gb.mw/gb.capmw; ser=gb.pivot(index='h',columns='pes',values='y'); q=PT[PT.set=='GB']; ids=list(q.id); ser=ser[[int(k) for k in ids]]
XG=build(ids,q.lat.values,q.lon.values,range(3,22),ser,False); XG['capmw']=gb.groupby('pes').capmw.last().values[XG.farm]; print('GB rows',len(XG),'regions',XG.farm.nunique()); OUT['GB']=(XG,test(XG,'GB'))

# single-run physics with area averaging needs neighbour cells that were not downloaded for Britain: ensemble-size test instead
mem=R['C']['sw']*0; m=load('ifs_sw_mem').astype('float32')[:,1:]
def ens(X,ids,lat,lon,HR,name):
    ix=[PT.index[(PT.id==str(d))][0] for d in ids]; g=geometry(np.asarray(lat),np.asarray(lon),np.asarray(HR)+24,nR); y=X.y.values; date=X.date.values; te=date>=np.datetime64('2025-12-01'); hh=X.hr.values-HR[0]; o={}
    loc=['pf0','hr','cs','zen','farm','d1','d7','x30','y2']
    for n,(sw,st,b) in {**{f'IFS {N} runs':(m[:,:,:N].mean(2),3,'I' if N==51 else 'C') for N in (1,3,5,10,20,51)},'AIFS single':(R['A']['sw'],6,'A')}.items():
        q=source(dict(step=st,sw=sw,lw=R[b]['lw'],t=R[b]['t']),g,ix,nR,tracker=False); Z=X[loc].copy(); Z['k']=q['k'][X.farm.values,X.i.values,hh]; Z['pf']=q['pf'][X.farm.values,X.i.values,hh]; Z['dk']=Z.k.groupby([X.farm,X.i]).transform('mean'); r=np.zeros(len(X)); r[~te]=np.nan
        for a,b_ in FOLD:
            tr=date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=2)); k=(date>=np.datetime64(a))&(date<np.datetime64(b_))
            for sd in range(3): r[k]+=np.clip(lgb.LGBMRegressor(**P,random_state=sd).fit(Z[tr],y[tr],categorical_feature=['farm']).predict(Z[k]),0,1.2)/3
        o['ens|'+n]=r; print(name,n,round(100*np.sqrt(np.mean((r-y)[te]**2)),3),flush=True)
    return o
OUT['GB'][1].update(ens(XG,ids,q.lat.values,q.lon.values,list(range(3,22)),'GB'))
# Egypt: satellite irradiance (NASA POWER) as target
C=W+''; qe=PT[PT.set=='EG']; S_={}
for n in qe.id: p_=pd.read_csv(C+'power_'+n.replace(' ','_')+'.csv',index_col=0,parse_dates=True).replace(-999,np.nan); S_[n]=p_.ALLSKY_SFC_SW_DWN/1000
se=pd.DataFrame(S_); XE=build(list(qe.id),qe.lat.values,qe.lon.values,range(3,17),se,False); print('EG rows',len(XE),XE.date.max()); OUT['EG']=(XE,test(XE,'EG')); OUT['EG'][1].update(ens(XE,list(qe.id),qe.lat.values,qe.lon.values,list(range(3,17)),'EG'))
pickle.dump(OUT,open(W+'ext.pkl','wb')); print('DONE',round(time.time()-t0))
