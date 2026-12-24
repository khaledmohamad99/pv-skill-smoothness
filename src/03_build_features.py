# Farm selection, target and all features
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, time; from feat import *
t0=time.time(); CUT=pd.Timestamp('2025-12-01')
H=pd.read_pickle(W+'hourly.pkl'); H['m']=H.h.dt.strftime('%Y-%m'); M=H[(H.h<CUT)&(H.h>='2025-03-01')].groupby(['DUID','m']).uigf.quantile(.985).unstack()
cap=M.max(axis=1); r=M.div(cap,axis=0); ok=(M.shape[1]==9)&M.notna().all(axis=1)&(r.min(axis=1)>.40)&(cap>10); F=pd.read_csv(W+'farms.csv')
sel=[d for d in F.duid if d in ok.index and ok[d]]; ix=[PT.index[PT.id==d][0] for d in sel]; G=F.set_index('duid').loc[sel].reset_index(); G['cap']=G.duid.map(cap); G.to_csv(W+'G3.csv',index=False); nF=len(G)
print('units with output before Dec 2025:',len(M),'| kept by the training-period-only rule:',nF,G.region.value_counts().to_dict(),'MW',round(G.cap.sum()))
HR=np.arange(5,20); L=HR+14; nR=len(RUN)-1; I=RUN[:nR]; g=geometry(G.lat.values,G.lon.values,L,nR); R=raw(); print('geometry',round(time.time()-t0)); D={}
s0=slice(L[0]-g['h0'],L[-1]-g['h0']+1); D['cs']=g['CS'].mean(1)[...,s0]; D['zen']=g['Z'].mean(1)[...,s0]; a,b=poa(g,np.ones_like(D['cs']),np.full_like(D['cs'],25.)); D['pt0'],D['pf0']=a,b
for s in 'GCIADE':
    for n,v in source(R[s],g,ix,nR).items(): D[f'{n}_{s}']=v
    if s in 'GCI':
        for n,v in source(R[s],g,ix,nR,step6=True).items(): D[f'{n}6_{s}']=v
    for n,v in source(R[s],g,ix,nR,lag=1).items(): D[f'{n}L_{s}']=v      # run started one day earlier, same valid hours (= two-day-ahead forecast)
print('sources',round(time.time()-t0))
piv=lambda c:H.pivot(index='h',columns='DUID',values=c).reindex(columns=sel)
P,PM,PC=piv('uigf'),piv('mw'),piv('cut'); full=pd.DatetimeIndex((I.values[:,None]+np.timedelta64(24,'h')+HR[None].astype('timedelta64[h]')).ravel()); arr=lambda X,sh:np.moveaxis(X.reindex(full-pd.Timedelta(hours=sh)).values.reshape(nR,15,nF).astype('float32'),2,0); c3=G.cap.values[:,None,None]
SG=pd.read_pickle(W+'scada_sig.pkl'); el=SG['ELAV'].unstack().reindex(columns=sel); lc=SG['LOCL'].unstack().reindex(columns=sel); q=(el.index.hour>=9)&(el.index.hour<=14)&(el.index<CUT); V=((el>=.9*el[q].quantile(.98))|el.isna().all().values)&((lc>=.9*G.cap.values)|lc.isna().all().values); va=lambda sh:np.moveaxis(V.reindex(full-pd.Timedelta(hours=sh)).fillna(False).values.astype(bool).reshape(nR,15,nF),2,0)
D['y']=arr(P,0)/c3; D['ym']=arr(PM,0)/c3; D['cut']=arr(PC,0); D['ok']=va(0).astype('float32'); e=np.maximum(D['pt0'],.05); rep=lambda x:np.repeat(np.asarray(x,'float32')[:,:,None],15,2)
def hist(day,suf):                 # farm history known at 18:00 on the issue day; day=1: issue on T-1, day=2: issue on T-2
    y1=np.where(va(24*day),arr(P,24*day)/c3,np.nan); y1[:,:,HR>=18]=np.nan; y2=np.where(va(24*day+24),arr(P,24*day+24)/c3,np.nan); w=np.isfinite(y1)&(e>.1); w[:,:,13:]=False
    n=np.where(w,y1,0).sum(2); d=np.where(w,e,0).sum(2); dl=np.where(w.sum(2)>=6,n/np.maximum(d,.1),np.nan); dd=pd.DataFrame(dl.T)
    for nme,v in dict(d1=dl,d7=dd.rolling(7,min_periods=2).mean().ffill().values.T,x30=dd.rolling(30,min_periods=4).quantile(.9).ffill().values.T,s7=dd.rolling(7,min_periods=3).std().ffill().values.T).items(): D[nme+suf]=rep(v)
    D['y1'+suf]=y1; D['y2'+suf]=y2
hist(1,''); hist(2,'_2'); fi,ii,hh=np.meshgrid(np.arange(nF),np.arange(nR),np.arange(15),indexing='ij')
X=pd.DataFrame({k:np.asarray(v,'float32').ravel() for k,v in D.items()}); X['farm']=fi.ravel(); X['i']=ii.ravel(); X['hr']=HR[hh.ravel()]; X['date']=I[X.i]+pd.Timedelta(days=1); X['lat']=G.lat.values[X.farm]; X['lon']=G.lon.values[X.farm]; X=X[X.cs>20]
base=X.dropna(subset=['y','ym','k_G','k_A','k_I','kL_G','kL_A','kL_I','x30','d7','x30_2','d7_2']); print('daylight hours',len(X),'| plant fully available',round(base.ok.mean(),3)); XA=base.reset_index(drop=True); XA['tgt']=np.where(XA.cut==0,XA.ym,XA.y).clip(0,1.1); XA['cap']=G.cap.values[XA.farm]
for s in 'GCIADE':
    for z in ('','L'): XA[f'dk{z}_{s}']=XA.groupby(['farm','i'])[f'k{z}_{s}'].transform('mean').astype('float32')
for s in 'GCI': XA[f'dk6_{s}']=XA.groupby(['farm','i'])[f'k6_{s}'].transform('mean').astype('float32')
XA.to_pickle(W+'XA3.pkl'); X=XA[XA.ok==1].reset_index(drop=True); te=(X.date>=CUT); print('rows used',len(X),'farms in test',X[te].farm.nunique(),'test hours',te.sum(),'test farm-days',X[te].groupby(['farm','i']).ngroups,'uncurtailed test',int((te&(X.cut==0)).sum()),X.date.min(),X.date.max(),'cols',X.shape[1],round(time.time()-t0)); print(X.isna().mean()[lambda s:s>.001].round(3).to_dict())
