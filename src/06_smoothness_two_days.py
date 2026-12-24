# Smoothness test two days ahead (Table B3)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time, os; from feat import *
G=pd.read_csv(W+'G3.csv'); ix=[PT.index[PT.id==d][0] for d in G.duid]; HR=np.arange(5,20); L=HR+14; nR=len(RUN)-1; g=geometry(G.lat.values,G.lon.values,L,nR); R=raw(); nF=len(G)
X=pd.read_pickle(W+'XA3.pkl'); X=X[X.ok==1].reset_index(drop=True); y=X.tgt.values; te=(X.date>='2025-12-01').values; date=X.date.values; fa,ii,hh=X.farm.values,X.i.values,X.hr.values-5
FOLD=[('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]; loc=['pt0','pf0','hr','cs','zen','lat','lon','farm','d1_2','d7_2','x30_2','s7_2','y1_2','y2_2']
p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=2)
f=W+'PR3c.pkl'; PR=pickle.load(open(f,'rb')) if os.path.exists(f) else {}; full=lambda a:(lambda z:(z.__setitem__((slice(None),slice(None),ix),a),z)[1])(np.full(a.shape[:2]+(len(PT),),np.nan,'float32'))
def job(name,step,sw,base):                # radiation features only, temperature from the same model
    if name in PR: return
    t=time.time(); o=source(dict(step=step,sw=sw,lw=R[base]['lw'],t=R[base]['t']),g,ix,nR,lag=1); Z=X[loc].copy()
    for k in ('k','pt','pf'): Z[k]=o[k][fa,ii,hh]
    Z['dk']=Z.k.groupby([X.farm,X.i]).transform('mean'); q=np.zeros(len(X)); q[~te]=np.nan
    for a,b in FOLD:
        tr=date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=1)); k=(date>=np.datetime64(a))&(date<np.datetime64(b))
        for sd in range(3): q[k]+=np.clip(lgb.LGBMRegressor(**p,random_state=sd).fit(Z[tr],y[tr],categorical_feature=['farm']).predict(Z[k]),0,1.1)/3
    PR[name]=q.astype('float32'); PR['sd|'+name]=float(np.nanstd(Z.k[te])); pickle.dump(PR,open(f,'wb')); print(f'{name:22s} {100*np.sqrt(np.mean((q-y)[te]**2)):.2f}  spread of clearness {PR["sd|"+name]:.4f} [{time.time()-t:.0f}s]',flush=True)

mem=load('ifs_sw_mem').astype('float32')[:,1:]
for N in (1,3,5,10,20,51): job(f'IFS {N} runs',3,mem[:,:,:N].mean(2),'I' if N==51 else 'C')
def cat(s):
    a,b=np.load(W+f'nb_{s}.npy'),np.load(W+f'nb2_{s}.npy'); return np.concatenate([a,b[:,1:]],1)
for s,st,nm in (('A',6,'AIFS'),('C',3,'IFS'),('G',1,'GFS')):
    a=cat(s)
    for r in ((0,3) if s!='C' else (1,2,3)): v=a[...,r]; sw=np.clip(deacc(v),0,None) if s=='G' else v[:,1:]; job(f'{nm} {2*r+1}x{2*r+1} area',st,full(sw),s)
print('DONE')
