# Negative controls of the version flag: the same flag for GFS, which had no major change in May 2026, and flags with a false date. June to November 2026, monthly refits, two seeds.
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time
X=pd.read_pickle(W+'XA3.pkl'); X=X[X.ok==1].reset_index(drop=True); y=X.tgt.values; d=X.date; te=(d>='2026-06-01').values
geo=['pt0','pf0','hr','cs','zen','lat','lon','farm','d1','d7','x30','s7','y1','y2']; p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=2); PV={}
mo=[(a,a+pd.offsets.MonthBegin(1)) for a in pd.date_range('2026-06-01','2026-11-01',freq='MS')]
for s,n in (('A','AIFS'),('G','GFS'),('C','IFS')):
    for lab,day in (('no flag',None),('flag 14 May','2026-05-14'),('false flag 1 Mar','2026-03-01'),('false flag 1 Jan','2026-01-01')):
        t=time.time(); o=np.full(len(X),np.nan); c=geo+[f'{a}_{s}' for a in ('k','lw','t','pt','pf','dk')]; Z=X[c].copy()
        if day: Z['flag']=(d>=day).astype('float32')
        for a,b in mo:
            tr=(d<a-pd.Timedelta(days=1)).values; k=((d>=a)&(d<b)).values; o[k]=0
            for sd in (0,1): o[k]+=np.clip(lgb.LGBMRegressor(**p,random_state=sd).fit(Z[tr],y[tr],categorical_feature=['farm']).predict(Z[k]),0,1.1)/2
        PV[(n,lab)]=o[te]; print(f'{n:5s} {lab:18s} {100*np.sqrt(np.mean((o-y)[te]**2)):.3f} [{time.time()-t:.0f}s]',flush=True)
        pickle.dump(dict(PV=PV,y=y[te],i=X.i.values[te]),open(W+'flag_tests.pkl','wb'))
