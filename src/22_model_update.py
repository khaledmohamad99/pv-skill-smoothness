# Weather-model update: first test
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time
X=pd.read_pickle(W+'XA3.pkl'); X=X[X.ok==1].reset_index(drop=True); y=X.tgt.values; UP=pd.Timestamp('2026-05-14'); X['newver']=(X.date>=UP).astype('float32'); d=X.date
geo=['pt0','pf0','hr','cs','zen','lat','lon','farm','d1','d7','x30','s7','y1','y2']; S=lambda s:geo+[f'{a}_{s}' for a in ('k','lw','t','pt','pf','dk')]; p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=1); PV={}
te=(d>='2026-06-01').values; q3=[('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]; mo=[(str(a.date()),str((a+pd.offsets.MonthBegin(1)).date())) for a in pd.date_range('2026-06-01','2026-11-01',freq='MS')]
for s,n in (('A','AIFS single'),('C','IFS single'),('I','IFS ens. mean')):
    for lab,F_,flag,wt in (('quarterly retraining',q3,0,1),('monthly retraining',mo,0,1),('monthly + version flag',mo,1,1),('monthly + version flag, new-version days weigh 5x',mo,1,5)):
        o=np.full(len(X),np.nan); t=time.time(); c=S(s)+(['newver'] if flag else [])
        for a,b in F_:
            tr=(d<pd.Timestamp(a)-pd.Timedelta(days=1)).values; k=((d>=a)&(d<b)).values; w=np.where(X.newver.values[tr]==1,wt,1.); o[k]=np.clip(lgb.LGBMRegressor(**p,random_state=0).fit(X.loc[tr,c],y[tr],sample_weight=w,categorical_feature=['farm']).predict(X.loc[k,c]),0,1.1)
        PV[(n,lab)]=o[te]; print(f'{n:14s} {lab:50s} {100*np.sqrt(np.mean((o-y)[te]**2)):.2f} [{time.time()-t:.0f}s]',flush=True)
pickle.dump(dict(PV=PV,i=X.i.values[te],y=y[te]),open(W+'version.pkl','wb')); print('DONE')
