# Weather-model update: remedies (Table 9)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time
X=pd.concat([pd.read_pickle(W+'XA3.pkl'),pd.read_pickle(W+'XAarea.pkl')],axis=1); X=X[X.ok==1].reset_index(drop=True); y=X.tgt.values; X['newver']=(X.date>='2026-05-14').astype('float32'); d=X.date; te=(d>='2026-06-01').values
S=lambda s:[f'{a}_{s}' for a in ('k','lw','t','pt','pf','dk')]; ar=lambda s:[f'{k}a{r}_{s}' for k in ('k','pt','pf') for r in (1,3)]; c0=['pt0','pf0','hr','cs','zen','lat','lon','farm','d1','d7','x30','s7','y1','y2']+S('G')+S('C')+S('I')+['c_G','s_I','q1_I','q9_I']+ar('G')+ar('C')+S('A')+S('D')+S('E')+['c_A','s_E']+ar('A')
p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=1); V=pickle.load(open(W+'version.pkl','rb')); t=time.time()
q3=[('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]; mo=[(str(a.date()),str((a+pd.offsets.MonthBegin(1)).date())) for a in pd.date_range('2026-06-01','2026-11-01',freq='MS')]
for lab,F_,c in (('quarterly retraining',q3,c0),('monthly + version flag',mo,c0+['newver'])):
    o=np.full(len(X),np.nan)
    for a,b in F_: tr=(d<pd.Timestamp(a)-pd.Timedelta(days=1)).values; k=((d>=a)&(d<b)).values; o[k]=np.clip(lgb.LGBMRegressor(**p,random_state=0).fit(X.loc[tr,c],y[tr],categorical_feature=['farm']).predict(X.loc[k,c]),0,1.1)
    V['PV'][('All sources (LightGBM)',lab)]=o[te]; print(lab,round(100*np.sqrt(np.mean((o-y)[te]**2)),2),round(time.time()-t),flush=True)
pickle.dump(V,open(W+'version.pkl','wb')); print('DONE')
