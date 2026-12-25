# The same months in 2025 and 2026 (Table B12)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time
X=pd.concat([pd.read_pickle(W+'XA3.pkl'),pd.read_pickle(W+'XAarea.pkl')],axis=1); X=X[X.ok==1].reset_index(drop=True); X['dka3_C']=X.groupby(['farm','i']).ka3_C.transform('mean'); y=X.tgt.values
geo=['pt0','pf0','hr','cs','zen','lat','lon','farm','d1','d7','x30','s7','y1','y2']; S=lambda s:geo+[f'{a}_{s}' for a in ('k','pt','pf','dk')]; C={'GFS':S('G'),'IFS single':S('C'),'IFS 7x7 area':geo+['ka3_C','pta3_C','pfa3_C','dka3_C'],'IFS ens. mean':S('I'),'AIFS single':S('A')}
p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=300,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=1); OUT={}
for nm,a,b in (('2025: 13 May - 30 Nov','2025-05-13','2025-12-01'),('2026: 13 May - 30 Nov','2026-05-14','2026-12-01')):   # same season, same length, trained only inside the period
    m=np.where((X.date>=a)&(X.date<b))[0]; Z=X.iloc[m]; blk=((Z.date-pd.Timestamp(a)).dt.days//10).values; day=(Z.date-pd.Timestamp(a)).dt.days.values; P={n:np.zeros(len(m)) for n in C}; t=time.time()
    for f in range(5):
        te=blk%5==f; near=np.zeros(day.max()+3,bool)
        for d in np.unique(day[te]): near[max(d-1,0):d+2]=True          # drop the days next to each test block from training
        tr=~te&~near[day]
        for n,c in C.items():
            for sd in (0,1): P[n][te]+=np.clip(lgb.LGBMRegressor(**p,random_state=sd).fit(Z.loc[tr,c],y[m][tr],categorical_feature=['farm']).predict(Z.loc[te,c]),0,1.1)/2
    w=day//7; nw=w.max()+1; l={n:np.bincount(w,(v-y[m])**2,nw) for n,v in P.items()}; c_=np.bincount(w,minlength=nw); I=np.random.default_rng(0).integers(0,nw,(2000,nw)); g=lambda a_,b_:[round(float(q),1) for q in (100*(1-np.sqrt(l[a_].sum()/l[b_].sum())),*np.percentile(100*(1-np.sqrt(l[a_][I].sum(1)/l[b_][I].sum(1))),[2.5,97.5]))]
    r={n:round(float(100*np.sqrt(v.sum()/c_.sum())),2) for n,v in l.items()}; OUT[nm]=dict(rmse=r,hours=len(m),**{'AIFS vs '+n:g('AIFS single',n) for n in C if n!='AIFS single'},area_vs_single=g('IFS 7x7 area','IFS single')); print(nm,OUT[nm],round(time.time()-t),flush=True)
pickle.dump(OUT,open(W+'season.pkl','wb'))
