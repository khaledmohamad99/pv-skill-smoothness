# Fair comparison of the weather models (Table 5, B1, B2)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time, os, warnings; warnings.filterwarnings('ignore')
X=pd.read_pickle(W+'XA3.pkl'); X=X[X.ok==1].reset_index(drop=True); y=X.tgt.values; te=(X.date>='2025-12-01').values; date=X.date.values
FOLD=[('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]
geo=['pt0','pf0','hr','cs','zen','lat','lon','farm']; h1=['d1','d7','x30','s7','y1','y2']; h2=[c+'_2' for c in h1]
p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=2)
S=lambda s,v=('k','lw','t','pt','pf','dk'),z='':[f'{a}{z}_{s}' for a in v]
rad=('k','pt','pf','dk'); CF={}
CF['No weather model']=geo+h1
for s,n in dict(G='GFS',C='IFS single',I='IFS ens. mean',A='AIFS single').items():
    CF[f'eq|{n}']=geo+h1+S(s); CF[f'rad|{n}']=geo+h1+S(s,rad); CF[f'2d|{n}']=geo+h2+S(s,z='L')
    if s!='A': CF[f'6h|{n}']=geo+h1+S(s,z='6')
for s,n in dict(C='IFS single',I='IFS ens. mean',A='AIFS single',D='AIFS ens. one member',E='AIFS ens. mean').items(): CF[f'jul|{n}']=geo+h1+S(s)
best=dict(G=S('G')+['c_G'],C=S('C'),I=S('I')+['s_I','q1_I','q9_I'],A=S('A')+['c_A'],D=S('D'),E=S('E')+['s_E'])
CF['comb|Physics models']=geo+h1+best['G']+best['C']+best['I']; CF['comb|AI models']=geo+h1+best['A']+best['D']+best['E']; allf=sum(best.values(),[])
CF['comb|All']=geo+h1+allf; lag=[f'{a}L_{s}' for s in 'GCIAE' for a in ('k','pt')]; CF['comb|All + earlier runs']=geo+h1+allf+lag
CF['2d|All']=geo+h2+sum([S(s,z='L') for s in 'GCIADE'],[])
f=W+'PR3.pkl'; PR=pickle.load(open(f,'rb')) if os.path.exists(f) else {}
for n,cols in CF.items():
    if n in PR: continue
    t=time.time(); o=np.zeros(len(X)); o[~te]=np.nan; mk=X.k_E.notna().values if n.startswith('jul|') else np.ones(len(X),bool)
    for a,b in FOLD:
        tr=(date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=1)))&mk; k=(date>=np.datetime64(a))&(date<np.datetime64(b))
        for sd in range(3): o[k]+=np.clip(lgb.LGBMRegressor(**p,random_state=sd).fit(X.loc[tr,cols],y[tr],categorical_feature=['farm']).predict(X.loc[k,cols]),0,1.1)/3
    PR[n]=o.astype('float32'); pickle.dump(PR,open(f,'wb')); print(f'{n:34s} {100*np.sqrt(np.mean((o-y)[te]**2)):.2f}  [{time.time()-t:.0f}s]',flush=True)
print('DONE')
