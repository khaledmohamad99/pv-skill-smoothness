# Areas from 9 x 9 to 25 x 25 cells (Table B3)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time, os; from feat import *
# Smoothness test with wider areas (9x9 to 25x25 cells); same model, inputs and folds as exp_smooth.py. Also scored on Oct-Nov 2025 (trained to September) to choose the area before the test year.
G=pd.read_csv(W+'G3.csv'); ix=[PT.index[PT.id==d][0] for d in G.duid]; HR=np.arange(5,20); L=HR+14; nR=len(RUN)-1; g=geometry(G.lat.values,G.lon.values,L,nR); R=raw(); nF=len(G)
X=pd.read_pickle(W+'XA3.pkl'); X=X[X.ok==1].reset_index(drop=True); y=X.tgt.values; date=X.date.values; te=date>=np.datetime64('2025-12-01'); fa,ii,hh=X.farm.values,X.i.values,X.hr.values-5
FOLD=[('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]; geo=['pt0','pf0','hr','cs','zen','lat','lon','farm']; LOC={0:geo+['d1','d7','x30','s7','y1','y2'],1:geo+['d1_2','d7_2','x30_2','s7_2','y1_2','y2_2']}
p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=2)
f=W+'PR3w.pkl'; PR=pickle.load(open(f,'rb')) if os.path.exists(f) else {}; full=lambda a:(lambda z:(z.__setitem__((slice(None),slice(None),ix),a),z)[1])(np.full(a.shape[:2]+(len(PT),),np.nan,'float32'))
def job(name,step,sw,base,lag):
    if name in PR: return
    t=time.time(); o=source(dict(step=step,sw=sw,lw=R[base]['lw'],t=R[base]['t']),g,ix,nR,lag=lag); Z=X[LOC[lag]].copy()
    for k in ('k','pt','pf'): Z[k]=o[k][fa,ii,hh]
    Z['dk']=Z.k.groupby([X.farm,X.i]).transform('mean'); q=np.full(len(X),np.nan)
    for a,b in [('2025-10-01','2025-12-01')]+FOLD:
        tr=date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=1)); k=(date>=np.datetime64(a))&(date<np.datetime64(b)); q[k]=0
        for sd in range(3): q[k]+=np.clip(lgb.LGBMRegressor(**p,random_state=sd).fit(Z[tr],y[tr],categorical_feature=['farm']).predict(Z[k]),0,1.1)/3
    va=(date>=np.datetime64('2025-10-01'))&~te; e=lambda k:100*np.sqrt(np.mean((q-y)[k]**2)); PR[name]=q.astype('float32'); PR['va|'+name]=float(e(va)); pickle.dump(PR,open(f,'wb')); print(f'{name:24s} Oct-Nov 2025 {e(va):.2f}  test year {e(te):.2f}  spread of clearness {np.nanstd(Z.k[te]):.4f} [{time.time()-t:.0f}s]',flush=True)
A,C=np.load(W+'wide_A.npz'),np.load(W+'wide_C.npz'); rad=list(C['rad'])
for lag,pre in ((0,'1d'),(1,'2d')):
    for r in (0,3,4,5,6,8,10,12): job(f'{pre}|IFS {2*r+1}x{2*r+1}',3,full(C['m'][:,1:,:,rad.index(r)]),'C',lag)
    for r in (0,3,6,12): job(f'{pre}|AIFS {2*r+1}x{2*r+1}',6,full(A['m'][:,1:,:,rad.index(r)]),'A',lag)
print('DONE')
