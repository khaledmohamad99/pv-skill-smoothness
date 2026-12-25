# Smoothness test with monthly refits and a version flag (Table 6)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time, os; from feat import *
# Smoothness test repeated with a calibration that knows about the weather-model update of 12 May 2026:
# December to May as in exp_wide.py (quarterly refits); June to November with monthly refits and a version flag. Same radiation inputs, model and seeds.
G=pd.read_csv(W+'G3.csv'); ix=[PT.index[PT.id==d][0] for d in G.duid]; HR=np.arange(5,20); L=HR+14; nR=len(RUN)-1; g=geometry(G.lat.values,G.lon.values,L,nR); R=raw(); nF=len(G)
X=pd.read_pickle(W+'XA3.pkl'); X=X[X.ok==1].reset_index(drop=True); y=X.tgt.values; date=X.date.values; fa,ii,hh=X.farm.values,X.i.values,X.hr.values-5; FIRST={0:'2026-05-14',1:'2026-05-15'}   # first target day whose 00 UTC run came from the new versions (first new run: 06 UTC, 12 May), one and two days ahead
MO=[(str(a.date()),str((a+pd.offsets.MonthBegin(1)).date())) for a in pd.date_range('2026-06-01','2026-11-01',freq='MS')]; geo=['pt0','pf0','hr','cs','zen','lat','lon','farm','newver']; LOC={0:geo+['d1','d7','x30','s7','y1','y2'],1:geo+['d1_2','d7_2','x30_2','s7_2','y1_2','y2_2']}
p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=2)
f=W+'PR3f.pkl'; PR=pickle.load(open(f,'rb')) if os.path.exists(f) else {}; full=lambda a:(lambda z:(z.__setitem__((slice(None),slice(None),ix),a),z)[1])(np.full(a.shape[:2]+(len(PT),),np.nan,'float32')); lt=date>=np.datetime64('2026-06-01')
def job(name,step,sw,base,lag):
    if name in PR: return
    t=time.time(); o=source(dict(step=step,sw=sw,lw=R[base]['lw'],t=R[base]['t']),g,ix,nR,lag=lag); X['newver']=(X.date>=FIRST[lag]).astype('float32'); Z=X[LOC[lag]].copy()
    for k in ('k','pt','pf'): Z[k]=o[k][fa,ii,hh]
    Z['dk']=Z.k.groupby([X.farm,X.i]).transform('mean'); q=np.full(len(X),np.nan)
    for a,b in MO:
        tr=date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=1)); k=(date>=np.datetime64(a))&(date<np.datetime64(b)); q[k]=0
        for sd in range(3): q[k]+=np.clip(lgb.LGBMRegressor(**p,random_state=sd).fit(Z[tr],y[tr],categorical_feature=['farm']).predict(Z[k]),0,1.1)/3
    PR[name]=q.astype('float32'); pickle.dump(PR,open(f,'wb')); print(f'{name:20s} Jun-Nov 2026 {100*np.sqrt(np.mean((q-y)[lt]**2)):.2f} [{time.time()-t:.0f}s]',flush=True)
A,C=np.load(W+'wide_A.npz'),np.load(W+'wide_C.npz'); rad=list(C['rad']); mem=load('ifs_sw_mem').astype('float32')[:,1:]
for lag,pre in ((0,'1d'),(1,'2d')):
    for r in (0,3,4): job(f'{pre}|IFS {2*r+1}x{2*r+1}',3,full(C['m'][:,1:,:,rad.index(r)]),'C',lag)
    job(f'{pre}|AIFS 1x1',6,full(A['m'][:,1:,:,0]),'A',lag); job(f'{pre}|IFS 51 runs',3,mem.mean(2),'I',lag)
print('DONE')
