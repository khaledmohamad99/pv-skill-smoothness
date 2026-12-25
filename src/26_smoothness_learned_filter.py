# A stronger smoothing reference: the calibration sees one IFS run averaged over ten areas (1 x 1 to 25 x 25 cells) at once
# and learns how much smoothing each situation needs. AIFS with the same ten areas is the control. Quarterly and adapted calibration (Table 6, B3).
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time; from feat import *
G=pd.read_csv(W+'G3.csv'); ix=[PT.index[PT.id==d][0] for d in G.duid]; HR=np.arange(5,20); L=HR+14; nR=len(RUN)-1; g=geometry(G.lat.values,G.lon.values,L,nR); R=raw()
X=pd.read_pickle(W+'XA3.pkl'); X=X[X.ok==1].reset_index(drop=True); y=X.tgt.values; date=X.date.values; fa,ii,hh=X.farm.values,X.i.values,X.hr.values-5
FIRST={0:'2026-05-14',1:'2026-05-15'}; Q=[('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]
MO=[(str(a.date()),str((a+pd.offsets.MonthBegin(1)).date())) for a in pd.date_range('2026-06-01','2026-11-01',freq='MS')]; geo=['pt0','pf0','hr','cs','zen','lat','lon','farm']; LOC={0:geo+['d1','d7','x30','s7','y1','y2'],1:geo+['d1_2','d7_2','x30_2','s7_2','y1_2','y2_2']}
p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=2)
f=W+'PR5.pkl'; PR=pickle.load(open(f,'rb')) if os.path.exists(f) else {}; full=lambda a:(lambda z:(z.__setitem__((slice(None),slice(None),ix),a),z)[1])(np.full(a.shape[:2]+(len(PT),),np.nan,'float32'))
def job(name,step,F,base,lag):
    if name in PR: return
    t=time.time(); Z=X[LOC[lag]].copy()
    for j,r in enumerate(rad):
        o=source(dict(step=step,sw=full(F[:,1:,:,j]),lw=R[base]['lw'],t=R[base]['t']),g,ix,nR,lag=lag); Z[f'k{r}']=o['k'][fa,ii,hh]
        if r in (0,3,8): Z[f'pt{r}'],Z[f'pf{r}']=o['pt'][fa,ii,hh],o['pf'][fa,ii,hh]; Z[f'dk{r}']=Z[f'k{r}'].groupby([X.farm,X.i]).transform('mean')
    out=[]
    for FO,flag in ((Q,0),(MO,1)):
        if flag: Z['newver']=(X.date>=FIRST[lag]).astype('float32').values
        q=np.full(len(X),np.nan)
        for a,b in FO:
            tr=date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=1)); k=(date>=np.datetime64(a))&(date<np.datetime64(b)); q[k]=0
            for sd in range(3): q[k]+=np.clip(lgb.LGBMRegressor(**p,random_state=sd).fit(Z[tr],y[tr],categorical_feature=['farm']).predict(Z[k]),0,1.1)/3
        out.append(q.astype('float32'))
    PR[name]=dict(quarterly=out[0],adapted=np.where(np.isnan(out[1]),out[0],out[1])); pickle.dump(PR,open(f,'wb')); e=lambda q:100*np.sqrt(np.nanmean((q-y)**2)); print(f"{name:22s} quarterly {e(PR[name]['quarterly']):.2f} adapted {e(PR[name]['adapted']):.2f} [{time.time()-t:.0f}s]",flush=True)
A,C=np.load(W+'wide_A.npz'),np.load(W+'wide_C.npz'); rad=[int(v) for v in C['rad']]; A,C=A['m'],C['m']
for lag,pre in ((0,'1d'),(1,'2d')): job(f'{pre}|IFS learned filter',3,C,'C',lag)
for lag,pre in ((0,'1d'),(1,'2d')): job(f'{pre}|AIFS learned filter',6,A,'A',lag)
print('DONE')
