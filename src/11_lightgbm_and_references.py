# LightGBM with all sources, ridge, persistence, physical model, unseen farms (Tables 7, B10)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, pickle, time, os, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
XA=pd.concat([pd.read_pickle(W+'XA3.pkl'),pd.read_pickle(W+'XAarea.pkl')],axis=1); okv=XA.ok.values==1; y=XA.tgt.values; date=XA.date.values; te=date>=np.datetime64('2025-12-01'); G=pd.read_csv(W+'G3.csv')
FOLD=[('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]; geo=['pt0','pf0','hr','cs','zen','lat','lon','farm']; h1=['d1','d7','x30','s7','y1','y2']
p=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=1)
S=lambda s:[f'{a}_{s}' for a in ('k','lw','t','pt','pf','dk')]; ar=lambda s:[f'{k}a{r}_{s}' for k in ('k','pt','pf') for r in (1,3)]
PH=S('G')+S('C')+S('I')+['c_G','s_I','q1_I','q9_I']+ar('G')+ar('C'); AI=S('A')+S('D')+S('E')+['c_A','s_E']+ar('A'); f=W+'PR4.pkl'; PR=pickle.load(open(f,'rb')) if os.path.exists(f) else {}      # predictions for every daylight hour (rows of XA3)
rm=lambda o:100*np.sqrt(np.nanmean((o-y)[te&okv]**2)); tick=lambda n,t:(pickle.dump(PR,open(f,'wb')),print(f'{n:34s} {rm(PR[n]):.3f} [{time.time()-t:.0f}s]',flush=True))
def lg(n,cols,seeds=3,trm=None,tem=None,cat=True):
    if n in PR: return
    t=time.time(); o=np.full(len(XA),np.nan)
    for a,b in FOLD:
        tr=okv&(date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=1))); k=(date>=np.datetime64(a))&(date<np.datetime64(b)); q=0
        for sd in range(seeds): q=q+np.clip(lgb.LGBMRegressor(**p,random_state=sd).fit(XA.loc[tr,cols],y[tr],categorical_feature=['farm'] if cat else 'auto').predict(XA.loc[k,cols]),0,1.1)/seeds
        o[k]=q
    PR[n]=o.astype('float32'); tick(n,t)
lg('LightGBM all sources',geo+h1+PH+AI); lg('LightGBM physics only',geo+h1+PH); lg('LightGBM AI only',geo+h1+AI)
# simple references --------------------------------------------------------------------------------------------
t=time.time(); fa=XA.farm.values; tr=okv&(date<np.datetime64('2025-11-30')); rat=pd.Series(y[tr]).groupby(fa[tr]).sum()/pd.Series(XA.pt0.values[tr]).groupby(fa[tr]).sum(); cl=pd.Series(fa).map(rat).values*XA.pt0.values; per=XA.d1.fillna(XA.d7).values*XA.pt0.values; u=(per-cl)[tr]; al=(u*(y-cl)[tr]).sum()/(u*u).sum(); PR['Climatology + persistence']=np.where(te,np.clip(al*per+(1-al)*cl,0,1.1),np.nan); tick('Climatology + persistence',t); PR['Persistence']=np.where(te,np.clip(per,0,1.1),np.nan); tick('Persistence',t)
def perfarm(n,cols,mk):
    if n in PR: return
    t=time.time(); o=np.full(len(XA),np.nan); Z=np.nan_to_num(XA[cols].values)
    for a,b in FOLD:
        tr=okv&(date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=1))); k=(date>=np.datetime64(a))&(date<np.datetime64(b))
        for j in range(len(G)):
            q=tr&(fa==j); r=k&(fa==j)
            if q.sum()>100 and r.any(): o[r]=np.clip(mk().fit(Z[q],y[q]).predict(Z[r]),0,1.1)
    PR[n]=o.astype('float32'); tick(n,t)
rdg=lambda:make_pipeline(StandardScaler(),RidgeCV(np.logspace(-1,4,8)))
perfarm('Physical PV model + linear fit',['pt_I','pf_I'],rdg); perfarm('Ridge, one per farm',['pt0','cs','zen']+PH+[c for c in AI if not c.endswith(('_D','_E'))],rdg)
# unseen farms: no local data at all; stage-2/unit-2 sisters stay in the same group ------------------------------
site=G.name.str.replace(r'\s*(One|Two|[0-9]+)$','',regex=True).str.strip(); gr=pd.factorize(site)[0]; per_=np.random.default_rng(1).permutation(gr.max()+1)%5; fg=per_[gr][fa]; z0=['pt0','pf0','hr','cs','zen','lat','lon']
for n,c in {'Unseen farm, all sources':PH+AI,'Unseen farm, GFS':S('G')+['c_G'],'Unseen farm, IFS ens. mean':S('I'),'Unseen farm, AIFS single':S('A')}.items():
    if n in PR: continue
    t=time.time(); o=np.full(len(XA),np.nan)
    for j in range(5):
        for a,b in FOLD:
            tr=okv&(date<np.datetime64(pd.Timestamp(a)-pd.Timedelta(days=1)))&(fg!=j); k=(date>=np.datetime64(a))&(date<np.datetime64(b))&(fg==j); o[k]=np.clip(lgb.LGBMRegressor(**p,random_state=0).fit(XA.loc[tr,z0+c],y[tr]).predict(XA.loc[k,z0+c]),0,1.1)
    PR[n]=o.astype('float32'); tick(n,t)
print('DONE')
