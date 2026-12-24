# The five models on October and November 2025, LightGBM and Table B7
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
exec(open(SRC+'netdata.py').read()); import lightgbm as lgb
a_,b_='2025-10-01','2025-12-01'; O=pickle.load(open(W+'valcomb.pkl','rb'))
S=lambda s:[f'{a}_{s}' for a in ('k','lw','t','pt','pf','dk')]; ar=lambda s:[f'{k}a{r}_{s}' for k in ('k','pt','pf') for r in (1,3)]
cols=['pt0','pf0','hr','cs','zen','lat','lon','farm','d1','d7','x30','s7','y1','y2']+S('G')+S('C')+S('I')+['c_G','s_I','q1_I','q9_I']+ar('G')+ar('C')+S('A')+S('D')+S('E')+['c_A','s_E']+ar('A')
pp=dict(n_estimators=300,learning_rate=.04,num_leaves=63,min_child_samples=500,reg_lambda=10,subsample=.7,subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=1)
k=X.ok.values==1; tr=k&(X.date.values<np.datetime64('2025-09-30')); va=k&(X.date.values>=np.datetime64(a_))&(X.date.values<np.datetime64(b_)); q=0
for sd in range(2): q=q+np.clip(lgb.LGBMRegressor(**pp,random_state=sd).fit(X.loc[tr,cols],X.tgt.values[tr],categorical_feature=['farm']).predict(X.loc[va,cols]),0,1.1)/2
M=np.zeros((nD,15),'float32'); M[inv[va],hh[va]]=q; O['LightGBM']=M
m=(D.m.numpy()>0)&np.isin(np.arange(nD),ixall(a_,b_))[:,None]; Y=D.y.numpy()[m]
O['Combined forecast, equal average of the five']=np.mean([O[k] for k in ('Gate','CNNLSTM','TiDE','Transformer','LightGBM')],0)
# weekly resampling
X=pd.read_pickle(W+'XA3.pkl'); uk=np.unique(X.farm.values*10000+X.i.values); wk=((uk%10000)//7)[:,None].repeat(15,1)[m]; wk-=wk.min(); n=wk.max()+1; I=np.random.default_rng(0).integers(0,n,(2000,n)); L={k:np.bincount(wk,(v[m]-Y)**2,n) for k,v in O.items()}
nm={'Gate':'Trust-gate network','CNNLSTM':'CNN-LSTM','TiDE':'TiDE','Transformer':'Transformer','LightGBM':'LightGBM'}; c=L['Combined forecast, equal average of the five']; r=[]
for k in O:
    g=100*(1-np.sqrt(c.sum()/L[k].sum())); q=np.percentile(100*(1-np.sqrt(c[I].sum(1)/L[k][I].sum(1))),[2.5,97.5]); r.append({'Model, all sources':nm.get(k,k),'Error, Oct-Nov 2025 (RMSE, %)':round(float(100*np.sqrt(L[k].sum()/m.sum())),2),'Combined forecast: error reduction, % [95% CI]':'reference' if k.startswith('Comb') else f'{g:.1f} [{q[0]:.1f}, {q[1]:.1f}]'})
t=pd.DataFrame(r); print(t.to_string()); pickle.dump(t,open(W+'valcomb_t.pkl','wb')); print('weeks',n)
