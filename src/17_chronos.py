# Chronos-2 without training
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, torch, time; from chronos import BaseChronosPipeline
torch.set_num_threads(1); X=pd.read_pickle(W+'XA3.pkl')[['farm','date','hr','y','ok','pt0','pt_G','pt_I','pt_A','pt_E']]; X['h']=X.date+pd.to_timedelta(X.hr,'h'); full=pd.date_range('2025-03-01','2026-11-30 23:00',freq='h'); nF=X.farm.max()+1
cube={c:X.pivot(index='h',columns='farm',values=c).reindex(index=full,columns=range(nF)).fillna(0).values.astype('float32') for c in ('y','pt0','pt_G','pt_I','pt_A','pt_E')}   # nights and gaps = 0
okd=X[X.ok==1].groupby(['farm','date']).size(); days=pd.date_range('2025-12-01','2026-11-30')[::8]; pipe=BaseChronosPipeline.from_pretrained('amazon/chronos-2',device_map='cpu'); CTX=24*28; jobs=[]
for d in days:
    t=full.get_loc(d)                      # target day starts at t; issue time is 18:00 the day before = t-6
    for f in range(nF):
        if (f,d) in okd.index: jobs.append((f,d,t))
print(len(jobs),'farm-days',flush=True); cov=('pt0','pt_G','pt_I','pt_A','pt_E'); M=[];Q=[]; t0=time.time(); B=32
for k in range(0,len(jobs),B):
    inp=[]
    for f,d,t in jobs[k:k+B]: s=t-6; inp.append(dict(target=cube['y'][s-CTX:s,f],past_covariates={c:cube[c][s-CTX:s,f] for c in cov},future_covariates={c:cube[c][s:s+30,f] for c in cov}))
    q,m=pipe.predict_quantiles(inp,prediction_length=30,quantile_levels=[i/20 for i in range(1,20)],batch_size=512); Q+=[x.reshape(-1,30,19)[0,11:26].numpy() for x in q]; M+=[x.reshape(-1,30)[0,11:26].numpy() for x in m]
    if k%(B*10)==0: print(k,round(time.time()-t0),flush=True)
np.savez(W+'chronos.npz',f=np.array([j[0] for j in jobs]),d=np.array([j[1] for j in jobs],dtype='datetime64[D]'),M=np.array(M),Q=np.array(Q)); print('DONE')
