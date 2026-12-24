# Averages over 3 x 3 and 7 x 7 cells as extra features
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, lightgbm as lgb, time; from feat import *
G=pd.read_csv(W+'G3.csv'); ix=[PT.index[PT.id==d][0] for d in G.duid]; HR=np.arange(5,20); nR=len(RUN)-1; g=geometry(G.lat.values,G.lon.values,HR+14,nR); R=raw(); XA=pd.read_pickle(W+'XA3.pkl'); fa,ii,hh=XA.farm.values,XA.i.values,XA.hr.values-5; full=lambda a:(lambda z:(z.__setitem__((slice(None),slice(None),ix),a),z)[1])(np.full(a.shape[:2]+(len(PT),),np.nan,'float32')); N={}
for s,st in (('C',3),('A',6),('G',1)):
    a=np.load(W+f'nb_{s}.npy')
    for r in (1,3):
        v=a[...,r]; sw=np.clip(deacc(np.concatenate([v,np.zeros((len(v),61-v.shape[1],v.shape[2]),'float32')],1)),0,None)[:,:36] if s=='G' else v[:,1:]
        o=source(dict(step=st,sw=full(sw),lw=R[s]['lw'],t=R[s]['t']),g,ix,nR)
        for k in ('k','pt','pf'): N[f'{k}a{r}_{s}']=o[k][fa,ii,hh]
N=pd.DataFrame(N); N.to_pickle(W+'XAarea.pkl'); print(N.shape,N.isna().mean().max())
