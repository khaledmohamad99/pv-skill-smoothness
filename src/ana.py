# Shared: loads the forecasts; bootstrap, Diebold-Mariano, model confidence set
import sys; from config import SRC,W
import numpy as np, pandas as pd, pickle, os, glob, warnings; warnings.filterwarnings('ignore'); from scipy import stats
pd.set_option('display.width',250,'display.max_columns',40)
XA=pd.read_pickle(W+'XA3.pkl')[['farm','i','hr','date','y','ym','cut','ok','tgt','pt0','cap','k_I','k_A','k_C','x30']]; okv=XA.ok.values==1; X=XA[okv].reset_index(drop=True); G=pd.read_csv(W+'G3.csv'); te=(X.date>='2025-12-01').values; T=X[te].reset_index(drop=True); y=T.tgt.values; unc=T.cut.values==0
P={}
for f in ('PR3','PR3b','PR3c'):
    if os.path.exists(W+f+'.pkl'):
        for k,v in pickle.load(open(W+f+'.pkl','rb')).items():
            if not isinstance(v,float): P[('2dS|' if f=='PR3c' else 'S|' if f=='PR3b' else '')+k]=np.asarray(v)[te]
if os.path.exists(W+'PR3w.pkl'):                # wider areas (9x9 to 25x25)
    for k,v in pickle.load(open(W+'PR3w.pkl','rb')).items():
        if not isinstance(v,float) and not k.endswith(('1x1','7x7')): P[('S|' if k[:2]=='1d' else '2dS|')+k[3:]+' area']=np.asarray(v)[te]
if os.path.exists(W+'PR4.pkl'):
    for k,v in pickle.load(open(W+'PR4.pkl','rb')).items(): P['M|'+k]=np.asarray(v)[okv][te]
key=T.farm.values*10000+T.i.values; hh=T.hr.values-5; QN={}; SEED={}
for f in glob.glob(W+'net_*.npz'):
    d=np.load(f); n=os.path.basename(f)[4:-4]; pos=np.searchsorted(d['uk'],key); P['N|'+n]=d['M'][pos,hh]; QN[n]=d['Q'][pos,hh]; SEED[n]=d['seeds']
    for k in d.files:
        if k.startswith('off_'): P[f'N|{n}|{k}']=d[k][pos,hh]
if 'N|Gate' in P and 'M|LightGBM all sources' in P: P['F|Proposed (gate + LightGBM)']=(P['N|Gate']+P['M|LightGBM all sources'])/2
i0=T.i.values-T.i.values.min(); wk=i0//7; nW=wk.max()+1; cnt=np.bincount(wk,minlength=nW).astype(float); RB=np.random.default_rng(0).integers(0,nW,(2000,nW))
def L2(n,m=None): e=(P[n]-y)**2; return e if m is None else np.where(m,e,0)
def ci(n,m=None):
    s=np.bincount(wk,L2(n,m),nW); c=cnt if m is None else np.bincount(wk,m.astype(float),nW); b=100*np.sqrt(s[RB].sum(1)/c[RB].sum(1)); return 100*np.sqrt(s.sum()/c.sum()),*np.percentile(b,[2.5,97.5])
def gain(a,b,m=None):                      # % lower RMSE of a than b, 95% interval by resampling whole weeks
    s,r=(np.bincount(wk,L2(n,m),nW) for n in (a,b)); g=100*(1-np.sqrt(s[RB].sum(1)/r[RB].sum(1))); return 100*(1-np.sqrt(s.sum()/r.sum())),*np.nanpercentile(g,[2.5,97.5])
def dm(a,b,lag=7):                         # Diebold-Mariano on daily mean loss, Newey-West variance with a lag of 7 days, t distribution (no small-sample factor)
    c=np.bincount(i0); d=(np.bincount(i0,L2(a)-L2(b))/np.maximum(c,1))[c>0]; n=len(d); u=d-d.mean(); v=u@u/n+2*sum((1-l/(lag+1))*(u[l:]@u[:-l])/n for l in range(1,lag+1)); s=d.mean()/np.sqrt(v/n); return s,2*stats.t.sf(abs(s),n-1)
def holm(p): p=np.asarray(p); o=np.argsort(p); q=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[o]); r=np.empty_like(q); r[o]=np.minimum(q,1); return r
def row(n): r=ci(n); return dict(nRMSE=r[0],lo=r[1],hi=r[2],nMAE=100*np.abs(P[n]-y).mean(),bias=100*(P[n]-y).mean(),nRMSE_uncurtailed=100*np.sqrt(((P[n]-y)[unc]**2).mean()))
def crps(q): t=np.arange(1,20)/20; e=y[:,None]-q; return 100*2*np.maximum(t*e,(t-1)*e).mean()   # average pinball loss over 19 quantiles x 2, % of capacity
def cover(q,a,b): return ((y>=q[:,a])&(y<=q[:,b])).mean(), 100*(q[:,b]-q[:,a]).mean()
def farmwins(a,b): e=pd.DataFrame(dict(f=T.farm,a=L2(a),b=L2(b))).groupby('f')[['a','b']].mean(); return int((e.a<e.b).sum()),len(e)
def mcs(names,B=1000,alpha=.05):           # model confidence set (Hansen et al.), Tmax, weekly blocks
    A=np.stack([np.bincount(wk,L2(n),nW)/cnt.mean() for n in names],1); idx=RB[:B]; S=list(range(len(names))); pv={}; pmax=0
    while len(S)>1:
        a=A[:,S]; d=a-a.mean(1,keepdims=True); m=d.mean(0); bm=d[idx].mean(1)-m; se=bm.std(0)+1e-12; t=m/se; p=(np.max(bm/se,1)>=t.max()).mean(); pmax=max(pmax,p); w=S[int(np.argmax(t))]; pv[names[w]]=pmax; S.remove(w)
    pv[names[S[0]]]=1.; return pv
