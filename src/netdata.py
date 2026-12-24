# Shared: input tensors and rolling test for the networks
import sys; from config import SRC,W
import numpy as np, pandas as pd, nets, torch, time, os, json, pickle, warnings; warnings.filterwarnings('ignore')
X=pd.concat([pd.read_pickle(W+'XA3.pkl'),pd.read_pickle(W+'XAarea.pkl')],axis=1);   # every daylight hour: tomorrow's plant availability is NOT known to the model
CUT=np.datetime64('2025-12-01'); SR=list('GCIADE'); nF=int(X.farm.max())+1
geo=['pt0','pf0','cs','zen','lat','lon','d1','d7','x30','s7','y1','y2']; grp={s:[f'{v}_{s}' for v in ('k','lw','t','pt','pf')]+[f'kL_{s}',f'ptL_{s}'] for s in SR}
for s in 'GCA': grp[s]+=[f'{v}a{r}_{s}' for v in ('k','pt') for r in (1,3)]
grp['G']+=['c_G']; grp['A']+=['c_A']; grp['I']+=['s_I','q1_I','q9_I']; grp['E']+=['s_E']; cont=geo+sum(grp.values(),[])
key=X.farm.values*10000+X.i.values; uk,inv=np.unique(key,return_inverse=True); nD=len(uk); hh=X.hr.values-5; tr0=(X.date.values<CUT-np.timedelta64(1,'D'))&(X.ok.values==1)
v=X[cont].values.astype('float32'); v=np.nan_to_num((v-np.nanmean(v[tr0],0))/(np.nanstd(v[tr0],0)+1e-6)).clip(-6,6)
av=np.stack([X[f'k_{s}'].notna().values for s in SR],1).astype('float32'); nf=len(cont)+len(SR)+1; x=np.zeros((nD,15,nf),'float32'); x[inv,hh,:len(cont)]=v; x[inv,hh,len(cont):-1]=av; x[inv,hh,-1]=1
p=np.zeros((nD,15,18),'float32'); p[inv,hh]=np.nan_to_num(X[[f'{a}_{s}' for s in SR for a in ('pt','pf')]+[f'{a}a3_{s}' for s in 'GCA' for a in ('pt','pf')]].values); a=np.zeros((nD,15,6),'float32'); a[inv,hh]=av
y=np.zeros((nD,15),'float32'); y[inv,hh]=X.tgt.values; m=np.zeros((nD,15),'float32'); m[inv,hh]=X.ok.values
G=[[cont.index(c) for c in grp[s]]+[len(cont)+j] for j,s in enumerate(SR)]; fday=uk//10000; dd=pd.date_range('2025-02-26','2026-11-30').values[uk%10000]+np.timedelta64(1,'D')
D=nets.Data(x,p,a,y,m,fday,G); del x,p,v
FOLD=[('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]
has=m.sum(1)>0
ix=lambda lo,hi:np.where((dd>=np.datetime64(lo))&(dd<np.datetime64(hi))&has)[0]
ixall=lambda lo,hi:np.where((dd>=np.datetime64(lo))&(dd<np.datetime64(hi)))[0]
def pick(name,cls,grid,**kw):                 # settings chosen on Oct-Nov 2025 only
    f=W+'net_val2.json'; J=json.load(open(f)) if os.path.exists(f) else {}
    if name not in J:
        r=[]
        for ep,lr in grid:
            t=time.time(); n=nets.fit(cls,D,ix('2025-01-01','2025-09-30'),ep,lr,0,nF,**kw); r.append((round(float(nets.rmse(nets.predict(n,D,ix('2025-10-01','2025-12-01'))[0],D,ix('2025-10-01','2025-12-01'))),3),ep,lr,round(time.time()-t))); print('val',name,r[-1],flush=True)
        J[name]=min(r)+(r,); json.dump(J,open(f,'w'))
    return J[name][1:3]
def run(name,cls,ep,lr,seeds=3,offs=None,weights=False,only=None,**kw):   # rolling quarterly test; mean over seeds
    f=W+f'net_{name}.npz'
    if os.path.exists(f): return
    M=np.zeros((nD,15),'float32'); Q=np.zeros((nD,15,19),'float32'); WT=np.zeros((nD,15,18),'float32') if weights else None; off={k:M.copy() for k in (offs or {})}; se=[]; t=time.time()
    for lo,hi in FOLD:
        tr=ix('2025-01-01',str(np.datetime64(lo)-np.timedelta64(1,'D'))); te=ixall(lo,hi); r=[]
        for sd in range(seeds):
            n=nets.fit(cls,DD(only),tr,ep,lr,sd,nF,**kw); o=nets.predict(n,DD(only),te,w=weights); M[te]+=o[0]/seeds; Q[te]+=o[1]/seeds; r.append(float(nets.rmse(o[0],D,te)))
            if weights: WT[te]+=o[2]/seeds
            for k,j in (offs or {}).items(): off[k][te]+=nets.predict(n,DD(only),te,off=j)[0]/seeds
        se.append(r)
    te=ixall('2025-12-01','2026-12-01'); d=dict(M=M,Q=Q,uk=uk,seeds=np.array(se),**{'off_'+k:v for k,v in off.items()})
    if weights: d['WT']=WT
    np.savez(f,**d); print(f'{name:28s} {nets.rmse(M[te],D,te):.3f}',{k:round(float(nets.rmse(v[te],D,te)),3) for k,v in off.items()},f'[{time.time()-t:.0f}s]',flush=True)
_c={None:D}
def DD(only):                                  # dataset with some sources removed for training and test
    if only not in _c:
        import copy; d=copy.copy(D); w=torch.ones(len(D.x),6,dtype=bool); w[:,[SR.index(s) for s in only]]=False; d.x,d.a=nets.drop(D.x,D.a,D.groups,w); _c[only]=d
    return _c[only]
