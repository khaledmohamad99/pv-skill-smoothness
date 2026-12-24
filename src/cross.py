# Shared: data handling and training loop for Cross-Unet
import sys; from config import SRC,W
# Cross-Unet (Zhang et al. 2026, Nature Communications 17, 7613): the authors' own model files (Apache 2.0), our data, our training loop
sys.path.insert(1,SRC+'xunet'); import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn, json, os, time; from types import SimpleNamespace as NS
torch.set_flush_denormal(True); torch.set_num_threads(1)
from models.Cross_Unet import Model
X=pd.read_pickle(W+'XA3.pkl'); A=pd.read_pickle(W+'XAarea.pkl'); X=pd.concat([X,A],axis=1); nF=int(X.farm.max())+1
for v in ('pt','pf','t','k','lw'):
    for s in 'DE': X[f'{v}_{s}']=X[f'{v}_{s}'].fillna(X[f'{v}_A'])       # AIFS ensemble starts in July 2025: the single run stands in before that
for q_ in ['0']+['_'+z for z in 'GCIADE']+['a3_'+z for z in 'GCA']:
    for v_ in ('pt','pf'):
        if v_+q_ in X: X['g'+v_+q_]=X[v_+q_]*X.x30.clip(.3,1.5)
geo=['pt0','pf0','zen','x30','d7']; one=['pt_C','pf_C','k_C','t_C','lw_C']
SETS={'one':geo+one,'all':geo+[f'{v}_{s}' for s in 'GCIADE' for v in ('pt','pf')]+['pta3_G','pta3_C','pta3_A','k_I','k_A','t_I','lw_I']}
SETS['one2']=['gpt0','gpt_C','gpf_C','k_C','t_C']; SETS['all2']=['gpt0']+['gpt_'+z for z in 'GCIADE']+['gpta3_G','gpta3_C','gpta3_A','k_I','k_A','t_I']
key=X.farm.values*10000+X.i.values; uk,inv=np.unique(key,return_inverse=True); nD=len(uk); hr=X.hr.values; CUT=np.datetime64('2025-12-01')
fday=torch.tensor(uk//10000).long(); dd=pd.date_range('2025-02-26','2026-11-30').values[uk%10000]+np.timedelta64(1,'D')
def grid(c): z=np.zeros((nD,24),'float32'); z[inv,hr]=np.nan_to_num(np.asarray(c,dtype='float32')); return z
Y=grid(X.tgt); M_=grid(X.ok); fb=(X.pt0*X.d7.fillna(.94)).clip(0,1.1)
Y1=grid(X.y1.fillna(X.y2).fillna(fb)); Y2=grid(X.y2.fillna(fb))         # power of the last two days known at 18:00 the day before; hours after 17:00 use the day before that
pos={k:j for j,k in enumerate(uk)}; prev=np.array([pos.get(k-1,j) for j,k in enumerate(uk)])      # the forecast that was issued for the day before
tr0=(X.date.values<CUT-np.timedelta64(1,'D'))&(X.ok.values==1); has=M_.sum(1)>0
ix=lambda lo,hi:np.where((dd>=np.datetime64(lo))&(dd<np.datetime64(hi))&has)[0]; ixall=lambda lo,hi:np.where((dd>=np.datetime64(lo))&(dd<np.datetime64(hi)))[0]
MU,SD=float(X.tgt.values[tr0].mean()),float(X.tgt.values[tr0].std()); Ys=torch.tensor((Y-MU)/SD); _n=np.ones((nD,24),'float32'); _n[inv,hr]=0; Mt=torch.tensor(np.maximum(M_,_n))      # training also covers the night, where output is zero, as in the paper
H1=torch.tensor((Y1-MU)/SD)[...,None]; H2=torch.tensor((Y2-MU)/SD)[...,None]
_w={}
def weather(name):
    if name not in _w:
        z=np.zeros((nD,24,len(SETS[name])),'float32')
        for j,c in enumerate(SETS[name]):
            v=X[c].values.astype('float32'); m,s=np.nanmean(v[tr0]),np.nanstd(v[tr0])+1e-6; z[inv,hr,j]=np.nan_to_num((v-m)/s) ; night=np.ones((nD,24),bool); night[inv,hr]=False
            z[...,j][night]=(0-m)/s if c.lstrip('g')[:2] in('pt','pf') else 0
        _w[name]=torch.tensor(z)
    return _w[name]
class XU(nn.Module):                              # authors' network + two learned farm channels, so that one model serves every farm
    def __init__(s,nc,d,dff,nl=True,drop=.05):
        super().__init__(); C=nc+2+1; s.f=nn.Embedding(nF,2); s.n=Model(NS(enc_in=C,seq_len=24,pred_len=24,seg_len=6,task_name='long_term_forecast',d_model=d,d_ff=dff,n_heads=4,e_layers=3,dropout=drop,factor=10,convmerge=False,twofilter=True,swichchannel=False,usebottle=True,useweather=True,usenonlinearproject=nl))
    def forward(s,w,wp,h1,h2,f): e=s.f(f)[:,None].expand(-1,24,-1); return s.n(h1,None,torch.cat([w,e],-1),None,torch.cat([wp,e],-1).detach(),h2)[...,-1]
def fit(name,tr,ep,lr,seed,d=256,dff=512,B=64,log=None,nl=True,drop=.05):
    w=weather(name); torch.manual_seed(seed); r=np.random.default_rng(seed); n=XU(w.shape[-1],d,dff,nl,drop); st=int(np.ceil(len(tr)/B)); op=torch.optim.Adam(n.parameters(),lr); sc=torch.optim.lr_scheduler.OneCycleLR(op,lr,total_steps=ep*st+1); n.train()
    for e in range(ep):
        pm=r.permutation(tr)
        for k in range(0,len(pm)-1,B):
            j=pm[k:k+B]
            with torch.autocast('cpu',dtype=torch.bfloat16): o=n(w[j],w[prev[j]],H1[j],H2[j],fday[j])
            o=o.float(); l=(((o-Ys[j])**2)*Mt[j]).sum()/Mt[j].sum(); op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(n.parameters(),1.); op.step(); sc.step()
        if log is not None: n.eval(); print('   epoch',e+1,round(float(l),3),round(float(rmse(predict(name,n,log),log)),3),flush=True); n.train()
    return n.eval()
@torch.no_grad()
def predict(name,n,j0):
    w=weather(name); return np.concatenate([(n(w[j],w[prev[j]],H1[j],H2[j],fday[j])*SD+MU).clamp(0,1.1).numpy() for j in np.array_split(j0,max(1,len(j0)//1024))])
rmse=lambda p,j:100*np.sqrt((((p-Y[j])**2)*M_[j]).sum()/M_[j].sum())
FOLD=[('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]
def run(tag,name,ep,lr,seeds,quarters=(0,1,2,3),**kw):              # rolling quarterly test, same folds as every other model; saved after each training run
    f=W+f'xu_{tag}.npz'; Z=dict(np.load(f)) if os.path.exists(f) else {}
    for sd in range(seeds):
        for q in quarters:
            lo,hi=FOLD[q]
            if f's{sd}q{q}' in Z: continue
            t=time.time(); te=ixall(lo,hi); n=fit(name,ix('2025-01-01',str(np.datetime64(lo)-np.timedelta64(1,'D'))),ep,lr,sd,**kw); p=predict(name,n,te); Z[f's{sd}q{q}']=p; Z['uk']=uk; np.savez(f,**Z); print(tag,'seed',sd,'quarter',q,round(float(rmse(p,te)),3),f'[{time.time()-t:.0f}s]',flush=True)

def tune(tag,name,grid):                         # settings chosen on October-November 2025 only, like every other network
    f=W+f'xutune_{tag}.json'; J=json.load(open(f)) if os.path.exists(f) else {}; tr,va=ix('2025-01-01','2025-09-30'),ix('2025-10-01','2025-12-01')
    for d,ep,lr in grid:
        k=f'{d}|{ep}|{lr}'
        if k in J: continue
        t=time.time(); J[k]=round(float(rmse(predict(name,fit(name,tr,ep,lr,0,d=d,dff=2*d),va),va)),3); json.dump(J,open(f,'w')); print(tag,k,J[k],f'[{time.time()-t:.0f}s]',flush=True)
    return J
