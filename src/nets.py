# Shared: the four networks and the trainer
import numpy as np, torch, torch.nn as nn, time
torch.set_num_threads(2); torch.set_flush_denormal(True)
QS=torch.arange(1,20)/20.
class Head(nn.Module):                       # shared by every network: mean + 19 ordered quantiles
    def __init__(s,d,direct=True): super().__init__(); s.m=nn.Linear(d,1) if direct else None; s.q=nn.Linear(d,19)
    def forward(s,z,mean=None):
        y=s.m(z)[...,0]+.3 if mean is None else mean; r=s.q(z); med=y+.1*r[...,9]; st=nn.functional.softplus(r-3)
        up=torch.cumsum(st[...,10:],-1); dn=torch.cumsum(st[...,:9].flip(-1),-1).flip(-1); return y,torch.cat([med[...,None]-dn,med[...,None],med[...,None]+up],-1)
class Base(nn.Module):
    def __init__(s,nf,nF,H=15,d=64,farm=True): super().__init__(); s.H=H; s.f=nn.Embedding(nF,8); s.h=nn.Embedding(H,8); s.usefarm=farm; s.ni=nf+16
    def inp(s,x,f):
        e=s.f(f)[:,None].expand(-1,s.H,-1); e=e if s.usefarm else e*0; return torch.cat([x,e,s.h(torch.arange(s.H))[None].expand(len(x),-1,-1)],-1)
def enc(d,l=2): return nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,128,.1,batch_first=True,norm_first=True),l,enable_nested_tensor=False)
class Transformer(Base):
    def __init__(s,nf,nF,nS,H=15,d=64,**k): super().__init__(nf,nF,H); s.i=nn.Linear(s.ni,d); s.e=enc(d); s.o=Head(d)
    def forward(s,x,p,a,f,pad): return s.o(s.e(s.i(s.inp(x,f)),src_key_padding_mask=pad))
class CNNLSTM(Base):
    def __init__(s,nf,nF,nS,H=15,d=64,**k): super().__init__(nf,nF,H); s.c=nn.Sequential(nn.Conv1d(s.ni,d,3,padding=1),nn.GELU(),nn.Dropout(.1),nn.Conv1d(d,d,3,padding=1),nn.GELU()); s.l=nn.LSTM(d,d,batch_first=True); s.o=Head(d)
    def forward(s,x,p,a,f,pad): return s.o(s.l(s.c(s.inp(x,f).transpose(1,2)).transpose(1,2))[0])
class RB(nn.Module):
    def __init__(s,i,o,h=128): super().__init__(); s.a=nn.Sequential(nn.Linear(i,h),nn.ReLU(),nn.Linear(h,o),nn.Dropout(.1)); s.s=nn.Linear(i,o); s.n=nn.LayerNorm(o)
    def forward(s,x): return s.n(s.a(x)+s.s(x))
class TiDE(Base):
    def __init__(s,nf,nF,nS,H=15,d=64,**k): super().__init__(nf,nF,H); s.r=RB(s.ni,16); s.e=nn.Sequential(RB(16*H,256,256),RB(256,256,256)); s.d=RB(256,16*H,256); s.t=RB(32,d); s.o=Head(d)
    def forward(s,x,p,a,f,pad): u=s.r(s.inp(x,f)); z=s.d(s.e(u.flatten(1))).view(len(x),s.H,16); return s.o(s.t(torch.cat([z,u],-1)))
class iTransformer(Base):
    def __init__(s,nf,nF,nS,H=15,d=64,**k): super().__init__(nf,nF,H); s.i=nn.Linear(H,d); s.v=nn.Parameter(torch.randn(nf,d)*.02); s.fe=nn.Linear(8,d); s.e=enc(d); s.p=nn.Linear(d,H); s.m=nn.Linear(nf+1,d); s.o=Head(d)
    def forward(s,x,p,a,f,pad): t=s.i(x.transpose(1,2))+s.v; t=torch.cat([t,s.fe(s.f(f))[:,None]],1); return s.o(torch.nn.functional.gelu(s.m(s.p(s.e(t)).transpose(1,2))))
class Gate(Base):                            # proposed: hourly trust weights over physically converted sources + bounded correction
    def __init__(s,nf,nF,nS,H=15,d=64,gate=True,corr=True,farm=True): super().__init__(nf,nF,H,farm=farm); s.i=nn.Linear(s.ni,d); s.e=enc(d); s.map=torch.tensor([0,0,1,1,2,2,3,3,4,4,5,5,0,0,1,1,3,3]); s.g=nn.Linear(d,len(s.map)); s.gain=nn.Embedding(nF,len(s.map)); nn.init.zeros_(s.gain.weight); s.a=nn.Linear(d,2); nn.init.zeros_(s.a.weight); nn.init.zeros_(s.a.bias); s.o=Head(d,False); s.gate=gate; s.corr=corr
    def forward(s,x,p,a,f,pad,w=False):
        z=s.e(s.i(s.inp(x,f)),src_key_padding_mask=pad); a2=a[...,s.map]; lg=s.g(z) if s.gate else torch.zeros(len(x),s.H,p.shape[-1]); wt=torch.softmax(lg.masked_fill(a2<.5,-1e9),-1); g=torch.exp(s.gain(f))[:,None] if s.usefarm else 1.
        y=(wt*p*g).sum(-1); c=s.a(z); y=y*(1+torch.tanh(c[...,0]))+.3*c[...,1] if s.corr else y; o=s.o(z,y); return (*o,wt) if w else o
class Data:
    """x: day x hour x feature (standardised, 0 = missing); p: physical power per source (track, fixed); a: source available; y,m: target and mask"""
    def __init__(s,x,p,a,y,m,f,groups): s.x,s.p,s.a,s.y,s.m=[torch.tensor(v,dtype=torch.float32) for v in (x,p,a,y,m)]; s.f=torch.tensor(f).long(); s.groups=[torch.tensor(g) for g in groups]; s.pad=s.m*0>0; s.pad=(s.x[...,-1]<.5)
def drop(x,a,groups,which):                  # remove sources completely: features, availability; which: day x source bool
    x=x.clone(); a=a.clone()
    for j,g in enumerate(groups):
        r=which[:,j].nonzero()[:,0]
        if len(r): x[r[:,None],:,g[None]]=0; a[r,:,j]=0
    return x,a
def loss(o,y,m):
    mu,q=o[:2]; e=y[...,None]-q; pb=torch.maximum(QS*e,(QS-1)*e).mean(-1); return (((mu-y)**2+pb)*m).sum()/m.sum()
def fit(cls,D,tr,ep,lr,seed,nF,pdrop=.1,**kw):
    torch.manual_seed(seed); r=np.random.default_rng(seed); n=cls(D.x.shape[-1],nF,D.a.shape[-1],H=D.x.shape[1],**kw); B=512; st=int(np.ceil(len(tr)/B)); op=torch.optim.AdamW(n.parameters(),lr,weight_decay=1e-2); sc=torch.optim.lr_scheduler.OneCycleLR(op,lr,total_steps=ep*st+1); n.train()
    for e in range(ep):
        pm=r.permutation(tr)
        for k in range(0,len(pm),B):
            j=pm[k:k+B]; x,a=D.x[j],D.a[j]
            if pdrop>0:
                w=torch.rand(len(j),a.shape[-1])<pdrop; left=((a.amax(1)>.5)&~w).any(1); w[~left]=False; x,a=drop(x,a,D.groups,w)
            l=loss(n(x,D.p[j],a,D.f[j],D.pad[j]),D.y[j],D.m[j]); op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(n.parameters(),1.); op.step(); sc.step()
    return n.eval()
@torch.no_grad()
def predict(n,D,ix,off=None,w=False):
    M,Q,WT=[],[],[]
    for k in range(0,len(ix),2048):
        j=ix[k:k+2048]; x,a=D.x[j],D.a[j]
        if off is not None: ww=torch.zeros(len(j),a.shape[-1],dtype=bool); ww[:,off]=True; x,a=drop(x,a,D.groups,ww)
        o=n(x,D.p[j],a,D.f[j],D.pad[j],**({'w':True} if w else {})); M.append(o[0].clamp(0,1.1)); Q.append(o[1].clamp(0,1.1))
        if w: WT.append(o[2])
    return torch.cat(M).numpy(),torch.cat(Q).numpy().astype('float32'),(torch.cat(WT).numpy() if w else None)
def rmse(p,D,ix): y,m=D.y[ix].numpy(),D.m[ix].numpy(); return 100*np.sqrt((((p-y)**2)*m).sum()/m.sum())
ARCH=dict(Transformer=Transformer,CNNLSTM=CNNLSTM,TiDE=TiDE,iTransformer=iTransformer,Gate=Gate)
