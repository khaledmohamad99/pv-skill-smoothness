# Leakage test: everything that is not known at the issue time (18:00 market time on day T-1) is replaced by noise, the features are built again,
# and the inputs for day T and all days before it must not change. Farm data after 18:00 on the cut day and every weather run that starts after the cut day are replaced (missing values stay missing, because a farm without an availability signal is known to have none).
import os,sys,subprocess,tempfile,shutil; HERE_=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE_); from config import W
import numpy as np, pandas as pd
RUN=pd.date_range('2025-02-26','2026-11-30'); KEEP=('hourly.pkl','scada_sig.pkl','XA3.pkl','G3.csv'); TARGET=('y','ym','cut','ok','tgt'); ref=pd.read_pickle(W+'XA3.pkl'); rng=np.random.default_rng(0); bad=0
for cutday in sys.argv[1:] or ('2026-01-15','2026-05-20','2026-09-10'):
    d=pd.Timestamp(cutday); t=tempfile.mkdtemp(prefix='leak_')+'/'
    for f in os.listdir(W):
        if f in KEEP or f.startswith('v2_') or not os.path.isfile(W+f): continue
        os.symlink(W+f,t+f)
    H=pd.read_pickle(W+'hourly.pkl'); late=(H.h>=d+pd.Timedelta(hours=18)).values; n0=int(late.sum())
    for c in H.columns:
        if c not in('h','DUID') and H[c].dtype.kind=='f': v=H[c].values.copy(); v[late]=np.where(np.isnan(v[late]),np.nan,rng.uniform(0,300,n0)); H[c]=v.astype(H[c].dtype)
    H.to_pickle(t+'hourly.pkl'); S=pd.read_pickle(W+'scada_sig.pkl'); h=S.index.get_level_values([k for k in range(S.index.nlevels) if S.index.levels[k].dtype.kind=='M'][0]); l2=np.asarray(h>=d+pd.Timedelta(hours=18))
    for c in S.columns:
        if S[c].dtype.kind=='f': v=S[c].values.copy(); v[l2]=np.where(np.isnan(v[l2]),np.nan,rng.uniform(0,300,int(l2.sum()))); S[c]=v.astype(S[c].dtype)
    S.to_pickle(t+'scada_sig.pkl'); k=int(np.where(RUN>d)[0][0])
    for f in os.listdir(W):
        if f.startswith('v2_'): a=np.load(W+f); a[k:]=rng.uniform(0,900,a[k:].shape).astype(a.dtype); np.save(t+f,a)
    q=subprocess.run([sys.executable,os.path.join(HERE_,'03_build_features.py')],env=dict(os.environ,SOLAR_WORK=t),capture_output=True,text=True); assert q.returncode==0,q.stderr[-800:]
    N=pd.read_pickle(t+'XA3.pkl'); shutil.rmtree(t); key=['farm','i','hr']; a=ref[ref.date<=d+pd.Timedelta(days=1)].set_index(key); b=N[N.date<=d+pd.Timedelta(days=1)].set_index(key).reindex(a.index); cols=[c for c in a.columns if c not in TARGET and c!='date']
    x,z=a[cols].to_numpy('float64'),b[cols].to_numpy('float64'); same=(x==z)|(np.isnan(x)&np.isnan(z)); new=(a.index.get_level_values('i')==k-1); bad+=int((~same).sum())
    aft=ref[ref.date>d+pd.Timedelta(days=1)].set_index(key); u=N.set_index(key).reindex(aft.index)[cols].to_numpy('float64'); w=aft[cols].to_numpy('float64'); ch=((u!=w)&~(np.isnan(u)&np.isnan(w))).any(1).mean()
    w_=[(c,int(n_),float(np.nanmax(np.abs(x[:,j]-z[:,j])))) for j,c in enumerate(cols) if (n_:=(~same[:,j]).sum())]; w_ and print('changed columns:',w_)
    print(f'cut {cutday} 18:00: {len(a):,} rows up to day T, {int(new.sum()):,} rows of day T, {len(cols)} inputs, changed values {int((~same).sum())}; later rows that changed (control) {100*ch:.0f}%',flush=True)
print('PASSED: no input for the target day changed' if bad==0 else 'FAILED'); sys.exit(bad>0)
