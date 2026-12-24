# Wider weather areas (up to 25 x 25 cells) and roughness of the fields
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, xarray as xr, dynamical_catalog, time, os, warnings; warnings.filterwarnings('ignore')
PT=pd.read_csv(W+'points.csv'); G3=pd.read_csv(W+'G3.csv'); ix=[PT.index[PT.id==d][0] for d in G3.duid]; la0=PT.lat.values[ix]; lo0=PT.lon.values[ix]; I=pd.date_range('2025-02-26','2026-11-30'); R=12
d=np.arange(-R,R+1)*.25; dy,dx=np.meshgrid(d,d,indexing='ij'); near=lambda v:np.round(v/.25)*.25
la=xr.DataArray(near(la0)[:,None]+dy.ravel()[None],dims=('p','n')); lo=xr.DataArray(near(lo0)[:,None]+dx.ravel()[None],dims=('p','n')); ring=np.maximum(np.abs(dy),np.abs(dx)).ravel()/.25
RAD=(0,1,2,3,4,5,6,8,10,12)
# keeps: mean over (2r+1)x(2r+1) cells for each r, and the spread of cells inside 3x3 and 7x7 (how rough the field is)
def pull(src,name,step,sel=None):
    f=W+'wide_'+name+'.npz'
    if os.path.exists(f): return
    x=dynamical_catalog.open(src)['downward_short_wave_radiation_flux_surface']; x=x.sel(ensemble_member=sel) if sel is not None else x; o=[]; s=[]; t=time.time()
    for k in range(0,len(I),step):
        for tr in range(5):
            try: y=x.sel(init_time=I[k:k+step]).sel(lead_time=slice(pd.Timedelta(0),pd.Timedelta(hours=60))).sel(latitude=la,longitude=lo,method='nearest').load().transpose('init_time','lead_time','p','n').values; break
            except Exception as e: print(name,k,repr(e)[:120],flush=True); time.sleep(8)
        o.append(np.stack([y[...,ring<=r].mean(-1) for r in RAD],-1).astype('float32')); s.append(np.stack([y[...,ring<=r].std(-1) for r in (1,3)],-1).astype('float32'))
        if k//step%8==0: print(name,k,round(time.time()-t),flush=True)
    o=np.concatenate(o); np.savez(f,m=o,s=np.concatenate(s),rad=RAD); print(name,o.shape,float(np.isnan(o[:,1:]).mean()),round(time.time()-t),flush=True)
pull('ecmwf-aifs-single-forecast','A',30); pull('ecmwf-ifs-ens-forecast-15-day-0-25-degree','C',10,0); print('DONE')


# ---- how smooth the fields are ----

import numpy as np, pandas as pd, xarray as xr, dynamical_catalog, time, pickle, warnings; warnings.filterwarnings('ignore')
PT=pd.read_csv(W+'points.csv'); G3=pd.read_csv(W+'G3.csv'); ix=[PT.index[PT.id==d][0] for d in G3.duid]; la0=PT.lat.values[ix]; lo0=PT.lon.values[ix]
I=pd.date_range('2025-12-03','2026-11-29',freq='9D'); R=3; d=np.arange(-R,R+1)*.25; dy,dx=np.meshgrid(d,d,indexing='ij'); near=lambda v:np.round(v/.25)*.25
la=xr.DataArray(near(la0)[:,None]+dy.ravel()[None],dims=('p','n')); lo=xr.DataArray(near(lo0)[:,None]+dx.ravel()[None],dims=('p','n')); ring=np.maximum(np.abs(dy),np.abs(dx)).ravel()/.25
V='downward_short_wave_radiation_flux_surface'; S={'aifs':'ecmwf-aifs-single-forecast','ifs':'ecmwf-ifs-ens-forecast-15-day-0-25-degree'}; H=lambda a,b:slice(pd.Timedelta(hours=a),pd.Timedelta(hours=b)); X={k:dynamical_catalog.open(v)[V] for k,v in S.items()}
# mean radiation over 00-06 UTC of the target day (10:00-16:00 market time) for every model: lead 30 h, so all have the same 6-hour step
rows=[]; t=time.time()
for j in I:
    for tr in range(5):
        try:
            a=X['aifs'].sel(init_time=j).sel(lead_time=pd.Timedelta(hours=30)).sel(latitude=la,longitude=lo,method='nearest').load().transpose('p','n').values
            b=X['ifs'].sel(init_time=j).sel(lead_time=H(27,30)).sel(latitude=la,longitude=lo,method='nearest').load().transpose('ensemble_member','lead_time','p','n').values.mean(1); break
        except Exception as e: print(j,repr(e)[:120],flush=True); time.sleep(6)
    F={'AIFS, one run':a,'IFS, one run':b[0],'IFS, mean of 10':b[:10].mean(0),'IFS, mean of 51':b.mean(0)}
    for n,f in F.items(): rows.append(dict(date=j,model=n,mean=f.mean(),s3=np.sqrt((f[:,ring<=1].var(-1)).mean()),s7=np.sqrt(f.var(-1).mean())))
    if len(rows)%40==0: print(j.date(),round(time.time()-t),flush=True)
Z=pd.DataFrame(rows); Z.to_pickle(W+'rough.pkl')
g=Z.groupby('model')[['mean','s3','s7']].agg(lambda v:np.sqrt((v**2).mean())); print(g.round(1)); print((g/g.loc['IFS, one run']).round(2)); print('DONE')
