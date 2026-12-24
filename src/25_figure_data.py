# Fields of one typical day and one typical farm week for Figs. 1, 3 and 6
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, xarray as xr, dynamical_catalog, warnings, time; warnings.filterwarnings('ignore')
Z=pd.read_pickle(W+'rough.pkl'); p=Z.pivot(index='date',columns='model',values='s3').astype(float); r=(p['AIFS, one run']/p['IFS, one run']).sort_values(); j=r.index[len(r)//2]; print('median day',j,round(r[j],3),'median',round(r.median(),3)) # init day; a typical day, not a hand-picked one
V='downward_short_wave_radiation_flux_surface'; H=lambda a,b:slice(pd.Timedelta(hours=a),pd.Timedelta(hours=b)); box=dict(latitude=slice(-19,-40),longitude=slice(136,154.5))
a=dynamical_catalog.open('ecmwf-aifs-single-forecast')[V].sel(init_time=j).sel(lead_time=pd.Timedelta(hours=30)).sel(**box).load()
b=dynamical_catalog.open('ecmwf-ifs-ens-forecast-15-day-0-25-degree')[V].sel(init_time=j).sel(lead_time=H(27,30)).sel(**box).load().transpose('ensemble_member','lead_time','latitude','longitude').mean('lead_time')
print(a.shape,b.shape); np.savez(W+'field_day.npz',aifs=a.values,ifs1=b.values[0],ifs51=b.values.mean(0),lat=a.latitude.values,lon=a.longitude.values,day=str(j.date())); print('saved')
D=pd.read_csv(W+'solar_fleet_dataset_v2.csv.gz',usecols=['duid','date','hour','target','curtailed_share','test_combined_forecast','test_q10','test_q90']); D=D[D.date>='2025-12-01'].copy(); D['e2']=(D.test_combined_forecast-D.target)**2
g=D.groupby('duid'); ok=g.size(); r=(100*np.sqrt(g.e2.mean()))[ok>3000].sort_values(); farm=r.index[len(r)//2]; print('median farm',farm,round(r[farm],2))
d=D[D.duid==farm].copy(); d['t']=pd.to_datetime(d.date); d['w']=(d.t-pd.Timestamp('2025-12-01')).dt.days//7; w=d.groupby('w').agg(e=('e2',lambda v:100*np.sqrt(v.mean())),n=('e2','size'),d0=('date','min')); w=w[w.n>=90].sort_values('e'); wk=w.index[len(w)//2]; print('median week',wk,w.loc[wk].to_dict()); d[d.w==wk].to_csv(W+'example_farm.csv',index=False)
