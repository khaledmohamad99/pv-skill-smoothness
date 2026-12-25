# Power spectra and roughness of midday irradiance (10:00 to 16:00 market time) over eastern Australia on 41 days: one IFS run, the same run averaged over
# 7 x 7 cells, the mean of 51 IFS runs and one AIFS run (Table B4, Fig. B1). Downloads the fields from dynamical.org.
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import numpy as np, pandas as pd, dynamical_catalog, time, pickle, warnings; warnings.filterwarnings('ignore'); from scipy.ndimage import uniform_filter; from scipy.fft import dctn
G=pd.read_csv(W+'G3.csv'); I=pd.date_range('2025-12-03','2026-11-29',freq='9D'); V='downward_short_wave_radiation_flux_surface'; n=116; lat=np.arange(n)*-.25-11.5; lon=np.arange(n)*.25+126.5; f=W+'spectra_fields.npz'      # 29 x 29 degrees
lat=np.round(lat,2)
if not os.path.exists(f):
    X={k:dynamical_catalog.open(v)[V] for k,v in dict(a='ecmwf-aifs-single-forecast',i='ecmwf-ifs-ens-forecast-15-day-0-25-degree').items()}; sl=dict(latitude=slice(lat[0],lat[-1]),longitude=slice(lon[0],lon[-1])); O=[]; t=time.time()
    for j in I:
        for tr in range(5):
            try:
                a=X['a'].sel(init_time=j).sel(lead_time=pd.Timedelta(hours=30)).sel(**sl).load().values; b=X['i'].sel(init_time=j).sel(lead_time=slice(pd.Timedelta(hours=27),pd.Timedelta(hours=30))).sel(**sl).load().transpose('ensemble_member','lead_time','latitude','longitude').values.mean(1); break
            except Exception as e: print(j,repr(e)[:150],flush=True); time.sleep(6)
        O.append(np.stack([b[0],b.mean(0),a]).astype('float32')); print(j.date(),O[-1].shape,round(time.time()-t),flush=True)
    np.savez_compressed(f,F=np.stack(O),lat=lat,lon=lon,days=I.astype(str).values)
F=np.load(f)['F']; one,men,ai=F[:,0],F[:,1],F[:,2]; bl=np.stack([uniform_filter(z,7,mode='nearest') for z in one]); S={'IFS, one run':one,'IFS, one run, 7 x 7 mean':bl,'IFS, mean of 51 runs':men,'AIFS, one run':ai}
def spec(z):                                     # variance per band of wavelength from the 2-D cosine transform (Denis et al. 2002)
    c=dctn(z-z.mean(),norm='ortho')**2/z.size; m=np.hypot(*np.meshgrid(np.arange(n)/n,np.arange(n)/n,indexing='ij')); k=np.round(m*n).astype(int); return np.bincount(k.ravel(),c.ravel(),minlength=n)[1:n]
P={k:np.mean([spec(z) for z in v],0) for k,v in S.items()}; wl=2*n*.25*111.2/np.arange(1,n)      # wavelength in km
T=pd.DataFrame({'wavelength_km':wl,**P}); T.to_csv(W+'spectra.csv',index=False); ref=P['IFS, one run']
for a,b in ((55,150),(150,300),(300,600),(600,1500)): q=(wl>=a)&(wl<b); print(f'{a}-{b} km, variance relative to one IFS run',{k:round(float(v[q].sum()/ref[q].sum()),2) for k,v in P.items()})
iy=np.array([np.abs(lat-v).argmin() for v in G.lat]); ix=np.array([np.abs(lon-v).argmin() for v in G.lon]); ok=(iy>=6)&(iy<n-6)&(ix>=6)&(ix<n-6); print('farms inside the field',ok.sum(),'of',len(G)); r=[]
for k,v in S.items():
    s={q:np.sqrt(np.mean([v[:,iy[f]-q:iy[f]+q+1,ix[f]-q:ix[f]+q+1].var((1,2)) for f in np.where(ok)[0]])) for q in (1,3)}; r.append(dict(field=k,s3=s[1],s7=s[3]))
r=pd.DataFrame(r); r['ratio3'],r['ratio7']=r.s3/r.s3[0],r.s7/r.s7[0]; print(r.round(2).to_string()); r.to_csv(W+'roughness_blurred.csv',index=False)
