# Shared: weather loading, solar geometry, physical PV model
from config import SRC,W
import numpy as np, pandas as pd, pvlib, warnings; warnings.filterwarnings('ignore')
PT=pd.read_csv(W+'points.csv'); RUN=pd.date_range('2025-02-26','2026-11-30')
def load(n): return np.load(W+'v2_'+n+'.npy')
def deacc(A):                      # GFS fluxes are means since the last 6-hourly reset -> hourly means; A: run x lead(0..60) x point
    O=np.empty((A.shape[0],60,A.shape[2]),'float32')
    for l in range(1,61):
        k=(l-1)%6+1; O[:,l-1]=A[:,l] if k==1 else k*A[:,l]-(k-1)*A[:,l-1]
    return O
def raw():
    R={}
    R['G']=dict(step=1,sw=np.clip(deacc(load('gfs_sw')),0,None),lw=deacc(load('gfs_lw')),t=load('gfs_t'),cc=np.clip(deacc(load('gfs_cc')),0,100))
    R['A']=dict(step=6,sw=load('aifs_sw')[:,1:],lw=load('aifs_lw')[:,1:],t=load('aifs_t'),cc=load('aifs_cc')[:,1:])
    m=load('ifs_sw_mem').astype('float32')[:,1:]; lw=load('ifs_lw'); t=load('ifs_t')
    R['C']=dict(step=3,sw=m[:,:,0],lw=lw[:,1:,0],t=t[:,:,0]); R['I']=dict(step=3,sw=m.mean(2),lw=lw[:,1:,1],t=t[:,:,1],sd=m.std(2),q=np.quantile(m,[.1,.9],axis=2))
    m=load('aife_sw_mem').astype('float32')[:,1:]; lw=load('aife_lw'); t=load('aife_t')
    R['D']=dict(step=6,sw=m[:,:,0],lw=lw[:,1:,0],t=t[:,:,0]); R['E']=dict(step=6,sw=m.mean(2),lw=lw[:,1:,1],t=t[:,:,1],sd=m.std(2))
    return R
def geometry(lat,lon,L,nR):        # clear-sky and sun position at 10,30,50 min of each hour from the start of the 6-h block to its end
    h0=L[0]//6*6; h1=(L[-1]//6+1)*6; H=np.arange(h0,h1); off=(10,30,50); n=len(lat); st=np.concatenate([(RUN.values[:nR,None]+(H[None]*60+o).astype('timedelta64[m]')).ravel() for o in off])
    ti=pd.DatetimeIndex(st).tz_localize('UTC'); ex=pvlib.irradiance.get_extra_radiation(ti).values; Z=np.zeros((n,3,nR,len(H)),'float32'); AZ=Z.copy(); CS=Z.copy()
    for k in range(n):
        s=pvlib.solarposition.ephemeris(ti,lat[k],lon[k]); z=s.zenith.values; Z[k]=z.reshape(3,nR,-1); AZ[k]=s.azimuth.values.reshape(3,nR,-1); CS[k]=np.nan_to_num(np.asarray(pvlib.clearsky.simplified_solis(90-z,aod700=.08,precipitable_water=1.5,dni_extra=ex)['ghi'])).reshape(3,nR,-1)
    return dict(Z=Z,AZ=AZ,CS=CS,h0=h0,lat=np.asarray(lat),L=np.asarray(L))
def poa(g,kt,T,tracker=True):      # clear-sky ratio + air temperature -> PV power per kWp: single-axis tracker and fixed tilt
    s=slice(g['L'][0]-g['h0'],g['L'][-1]-g['h0']+1); zz=g['Z'][...,s]; aa=g['AZ'][...,s]; G=np.clip(kt,0,1.15)[:,None]*g['CS'][...,s]; cz=np.maximum(np.cos(np.radians(zz)),.065); K=np.clip(G/(1361*cz),0,1)
    df=np.where(K<=.22,1-.09*K,np.where(K<=.8,.9511-.1604*K+4.388*K**2-16.638*K**3+12.336*K**4,.165)); dhi=df*G; dni=np.clip((G-dhi)/cz,0,1100)
    lat=g['lat'][:,None,None,None]; az=np.where(lat<0,0.,180.)+0*zz; cf=np.cos(np.radians(pvlib.irradiance.aoi(np.abs(lat)*.85+0*zz,az,zz,aa))).clip(0); P=[dni*cf+dhi*.96]
    if tracker:
        if 'ct' not in g:
            tr=pvlib.tracking.singleaxis(zz.ravel(),aa.ravel(),axis_tilt=0,axis_azimuth=0,max_angle=60,backtrack=True,gcr=.4); g['ct']=np.cos(np.radians(np.nan_to_num(tr['aoi'],nan=90).reshape(zz.shape))).clip(0); g['tl']=np.nan_to_num(tr['surface_tilt'],nan=0).reshape(zz.shape)
        P=[dni*g['ct']+dhi*(1+np.cos(np.radians(g['tl'])))/2]+P
    return [((lambda q:q/1000*(1-.004*(T+q/1000*28-25)))(p.mean(1))).astype('float32') for p in P]
def source(R,g,ix,nR,lag=0,step6=False,tracker=True):   # lag: use the run started this many days earlier (same valid hours)
    L=g['L']+24*lag; csh=g['CS'].mean(1); mv=lambda x:np.moveaxis(x,2,0); st=R['step']; step=6 if step6 else st
    def shift(x): 
        x=x[:nR]
        if lag==0: return x
        o=np.full_like(x,np.nan); o[lag:]=x[:-lag]; return o
    def block(x):
        x=shift(x)[...,ix]
        if step==st: return mv(x[:,L//st])
        q=step//st; return np.stack([mv(x[:,b*q:(b+1)*q]).mean(2) for b in L//step],2)
    b=(g['L']//step)*step-g['h0']; cb=np.stack([csh[:,:,x:x+step].mean(2) for x in b],2); o={}
    o['k']=np.clip(block(R['sw'])/np.maximum(cb,15),0,1.3); o['lw']=block(R['lw'])
    t=shift(R['t'])[...,ix]; pos=(L+.5)/(1 if R['t'].shape[1]==61 else 60/(R['t'].shape[1]-1)); lo=np.floor(pos).astype(int); fr=pos-lo; o['t']=mv(t[:,lo])*(1-fr)+mv(t[:,lo+1])*fr
    if 'cc' in R: o['c']=block(R['cc'])
    if 'sd' in R: o['s']=np.clip(block(R['sd'])/np.maximum(cb,15),0,1)
    if 'q' in R: o['q1']=np.clip(block(R['q'][0])/np.maximum(cb,15),0,1.3); o['q9']=np.clip(block(R['q'][1])/np.maximum(cb,15),0,1.3)
    bad=~np.isfinite(o['k']+o['t']); P=poa(g,np.nan_to_num(o['k'],nan=.8),np.nan_to_num(o['t'],nan=20),tracker)
    for n,p in zip(('pt','pf') if tracker else ('pf',),P): p[bad]=np.nan; o[n]=p
    return {k:np.asarray(v,'float32') for k,v in o.items()}
