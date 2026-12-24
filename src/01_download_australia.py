# Download steps for farm output, operator forecast and weather 
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
# Data collection steps, in the order they ran. Blocks share names set earlier.
# ---- next block ----
import subprocess, os, re, csv, io, time, json, urllib.parse
from concurrent.futures import ThreadPoolExecutor
B='https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM'
fac=json.load(open(W+'fac.json'))['data']
units=[u['code'] for f in fac for u in f['units'] if u['fueltech_id']=='solar_utility' and f['network_id']=='NEM']
open(W+'duid.txt','w').write('\n'.join(f',{c},' for c in units)+'\n')
months=[(2025,m) for m in range(2,13)]+[(2026,m) for m in range(1,12)]
def ls(url):
    h=subprocess.run(['curl','-sL','--retry','3',url],capture_output=True,text=True).stdout
    return re.findall(r'<A HREF="[^"]+">([^<]+\.zip)</A>',h,re.I)
def get(url,f):
    for k in range(4):
        r=subprocess.run(['curl','-s','-f','--retry','3','-o',f,url]).returncode
        if r==0 and subprocess.run(['unzip','-tq',f],capture_output=True).returncode==0: return True
        time.sleep(5)
    return False
JOBS=[('DATA','DISPATCHLOAD','DL',['SETTLEMENTDATE','DUID','INTERVENTION','INITIALMW','TOTALCLEARED','AVAILABILITY','SEMIDISPATCHCAP','UIGF']),
      ('DATA','DISPATCHREGIONSUM','RS',['SETTLEMENTDATE','REGIONID','INTERVENTION','SS_SOLAR_UIGF','SS_SOLAR_CLEAREDMW','SS_SOLAR_AVAILABILITY','TOTALDEMAND']),
      ('DATA','DISPATCHPRICE','PR',['SETTLEMENTDATE','REGIONID','INTERVENTION','RRP']),
      ('PREDISP_ALL_DATA','PREDISPATCHREGIONSUM','PD',['PREDISPATCHSEQNO','REGIONID','INTERVENTION','DATETIME','LASTCHANGED','SS_SOLAR_UIGF','SS_SOLAR_CLEAREDMW'])]
def month(a):
    y,m=a; base=f'{B}/{y}/MMSDM_{y}_{m:02d}/MMSDM_Historical_Data_SQLLoader/'; log=[]
    for sub,tab,tag,cols in JOBS:
        out=f'{W}{tag}_{y}{m:02d}.csv'
        if os.path.exists(out): continue
        names=[n for n in ls(base+sub+'/') if f'#{tab}#' in n]
        if not names: log.append(f'{y}-{m} {tab} NONE'); continue
        with open(out+'.p','w') as fo:
            fo.write(','.join(cols)+'\n')
            for n in names:
                z=f'{W}{tag}_{y}{m:02d}.zip'
                if not get(base+sub+'/'+urllib.parse.quote(n),z): log.append(f'{y}-{m} {tab} FAIL'); continue
                hd=subprocess.run(f"unzip -p '{z}' | head -2 | tail -1",shell=True,capture_output=True,text=True).stdout.strip().split(',')
                miss=[c for c in cols if c not in hd]
                if miss: log.append(f'{y}-{m} {tab} missing {miss}')
                idx=','.join('$'+str(hd.index(c)+1) if c in hd else '""' for c in cols)
                fil=f"grep -F -f {W}duid.txt" if tag=='DL' else "grep '^D,'"
                p=subprocess.run(f"unzip -p '{z}' | {fil} | mawk -F, 'BEGIN{{OFS=\",\"}}{{print {idx}}}' | tr -d '\"'",shell=True,stdout=fo if False else subprocess.PIPE,text=True); fo.write(p.stdout)
                os.remove(z)
        os.rename(out+'.p',out)
    print(a,log,round(time.time()-t0),flush=True)
t0=time.time()
print(subprocess.run('which mawk unzip',shell=True,capture_output=True,text=True).stdout)
with ThreadPoolExecutor(2) as ex: list(ex.map(month,months))
print(subprocess.run(f'ls -la {W}*.csv | head -100; df -h /root | tail -1',shell=True,capture_output=True,text=True).stdout)

# ---- next block ----
import numpy as np, pandas as pd, xarray as xr, json, os, time, warnings, dynamical_catalog; warnings.filterwarnings('ignore')

fac=json.load(open(W+'fac.json'))['data']
R=[dict(name=f['name'],region=f['network_region'],lat=f['location']['lat'],lon=f['location']['lng'],duid=u['code'],reg=u.get('capacity_registered'),mx=u.get('capacity_maximum'),status=u['status_id']) for f in fac for u in f['units'] if u['fueltech_id']=='solar_utility' and f['network_id']=='NEM' and f.get('location')]
F=pd.DataFrame(R).sort_values('duid').reset_index(drop=True); print(len(F),F.region.value_counts().to_dict(),F.lat.min(),F.lat.max(),F.lon.min(),F.lon.max()); F.to_csv(W+'farms.csv',index=False)
la=xr.DataArray(F.lat.values,dims='farm'); lo=xr.DataArray(F.lon.values,dims='farm')
box=dict(latitude=slice(-19,-39),longitude=slice(137,154))
I=pd.date_range('2025-02-26','2026-11-30')
def pull(n,var,name,lead,ens=False,step=30):
    f=W+name+'.npy'
    if os.path.exists(f): return
    x=dynamical_catalog.open(n)[var]; av=pd.DatetimeIndex(x.init_time.values); o=[]; t=time.time()
    for k in range(0,len(I),step):
        ii=I[k:k+step]; j=ii[ii.isin(av)]
        for tr in range(4):
            try:
                y=x.sel(init_time=j).sel(lead_time=slice(pd.Timedelta(hours=lead[0]),pd.Timedelta(hours=lead[1])))
                if ens:   # unique grid cells first, then ensemble mean and spread
                    y=y.sel(latitude=la,longitude=lo,method='nearest').load(); y=xr.concat([y.mean('ensemble_member'),y.std('ensemble_member')],dim='stat')
                    y=y.transpose('init_time','stat','lead_time','farm')
                else: y=y.sel(latitude=la,longitude=lo,method='nearest').load().transpose('init_time','lead_time','farm')
                break
            except Exception as e: print(name,k,repr(e)[:150]); time.sleep(5)
        o.append(y.reindex(init_time=ii).values.astype('float32'))
        if k==0: print(name,'first',round(time.time()-t,1),flush=True)
    o=np.concatenate(o); np.save(f,o); print(name,o.shape,round(float(np.isnan(o).mean()),4),round(time.time()-t),flush=True)
SWn='downward_short_wave_radiation_flux_surface'; TC='total_cloud_cover_atmosphere'
pull('noaa-gfs-forecast',SWn,'gfs_sw',(0,36)); pull('noaa-gfs-forecast',TC,'gfs_cc',(0,36)); pull('noaa-gfs-forecast','temperature_2m','gfs_t',(0,36))
pull('ecmwf-aifs-single-forecast',SWn,'aifs_sw',(0,36)); pull('ecmwf-aifs-single-forecast',TC,'aifs_cc',(0,36)); pull('ecmwf-aifs-single-forecast','temperature_2m','aifs_t',(0,36))
pull('ecmwf-ifs-ens-forecast-15-day-0-25-degree',SWn,'ifs_sw',(0,36),True,10)

# ---- next block ----
import numpy as np, pandas as pd, glob, time
F=pd.read_csv(W+'farms.csv'); fs_=sorted(glob.glob(W+'DL_*.csv')); print(len(fs_),len(glob.glob(W+'PD_*.csv')))
t=time.time(); H=[]
for f in fs_:
    d=pd.read_csv(f,dtype={'DUID':'category'},on_bad_lines='skip'); d=d[pd.to_numeric(d.INTERVENTION,errors='coerce').fillna(0)==0]
    d['SETTLEMENTDATE']=pd.to_datetime(d.SETTLEMENTDATE,format='%Y/%m/%d %H:%M:%S')
    for c in ['INITIALMW','TOTALCLEARED','AVAILABILITY','SEMIDISPATCHCAP','UIGF']: d[c]=pd.to_numeric(d[c],errors='coerce')
    d['h']=(d.SETTLEMENTDATE-pd.Timedelta(minutes=5)).dt.floor('h')     # hour beginning, market time (UTC+10)
    tol=np.maximum(1.0,0.02*d.UIGF)
    d['cut']=((d.SEMIDISPATCHCAP==1)|(d.AVAILABILITY<d.UIGF-tol)|(d.TOTALCLEARED<d.UIGF-tol)).astype(float)
    g=d.groupby(['DUID','h'],observed=True).agg(mw=('INITIALMW','mean'),uigf=('UIGF','mean'),cut=('cut','mean'),n=('INITIALMW','size')).reset_index(); H.append(g)
H=pd.concat(H).drop_duplicates(['DUID','h']); H['mw']=H.mw.clip(lower=0); H.to_parquet(W+'hourly.parquet') if False else H.to_pickle(W+'hourly.pkl')
print(len(H),H.h.min(),H.h.max(),H.n.value_counts().head(3).to_dict(),round(time.time()-t))
day=H[(H.uigf>0)]; print('hours with output',len(day),'curtailed share of those hours',round((day.cut>0).mean(),3))
q=H[(H.cut==0)&(H.uigf>0)]; print('uncurtailed: corr(mw,uigf)',round(np.corrcoef(q.mw,q.uigf)[0,1],4),'mean ratio',round(q.mw.sum()/q.uigf.sum(),4))
# QC per farm: monthly high quantile of potential output
H['m']=H.h.dt.to_period('M'); M=H.groupby(['DUID','m'],observed=True).uigf.quantile(.985).unstack(); print(M.shape)
M=M.loc[:,[c for c in M.columns if str(c)>='2025-03']]; r=M.div(M.max(axis=1),axis=0)
ok=(M.notna().all(axis=1))&(r.min(axis=1)>.45)&(M.max(axis=1)>10); print('stable farms',ok.sum(),'of',len(M)); print(r[~ok].round(2).to_string()[:3500])

# ---- next block ----
import numpy as np, pandas as pd, xarray as xr, dynamical_catalog, time, os, warnings; warnings.filterwarnings('ignore')
F=pd.read_csv(W+'farms.csv'); la=xr.DataArray(F.lat.values,dims='farm'); lo=xr.DataArray(F.lon.values,dims='farm'); I=pd.date_range('2025-02-26','2026-11-30')
SWn='downward_short_wave_radiation_flux_surface'
d=dynamical_catalog.open('ecmwf-aifs-ens-forecast'); print(dict(d.sizes),d.init_time.values[[0,-1]],SWn in d, d[SWn].encoding.get('chunks') if SWn in d else None)
di=dynamical_catalog.open('ecmwf-ifs-ens-forecast-15-day-0-25-degree'); print(di.ensemble_member.values[:3])
def pull(ds,name,var,fn,step,hrs=(0,36)):
    f=W+name+'.npy'; x=ds[var]; av=pd.DatetimeIndex(x.init_time.values); o=[]; t=time.time()
    if os.path.exists(f): return
    for k in range(0,len(I),step):
        ii=I[k:k+step]; j=ii[ii.isin(av)]
        if len(j)==0: o.append(None); continue
        for tr in range(4):
            try: y=fn(x.sel(init_time=j).sel(lead_time=slice(pd.Timedelta(hours=hrs[0]),pd.Timedelta(hours=hrs[1])))).sel(latitude=la,longitude=lo,method='nearest').load(); break
            except Exception as e: print(k,repr(e)[:150]); time.sleep(5)
        y=(y.mean('ensemble_member') if 'ensemble_member' in y.dims else y).transpose('init_time','lead_time','farm').reindex(init_time=ii); o.append(y.values.astype('float32'))
    sh=[q for q in o if q is not None][0].shape[1:]; o=np.concatenate([q if q is not None else np.full((len(I[k*step:(k+1)*step]),)+sh,np.nan,'float32') for k,q in enumerate(o)]); np.save(f,o); print(name,o.shape,round(float(np.isnan(o[:,1:]).mean()),3),round(time.time()-t),flush=True)
pull(di,'ifsc_sw',SWn,lambda x:x.sel(ensemble_member=0),10)
if SWn in d: pull(d,'aifse_sw',SWn,lambda x:x,10)

# ---- next block ----
import subprocess, os, re, time, urllib.parse, pandas as pd, numpy as np
from concurrent.futures import ThreadPoolExecutor
B='https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM'; t0=time.time()
def month(a):
    y,m=a; out=f'{W}SC_{y}{m:02d}.csv'
    if os.path.exists(out): return
    base=f'{B}/{y}/MMSDM_{y}_{m:02d}/MMSDM_Historical_Data_SQLLoader/DATA/'
    h=subprocess.run(['curl','-sL','--retry','3',base],capture_output=True,text=True).stdout
    ns=[n for n in re.findall(r'<A HREF="[^"]+">([^<]+\.zip)</A>',h,re.I) if '#INTERMITTENT_GEN_SCADA#' in n]
    # hourly mean per unit and signal, aggregated while streaming
    awk='''{gsub(/"/,"",$5); k=substr($5,1,13); mi=substr($5,15,2); if(mi=="00")next; key=k","$6","$7; s[key]+=$8; c[key]++} END{for(i in s)print i","s[i]/c[i]","c[i]}'''
    r=[]
    for n in ns:
        z=f'{W}sc_{y}{m:02d}.zip'
        for k in range(4):
            subprocess.run(['curl','-s','-f','--retry','3','-o',z,base+urllib.parse.quote(n)])
            p=subprocess.run(f"unzip -p '{z}' | grep -F -f {W}duid.txt | mawk -F, '{awk}'",shell=True,capture_output=True,text=True)
            if p.stdout and 'error' not in p.stderr.lower(): break
        r.append(p.stdout); os.remove(z)
    open(out,'w').write('h,duid,type,v,n\n'+''.join(r)); print(a,len(ns),len(''.join(r)),round(time.time()-t0),flush=True)
with ThreadPoolExecutor(2) as ex: list(ex.map(month,[(2025,m) for m in range(3,13)]+[(2026,m) for m in range(1,12)]))
S_=pd.concat([pd.read_csv(f'{W}SC_{y}{m:02d}.csv') for y,m in [(2025,m) for m in range(3,13)]+[(2026,m) for m in range(1,12)]]); S_['h']=pd.to_datetime(S_.h,format='%Y/%m/%d %H')
S_=S_.groupby(['h','duid','type']).v.mean().unstack(); S_.to_pickle(W+'scada_sig.pkl')

# ---- next block ----
import pandas as pd, numpy as np, glob
o=[]
for f in sorted(glob.glob(W+'PD_*.csv')):
    d=pd.read_csv(f,on_bad_lines='skip',dtype={'PREDISPATCHSEQNO':str}); d=d[pd.to_numeric(d.INTERVENTION,errors='coerce').fillna(0)==0]
    d['T']=pd.to_datetime(d.DATETIME,format='%Y/%m/%d %H:%M:%S'); d['LC']=pd.to_datetime(d.LASTCHANGED,format='%Y/%m/%d %H:%M:%S'); d['S']=pd.to_numeric(d.SS_SOLAR_UIGF,errors='coerce')
    d['D']=(d['T']-pd.Timedelta(minutes=30)).dt.normalize()                # target day
    iss=d.D-pd.Timedelta(hours=6)                                        # 18:00 the day before
    k=d[(d.LC<=iss)&(d.LC>iss-pd.Timedelta(hours=3))]; k=k.sort_values('LC').groupby(['REGIONID','T']).tail(1); o.append(k[['REGIONID','T','LC','S']])
P=pd.concat(o).sort_values('LC').groupby(['REGIONID','T']).tail(1); P['h']=(P['T']-pd.Timedelta(minutes=30)).dt.floor('h'); print(((P['T']-P.LC).dt.total_seconds()/3600).describe().round(1).to_dict())
OP=P.groupby(['REGIONID','h']).S.mean()
r=[]
for f in sorted(glob.glob(W+'RS_*.csv')):
    d=pd.read_csv(f,on_bad_lines='skip'); d=d[pd.to_numeric(d.INTERVENTION,errors='coerce').fillna(0)==0]; d['T']=pd.to_datetime(d.SETTLEMENTDATE,format='%Y/%m/%d %H:%M:%S'); d['h']=(d['T']-pd.Timedelta(minutes=5)).dt.floor('h'); d['S']=pd.to_numeric(d.SS_SOLAR_UIGF,errors='coerce'); r.append(d.groupby(['REGIONID','h']).S.mean())
AC=pd.concat(r).groupby(level=[0,1]).mean(); Z=pd.concat([OP.rename('op'),AC.rename('act')],axis=1).dropna(); Z.to_pickle(W+'oper.pkl')
q=Z[(Z.index.get_level_values(1).hour>=5)&(Z.index.get_level_values(1).hour<20)]; q=q[q.index.get_level_values(1)>='2025-12-01']
print(q.groupby(level=0).apply(lambda d:pd.Series(dict(n=len(d),mean=d.act.mean(),mx=d.act.max(),bias=(d.op-d.act).mean(),rmse=((d.op-d.act)**2).mean()**.5,corr=d.corr().iloc[0,1]))).round(2))

# ---- next block ----
import numpy as np, pandas as pd, xarray as xr, dynamical_catalog, time, os, warnings; warnings.filterwarnings('ignore')
F=pd.read_csv(W+'farms.csv')
GB=[(10,52.3,.5),(11,52.9,-.8),(12,51.5,-.1),(13,53.0,-3.0),(14,52.4,-2.2),(15,54.9,-1.7),(16,53.9,-2.6),(17,57.3,-3.5),(18,55.7,-3.5),(19,51.1,.6),(20,51.2,-1.4),(21,51.7,-3.6),(22,50.7,-4.0),(23,53.7,-1.1)]
EG=[('Kafr El-Sheikh',31.11,30.94),('Cairo',30.04,31.24),('Marsa Matrouh',31.35,27.24),('Benban',24.45,32.74)]
P=pd.concat([F[['duid','lat','lon']].rename(columns={'duid':'id'}).assign(set='AU'),pd.DataFrame(GB,columns=['id','lat','lon']).assign(set='GB'),pd.DataFrame(EG,columns=['id','lat','lon']).assign(set='EG')]).reset_index(drop=True); P.to_csv(W+'points.csv',index=False)
la=xr.DataArray(P.lat.values,dims='p'); lo=xr.DataArray(P.lon.values,dims='p'); I=pd.date_range('2025-02-26','2026-11-30')
V=dict(sw='downward_short_wave_radiation_flux_surface',lw='downward_long_wave_radiation_flux_surface',t='temperature_2m',cc='total_cloud_cover_atmosphere')
def pull(src,var,name,step,members=False):
    f=W+'v2_'+name+'.npy'
    if os.path.exists(f): return
    x=dynamical_catalog.open(src)[V[var]]; av=pd.DatetimeIndex(x.init_time.values); o=[]; t=time.time()
    for k in range(0,len(I),step):
        ii=I[k:k+step]; j=ii[ii.isin(av)]; y=None
        if len(j):
            for tr in range(5):
                try: y=x.sel(init_time=j).sel(lead_time=slice(pd.Timedelta(0),pd.Timedelta(hours=60))).sel(latitude=la,longitude=lo,method='nearest').load().transpose('init_time',...,'p'); break
                except Exception as e: print(name,k,repr(e)[:120],flush=True); time.sleep(8)
        o.append((ii,j,y))
    ref=next(y for _,_,y in o if y is not None); ens='ensemble_member' in ref.dims; R=[]
    for ii,j,y in o:
        if ens: sh=(len(ii),ref.sizes['lead_time'],ref.sizes['ensemble_member'],len(P)); a=np.full(sh,np.nan,'float32')
        else: a=np.full((len(ii),ref.sizes['lead_time'],len(P)),np.nan,'float32')
        if y is not None: y=y.transpose('init_time','lead_time','ensemble_member','p') if ens else y.transpose('init_time','lead_time','p'); a[ii.get_indexer(j)]=y.values
        if ens and not members: a=np.stack([a[:,:,0],np.nanmean(a,2),np.nanstd(a,2)],2)
        R.append(a.astype('float16') if members else a)
    R=np.concatenate(R); np.save(f,R); print(name,R.shape,'nan (lead>0)',round(float(np.isnan(R[:,1:].astype('float32')).mean()),4),round(time.time()-t),flush=True)
for v in ('sw','lw','t','cc'): pull('noaa-gfs-forecast',v,'gfs_'+v,30)
for v in ('sw','lw','t','cc'): pull('ecmwf-aifs-single-forecast',v,'aifs_'+v,30)
pull('ecmwf-ifs-ens-forecast-15-day-0-25-degree','sw','ifs_sw_mem',8,True)
for v in ('lw','t'): pull('ecmwf-ifs-ens-forecast-15-day-0-25-degree',v,'ifs_'+v,8)
pull('ecmwf-aifs-ens-forecast','sw','aife_sw_mem',8,True)
for v in ('lw','t'): pull('ecmwf-aifs-ens-forecast',v,'aife_'+v,8)

# ---- next block ----
import subprocess, json, pandas as pd, numpy as np, time
o=[]
for pid in range(10,24):
    for a,b in [('2025-02-20','2025-09-01'),('2025-09-01','2026-03-01'),('2026-03-01','2026-08-01'),('2026-08-01','2026-12-01')]:
        u=f'https://api.solar.sheffield.ac.uk/pvlive/api/v4/pes/{pid}?start={a}T00:00:00&end={b}T00:00:00&extra_fields=installedcapacity_mwp'
        for k in range(4):
            r=subprocess.run(['curl','-s','--retry','3',u],capture_output=True,text=True).stdout
            try: d=json.loads(r)['data']; break
            except Exception: time.sleep(5); d=[]
        o+=d
G=pd.DataFrame(o,columns=['pes','t','mw','capmw']).drop_duplicates(['pes','t']); G['t']=pd.to_datetime(G.t).dt.tz_localize(None); G['h']=(G.t-pd.Timedelta(minutes=30)).dt.floor('h')
g=G.groupby(['pes','h'])[['mw','capmw']].mean().reset_index(); g.to_pickle(W+'gb.pkl'); print(len(g),g.h.min(),g.h.max(),g.groupby('pes').capmw.last().round(0).to_dict(), g.isna().mean().to_dict())

# ---- next block ----
import numpy as np, pandas as pd, xarray as xr, dynamical_catalog, time, os, warnings; warnings.filterwarnings('ignore')
PT=pd.read_csv(W+'points.csv'); G3=pd.read_csv(W+'G3.csv'); ix=[PT.index[PT.id==d][0] for d in G3.duid]; la0=PT.lat.values[ix]; lo0=PT.lon.values[ix]; I=pd.date_range('2025-02-26','2026-11-30'); R=3
d=np.arange(-R,R+1)*.25; dy,dx=np.meshgrid(d,d,indexing='ij'); near=lambda v:np.round(v/.25)*.25
la=xr.DataArray(near(la0)[:,None]+dy.ravel()[None],dims=('p','n')); lo=xr.DataArray(near(lo0)[:,None]+dx.ravel()[None],dims=('p','n')); ring=np.maximum(np.abs(dy),np.abs(dx)).ravel()/.25
def pull(src,name,step,sel=None):
    f=W+'nb_'+name+'.npy'
    if os.path.exists(f): return
    x=dynamical_catalog.open(src)['downward_short_wave_radiation_flux_surface']; x=x.sel(ensemble_member=sel) if sel is not None else x; o=[]; t=time.time()
    for k in range(0,len(I),step):
        for tr in range(5):
            try: y=x.sel(init_time=I[k:k+step]).sel(lead_time=slice(pd.Timedelta(0),pd.Timedelta(hours=36))).sel(latitude=la,longitude=lo,method='nearest').load().transpose('init_time','lead_time','p','n').values; break
            except Exception as e: print(name,k,repr(e)[:120],flush=True); time.sleep(8)
        o.append(np.stack([y[...,ring<=r].mean(-1) for r in range(R+1)],-1).astype('float32'))     # mean over 1x1, 3x3, 5x5, 7x7 cells
    o=np.concatenate(o); np.save(f,o); print(name,o.shape,float(np.isnan(o[:,1:]).mean()),round(time.time()-t),flush=True)
pull('ecmwf-aifs-single-forecast','A',30); pull('noaa-gfs-forecast','G',30); pull('ecmwf-ifs-ens-forecast-15-day-0-25-degree','C',10,0)

# ---- next block ----
import numpy as np, pandas as pd, xarray as xr, dynamical_catalog, time, os, warnings; warnings.filterwarnings('ignore')
PT=pd.read_csv(W+'points.csv'); G3=pd.read_csv(W+'G3.csv'); ix=[PT.index[PT.id==d][0] for d in G3.duid]; la0=PT.lat.values[ix]; lo0=PT.lon.values[ix]; I=pd.date_range('2025-02-26','2026-11-30'); R=3
d=np.arange(-R,R+1)*.25; dy,dx=np.meshgrid(d,d,indexing='ij'); near=lambda v:np.round(v/.25)*.25
la=xr.DataArray(near(la0)[:,None]+dy.ravel()[None],dims=('p','n')); lo=xr.DataArray(near(lo0)[:,None]+dx.ravel()[None],dims=('p','n')); ring=np.maximum(np.abs(dy),np.abs(dx)).ravel()/.25
def pull(src,name,step,sel=None):
    f=W+'nb2_'+name+'.npy'
    if os.path.exists(f): return
    x=dynamical_catalog.open(src)['downward_short_wave_radiation_flux_surface']; x=x.sel(ensemble_member=sel) if sel is not None else x; o=[]; t=time.time()
    for k in range(0,len(I),step):
        for tr in range(5):
            try: y=x.sel(init_time=I[k:k+step]).sel(lead_time=slice(pd.Timedelta(hours=36),pd.Timedelta(hours=60))).sel(latitude=la,longitude=lo,method='nearest').load().transpose('init_time','lead_time','p','n').values; break
            except Exception as e: print(name,k,repr(e)[:120],flush=True); time.sleep(8)
        o.append(np.stack([y[...,ring<=r].mean(-1) for r in range(R+1)],-1).astype('float32'))
    o=np.concatenate(o); np.save(f,o); print(name,o.shape,float(np.isnan(o).mean()),round(time.time()-t),flush=True)
pull('ecmwf-aifs-single-forecast','A',30); pull('noaa-gfs-forecast','G',30); pull('ecmwf-ifs-ens-forecast-15-day-0-25-degree','C',10,0)

# ---- next block ----
import numpy as np, pandas as pd, xarray as xr, dynamical_catalog, time, os, warnings; warnings.filterwarnings('ignore')
# (a) scripts: earlier-study style baselines = one physics run, no area averages, no earlier runs, same tuning as before
s=open(SRC+'ablB.py').read().split("run('abl_no_farm_identity'")[0]+"print('DONE')"; open(W+'ablB.py','w').write(s)
prior="exec(open(SRC+'netdata.py').read()); torch.set_num_threads(1); CH=json.load(open(W+'chosen.json'))\n"+r'''
cols=cont+[f'av_{s}' for s in SR]+['row']; ex=torch.tensor([j for j,c in enumerate(cols) if 'a1_' in c or 'a3_' in c or 'L_' in c]); D.x[...,ex]=0
for n in ('CNNLSTM','TiDE','Transformer'): run('prior_'+n,nets.ARCH[n],*CH[n],seeds=2,only=('C',))
print('DONE')
'''
compile(prior,'x','exec'); open(W+'prior.py','w').write(prior)
# (b) area averages for Britain and Egypt
PT=pd.read_csv(W+'points.csv'); q=PT[PT.set!='AU']; la0=q.lat.values; lo0=q.lon.values; I=pd.date_range('2025-02-26','2026-11-30'); d=np.arange(-3,4)*.25; dy,dx=np.meshgrid(d,d,indexing='ij'); near=lambda v:np.round(v/.25)*.25; ring=np.maximum(np.abs(dy),np.abs(dx)).ravel()/.25
la=xr.DataArray(near(la0)[:,None]+dy.ravel()[None],dims=('p','n')); lo=xr.DataArray(near(lo0)[:,None]+dx.ravel()[None],dims=('p','n')); x=dynamical_catalog.open('ecmwf-ifs-ens-forecast-15-day-0-25-degree')['downward_short_wave_radiation_flux_surface'].sel(ensemble_member=0); o=[]; t=time.time()
for k in range(0,len(I),10):
    for tr in range(5):
        try: y=x.sel(init_time=I[k:k+10]).sel(lead_time=slice(pd.Timedelta(0),pd.Timedelta(hours=60))).sel(latitude=la,longitude=lo,method='nearest').load().transpose('init_time','lead_time','p','n').values; break
        except Exception as e: print(k,repr(e)[:100]); time.sleep(6)
    o.append(np.stack([y[...,ring<=r].mean(-1) for r in range(4)],-1).astype('float32'))
o=np.concatenate(o); np.save(W+'nbx_C.npy',o); print(o.shape,np.isnan(o[:,1:]).mean(),round(time.time()-t))