# Writes the public dataset and the file with all test forecasts
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
import pandas as pd, numpy as np
exec(open(SRC+'29_additional_tables.py').read())
XB=pd.concat([pd.read_pickle(W+'XA3.pkl'),pd.read_pickle(W+'XAarea.pkl')],axis=1); G=pd.read_csv(W+'G3.csv'); XB=XB[XB.ok==1]
CB=np.mean([P['N|'+n] for n in ('Gate','CNNLSTM','TiDE','Transformer')]+[P['M|LightGBM all sources']],0); QQ=np.mean([QN[n] for n in ('Gate','CNNLSTM','TiDE','Transformer')],0)
B=XB.reset_index(drop=True); O=pd.DataFrame(dict(duid=G.duid.values[B.farm],date=B.date.dt.strftime('%Y-%m-%d'),hour=B.hr))
N_={'tgt':'target','ym':'measured','y':'operator_uigf','cut':'curtailed_share','pt0':'clearsky_tracker','pf0':'clearsky_fixed','cs':'clearsky_irradiance','zen':'zenith','d1':'last_day_ratio','d7':'last_7_days_ratio','x30':'max_30_days','s7':'sd_7_days','y1':'same_hour_1_day_before','y2':'same_hour_2_days_before'}
for a,b in N_.items(): O[b]=B[a]
SS=dict(G='gfs',C='ifs_single',I='ifs_mean51',A='aifs_single',D='aifs_member',E='aifs_mean')
for s,n in SS.items():
    for v,w in (('k','clearsky_ratio'),('lw','longwave'),('t','temp_c'),('pt','pv_tracker')): O[f'{n}_{w}']=B[f'{v}_{s}']
O['ifs_spread']=B.s_I
for s in 'GCA': O[f'{SS[s]}_clearsky_ratio_7x7']=B[f'ka3_{s}']
q=(B.date>='2025-12-01').values; assert q.sum()==len(CB) and np.allclose(B.tgt.values[q],y); O['test_combined_forecast']=np.nan; O.loc[q,'test_combined_forecast']=CB
for i,l in ((1,'q10'),(9,'q50'),(17,'q90')): O['test_'+l]=np.nan; O.loc[q,'test_'+l]=QQ[:,i]
print(O.describe().T[['count','mean','min','max']].round(3).to_string())
for c in O.columns[3:]: O[c]=O[c].astype('float64').round(4 if 'temp' not in c and 'longwave' not in c and 'zenith' not in c else 1)
O.to_csv(W+'solar_fleet_dataset_v2.csv.gz',index=False,compression=dict(method='gzip',compresslevel=6)); G.to_csv('farms.csv',index=False); print(os.path.getsize('solar_fleet_dataset_v2.csv.gz')/1e6,O.shape)
print(100*np.sqrt(np.nanmean((O.test_combined_forecast-O.target)[q]**2)), list(G.columns), G.status.unique())
# ---- all test forecasts used in the main tables, one column each
for h_,h in (('1d','1 day'),('2d','2 days')):
    for k,n_ in AD[h].items(): P[f'aw{h_}|{k}']=P[n_]
    P[f'qf{h_}']=P[QU[h]['LF']]
COL={ # column in the file: forecast
'd1_gfs':'eq|GFS','d1_ifs':'eq|IFS single','d1_aifs':'eq|AIFS single','d1_ifs51':'eq|IFS ens. mean',
'd2_gfs':'2d|GFS','d2_ifs':'2d|IFS single','d2_aifs':'2d|AIFS single','d2_ifs51':'2d|IFS ens. mean',
**{f'sun_d1_{b}':a for a,b in (('S|IFS 1 runs','ifs'),('S|IFS 7x7 area','ifs_7x7'),('S|IFS 9x9 area','ifs_9x9'),('S|IFS 10 runs','ifs10'),('S|IFS 51 runs','ifs51'),('rad|AIFS single','aifs'))},
**{f'sun_d2_{b}':a for a,b in (('2dS|IFS 1 runs','ifs'),('2dS|IFS 7x7 area','ifs_7x7'),('2dS|IFS 9x9 area','ifs_9x9'),('2dS|IFS 51 runs','ifs51'),('2dS|AIFS 1x1 area','aifs'))},
**{f'adapted_{h}_{b}':f'aw{h_}|{a}' for h,h_ in (('d1','1d'),('d2','2d')) for a,b in (('IFS','ifs'),('I7','ifs_7x7'),('I9','ifs_9x9'),('M51','ifs51'),('AIFS','aifs'))},
'persistence':'M|Persistence','reference':'M|Climatology + persistence','physical_linear':'M|Physical PV model + linear fit',
'usual_cnnlstm':'N|prior3_CNNLSTM','usual_tide':'N|prior3_TiDE','usual_transformer':'N|prior3_Transformer','usual_crossunet':'X|one',
'ridge':'M|Ridge, one per farm','lightgbm':'M|LightGBM all sources','tide':'N|TiDE','transformer':'N|Transformer','cnnlstm':'N|CNNLSTM','crossunet':'X|all','trustgate':'N|Gate','combined':'F|Combined'}

F=pd.DataFrame(dict(duid=G.duid.values[T.farm],date=T.date.dt.strftime('%Y-%m-%d'),hour=T.hr,actual=y.astype('float64').round(4),curtailed=(T.cut.values>0).astype(int)))
for c,k in COL.items(): F[c]=np.asarray(P[k],'float64').round(4)
F.to_csv(W+'test_forecasts.csv.gz',index=False,compression=dict(method='gzip',compresslevel=9)); F.to_csv(W+'test_forecasts.csv.xz',index=False); print(F.shape,round(os.path.getsize(W+'test_forecasts.csv.gz')/1e6,1),'MB')
H=N[['act','op','op_c','C_c','mix']].rename(columns=dict(act='actual_mw',op='operator_mw',op_c='operator_corrected_mw',C_c='this_work_corrected_mw',mix='average_mw')).round(2); H.index.name='hour_start'; H.to_csv(W+'national_hourly.csv'); print(H.shape)

# ---- learned filter, sky class (by forecast) and region, same rows (a separate file keeps each file below 25 MB)
D_=F[['duid','date','hour']].copy(); D_['region']=reg; D_['sky']=np.select([rf<qc[0],rf<qc[1]],['overcast','mixed'],'clear')
for c,k in (('sun_d1_ifs_filter','qf1d'),('sun_d2_ifs_filter','qf2d'),('adapted_d1_ifs_filter','aw1d|LF'),('adapted_d2_ifs_filter','aw2d|LF')): D_[c]=np.asarray(P[k],'float64').round(4)
D_.to_csv(W+'filter_forecasts.csv.xz',index=False)
# ---- June to November 2026: remedies for the weather-model update (Table 9) and negative controls of the version flag
m=(T.date>='2026-06-01').values; U=F.loc[m,['duid','date','hour','actual']].reset_index(drop=True); V=pickle.load(open(W+'version.pkl','rb')); C_=pickle.load(open(W+'flag_tests.pkl','rb')); assert np.allclose(V['y'],y[m]) and np.allclose(C_['y'],y[m])
RT={'quarterly retraining':'quarterly','monthly retraining':'monthly','monthly + version flag':'flag','monthly + version flag, new-version days weigh 5x':'flag_weight5'}; SR={'AIFS single':'aifs','IFS single':'ifs','IFS ens. mean':'ifs51','All sources (LightGBM)':'all'}; FT={'no flag':'none','flag 14 May':'true','false flag 1 Mar':'false_mar','false flag 1 Jan':'false_jan'}
for (n,l),v in V['PV'].items(): U[f'remedy_{SR[n]}_{RT[l]}']=np.round(np.asarray(v,'float64'),4)
for (n,l),v in C_['PV'].items(): U[f'control_{n.lower()}_{FT[l]}']=np.round(np.asarray(v,'float64'),4)
U.to_csv(W+'update_forecasts.csv.xz',index=False); print(U.shape)
