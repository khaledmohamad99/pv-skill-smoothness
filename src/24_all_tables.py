# All tables and tests; writes final.pkl
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
exec(open(SRC+'ana.py').read()); exec(open(SRC+'nat.py').read())
OUTD=W+'paper/'; os.makedirs(OUTD,exist_ok=True); TB={}
rn=lambda d,k=2:{a:(round(float(b),k) if isinstance(b,(float,np.floating)) else b) for a,b in d.items()}; fm=lambda g:f'{g[0]:.1f} [{g[1]:.1f}, {g[2]:.1f}]'
for k in list(P):                               # one farm has too little history for a farm-only model at first: use the physical conversion there
    b=np.isnan(P[k])
    if b.any(): print('filled',k,round(b.mean(),4)); P[k]=np.where(b,np.clip(pd.concat([pd.read_pickle(W+'XA3.pkl')['pt_I']],axis=1)['pt_I'].values[okv][te],0,1.1),P[k])
NETS=[n for n in ('Gate','CNNLSTM','TiDE','Transformer') if n in QN]; P['F|Combined']=np.mean([P['N|'+n] for n in NETS]+[P['M|LightGBM all sources']],0); P['F|usual3']=np.mean([P['N|prior3_'+n] for n in ('CNNLSTM','TiDE','Transformer')],0); print('combined =',NETS,'+ LightGBM, equal weights')
# T1 fair comparison ------------------------------------------------------------------------------------------
SRC=['GFS','IFS single','AIFS single','IFS ens. mean']; r=[]
for lab,pre in (('1 day ahead, same variables','eq|'),('1 day ahead, radiation only','rad|'),('1 day ahead, same 6-hour resolution','6h|'),('2 days ahead, same variables','2d|')):
    for s in SRC: n=(pre if not (pre=='6h|' and s=='AIFS single') else 'eq|')+s; g=gain((pre if pre!='6h|' else 'eq|')+'AIFS single',n) if s!='AIFS single' else None; r.append(dict(test=lab,weather_model=s,**rn(row(n)),AIFS_RMSE_gain_pct=fm(g) if g else '',p=dm((pre if pre!='6h|' else 'eq|')+'AIFS single',n)[1] if g else np.nan,farms_where_AIFS_wins='%d/%d'%farmwins((pre if pre!='6h|' else 'eq|')+'AIFS single',n) if g else ''))
t=pd.DataFrame(r); j=t.p.notna(); t.loc[j,'p_holm']=holm(t.p[j]); TB['T1 fair weather comparison']=t
r=[dict(weather_model=n,**rn(row('jul|'+n))) for n in ('IFS single','AIFS ens. one member','AIFS single','AIFS ens. mean','IFS ens. mean')]; TB['T2 ensembles, trained from Jul25']=pd.DataFrame(r)
# T3 smoothness ------------------------------------------------------------------------------------------------
r=[]
for lab,pre,ai in (('1 day','S|','rad|AIFS single'),('2 days','2dS|','2dS|AIFS 1x1 area')):
    base=pre+'IFS 1 runs'
    for n in [f'IFS {k} runs' for k in (1,2,3,5,10,20,51)]+[f'IFS {q}x{q} area' for q in (3,5,7,9,11,13,17,21,25)]+['AIFS 1x1 area','AIFS 3x3 area','AIFS 5x5 area','AIFS 7x7 area','AIFS 13x13 area','AIFS 25x25 area','GFS 1x1 area','GFS 3x3 area','GFS 5x5 area','GFS 7x7 area']:
        k=pre+n
        if k not in P: k={'S|AIFS 1x1 area':'rad|AIFS single','S|GFS 1x1 area':'rad|GFS'}.get(k)
        if k is None: continue
        r.append(dict(horizon=lab,forecast=n,**{a:b for a,b in rn(row(k)).items() if a in('nRMSE','lo','hi')},gain_over_one_IFS_run_pct=fm(gain(k,base)),AIFS_gain_over_this_pct=fm(gain(ai,k)),p_AIFS_vs_this=round(dm(ai,k)[1],4) if k!=ai else np.nan))
TB['T3 smoothness test']=pd.DataFrame(r)
s1=lambda a:ci(a)[0]; f1=(s1('S|IFS 1 runs')-s1('S|IFS 7x7 area'))/(s1('S|IFS 1 runs')-s1('rad|AIFS single')); f2=(s1('2dS|IFS 1 runs')-s1('2dS|IFS 7x7 area'))/(s1('2dS|IFS 1 runs')-s1('2dS|AIFS 1x1 area'))
def share(b,a7,ai): q=[np.bincount(wk,L2(k),nW) for k in (b,a7,ai)]; v=[np.sqrt(z[RB].sum(1)/cnt[RB].sum(1)) for z in q]; f=(v[0]-v[1])/(v[0]-v[2]); return np.percentile(100*f,[2.5,97.5]).round(0)
print('share of the AI advantage over one IFS run reproduced by 7x7 averaging: 1 day %.0f%%'%(100*f1),share('S|IFS 1 runs','S|IFS 7x7 area','rad|AIFS single'),' 2 days %.0f%%'%(100*f2),share('2dS|IFS 1 runs','2dS|IFS 7x7 area','2dS|AIFS 1x1 area'))
for pre,ai in (('S|','rad|AIFS single'),('2dS|','2dS|AIFS 1x1 area')):
    N=[k for k in (1,3,5,10,20,51)]; v=[s1(pre+f'IFS {k} runs') for k in N]; print(pre,'AIFS equals an IFS mean of about',round(float(np.exp(np.interp(-s1(ai),[-x for x in v],np.log(N)))),1),'runs')
# Cross-Unet (Zhang et al. 2026), rolling test files written by cross.py: mean over the complete training runs
for tg in ('one','all'):
    f_=W+f'xu_{tg}.npz'
    if os.path.exists(f_):
        z_=np.load(f_); uk_=z_['uk']; dd_=pd.date_range('2025-02-26','2026-11-30').values[uk_%10000]+np.timedelta64(1,'D'); FO=[('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01')]; runs=[]
        for sd in range(5):
            if all(f's{sd}q{q}' in z_.files for q in range(4)):
                F_=np.full((len(uk_),24),np.nan,'float32')
                for q,(lo,hi) in enumerate(FO): F_[(dd_>=np.datetime64(lo))&(dd_<np.datetime64(hi))]=z_[f's{sd}q{q}']
                runs.append(F_[np.searchsorted(uk_,T.farm.values*10000+T.i.values),T.hr.values])
        if runs:
            P[f'X|{tg}']=np.mean(runs,0); assert np.isfinite(P[f'X|{tg}']).all(); print('Cross-Unet',tg,len(runs),'runs')
            fo=[((T.date>=lo)&(T.date<hi)).values for lo,hi in FO]; SEED['xu_'+tg]=np.array([[100*np.sqrt(np.mean((r_[k]-y[k])**2)) for r_ in runs] for k in fo])
# T4 models -----------------------------------------------------------------------------------------------------
M=[('Persistence','M|Persistence'),('Climatology + persistence (reference)','M|Climatology + persistence'),('Physical PV model + linear fit, mean of 51 IFS runs','M|Physical PV model + linear fit')]+[(f'Earlier-study setup: {a}, one IFS run','N|prior3_'+b) for a,b in (('CNN-LSTM','CNNLSTM'),('TiDE','TiDE'),('Transformer','Transformer'))]+[('Average of these three networks, one IFS run','F|usual3')]+[('Earlier-study setup: Cross-Unet, one IFS run','X|one')]+[('Ridge, one per farm, all sources','M|Ridge, one per farm'),('LightGBM, all sources','M|LightGBM all sources'),('TiDE, all sources','N|TiDE'),('Transformer, all sources','N|Transformer'),('CNN-LSTM, all sources','N|CNNLSTM'),('Cross-Unet, all sources','X|all'),('Trust-gate network, all sources','N|Gate'),('Combined forecast (this work)','F|Combined')]
M=[(a,b) for a,b in M if b in P]; ref=s1('M|Climatology + persistence'); r=[]
for a,b in M: q=QN.get(b[2:]) if b[:2]=='N|' else None; r.append(dict(model=a,**rn(row(b)),skill_vs_reference_pct=round(100*(1-s1(b)/ref),1),CRPS=round(crps(q),2) if q is not None else np.nan,combined_gain_pct=fm(gain('F|Combined',b)) if b!='F|Combined' else '',p=dm('F|Combined',b)[1] if b!='F|Combined' else np.nan))
t=pd.DataFrame(r); j=t.p.notna(); t.loc[j,'p_holm']=holm(t.p[j]); pv=mcs([b for _,b in M]); t['MCS_p']=[round(pv[b],3) for _,b in M]; TB['T4 forecasting models']=t
# T5 ablation ---------------------------------------------------------------------------------------------------
r=[]
for a,b in [('Full trust-gate network','N|Gate'),('Without AI weather','N|abl_physics_sources'),('Without physics weather','N|abl_AI_sources'),('Equal weights, no gate','N|abl_equal_weights'),('No bounded correction','N|abl_no_correction'),('No source dropout','N|abl_no_source_dropout'),('LightGBM all sources','M|LightGBM all sources'),('LightGBM without AI weather','M|LightGBM physics only'),('LightGBM without physics weather','M|LightGBM AI only')]:
    if b in P: f='N|Gate' if b[0]=='N' else 'M|LightGBM all sources'; r.append(dict(variant=a,**{k:v for k,v in rn(row(b)).items() if k in('nRMSE','lo','hi','nMAE')},CRPS=round(crps(QN[b[2:]]),2) if b[0]=='N' else np.nan,full_model_gain_pct=fm(gain(f,b)) if b!=f else '',p=round(dm(f,b)[1],4) if b!=f else np.nan))
fw=np.array([((T.date>=u)&(T.date<v)).sum() for u,v in (('2025-12-01','2026-03-01'),('2026-03-01','2026-06-01'),('2026-06-01','2026-09-01'),('2026-09-01','2026-12-01'))],float)
def one_run(b):                              # error of a single training run, averaged over runs: fair where the numbers of runs differ
    e=SEED.get(b[2:])
    if b[0]!='N' or e is None: return np.nan
    e=np.asarray(e,float); return round(float(np.sqrt((fw[:,None]*e**2).sum(0)/fw.sum()).mean()),2)
nmb={'Full trust-gate network':'N|Gate','Without AI weather':'N|abl_physics_sources','Without physics weather':'N|abl_AI_sources','Equal weights, no gate':'N|abl_equal_weights','No bounded correction':'N|abl_no_correction','No source dropout':'N|abl_no_source_dropout'}
for q in r: q['single_run_nRMSE']=one_run(nmb.get(q['variant'],'M|'))
TB['T5 ablation']=pd.DataFrame(r); r=[]
for k,a in (('AI','AI weather missing'),('IFS','IFS missing'),('GFS','GFS missing'),('IFS+GFS','All physics weather missing')):
    d=dict(at_test_time=a)
    for m in ('Gate','abl_no_source_dropout'):
        if f'N|{m}|off_{k}' in P: d[{'Gate':'trained with source dropout','abl_no_source_dropout':'trained without'}[m]]=round(s1(f'N|{m}|off_{k}'),2)
    r.append(d)
TB['T6 missing weather source']=pd.DataFrame(r)
# T7 probabilistic: rolling recalibration of quantile levels on the last 45 days known at issue time ------------
TAU=np.arange(1,20)/20; dn=T.i.values
def recal(Q):
    R_=Q.copy(); g=np.concatenate([[0],TAU,[1]])
    for d in np.unique(dn):
        w=(dn>=d-46)&(dn<=d-2)
        if w.sum()<8000: continue
        c=np.maximum.accumulate((y[w][:,None]<=Q[w]).mean(0)); lv=np.interp(TAU,np.concatenate([[0],c+np.arange(19)*1e-9,[1]]),g).clip(.01,.99); m=dn==d; q=Q[m]; ext=np.concatenate([q[:,:1]-(q[:,1:2]-q[:,:1]),q,q[:,-1:]+(q[:,-1:]-q[:,-2:-1])],1); R_[m]=np.stack([(lambda i,f:ext[:,i]*(1-f)+ext[:,i+1]*f)(int(l*20) if l<1 else 19,l*20-int(l*20)) for l in lv],1).clip(0,1.1)
    return np.sort(R_,1)
QN['combined']=np.mean([QN[n] for n in NETS],0); QN['combined, recalibrated']=recal(QN['combined']); r=[]
for a,b in [('GFS only','only_GFS'),('One IFS run only','only_IFSsingle'),('AIFS only','only_AIFS'),('IFS ensemble only','only_IFSens'),('All sources, trust gate','Gate'),('All sources, combined networks','combined'),('All sources, combined, recalibrated','combined, recalibrated')]:
    if b in QN: q=QN[b]; r.append(dict(forecast=a,CRPS=round(crps(q),2),**{f'coverage_{p_}':round(100*cover(q,i,k)[0],1) for p_,i,k in (('50',4,14),('80',1,17),('90',0,18))},width_80=round(cover(q,1,17)[1],1),width_90=round(cover(q,0,18)[1],1)))
TB['T7 probabilistic forecasts']=pd.DataFrame(r)
# T8 national ---------------------------------------------------------------------------------------------------
PR4=pickle.load(open(W+'PR4.pkl','rb')); PR3=pickle.load(open(W+'PR3.pkl','rb')); ka=XA.farm.values*10000+XA.i.values; ha=XA.hr.values-5; al=[PR4['LightGBM all sources']]
for n in NETS: d=np.load(W+f'net_{n}.npz'); al.append(d['M'][np.searchsorted(d['uk'],ka),ha])
cm=np.mean(al,0); cm[(XA.date<'2025-12-01').values]=np.nan; R_,N=national({'C':cm}); N['mix']=(N.C_c+N.op_c)/2; cp=N.act.max(); r=[]
for a,b in (('Operator, official','op'),('Operator, level corrected','op_c'),('This work, level corrected','C_c'),('Average of this work and the level-corrected operator forecast','mix')): r.append(dict(forecast=a,**rn(natstats(N,b,cp),1),gain_over_official_pct=fm(natgain(N,b,'op')) if b!='op' else '',gain_over_corrected_pct=fm(natgain(N,b,'op_c')) if b not in('op','op_c') else ''))
TB['T8 national vs grid operator']=pd.DataFrame(r); t=R_.groupby('reg').apply(lambda d:pd.Series({'operator':((d.op-d.act)**2).mean()**.5,'operator, corrected':((d.op_c-d.act)**2).mean()**.5,'this work':((d.C_c-d.act)**2).mean()**.5,'averaged':(((d.C_c+d.op_c)/2-d.act)**2).mean()**.5,'max output MW':d.act.max()})).round(1).reset_index(); TB['T9 by grid region, RMSE MW']=t
TB['T10 farms never seen in training']=pd.DataFrame([dict(forecast=a,**{k:v for k,v in rn(row(b)).items() if k in('nRMSE','lo','hi','nMAE')},same_inputs_with_farm_history=round(s1(c),2)) for a,b,c in (('GFS','M|Unseen farm, GFS','eq|GFS'),('AIFS, one run','M|Unseen farm, AIFS single','eq|AIFS single'),('IFS ensemble mean','M|Unseen farm, IFS ens. mean','eq|IFS ens. mean'),('All sources','M|Unseen farm, all sources','M|LightGBM all sources'))])
# T11 other places -----------------------------------------------------------------------------------------------
O=pickle.load(open(W+'ext.pkl','rb')); r=[]; EXT={}
for c,(Xc,o) in O.items():
    q=(Xc.date>='2025-12-01').values; w=((Xc.i.values-Xc.i.values[q].min())//7)[q]; nw=w.max()+1; yy=Xc.y.values[q]; I=np.random.default_rng(0).integers(0,nw,(2000,nw)); l={k:np.bincount(w,(v[q]-yy)**2,nw) for k,v in o.items()}; c_=np.bincount(w,minlength=nw); gg=lambda a,b:(100*(1-np.sqrt(l[a].sum()/l[b].sum())),*np.percentile(100*(1-np.sqrt(l[a][I].sum(1)/l[b][I].sum(1))),[2.5,97.5])); EXT[c]={k:(100*np.sqrt(v.sum()/c_.sum()),*np.percentile(100*np.sqrt(v[I].sum(1)/c_[I].sum(1)),[2.5,97.5])) for k,v in l.items()}
    for k in ['No weather model','GFS','IFS single','AIFS single','IFS ens. mean','Physics models','All']+[f'ens|{z}' for z in ('IFS 1 runs','IFS 5 runs','IFS 10 runs','IFS 20 runs','IFS 51 runs','IFS 3x3 area','IFS 5x5 area','IFS 7x7 area','AIFS single') if f'ens|{z}' in l]: r.append(dict(place={'GB':'Great Britain, 14 regions, measured-based output','EG':'Egypt, 4 sites, satellite irradiance'}[c],forecast=k.replace('ens|','radiation only: '),nRMSE=round(EXT[c][k][0],2),lo=round(EXT[c][k][1],2),hi=round(EXT[c][k][2],2),AIFS_gain_pct=fm(gg('ens|AIFS single' if 'ens|' in k else 'AIFS single',k)) if 'AIFS' not in k else ''))
TB['T11 Britain and Egypt']=pd.DataFrame(r)
# T12 robustness -------------------------------------------------------------------------------------------------
fa=G.duid.values[T.farm]; mo=T.date.dt.month.values; reg=G.region.values[T.farm]; g2=[T.farm,T.i]; den=(T.x30*T.pt0).groupby(g2).transform('sum').values; ratio=lambda v:pd.Series(v).groupby([T.farm.values,T.i.values]).transform('sum').values/den
rt=ratio(y)                                      # observed clear-sky ratio of the day
rf=ratio((P['eq|IFS single']+P['eq|AIFS single'])/2)   # the same ratio from the forecasts (mean of IFS and AIFS); sky classes are formed with this one, because sorting by the outcome biases a comparison of forecasts
qc=np.quantile(rf,[(rt<.4).mean(),(rt<.8).mean()])     # limits that give classes of the same size as 0.4 and 0.8 on the observed ratio
SUB={'All test hours':np.ones(len(T),bool),'Uncurtailed hours only (metered output)':unc,'Before the update (to 12 May 2026)':(T.date<'2026-05-13').values,'After the update (from 14 May 2026)':(T.date>='2026-05-14').values,'Overcast days (by forecast)':rf<qc[0],'Mixed days (by forecast)':(rf>=qc[0])&(rf<qc[1]),'Clear days (by forecast)':rf>=qc[1],'Dec-Feb':np.isin(mo,[12,1,2]),'Mar-May':np.isin(mo,[3,4,5]),'Jun-Aug':np.isin(mo,[6,7,8]),'Sep-Nov':np.isin(mo,[9,10,11]),**{g:reg==g for g in ('NSW1','QLD1','SA1','VIC1')}}; r=[]
for a,m in SUB.items(): r.append(dict(subset=a,hours=int(m.sum()),**{n:round(ci(k,m)[0],2) for n,k in (('IFS single','S|IFS 1 runs'),('IFS 7x7','S|IFS 7x7 area'),('IFS mean','S|IFS 51 runs'),('AIFS','rad|AIFS single'),('Combined','F|Combined'))},AIFS_vs_IFS_single=fm(gain('rad|AIFS single','S|IFS 1 runs',m)),AIFS_vs_IFS_7x7=fm(gain('rad|AIFS single','S|IFS 7x7 area',m)),Combined_vs_IFS_mean=fm(gain('F|Combined','S|IFS 51 runs',m))))
TB['T12 robustness']=pd.DataFrame(r); TB['T13 seeds']=pd.DataFrame([dict(network=n,**{f'fold{f+1}':f'{s.mean():.2f} ± {s.std(ddof=1):.2f}' for f,s in enumerate(SEED[n])}) for n in SEED if SEED[n].shape[1]>1])
if os.path.exists(W+'chronos.npz'):
    d=np.load(W+'chronos.npz'); kk=d['f'].astype(int)*10000+(pd.DatetimeIndex(d['d'].astype('datetime64[ns]'))-pd.Timestamp('2025-02-27')).days.values; o=np.argsort(kk); pos=np.searchsorted(kk[o],key); pos=np.minimum(pos,len(kk)-1); m=kk[o][pos]==key; cpz=np.full(len(T),np.nan); cpz[m]=d['M'][o][pos[m],hh[m]].clip(0,1.1); P['Chronos']=np.where(m,cpz,y); qz=d['Q'][o][pos[m],hh[m]].clip(0,1.1); e=y[m][:,None]-qz; t_=TAU
    TB['T14 Chronos-2, every 8th day']=pd.DataFrame([dict(model=a,hours=int(m.sum()),nRMSE=round(ci(b,m)[0],2),nMAE=round(100*np.abs(P[b]-y)[m].mean(),2),combined_gain_pct=fm(gain('F|Combined',b,m)) if b!='F|Combined' else '') for a,b in (('Chronos-2, zero-shot, weather inputs','Chronos'),('LightGBM, all sources','M|LightGBM all sources'),('CNN-LSTM, all sources','N|CNNLSTM'),('Combined forecast','F|Combined'))]); print('Chronos CRPS',round(100*2*np.maximum(t_*e,(t_-1)*e).mean(),2))
if 'Gate' in QN:
    d=np.load(W+'net_Gate.npz'); wt=d['WT'][np.searchsorted(d['uk'],key),hh]; mp=np.array([0,0,1,1,2,2,3,3,4,4,5,5,0,0,1,1,3,3]); ws=pd.DataFrame({n:wt[:,mp==j].sum(1) for j,n in enumerate(['GFS','IFS single','IFS ens. mean','AIFS single','AIFS ens. member','AIFS ens. mean'])}); ws['sky']=np.select([rt<.4,rt<.8],['overcast','mixed'],'clear'); TB['T15 trust weights by sky']=pd.concat([ws.groupby('sky').mean(),ws.drop(columns='sky').mean().to_frame('all').T]).round(3).reset_index(names='sky')

# T16-T18: the 12 May 2026 weather-model update ------------------------------------------------------------------
sn=pickle.load(open(W+'season.pkl','rb')); TB['T16 same months, two years']=pd.DataFrame([dict(period=k,hours=v['hours'],**v['rmse'],**{('AIFS_gain_'+a[8:] if a.startswith('AIFS vs') else a):'%.1f [%.1f, %.1f]'%tuple(b) for a,b in v.items() if a not in('rmse','hours')}) for k,v in sn.items()])
V=pickle.load(open(W+'version.pkl','rb')); vi=V['i']; vw=(vi-vi.min())//7; nv=vw.max()+1; vc=np.bincount(vw,minlength=nv); IV=np.random.default_rng(0).integers(0,nv,(2000,nv)); lv={k:np.bincount(vw,(o-V['y'])**2,nv) for k,o in V['PV'].items()}; vg=lambda a,b:(100*(1-np.sqrt(lv[a].sum()/lv[b].sum())),*np.percentile(100*(1-np.sqrt(lv[a][IV].sum(1)/lv[b][IV].sum(1))),[2.5,97.5])); r=[]
for (n,l) in V['PV']:
    r.append(dict(weather_source=n,retraining=l,nRMSE_Jun_Nov_2026=round(float(100*np.sqrt(lv[(n,l)].sum()/vc.sum())),2),gain_over_quarterly_pct=fm(vg((n,l),(n,'quarterly retraining'))) if l!='quarterly retraining' else ''))
TB['T17 cure for a weather-model update']=pd.DataFrame(r); print('with the cure, AIFS vs IFS single',fm(vg(('AIFS single','monthly + version flag'),('IFS single','monthly + version flag'))),'vs IFS mean',fm(vg(('AIFS single','monthly + version flag'),('IFS ens. mean','monthly + version flag'))))
r=[]
def pgain(Xc,o,q,A_,B_):                          # AIFS gain with its interval for a period and place
    w=Xc.i.values[q]; w=(w-w.min())//7; n=w.max()+1; I=np.random.default_rng(0).integers(0,n,(2000,n)); l=[np.bincount(w,(o[k][q]-Xc.y.values[q])**2,n) for k in (A_,B_)]; return 100*(1-np.sqrt(l[0].sum()/l[1].sum())),*np.percentile(100*(1-np.sqrt(l[0][I].sum(1)/l[1][I].sum(1))),[2.5,97.5])
for c,(Xc,o) in O.items():
    for lab,q in (('before 12 May 2026',((Xc.date>='2025-12-01')&(Xc.date<'2026-05-13')).values),('after',(Xc.date>='2026-05-14').values)):
        e=lambda k:100*np.sqrt(np.mean((o[k][q]-Xc.y.values[q])**2)); r.append(dict(place=c,period=lab,hours=int(q.sum()),**{k:round(float(e(k)),2) for k in ('GFS','IFS single','AIFS single','IFS ens. mean','All')},AIFS_gain_over_IFS_single_pct=fm(pgain(Xc,o,q,'AIFS single','IFS single'))))
TB['T18 update effect elsewhere']=pd.DataFrame(r)
for k,v in TB.items(): print('\n###',k); print(v.to_string(index=False))
if os.path.exists(W+'rough.pkl'):
    z_=pd.read_pickle(W+'rough.pkl'); q_=z_.groupby('model')[['mean','s3','s7']].agg(lambda v:np.sqrt((v.astype(float)**2).mean())); b_=q_.loc['IFS, one run']; pv_=z_.pivot(index='date',columns='model',values='s3'); TB['T21 roughness of the fields']=pd.DataFrame([dict(field=n,variation_3x3=round(q_.s3[n],1),share_of_one_IFS_run_3x3=round(q_.s3[n]/b_.s3,2),variation_7x7=round(q_.s7[n],1),share_of_one_IFS_run_7x7=round(q_.s7[n]/b_.s7,2),days_smoother_than_one_IFS_run='' if n=='IFS, one run' else f"{int((pv_[n]<pv_['IFS, one run']).sum())}/{len(pv_)}") for n in ('IFS, one run','IFS, mean of 10','IFS, mean of 51','AIFS, one run')])
pickle.dump(dict(TB=TB,EXT=EXT,N=N),open(W+'final.pkl','wb'))

# readable names in the table of training runs
Z=pickle.load(open(W+'final.pkl','rb')); t=Z['TB']['T13 seeds']; t=t[~t.network.str.match(r'prior_')].copy(); t.loc[len(t)+99]=['xu_all']+[f'{v:.2f} (one run)' for v in SEED['xu_all'][:,0]]
NM={'Gate':'Trust-gate network','CNNLSTM':'CNN-LSTM','TiDE':'TiDE','Transformer':'Transformer','xu_all':'Cross-Unet','xu_one':'Earlier-study setup: Cross-Unet','only_GFS':'Trust-gate, GFS only','only_IFSsingle':'Trust-gate, one IFS run only','only_IFSens':'Trust-gate, IFS ensemble only','only_AIFS':'Trust-gate, AIFS only','prior3_CNNLSTM':'Earlier-study setup: CNN-LSTM','prior3_TiDE':'Earlier-study setup: TiDE','prior3_Transformer':'Earlier-study setup: Transformer','abl_physics_sources':'Trust-gate without AI weather','abl_AI_sources':'Trust-gate without physics weather','abl_equal_weights':'Trust-gate, equal weights','abl_no_correction':'Trust-gate, no bounded correction','abl_no_source_dropout':'Trust-gate, no source dropout'}
assert set(t.network)==set(NM); t['network']=t.network.map(NM); Z['TB']['T13 seeds']=t.sort_values('network').rename(columns=dict(fold1='Dec-Feb',fold2='Mar-May',fold3='Jun-Aug',fold4='Sep-Nov')).reset_index(drop=True); pickle.dump(Z,open(W+'final.pkl','wb'))
