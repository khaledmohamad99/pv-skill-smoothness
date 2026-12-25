# Additional checks: smoothing references, seasons, error parts, sensitivity to lag and block length, negative controls of the version flag, farm coverage.
# Runs 24_all_tables.py first and adds its tables to final.pkl.
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
exec(open(SRC+'24_all_tables.py').read())
Q3f=pickle.load(open(W+'PR3f.pkl','rb')); P5=pickle.load(open(W+'PR5.pkl','rb')); late=(T.date>='2026-06-01').values; pre=(T.date<'2026-05-13').values
QU={'1 day':{'IFS':'S|IFS 1 runs','I7':'S|IFS 7x7 area','I9':'S|IFS 9x9 area','M51':'S|IFS 51 runs','AIFS':'rad|AIFS single'},'2 days':{'IFS':'2dS|IFS 1 runs','I7':'2dS|IFS 7x7 area','I9':'2dS|IFS 9x9 area','M51':'2dS|IFS 51 runs','AIFS':'2dS|AIFS 1x1 area'}}; SF={'IFS':'IFS 1x1','I7':'IFS 7x7','I9':'IFS 9x9','AIFS':'AIFS 1x1','M51':'IFS 51 runs'}; AD={}
for h,o in QU.items():
    d_='1d' if h=='1 day' else '2d'; AD[h]={}
    for k,v in o.items(): AD[h][k]=f'ad{d_}|{k}'; P[AD[h][k]]=np.where(late,np.asarray(Q3f[f'{d_}|{SF[k]}'])[te],P[v])
    for k,s_ in (('LF','IFS'),('AF','AIFS')):
        if f'{d_}|{s_} learned filter' in P5: z=P5[f'{d_}|{s_} learned filter']; o[k]=f'q{d_}|{k}'; AD[h][k]=f'ad{d_}|{k}'; P[o[k]]=np.asarray(z['quarterly'])[te].astype(float); P[AD[h][k]]=np.asarray(z['adapted'])[te].astype(float)
def shr(b,a,ai,m=None):
    s=[np.bincount(wk,L2(k,m),nW) for k in (b,a,ai)]; f=lambda r:100*(np.sqrt(r[0])-np.sqrt(r[1]))/(np.sqrt(r[0])-np.sqrt(r[2])); return '%.0f [%.0f, %.0f]'%(f([x.sum() for x in s]),*np.percentile(f([x[RB].sum(1) for x in s]),[2.5,97.5]))
RN={'I7':'7 x 7 mean','LF':'learned filter','M51':'mean of 51 runs'}; r=[]; r2=[]
for h in QU:
    for case,S_,m in (('whole year, quarterly',QU[h],None),('1 Dec - 12 May, quarterly',QU[h],pre),('whole year, adapted',AD[h],None)):
        for k,n in RN.items(): r.append(dict(horizon=h,case=case,reference=n,E_IFS=round(ci(S_['IFS'],m)[0],2),E_ref=round(ci(S_[k],m)[0],2),E_AIFS=round(ci(S_['AIFS'],m)[0],2),AIFS_vs_IFS=fm(gain(S_['AIFS'],S_['IFS'],m)),share=shr(S_['IFS'],S_[k],S_['AIFS'],m),AIFS_vs_ref=fm(gain(S_['AIFS'],S_[k],m)),p=dm(S_['AIFS'],S_[k])[1] if m is None else np.nan))
    for n,q in (('Dec-Feb',[12,1,2]),('Mar-May',[3,4,5]),('Jun-Aug',[6,7,8]),('Sep-Nov',[9,10,11])):
        m=np.isin(mo,q); S_=AD[h]; r2.append(dict(horizon=h,season=n,**{k:round(ci(S_[k],m)[0],2) for k in ('IFS','I7','LF','M51','AIFS')},**{'vs_'+k:fm(gain(S_['AIFS'],S_[k],m)) for k in ('IFS','I7','LF','M51')}))
TB['T22 smoothness references']=pd.DataFrame(r); TB['T23 smoothness by season']=pd.DataFrame(r2)
for h in QU: print(h,'adapted, 9 x 9: share',shr(AD[h]['IFS'],AD[h]['I9'],AD[h]['AIFS']),'gain',fm(gain(AD[h]['AIFS'],AD[h]['I9'])),'| learned filter against 7 x 7',fm(gain(AD[h]['LF'],AD[h]['I7'])),'AIFS filter against AIFS',fm(gain(AD[h]['AF'],AD[h]['AIFS'])) if 'AF' in AD[h] else '')
r=[]                                             # Eq. (7)
for h in QU:
    for lab,S_ in (('quarterly',QU[h]),('adapted',AD[h])):
        for k,n in (('IFS','IFS, one run'),('I7','IFS, 7 x 7 mean'),('LF','IFS, learned filter'),('M51','IFS, mean of 51 runs'),('AIFS','AIFS, one run')):
            f_=P[S_[k]]; c_=np.corrcoef(f_,y)[0,1]; r.append(dict(horizon=h,calibration=lab,forecast=n,bias=round(100*(f_-y).mean(),2),bias2=1e4*(f_-y).mean()**2,spread=1e4*(f_.std()-c_*y.std())**2,corr=1e4*(1-c_**2)*y.var(),rho=c_))
TB['T24 error parts']=pd.DataFrame(r).round(4)
def gblock(a,b,days):
    w=i0//days; n=w.max()+1; I=np.random.default_rng(0).integers(0,n,(2000,n)); s,q=(np.bincount(w,L2(k),n) for k in (a,b)); return 100*(1-np.sqrt(s.sum()/q.sum())),*np.percentile(100*(1-np.sqrt(s[I].sum(1)/q[I].sum(1))),[2.5,97.5])
r=[]
for h in QU:
    for k,n in (('I7','7 x 7 mean'),('LF','learned filter')): r.append(dict(horizon=h,reference=n,**{f'p_lag_{l}':round(dm(AD[h]['AIFS'],AD[h][k],l)[1],4) for l in (7,14,28)},week_blocks=fm(gblock(AD[h]['AIFS'],AD[h][k],7)),four_week_blocks=fm(gblock(AD[h]['AIFS'],AD[h][k],28))))
TB['T25 lag and block length']=pd.DataFrame(r)
r=[]                                             # gain by period, quarterly refits, all variables and irradiance only
for n,m in (('Dec-Feb',np.isin(mo,[12,1,2])),('1 Mar - 12 May',pre&(T.date>='2026-03-01').values),('April',mo==4),('1 Dec - 12 May (before the update)',pre),('14 May - 30 Nov (after the update)',(T.date>='2026-05-14').values)): r.append(dict(period=n,hours=int(m.sum()),all_variables=fm(gain('eq|AIFS single','eq|IFS single',m)),irradiance_only=fm(gain('rad|AIFS single','S|IFS 1 runs',m)),vs_51_runs=fm(gain('eq|AIFS single','eq|IFS ens. mean',m))))
TB['T26 gain by period']=pd.DataFrame(r)
f_=W+'flag_tests.pkl'                             # negative controls of the version flag (script 30)
if os.path.exists(f_):
    C_=pickle.load(open(f_,'rb')); w=(C_['i']-C_['i'].min())//7; n=w.max()+1; I=np.random.default_rng(0).integers(0,n,(2000,n)); l={k:np.bincount(w,(v-C_['y'])**2,n) for k,v in C_['PV'].items()}; c=np.bincount(w); r=[]
    for s in ('AIFS','IFS','GFS'):
        for q in ('no flag','flag 14 May','false flag 1 Mar','false flag 1 Jan'): a,b=l[(s,q)],l[(s,'no flag')]; r.append(dict(weather_model=s,flag=q,nRMSE=round(100*np.sqrt(a.sum()/c.sum()),2),gain=fm((100*(1-np.sqrt(a.sum()/b.sum())),*np.percentile(100*(1-np.sqrt(a[I].sum(1)/b[I].sum(1))),[2.5,97.5]))) if q!='no flag' else ''))
    a,b=l[('AIFS','flag 14 May')],l[('AIFS','false flag 1 Mar')]; print('AIFS, true flag against false flag of 1 March',fm((100*(1-np.sqrt(a.sum()/b.sum())),*np.percentile(100*(1-np.sqrt(a[I].sum(1)/b[I].sum(1))),[2.5,97.5]))))
    TB['T27 negative controls of the version flag']=pd.DataFrame(r)
nd=T.groupby('farm').date.nunique(); e=pd.DataFrame(dict(f=T.farm,A=L2('eq|AIFS single'),I=L2('eq|IFS single'))).groupby('f').mean(); r=[]
for k in (0,100,180,300): q=nd>=k; r.append(dict(min_test_days=k,farms=int(q.sum()),AIFS_wins=int((e.A<e.I)[q].sum())))
TB['T28 farm coverage']=pd.DataFrame(r); print(nd.describe())
print('error reduction against one IFS run by the learned filter',{h:fm(gain(QU[h]['LF'],QU[h]['IFS'])) for h in QU},'by the 7 x 7 mean',{h:fm(gain(QU[h]['I7'],QU[h]['IFS'])) for h in QU}); print('sorted by observed output',{n:fm(gain('rad|AIFS single','S|IFS 1 runs',m)) for n,m in (('overcast',rt<.4),('mixed',(rt>=.4)&(rt<.8)),('clear',rt>=.8))},'all variables, by forecast',{n:fm(gain('eq|AIFS single','eq|IFS single',m)) for n,m in (('overcast',rf<qc[0]),('mixed',(rf>=qc[0])&(rf<qc[1])),('clear',rf>=qc[1]))},'uncurtailed, all variables',fm(gain('eq|AIFS single','eq|IFS single',unc)),'limits',qc)
for c,(Xc,o) in O.items(): q=(Xc.date>='2025-12-01'); print(c,int(q.sum()),Xc.date[q].min(),Xc.date[q].max())
if os.path.exists(W+'roughness_blurred.csv'): TB['T29 roughness with the averaged run']=pd.read_csv(W+'roughness_blurred.csv').round(3)
for k,v in TB.items():
    if k[1:3].isdigit() and int(k[1:3]) in (12,18,22,23,24,25,26,27,28,29): print('\n###',k); print(v.to_string(index=False))
Z=pickle.load(open(W+'final.pkl','rb')); Z['TB'].update({k:v for k,v in TB.items() if k!='T13 seeds'}); pickle.dump(Z,open(W+'final.pkl','wb')); pickle.dump(dict(T=T[['farm','i','hr','date']],rf=rf,qc=qc),open(W+'sky.pkl','wb'))
