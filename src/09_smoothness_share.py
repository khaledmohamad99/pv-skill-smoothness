# Share of the AI advantage recovered by smoothing, 7 x 7 and 9 x 9 cells (first version; script 29 adds the other references)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
# Share of the AI advantage that smoothing reproduces, by period and by calibration (run after exp_wide.py and exp_wide_flag.py)
exec(open(SRC+'ana.py').read()); import pickle
Q=pickle.load(open(W+'PR3f.pkl','rb')); late=(T.date>='2026-06-01').values; okx=te
def aware(k,p):                                     # December-May as before, June-November with monthly refits and the version flag
    return np.where(late,np.asarray(Q[p])[te],P[k])
MAP={'1d':{'IFS':'S|IFS 1 runs','I7':'S|IFS 7x7 area','I9':'S|IFS 9x9 area','AIFS':'rad|AIFS single','M51':'S|IFS 51 runs'},'2d':{'IFS':'2dS|IFS 1 runs','I7':'2dS|IFS 7x7 area','I9':'2dS|IFS 9x9 area','AIFS':'2dS|AIFS 1x1 area','M51':'2dS|IFS 51 runs'}}
SUF={'IFS':'IFS 1x1','I7':'IFS 7x7','I9':'IFS 9x9','AIFS':'AIFS 1x1','M51':'IFS 51 runs'}
for h in MAP:
    for k,v in MAP[h].items():
        if f'{h}|{SUF[k]}' in Q: P[f'aw{h}|{k}']=aware(v,f'{h}|{SUF[k]}')
def share2(b,a,ai,m=None):
    s=[np.bincount(wk,L2(k,m),nW) for k in (b,a,ai)]; c=cnt if m is None else np.bincount(wk,m.astype(float),nW); f=lambda r:(np.sqrt(r[0])-np.sqrt(r[1]))/(np.sqrt(r[0])-np.sqrt(r[2])); pt=f([x.sum()/c.sum() for x in s]); bs=f([x[RB].sum(1)/np.maximum(c[RB].sum(1),1) for x in s]); return f'{100*pt:.0f} [{np.percentile(100*bs,2.5):.0f}, {np.percentile(100*bs,97.5):.0f}]'
fm=lambda g:f'{g[0]:.1f} [{g[1]:.1f}, {g[2]:.1f}]'; rows=[]
for h,lab in (('1d','1 day'),('2d','2 days')):
    if f'aw{h}|M51' not in P: continue
    o=MAP[h]; w={k:f'aw{h}|{k}' for k in o}
    for nm,S_,m in (('Whole year, quarterly refits',o,None),('Whole year, calibration adapted to the update',w,None),('December to May',o,~late),('June to November, quarterly refits',o,late),('June to November, adapted calibration',w,late)):
        r={k:round(float(ci(S_[k],m)[0]),2) for k in ('IFS','I7','M51','AIFS')}; rows.append(dict(horizon=lab,case=nm,**r,AIFS_vs_IFS=fm(gain(S_['AIFS'],S_['IFS'],m)),AIFS_vs_I7=fm(gain(S_['AIFS'],S_['I7'],m)),AIFS_vs_M51=fm(gain(S_['AIFS'],S_['M51'],m)),share_I7=share2(S_['IFS'],S_['I7'],S_['AIFS'],m)))
        if m is None and 'adapted' in nm: print(lab,'adapted, 9x9: AIFS vs',fm(gain(S_['AIFS'],S_['I9'])),'share',share2(S_['IFS'],S_['I9'],S_['AIFS']),'DM p AIFS vs I7',dm(S_['AIFS'],S_['I7'])[1],'vs M51',dm(S_['AIFS'],S_['M51'])[1],'IFS51 vs IFS',fm(gain(S_['M51'],S_['IFS'])))
DEC=pd.DataFrame(rows); print(DEC.to_string()); pickle.dump(DEC,open(W+'decomp.pkl','wb'))
