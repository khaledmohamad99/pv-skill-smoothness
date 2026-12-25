# CNN-LSTM, TiDE and Transformer with one physics run (Table 8)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
exec(open(SRC+'netdata.py').read()); torch.set_num_threads(1); import sys
cols=cont+[f'av_{s}' for s in SR]+['row']; ex=torch.tensor([j for j,c in enumerate(cols) if 'a1_' in c or 'a3_' in c or 'L_' in c]); D.x[...,ex]=0
d1=DD(('C',)); tr,va=ix('2025-01-01','2025-09-30'),ix('2025-10-01','2025-12-01')
for n in WHICH:                         # own tuning of the earlier-study setup, one physics run only, October-November 2025
    f=W+f'priortune_{n}.json'; J={}
    for ep,lr in ((8,.003),(16,.003),(16,.006),(24,.003)):
        J[f'{ep}|{lr}']=round(float(nets.rmse(nets.predict(nets.fit(nets.ARCH[n],d1,tr,ep,lr,0,nF),d1,va)[0],D,va)),3); json.dump(J,open(f,'w'))
    b=min(J,key=J.get).split('|'); print(n,J,'->',b,flush=True); run('prior3_'+n,nets.ARCH[n],int(b[0]),float(b[1]),seeds=3,only=('C',))
print('DONE')
