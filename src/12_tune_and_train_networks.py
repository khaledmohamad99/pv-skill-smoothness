# Settings and training of the trust-gate network, CNN-LSTM, TiDE and Transformer (Table 7)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
exec(open(SRC+'netdata.py').read()); torch.set_num_threads(1)
GR=[(8,3e-3),(16,3e-3),(16,6e-3)]; f=W+'net_val4.json'; J=json.load(open(f)) if os.path.exists(f) else {}; va=ix('2025-10-01','2025-12-01'); trv=ix('2025-01-01','2025-09-30'); CH={}
for n in ('Gate','CNNLSTM','TiDE','Transformer'):       # settings chosen on October and November 2025, two training runs each
    d=J.get(n,{})
    for e,l in GR:
        k=f'{e}|{l}'
        if k not in d: d[k]=round(float(np.mean([nets.rmse(nets.predict(nets.fit(nets.ARCH[n],D,trv,e,l,sd,nF),D,va)[0],D,va) for sd in (0,1)])),3); J[n]=d; json.dump(J,open(f,'w'))
    b=min(d,key=d.get); CH[n]=(int(b.split('|')[0]),float(b.split('|')[1])); print('chosen',n,CH[n],d[b],flush=True)
json.dump(CH,open(W+'chosen.json','w'))
run('Gate',nets.Gate,*CH['Gate'],offs={'AI':[3,4,5],'IFS':[1,2],'GFS':[0],'IFS+GFS':[0,1,2]},weights=True)
for n in ('CNNLSTM','TiDE','Transformer'): run(n,nets.ARCH[n],*CH[n])
print('DONE')
