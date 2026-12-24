# The five models on October and November 2025, networks (Table B7)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
exec(open(SRC+'netdata.py').read()); torch.set_num_threads(1); import lightgbm as lgb
CH=json.load(open(W+'chosen.json')); a_,b_='2025-10-01','2025-12-01'; te=ixall(a_,b_); O={}
for n,c in (('Gate',nets.Gate),('CNNLSTM',nets.CNNLSTM),('TiDE',nets.TiDE),('Transformer',nets.Transformer)):
    q=0
    for sd in range(2): q=q+np.asarray(nets.predict(nets.fit(c,D,ix('2025-01-01','2025-09-30'),*CH[n],sd,nF),D,te)[0])/2
    M=np.zeros((nD,15),'float32'); M[te]=q; O[n]=M; print(n,round(float(nets.rmse(q,D,te)),3),flush=True); pickle.dump(O,open(W+'valcomb.pkl','wb'))
print('DONE')
