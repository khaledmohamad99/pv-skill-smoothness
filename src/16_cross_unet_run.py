# Cross-Unet: settings and rolling test (Tables 8, B17)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
exec(open(SRC+'cross.py').read()); assert Mt.mean()>.8
J=tune(TAG,TAG+'2',GRID); d,ep,lr=min(J,key=J.get).split('|'); print('chosen',TAG,d,ep,lr,flush=True)
run(TAG,TAG+'2',int(ep),float(lr),3,d=int(d),dff=2*int(d)); print('DONE')
