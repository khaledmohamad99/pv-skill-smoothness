# Trust-gate network with one weather source (Table B10)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
exec(open(SRC+'netdata.py').read()); torch.set_num_threads(1); CH=json.load(open(W+'chosen.json')); g=CH['Gate']
allo={'AI':[3,4,5],'IFS':[1,2],'GFS':[0],'IFS+GFS':[0,1,2]}
for s,n in dict(I='IFSens',A='AIFS',C='IFSsingle',G='GFS').items(): run('only_'+n,nets.Gate,*g,seeds=2,only=(s,))
print('DONE')