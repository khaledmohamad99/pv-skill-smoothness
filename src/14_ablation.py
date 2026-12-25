# Ablation of the trust-gate network (Tables B7, B8)
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from config import SRC,W
exec(open(SRC+'netdata.py').read()); torch.set_num_threads(1); CH=json.load(open(W+'chosen.json')); g=CH['Gate']
allo={'AI':[3,4,5],'IFS':[1,2],'GFS':[0],'IFS+GFS':[0,1,2]}
run('abl_physics_sources',nets.Gate,*g,seeds=2,only=('G','C','I'))
run('abl_AI_sources',nets.Gate,*g,seeds=2,only=('A','D','E'))
run('abl_equal_weights',nets.Gate,*g,seeds=2,gate=False)
run('abl_no_correction',nets.Gate,*g,seeds=2,corr=False)
run('abl_no_source_dropout',nets.Gate,*g,seeds=2,offs=allo,pdrop=0.)
print('DONE')