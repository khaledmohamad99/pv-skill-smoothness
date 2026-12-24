from style import *
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from scipy.ndimage import uniform_filter
import matplotlib as mpl

F=np.load(RES+'field_day.npz'); mpl.rcParams.update({'font.size':8.5})
S1,BL2,GN,OG,RD='#5B6777','#1F6FC4','#1B8A5A','#A86400','#B7352B'
W_,H_=7.0,6.05; fig=plt.figure(figsize=(W_,H_)); A=fig.add_axes([0,0,1,1]); A.set_xlim(0,W_); A.set_ylim(0,H_); A.axis('off')
def panel(x,y,w,h,c,n,t):
    A.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.09',fc=mpl.colors.to_rgba(c,.07),ec=c,lw=1.4)); A.add_patch(Circle((x+.25,y+h-.24),.145,fc=c,ec='none')); A.text(x+.25,y+h-.245,str(n),color='white',ha='center',va='center',fontsize=9.5,fontweight='bold'); A.text(x+.48,y+h-.24,t,color=c,fontsize=10.5,fontweight='bold',va='center')
def arrow(p,q,c='#222222',lw=1.6): A.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=12,color=c,lw=lw,shrinkA=0,shrinkB=0))
def frame(a,c):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_color(c); s.set_linewidth(1.4)
def mini(x,y,w,h,z,lab,c):
    a=fig.add_axes([x/W_,y/H_,w/W_,h/H_]); a.imshow(z,cmap='cividis',vmin=330,vmax=630,aspect='auto',interpolation='nearest'); frame(a,c); A.text(x+w/2,y-.12,lab,ha='center',va='center',fontsize=8.5)
def chip(xc,y,w,s,c,fs=8.3): A.add_patch(FancyBboxPatch((xc-w/2,y),w,.29,boxstyle='round,pad=0,rounding_size=.14',fc='white',ec=c,lw=1)); A.text(xc,y+.14,s,ha='center',va='center',fontsize=fs)
cut=(slice(26,56),slice(34,72)); one,men,ai=F['ifs1'][cut],F['ifs51'][cut],F['aifs'][cut]
panel(.1,4.23,6.8,1.72,S1,1,'Inputs'); y0,h0,w0=4.5,.98,1.46
for x,z,l in ((.28,one,'Physics, one run'),(1.94,men,'Physics, mean of 51 runs'),(3.6,ai,'AI, one run')): mini(x,y0,w0,h0,z,l,S1)
a=fig.add_axes([5.26/W_,y0/H_,w0/W_,h0/H_]); t=np.linspace(5,20,120); cs=np.clip(np.sin(np.pi*(t-5)/15),0,1)**.8; ob=cs*(1-.45*np.exp(-((t-13.6)/.8)**2)-.25*np.exp(-((t-10)/.6)**2)); a.fill_between(t,0,ob,color='#E9B44C',lw=0); a.plot(t,cs,color=S1,lw=1,ls='--'); a.set_ylim(0,1.12); a.set_xlim(4,21); frame(a,S1); A.text(5.99,y0-.12,'Output of 87 solar farms',ha='center',va='center',fontsize=8.5)
arrow((3.5,4.22),(3.5,3.98))
panel(.1,3.13,6.8,.84,BL2,2,'One fair test for every weather source')
for i,s in enumerate(('same start time','same variables','same model','past data only')): chip(.96+i*1.69,3.23,1.5,s,BL2)
arrow((1.76,3.12),(1.76,2.88)); arrow((5.23,3.12),(5.23,2.88))
panel(.1,1.13,3.33,1.74,GN,3,'Skill versus smoothness'); y1,h1,w1=1.62,.7,.86
mini(.24,y1,w1,h1,one,'physics run',GN); arrow((1.12,y1+h1/2),(1.43,y1+h1/2),GN); A.text(1.265,y1+h1/2+.1,'blur',ha='center',va='bottom',fontsize=8.2,color=GN); mini(1.46,y1,w1,h1,uniform_filter(F['ifs1'],7)[cut],'smoothed run',GN); mini(2.5,y1,.8,h1,ai,'AI run',GN); A.text(2.41,y1+h1/2,'?',ha='center',va='center',fontsize=12,fontweight='bold',color=GN); A.text(1.765,1.25,'If they tie, the AI gain is smoothness, not skill',ha='center',va='center',fontsize=8,style='italic')
panel(3.57,1.13,3.33,1.74,OG,4,'Combine all sources')
for i,s in enumerate(('Trust-gate','CNN-LSTM','TiDE','Transformer','LightGBM')):
    yy=2.31-i*.205; A.add_patch(FancyBboxPatch((3.72,yy-.08),.98,.16,boxstyle='round,pad=0,rounding_size=.07',fc='white',ec=OG,lw=.9)); A.text(4.21,yy-.005,s,ha='center',va='center',fontsize=7.6); A.plot([4.7,5.2],[yy,1.9],color=OG,lw=1,zorder=1)
A.add_patch(Circle((5.36,1.9),.22,fc=OG,ec='none',zorder=3)); A.text(5.36,1.895,'mean',color='white',ha='center',va='center',fontsize=7.6,fontweight='bold',zorder=4); arrow((5.59,1.9),(5.83,1.9),OG); A.text(6.33,1.9,'one forecast\nwith its\nuncertainty',ha='center',va='center',fontsize=8.4); A.text(5.235,1.25,'Five models, equal weights',ha='center',va='center',fontsize=8,style='italic')
arrow((1.76,1.12),(1.76,.89)); arrow((5.23,1.12),(5.23,.89))
panel(.1,.05,6.8,.83,RD,5,'Checks in real use')
for i,s in enumerate(('grid operator','weather-model update','farms never seen','Britain and Egypt')): chip(.96+i*1.69,.14,1.56,s,RD)
# Shows: Workflow of the study: schematic in five steps. Weather inputs and farm output, one fair test for every weather source, the skill or smoothness test, the combined forecast, and checks in real use.
# Changed: tighter layout, stronger map contrast, shorter labels.
# Methods:
# 1. The small maps are real forecasts of midday sunlight over eastern Australia for one typical day.
# 2. The smoothed run averages each point over 7 by 7 grid cells.
# 3. The output curve in step 1 is a drawing, not data.
fig.savefig(OUT+'fig1_workflow.png'); check_figure(fig,OUT+'fig1_workflow.png',final_width_in=7.0,min_pt=7); plt.close(fig)
