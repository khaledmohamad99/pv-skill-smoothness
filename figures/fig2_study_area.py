from style import *
import json
from matplotlib.collections import PolyCollection
tj=json.load(open(HERE+'countries-50m.json')); sc,tr_=tj['transform']['scale'],tj['transform']['translate']; arcs=[np.cumsum(np.array(a),0)*sc+tr_ for a in tj['arcs']]
g_=[c for c in tj['objects']['countries']['geometries'] if c['properties']['name']=='Australia'][0]; PO=[np.concatenate([arcs[i] if i>=0 else arcs[~i][::-1] for i in p[0]]) for p in g_['arcs']]
G=pd.read_csv(W+'G3.csv'); RG_=[('QLD1','Queensland','#C8501E','o'),('NSW1','New South Wales','#2F6DA8','s'),('VIC1','Victoria','#111111','^'),('SA1','South Australia','#6B6B6B','D')]
fig=plt.figure(figsize=(7.0,3.3),layout='constrained'); gs=fig.add_gridspec(1,2,width_ratios=[1,1.35]); a=fig.add_subplot(gs[0]); a.add_collection(PolyCollection(PO,facecolor='#EEEDE8',edgecolor='#8A8A8A',lw=.7))
for r,l,c,m in RG_: q=G[G.region==r]; a.scatter(q.lon,q.lat,s=8+q.cap*.22,marker=m,facecolor=c,edgecolor='white',lw=.5,alpha=.85,label=f'{l} ({len(q)})',zorder=3)
a.set_xlim(128,155); a.set_ylim(-44.5,-9.5); a.set_aspect(1/np.cos(np.radians(27))); a.set_xlabel('Longitude (°E)'); a.set_ylabel('Latitude (°S)'); a.set_yticks([-40,-30,-20,-10],['40','30','20','10']); a.set_xticks([130,140,150]); a.set_title('Solar farms',loc='left'); panel_letter(a,'a',dx=-.2,dy=1.02)
b=fig.add_subplot(gs[1]); b.set_xlim(-3,47.5); b.set_ylim(-1.2,5.6); b.axis('off'); b.set_title('Timing of one forecast (UTC+10)',loc='left')
b.fill_between([29,44],2.0,3.3,color='#F3D9A4',lw=0); b.text(36.5,2.65,'Target hours\n05 to 20',ha='center',va='center',fontsize=8.5); b.plot([0,46],[2,2],color='#111111',lw=1.2)
for t in range(0,43,6): b.plot([t,t],[1.88,2],color='#111111',lw=1); b.text(t,1.75,f'{t%24:02d}',ha='center',va='top',fontsize=8)
b.text(12,.95,'Day T − 1',ha='center',fontsize=9); b.text(35,.95,'Day T',ha='center',fontsize=9); b.plot([24,24],[.9,1.35],color='#888888',lw=.8)
for t,yy,s_,c in ((9.7,4.3,'All weather runs\nstart (00 UTC)','#2F6DA8'),(18,3.75,'Forecast issued','#C8501E')):
    t=10 if t<11 else t; b.annotate('',xy=(t,2.05),xytext=(t,yy),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.4,shrinkA=0,shrinkB=0)); b.text(t if t==10 else t-.5,yy+.08,s_,ha='center' if t==10 else 'left',va='bottom',fontsize=8.5,color=c)
b.annotate('',xy=(0,.35),xytext=(18,.35),arrowprops=dict(arrowstyle='<-',color='#555555',lw=1.2,shrinkA=0,shrinkB=0)); b.text(0,-.05,'Farm output known until 18:00',fontsize=8.5,color='#555555',va='top')
panel_letter(b,'b',dx=-.05,dy=1.02); h,l=a.get_legend_handles_labels(); lg=fig.legend(h,l,loc='outside lower center',ncols=4,handletextpad=.2,columnspacing=1.2)
for k in lg.legend_handles: k.set_sizes([28])
# Shows: Study area and timing: map of the solar farms by region, and a time line of one forecast. Weather runs start at 10:00 on the day before, the forecast is issued at 18:00, and the target hours are 05 to 20.
# Changed: the label of the issue time no longer touches the target box.
# Methods:
# 1. Points are the selected solar farms; point size grows with capacity; numbers in the key count farms.
# 2. Coastline is Natural Earth, 1:50 million.
# 3. Times are in Australian market time, which is ten hours ahead of UTC.
fig.savefig(OUT+'fig2_study_area.png'); check_figure(fig,OUT+'fig2_study_area.png',final_width_in=7.2,min_pt=7); plt.close(fig)


