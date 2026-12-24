from style import *
N=Z['N']; d=pd.read_csv(RES+'example_farm.csv')
q=N.copy(); q['w']=(q.index.normalize()-q.index.normalize().min()).days//7; w=q.groupby('w').apply(lambda v:np.sqrt(((v.mix-v.act)**2).mean())); n=q.groupby('w').size(); w=w[n>=.9*n.max()].sort_values(); wk=w.index[len(w)//2]; v=q[q.w==wk].copy(); print(len(w),'full weeks; national median week',v.index[0],v.index[-1],round(w[wk],1))
fig,ax=plt.subplots(2,1,figsize=(7.0,4.2),layout='constrained')
def days(a,z,cols):
    for i,(dd,u) in enumerate(z.groupby('_d')):
        for c,k in cols.items(): a.plot(i*16+u._h-5,u[c],**{**k,'label':k['label'] if i==0 else '_'})
    D_=sorted(z._d.unique()); a.set_xticks([i*16+7 for i in range(len(D_))],[pd.Timestamp(x).strftime('%d %b %Y' if i==0 else '%d %b') for i,x in enumerate(D_)]); a.set_xlim(-1,16*len(D_)-1); a.tick_params(axis='x',length=0); a.grid(axis='y',color='#E8E8E8',lw=.6); a.set_axisbelow(True)
v['_h']=v.index.hour; v['_d']=v.index.normalize(); v[['act','op','mix']]/=1000; a,b=ax
days(a,v,{'act':dict(color='#111111',lw=1.8,label='Actual'),'op':dict(color=GR,lw=1.3,ls='--',label='Operator, official'),'mix':dict(color=OR,lw=1.5,label='This work and operator, averaged')}); a.set_ylabel('National output (GW)'); a.set_title('Whole market',loc='left'); a.set_ylim(0,None)
d['_h']=d.hour; d['_d']=pd.to_datetime(d.date)
for i,(dd,u) in enumerate(d.groupby('_d')): b.fill_between(i*16+u._h-5,100*u.test_q10,100*u.test_q90,color=BL,alpha=.22,lw=0,label='80% interval' if i==0 else '_')
d[['target','test_combined_forecast']]*=100; days(b,d,{'target':dict(color='#111111',lw=1.8,label='Actual'),'test_combined_forecast':dict(color=BL,lw=1.5,label='Combined forecast')}); b.set_ylabel('Output (% of capacity)'); b.set_title('One farm (Mokoan, 46 MW)',loc='left'); b.set_ylim(0,None)
for a_,l in zip(ax,'ab'): a_.legend(loc='lower right',bbox_to_anchor=(1.0,1.0),ncols=3,fontsize=8,borderaxespad=0,handlelength=1.6,columnspacing=1.2); panel_letter(a_,l,dx=-.075,dy=1.03)
# Shows: Day-ahead forecasts in a typical week: two line plots, days across, output up, whole market and one farm. The forecasts follow the actual output, and the farm panel adds the 80% interval.
# Methods:
# 1. National panel: the test week whose error is the median of all full weeks.
# 2. Farm panel: the farm with the median error and its median week.
# 3. Actual output is the operator estimate of unconstrained output when a farm was curtailed.
fig.savefig(OUT+'fig6_typical_week.png'); check_figure(fig,OUT+'fig6_typical_week.png',final_width_in=7.0,min_pt=7); plt.close(fig)
