from style import *
import re
t3=TB['T3 smoothness test']; t11=TB['T11 Britain and Egypt']; ps=lambda s:[float(x) for x in re.findall(r'-?[\d.]+',s)]; NS=[1,5,10,20,51]
au=lambda h:(lambda f:ps(t3[(t3.horizon==h)&(t3.forecast==f)].AIFS_gain_over_this_pct.iloc[0])); ot=lambda c:(lambda f:ps(t11[t11.place.str.startswith(c)&(t11.forecast=='radiation only: '+f)].AIFS_gain_pct.iloc[0]))
PN=[('Australia, 1 day ahead',au('1 day')),('Australia, 2 days ahead',au('2 days')),('Britain, 1 day ahead',ot('Great')),('Egypt, 1 day ahead (satellite)',ot('Egypt'))]
fig,ax=plt.subplots(1,4,figsize=(7.0,3.0),layout='constrained',sharey=True); X=np.arange(6)
for a,(ti,g),l in zip(ax,PN,'abcd'):
    v=np.array([g('IFS 7x7 area')]+[g(f'IFS {n} runs') for n in NS]); x=np.array([0]+[1.4,2.4,3.4,4.4,5.4]); a.axhline(0,color=GR,lw=1)
    a.errorbar(x[1:],v[1:,0],yerr=[v[1:,0]-v[1:,1],v[1:,2]-v[1:,0]],fmt='-o',color=BL,ms=4.5,capsize=2.2,lw=1.2); a.errorbar(x[:1],v[:1,0],yerr=[v[:1,0]-v[:1,1],v[:1,2]-v[:1,0]],fmt='s',color=OR,mfc='white',mew=1.4,ms=5.5,capsize=2.2,lw=1.2)
    a.set_xticks(x,['1 run,\narea\nmean']+[str(n) for n in NS]); a.set_xlim(-.7,5.9); a.set_title(ti.replace(', ',',\n',1),loc='left'); a.grid(axis='y',color='#E2E2E2',lw=.6); a.set_axisbelow(True); a.set_ylim(-6.5,11.5); panel_letter(a,l,dx=-.12,dy=1.14)
ax[0].set_ylabel('AI run: error reduction against\nthe physics forecast (%)'); fig.supxlabel('Physics forecast (IFS): one run averaged over 7 × 7 grid cells, or the mean of 1 to 51 runs',fontsize=9); ax[0].text(5.8,-5.9,'below 0: physics better',ha='right',fontsize=8,color='#555555')
# Shows: One AI run against physics forecasts: four dot plots, physics forecast type across, error reduction by the AI run up. In Australia one day ahead the gain is 3.1% over one run and 0.4% over the area mean, whose interval includes zero.
# Methods:
# 1. Each forecast feeds the same gradient-boosted model with radiation inputs only.
# 2. Physics runs are the first N members of the ECMWF ensemble, averaged.
# 3. The open square averages one physics run over 7 by 7 grid cells around the site.
# 4. Australia is metered farm output, Britain is regional solar output, Egypt is satellite radiation.
# 5. Bars are 95% intervals of the paired difference, from resampling whole weeks of the test year.
fig.savefig(OUT+'fig4_ai_vs_physics.png'); check_figure(fig,OUT+'fig4_ai_vs_physics.png',final_width_in=7.2,min_pt=7); plt.close(fig)


