from style import *
import re
ps=lambda s:[float(x) for x in re.findall(r'-?[\d.]+',s)]
t17=TB['T17 cure for a weather-model update']; t8=TB['T8 national vs grid operator']; t9=TB['T9 by grid region, RMSE MW']
fig,ax=plt.subplots(1,2,figsize=(7.0,3.1),layout='constrained'); fig.get_layout_engine().set(wspace=.06)
S=[('AIFS single','One AI run (AIFS)',OR,'s'),('IFS single','One physics run (IFS control)',BL,'o'),('IFS ens. mean','Physics, mean of 51 runs',BK,'D'),('All sources (LightGBM)','All sources (LightGBM)',GR,'^')]
R=['quarterly retraining','monthly retraining','monthly + version flag']; a=ax[0]
for n,l,c,m in S:
    v=[t17[(t17.weather_source==n)&(t17.retraining==r)].nRMSE_Jun_Nov_2026.tolist() for r in R]; x=[i for i,q in enumerate(v) if q]; a.plot(x,[v[i][0] for i in x],marker=m,color=c,ms=5.5,lw=1.4,label=l,ls='--' if n.startswith('All') else '-')
a.set_xticks(range(3),['Quarterly\nretraining','Monthly\nretraining','Monthly, with\nversion flag']); a.set_xlim(-.3,2.3); a.set_ylabel('Forecast error\n(RMSE, % of capacity)'); a.set_title('Error, June to November 2026',loc='left'); a.grid(axis='y',color='#E2E2E2',lw=.6); a.set_axisbelow(True); panel_letter(a,'a',dx=-.14,dy=1.03)
a=ax[1]; y=0; yt=[]; yl=[]
for n,l,c,m in S:
    for r,rl in ((R[1],'monthly'),(R[2],'monthly + flag')):
        q=t17[(t17.weather_source==n)&(t17.retraining==r)]
        if len(q)==0: continue
        g,lo,hi=ps(q.gain_over_quarterly_pct.iloc[0]); a.errorbar(g,-y,xerr=[[g-lo],[hi-g]],fmt=m,color=c,mfc=c if r==R[2] else 'white',mew=1.3,ms=5.5,capsize=2.2,lw=1.2); yt.append(-y); yl.append(rl); y+=1
    y+=.5
a.set_yticks(yt,yl); a.axvline(0,color=GR,lw=1); a.set_xlabel('Error reduction against\nquarterly retraining (%)'); a.set_title('Gain from each remedy',loc='left'); a.grid(axis='x',color='#E2E2E2',lw=.6); a.set_axisbelow(True); a.set_xlim(-.3,5.6); panel_letter(a,'b',dx=-.36,dy=1.03)
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='outside lower center',ncols=4)
# Shows: fig3_update.png: Weather-model update: error by retraining method, and gain with intervals, for four weather inputs. Monthly retraining with a version flag cuts the AI-run error from 14.54% to 13.95%.
# Changed: fig3_update.png: panel letter moved off the axis title.
# Methods: fig3_update.png
# 1. ECMWF replaced both of its weather models on 12 May 2026; error is on June to November 2026.
# 2. Quarterly retraining is the main setup; monthly retraining refits the same model each month.
# 3. The version flag tells the model whether a day's weather came from the old or the new release.
# 4. Gains are paired differences; bars are 95% intervals from resampling whole weeks.
fig.savefig(OUT+'fig7_update.png'); check_figure(fig,OUT+'fig7_update.png',final_width_in=7.2,min_pt=7); plt.close(fig)
# ---------------- Figure 4: national forecast against the grid operator, and regions
print(t9.to_string())
fig,ax=plt.subplots(1,2,figsize=(7.0,2.9),layout='constrained',gridspec_kw=dict(width_ratios=[1,1.15])); fig.get_layout_engine().set(wspace=.06)
C=[GR,BL,OR,BK]; M=['D','o','s','^']; nm=['Operator, official','Operator, level corrected','This work, level corrected','Average of this work and\nlevel-corrected operator']
a=ax[0]
for k in range(4): r=t8.iloc[k]; a.errorbar(r.RMSE_MW,3-k,xerr=[[r.RMSE_MW-r.lo],[r.hi-r.RMSE_MW]],fmt=M[k],color=C[k],ms=6,capsize=2.5,lw=1.3)
a.set_yticks([3,2,1,0],nm); a.set_ylim(-.6,3.6); a.set_xlim(380,640); a.set_xlabel('National forecast error (RMSE, MW)'); a.set_title('Whole market',loc='left'); a.grid(axis='x',color='#E2E2E2',lw=.6); a.set_axisbelow(True); panel_letter(a,'a',dx=-.62,dy=1.03)
a=ax[1]; rg=['NSW1','QLD1','VIC1','SA1']; t9=t9.set_index('reg').loc[rg]; o=t9['operator'].values
for k,c in enumerate(['operator, corrected','this work','averaged']): a.plot(np.arange(4)+(k-1)*.17,100*(1-t9[c].values/o),ls='none',marker=M[k+1],color=C[k+1],ms=6)
a.axhline(0,color=GR,lw=1); a.set_xticks(range(4),['New South\nWales','Queensland','Victoria','South\nAustralia']); a.set_ylabel('Error reduction against\nofficial forecast (%)'); a.set_title('By region',loc='left'); a.set_xlim(-.5,3.5); a.margins(y=.12); a.grid(axis='y',color='#E2E2E2',lw=.6); a.set_axisbelow(True); panel_letter(a,'b',dx=-.2,dy=1.03)
# Shows: fig4_operator.png: Forecasts against the grid operator: national error with intervals, and error reduction in four regions. The average of this work and the corrected operator is lowest nationally, 444.0 MW.
# Methods: fig4_operator.png
# 1. Hourly sums over the farms of the Australian national market, from 12 December 2025 to November 2026.
# 2. The official forecast is the operator's own day-ahead forecast issued at the same time as ours.
# 3. Level corrected means scaled by the operator's recent errors, using days that end two days before the target.
# 4. Bars are 95% intervals from resampling whole weeks; panel b shows no intervals.
fig.savefig(OUT+'fig8_operator.png'); check_figure(fig,OUT+'fig8_operator.png',final_width_in=7.2,min_pt=7); plt.close(fig)
