from style import *
t=TB['T4 forecasting models'].iloc[2:]; fig,a=plt.subplots(figsize=(7.0,3.8),layout='constrained'); y=np.arange(len(t))[::-1]; t=t[~t.model.str.contains('Cross-Unet')]; y=np.arange(len(t))[::-1]; one=[('Earlier' in m or 'Physical' in m or 'three networks' in m) for m in t.model]; col=[BK if 'Combined' in m else GR if o else BL for m,o in zip(t.model,one)]; mk=['s' if 'Combined' in m else '^' if 'Physical' in m else 'D' if o else 'o' for m,o in zip(t.model,one)]; XT=15.75
for yi,(_,r),c,m in zip(y,t.iterrows(),col,mk): a.errorbar(r.nRMSE,yi,xerr=[[r.nRMSE-r.lo],[r.hi-r.nRMSE]],fmt=m,color=c,ms=5.5,capsize=2.2,lw=1.2); a.text(XT,yi,r.combined_gain_pct if r.combined_gain_pct else 'reference',va='center',fontsize=8)
a.set_yticks(y,[m.replace('Earlier-study setup: ','').replace(', one IFS run',', IFS control run').replace('Physical PV model + linear fit, mean of 51 IFS runs','Physical PV model + linear fit,\nmean of 51 IFS runs').replace('Average of these three networks','Average of the three networks') for m in t.model]); a.set_xlim(12.6,17.35); a.set_xticks([13,13.5,14,14.5,15,15.5]); a.set_xlabel('Forecast error (RMSE, % of capacity)'); a.text(XT,len(t)-.25,'Combined forecast:\nerror reduction, % [95% CI]',fontsize=8,va='bottom'); a.grid(axis='x',color='#E2E2E2',lw=.6); a.set_axisbelow(True); a.set_ylim(-.6,len(t)+.75)
# Shows: Forecasting models: dot plot, error across, models down: physical model with the ensemble mean, networks with one physics run, all-source models and the combined forecast. The combined forecast has the lowest error, 13.30% of capacity.
# Changed: the physical model has its own symbol, because its input is the mean of 51 runs; the average of the three one-run networks is added; Cross-Unet is shown in the appendix table only.
# Methods:
# 1. 87 Australian solar farms, day-ahead hourly output, test year December 2025 to November 2026.
# 2. One-physics-run networks repeat the usual input of earlier studies; the others use every weather source.
# 3. All networks were tuned on October and November 2025 only. Each network is the mean of three training runs.
# 4. The combined forecast is the equal average of the trust-gate network, CNN-LSTM, TiDE, Transformer and LightGBM with all sources.
# 5. Bars are 95% intervals from resampling whole weeks; the right column is the paired difference.
fig.savefig(OUT+'fig5_models.png'); check_figure(fig,OUT+'fig5_models.png',final_width_in=7.2,min_pt=7); plt.close(fig)


