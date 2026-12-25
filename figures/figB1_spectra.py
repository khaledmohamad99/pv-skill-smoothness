from style import *
s=pd.read_csv(RES+'spectra.csv'); s=s[(s.wavelength_km>=55)&(s.wavelength_km<=2500)]; ref=s['IFS, one run']
S=[('IFS, one run','IFS, control run',BL,'-',1.6),('IFS, mean of 51 runs','IFS, mean of 51 runs',BK,'--',1.4),('IFS, one run, 7 x 7 mean','IFS, control run, 7 × 7 mean','#4FA3A5','-.',1.8),('AIFS, one run','AIFS, one run (AI)',OR,'-',2)]
fig,ax=plt.subplots(1,2,figsize=(7.0,3.1),layout='constrained')
for c,l,k,ls,lw in S: ax[0].plot(s.wavelength_km,s[c],color=k,ls=ls,lw=lw,label=l); ax[1].plot(s.wavelength_km,s[c]/ref,color=k,ls=ls,lw=lw)
T=[60,100,200,500,1000,2000]
for a,l in zip(ax,'ab'):
    a.set_xscale('log'); a.set_xlim(2600,53); a.set_xticks(T,[f'{t:,}' for t in T]); a.minorticks_off(); a.set_xlabel('Wavelength (km)'); a.grid(color='#E8E8E8',lw=.6); a.set_axisbelow(True); a.axvline(175,color='#888888',lw=.9,ls=':'); panel_letter(a,l,dx=-.15,dy=1.03)
ax[0].set_yscale('log'); ax[0].set_ylabel('Variance per wavenumber (W²/m⁴)'); ax[0].set_title('Power spectrum',loc='left'); ax[0].minorticks_off(); ax[1].set_ylim(-.03,1.08); ax[1].set_ylabel('Variance relative to the control run'); ax[1].set_title('Ratio to the control run',loc='left'); ax[1].text(168,1.03,'7 cells',fontsize=8,color='#555555',va='center')
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='outside lower center',ncols=4,handlelength=2.6,columnspacing=1.2)
# Shows: Power spectra of forecast irradiance: two line plots, wavelength across, variance and its ratio to the control run up, for four forecasts. Below 300 km the AI run and the averaged control run both hold little variance.
# Methods:
# 1. Mean irradiance from 10:00 to 16:00 market time over 29 by 29 degrees of eastern Australia, on 41 days of the test year.
# 2. Variance per wavelength comes from the two-dimensional cosine transform of each field and is averaged over the days.
# 3. The averaged control run is a mean over 7 by 7 grid cells; the dotted line marks the width of that area.
fig.savefig(OUT+'figB1_spectra.png'); check_figure(fig,OUT+'figB1_spectra.png',final_width_in=7.2,min_pt=7); plt.close(fig)
