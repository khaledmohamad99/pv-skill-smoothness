from style import *
import re; 
F=np.load(RES+'field_day.npz'); t3=TB['T3 smoothness test']; r21=TB['T21 roughness of the fields'].set_index('field')
E=[F['lon'].min()-.125,F['lon'].max()+.125,F['lat'].min()-.125,F['lat'].max()+.125]
fm=pd.read_csv(W+'G3.csv') if os.path.exists(W+'G3.csv') else pd.DataFrame(dict(lon=[],lat=[]))   # farm dots only when the coordinates are there
fig=plt.figure(figsize=(7.0,5.3),layout='constrained'); gs=fig.add_gridspec(2,1,height_ratios=[1.12,1]); g1=gs[0].subgridspec(1,3); g2=gs[1].subgridspec(1,2)
nm=[('ifs1','IFS control run','IFS, one run'),('ifs51','IFS, mean of 51 runs','IFS, mean of 51'),('aifs','AIFS, one run (AI)','AIFS, one run')]; ax=[]
for i,(k,l,q) in enumerate(nm):
    a=fig.add_subplot(g1[i]); ax.append(a); im=a.imshow(F[k],extent=E,origin='upper',cmap='cividis',vmin=80,vmax=680,aspect=1/np.cos(np.radians(30))); a.plot(fm.lon,fm.lat,'o',ms=1.6,color='white',mec='#222222',mew=.3); a.set_title(l,loc='left'); a.set_xticks([140,145,150]); a.set_yticks([-20,-25,-30,-35,-40],['20','25','30','35','40']); a.set_xlabel('Longitude (°E)'); [s.set_visible(True) for s in a.spines.values()]; panel_letter(a,'abc'[i],dx=-.14,dy=1.03)
    if i: a.set_yticklabels([])
    else: a.set_ylabel('Latitude (°S)')
cb=fig.colorbar(im,ax=ax,shrink=.85,pad=.02); cb.set_label('Forecast irradiance (W/m²)')
ps=lambda n,h:(lambda q:(q.nRMSE,q.lo,q.hi))(t3[(t3.horizon==h)&(t3.forecast==n)].iloc[0]); R=[1,3,5,7,9,11,13,17,21,25]
for j,h in enumerate(('1 day','2 days')):
    a=fig.add_subplot(g2[j]); b=ps('AIFS 1x1 area',h)[0]; v=[ps('IFS 1 runs' if r==1 else f'IFS {r}x{r} area',h)[0] for r in R]; m=ps('IFS 51 runs',h)[0]
    a.plot(R,v,'-o',color=BL,ms=4.5,lw=1.4); a.axhline(b,color=OR,lw=1.6); a.axhline(m,color='#222222',lw=1.2,ls='--'); k=int(np.argmin(v)); a.plot(R[k],v[k],'o',ms=9,mfc='none',mec=BL,mew=1.4)
    lo=min(m,b)-.16; a.set_ylim(lo-.05,max(v)+.18); a.set_xlim(-.2,28); a.set_xticks([1,7,13,19,25]); a.set_xlabel('Width of the averaging area (grid cells)'); a.set_title(f'{h} ahead',loc='left'); a.grid(axis='y',color='#E2E2E2',lw=.6); a.set_axisbelow(True); panel_letter(a,'de'[j],dx=-.14,dy=1.03)
    a.text(16.5,np.interp(16.5,R,v)+.2,'IFS control run, averaged',color=BL,ha='right',fontsize=8)
    if h=='1 day': a.text(27.8,b+.03,'AIFS, one run (AI)',color='#A33F16',ha='right',va='bottom',fontsize=8); a.text(27.8,m-.03,'IFS, mean of 51 runs',color='#222222',ha='right',va='top',fontsize=8)
    else: a.text(27.8,b+.03,'AIFS, one run (AI)',color='#A33F16',ha='right',va='bottom',fontsize=8); a.text(27.8,m-.03,'IFS, mean of 51 runs',color='#222222',ha='right',va='top',fontsize=8)
    if j==0: a.set_ylabel('Forecast error (nRMSE, %)')
print(r21.to_string())
# Shows: Smoothness: three maps of forecast irradiance over eastern Australia and two line plots, averaging width across, error up. One day ahead the averaged physics run is best at 7 cells (14.36%), close to the AI run (14.30%).
# Methods:
# 1. Maps show mean irradiance from 10:00 to 16:00 market time for the forecast started on 23 May 2026, the sample day whose roughness ratio is the median of 41 days.
# 2. White dots are the selected farms.
# 3. In the line plots one physics run is averaged over a square of grid cells around each farm; every forecast uses radiation inputs only and the same model.
# 4. The ring marks the lowest error. Areas wider than 7 cells were added later as a check.
fig.savefig(OUT+'fig3_smoothness.png'); check_figure(fig,OUT+'fig3_smoothness.png',final_width_in=7.0,min_pt=7); plt.close(fig)
