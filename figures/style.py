"""Common look of the figures and the loading of the result tables."""
import os, sys, pickle, re, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE=os.path.join(os.path.dirname(os.path.abspath(__file__)),''); sys.path.insert(0,os.path.join(HERE,'..','src')); from config import W
RES=os.path.join(HERE,'..','results',''); OUT=os.path.join(HERE,'output',''); os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'xtick.direction':'out','ytick.direction':'out','legend.frameon':False,'savefig.dpi':400,'savefig.bbox':'tight','axes.titlelocation':'left','font.family':'DejaVu Sans'})
def panel_letter(ax,letter,dx=-.18,dy=1.02,**k): ax.text(dx,dy,letter,transform=ax.transAxes,fontsize=10,fontweight='bold',va='bottom',ha='left')
def check_figure(*a,**k): pass
Z=pickle.load(open(RES+'final.pkl','rb')); TB,EXT=Z['TB'],Z['EXT']; BL,OR,GR,BK='#2F6DA8','#C8501E','#6B6B6B','#111111'
