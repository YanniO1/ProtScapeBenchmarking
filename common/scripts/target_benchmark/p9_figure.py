"""Compact report figure from aggregate P7/P8 outputs (no individual labels)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    g=pd.read_csv(a.results/'p8/global_summary.csv');s=pd.read_csv(a.results/'p8/degree_stratified_summary.csv');b=pd.read_csv(a.results/'p7/baselines_macro.csv');p7=pd.read_csv(a.results/'p7/observed_macro.csv')
    names=['max','mean','top3','adjusted_max'];labels=['Max','Mean','Top-3','Adj. max'];x=np.arange(4)
    plt.rcParams.update({'font.size':8,'axes.labelsize':9,'axes.titlesize':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(6.55,2.55),sharey=True)
    for ax,scope,title in zip(axes,['fold0','fold0_clean'],['(a) Covered fold 0','(b) Indication-restricted fold 0']):
        for df,off,marker,color,label in [(g,-.24,'o','#8a929b','Global null (C)'),(s,-.08,'s','#b47c32','Degree-stratified null (C)')]:
            d=df.query('scope==@scope and metric=="ap" and arm=="C"').set_index('pooling').loc[names];y=d.null_mean.to_numpy();ax.errorbar(x+off,y,yerr=[y-d.null_q025.to_numpy(),d.null_q975.to_numpy()-y],fmt=marker,color=color,capsize=2,markersize=3.6,lw=.9,label=label)
        for arm,off,marker,color,label in [('A',.08,'^','#53677e','Observed A'),('C',.24,'D','#176b76','Observed C')]:
            y=p7.query('scope==@scope and arm==@arm').groupby('pooling').ap.mean().loc[names];ax.scatter(x+off,y,marker=marker,color=color,s=23,zorder=4,label=label)
        degree=b.query('scope==@scope and method=="degree"').ap.iloc[0];prev=b.query('scope==@scope and method=="constant"').ap.iloc[0]
        ax.axhline(degree,ls='--',lw=1,color='#263238',label='Degree-only');ax.axhline(prev,ls=':',lw=1,color='#777777',label='Prevalence');ax.set_title(title,loc='left',fontweight='bold');ax.set_xticks(x,labels);ax.set_ylim(0,.32);ax.set_xlim(-.48,3.48);ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True)
    axes[0].set_ylabel('Macro average precision');h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=3,fontsize=7.4,frameon=False,bbox_to_anchor=(.5,.00),columnspacing=1.3,handletextpad=.4);fig.subplots_adjust(left=.1,right=.98,bottom=.28,top=.88,wspace=.11)
    for ext in ['pdf','png','svg']:fig.savefig(a.out/f'pooling_robustness.{ext}',dpi=240,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
if __name__=='__main__':main()
