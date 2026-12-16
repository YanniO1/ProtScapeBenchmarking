"""Render the matched-background P12 result from aggregate metrics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.results/'summary.csv')
    matched=pd.read_csv(a.results/'matched_background_summary.csv')
    labels=['Topology only','Correct disease','Mean of other 14','Mean of other 13','Other 13 + wrong disease','Other 13 + correct disease']
    colors=['#929ba5','#3976a3','#d28f39','#c8c0ac','#c5a46e','#36826b']
    fig,axs=plt.subplots(1,2,figsize=(8.2,3.1),sharex=True,sharey=True)
    for ax,scope,title in zip(axs,['covered','restricted'],['Covered test fold','Restricted test fold']):
        g=df[df.scope==scope];h=matched[matched.scope==scope]
        def val(model,control):
            return float(g[(g.model==model)&(g.control==control)].ap.iloc[0])
        def mv(control):
            return float(h[h.control==control].ap.iloc[0])
        vals=[val('log_topology','topology_only'),val('log_topo_AC','correct'),
              val('log_topo_AC','other_mean'),mv('background_only'),mv('background_plus_wrong'),mv('background_plus_correct')]
        y=np.arange(len(vals))
        ax.barh(y,vals,color=colors,height=.65,zorder=2)
        for i,v in enumerate(vals): ax.text(v+.006,i,f'{v:.3f}',va='center',fontsize=9)
        ax.set_yticks(y,labels); ax.set_xlim(0,.41);ax.set_title(title,fontsize=11,weight='bold',pad=10)
        ax.grid(axis='x',alpha=.18,zorder=0);ax.set_xlabel('Macro average precision',fontsize=9)
        ax.axhline(2.5,color='#b8b8b8',lw=.7)
        for k in ('top','right','left'):ax.spines[k].set_visible(False)
        ax.tick_params(axis='both',length=0,labelsize=9)
    axs[0].invert_yaxis()
    fig.text(.01,.01,'A+C TxGNN scores; average over 15 diseases and five validation rotations. Bottom three rows also average 14 paired donors.',fontsize=7.2,color='#424a52')
    fig.tight_layout(rect=[0,.065,1,1],w_pad=1.2)
    for ext in ['pdf','png']:
        fig.savefig(a.out/f'disease_specificity.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
