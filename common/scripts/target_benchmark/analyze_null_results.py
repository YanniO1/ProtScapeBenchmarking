#!/usr/bin/env python3
"""Reproduce P0–P6 audit, tables and figures from TargetBenchmark_results.zip.
Usage: python analyze_null_results.py ARCHIVE --out OUTPUT_DIR
Dependencies: numpy pandas matplotlib scikit-learn.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

NAMES = dict(zip('EFO_0003767 EFO_0000685 EFO_0000305 EFO_1001207 EFO_0000571 EFO_0000676 EFO_0001361 MONDO_0005148 MONDO_0007915 EFO_0000274 MONDO_0004979 EFO_0000341 EFO_1001249 EFO_0003884 MONDO_0005180'.split(), ['Inflammatory bowel disease','Rheumatoid arthritis','Breast carcinoma','Systolic heart failure','Lung adenocarcinoma','Psoriasis','Pulmonary hypertension','Type 2 diabetes','Systemic lupus erythematosus','Atopic eczema','Asthma','COPD','NASH','Chronic kidney disease','Parkinson disease']))
METHODS=['max','top3','mean','adjusted_max_uniform']
LABELS=['Max','Top-3 mean','Mean','Adjusted max']

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    t=a.out/'tables'; f=a.out/'figures';t.mkdir(parents=True,exist_ok=True); f.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        files={}
        for n in z.namelist():
            k=Path(n.replace('\\','/')).name
            if k in {"job.sh", "job_id.txt"}: continue
            if k in files: raise ValueError('Ambiguous basename: '+k)
            files[k]=z.read(n)
    def read(n):return pd.read_csv(io.BytesIO(files[n]))
    provenance=json.loads(files['provenance.json']); hashes={n:hashlib.sha256(files[n]).hexdigest()==h for n,h in provenance['hashes'].items()};assert all(hashes.values())
    c=read('coverage_degree.csv'); b=read('benchmark_proteins.csv'); r=read('null_replicates.csv'); s=read('null_summary.csv'); m=read('macro_summary.csv'); audit=read('mapping_sensitivity_audit.csv')
    keys=['disease','population','baseline','pooling','replicate']; assert not r.duplicated(keys).any();assert not b.duplicated(['disease','gene']).any();assert set(b.label)=={0,1}
    assert np.isfinite(r[['ap','auroc']]).all().all(); assert r[['ap','auroc']].apply(lambda x:x.between(0,1).all()).all()
    # Independently recompute the degree metrics and population sizes.
    for row in c.itertuples():
        sub=b[b.disease==row.disease]
        if row.scope=='fold0':sub=sub[sub.fold==0]
        if row.population!='all_labelled':sub=sub[sub.degree>0]
        if row.population=='covered_unambiguous':sub=sub[sub.ambiguous_symbol==0]
        assert len(sub)==row.n and sub.label.sum()==row.positive
        assert np.isclose(average_precision_score(sub.label,sub.degree),row.degree_ap) and np.isclose(roc_auc_score(sub.label,sub.degree),row.degree_auroc)
    gkeys=keys[:-1]; rs=r.groupby(gkeys).agg(replicates=('ap','size'),mean_ap=('ap','mean'),mean_auroc=('auroc','mean')).reset_index(); chk=s.merge(rs,on=gkeys,suffixes=('_stored','_recalc'),validate='1:1');assert len(chk)==len(s)==len(rs)
    for k in ['replicates','mean_ap','mean_auroc']:assert np.allclose(chk[k+'_stored'],chk[k+'_recalc'])
    assert (rs[rs.baseline.str.startswith('random')].replicates==provenance['replicates']).all()
    recalc=s.groupby(['population','baseline','pooling']).agg(diseases=('disease','size'),macro_ap=('mean_ap','mean'),macro_auroc=('mean_auroc','mean'),macro_prevalence=('prevalence','mean')).reset_index(); mc=m.merge(recalc,on=['population','baseline','pooling'],suffixes=('_stored','_recalc'),validate='1:1');assert len(mc)==len(m)==len(recalc)
    for k in ['diseases','macro_ap','macro_auroc','macro_prevalence']:assert np.allclose(mc[k+'_stored'],mc[k+'_recalc'])
    fold=c[(c.scope=='fold0')&(c.population=='covered')].copy(); fold['name']=fold.disease.map(NAMES); assert fold.name.notna().all()
    fold.to_csv(t/'fold0_degree_coverage.csv',index=False);c.to_csv(t/'all_cohorts_degree_coverage.csv',index=False);s.to_csv(t/'per_disease_null_summary.csv',index=False);m.to_csv(t/'macro_summary.csv',index=False);audit.to_csv(t/'mapping_sensitivity_audit.csv',index=False)
    # One macro replicate is one independent draw per disease (fixed disease set).
    nr=r[(r.population=='covered')&r.baseline.str.startswith('random')]; assert (nr.groupby(['baseline','pooling','replicate']).disease.nunique()==15).all()
    macro=nr.groupby(['baseline','pooling','replicate'])[['ap','auroc']].mean().reset_index(); macro.to_csv(t/'macro_null_replicates.csv',index=False)
    def stat(v):return {'mean':v.mean(),'sd':v.std(ddof=1),'mc_se':v.std(ddof=1)/np.sqrt(len(v)),'q025':v.quantile(.025),'q975':v.quantile(.975),'n':len(v)}
    stats=[]
    for (base,method),grp in macro.groupby(['baseline','pooling']):
        for metric in ['ap','auroc']:stats.append(dict(baseline=base,pooling=method,metric=metric,**stat(grp[metric])))
    pd.DataFrame(stats).to_csv(t/'macro_null_intervals.csv',index=False)
    diffs=[]
    shared=macro[macro.baseline=='random_shared_drug']
    for metric in ['ap','auroc']:
        piv=shared.pivot(index='replicate',columns='pooling',values=metric)
        for method in ['top3','mean','adjusted_max_uniform']:
            diffs.append(dict(contrast=method+' minus max',metric=metric,**stat(piv[method]-piv['max'])))
    pd.DataFrame(diffs).to_csv(t/'paired_null_pooling_differences.csv',index=False)
    restr=s[(s.population!='covered')&(s.baseline=='degree_only')]; before=fold[fold.disease.isin(restr.disease)]
    pd.DataFrame([dict(cohort='before',diseases=len(before),n=before.n.sum(),positive=before.positive.sum(),ap=before.degree_ap.mean(),auroc=before.degree_auroc.mean(),prevalence=before.prevalence.mean()),dict(cohort='after',diseases=len(restr),n=restr.n.sum(),positive=restr.positive.sum(),ap=restr.mean_ap.mean(),auroc=restr.mean_auroc.mean(),prevalence=restr.prevalence.mean())]).to_csv(t/'matched_11_disease_sensitivity.csv',index=False)
    # Figures: restrained, legible and suitable for a paper or slides.
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220,'svg.fonttype':'none'})
    blue='#28658A'; orange='#C07931'; teal='#317C72'; gray='#A3AAB1'
    def save(fig,name):
        fig.savefig(f/(name+'.png'),bbox_inches='tight',facecolor='white');fig.savefig(f/(name+'.svg'),bbox_inches='tight',facecolor='white');plt.close(fig)
    z=fold.sort_values('degree_ap'); yy=np.arange(len(z)); fig,ax=plt.subplots(figsize=(8.4,6.1),layout='constrained');ax.barh(yy,z.degree_ap,color=blue,height=.63,label='Degree only');ax.scatter(z.prevalence,yy,color=orange,marker='D',s=25,label='Positive prevalence',zorder=4);ax.set_yticks(yy,z.name);ax.set_xlim(0,.82);ax.set_xlabel('Average precision');ax.set_title('Drug–target degree alone predicts benchmark labels',loc='left',weight='bold');ax.legend(loc='lower right',frameon=False);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True);save(fig,'01_degree_baseline')
    fig,axes=plt.subplots(1,2,figsize=(9,4.2),layout='constrained');colors=[orange,orange,teal,teal]
    for ax,metric,ref,label in zip(axes,['ap','auroc'],[fold.prevalence.mean(),.5],['Macro average precision','Macro AUROC']):
        vals=[shared[shared.pooling==method][metric].to_numpy() for method in METHODS]
        bp=ax.boxplot(vals,patch_artist=True,showfliers=False,labels=LABELS,whis=(2.5,97.5),medianprops={'color':'#17212A','linewidth':1.3});
        for patch,col in zip(bp['boxes'],colors):patch.set_facecolor(col);patch.set_alpha(.65)
        ax.axhline(ref,color=gray,ls='--',label='Constant baseline');ax.set_ylabel(label);ax.tick_params(axis='x',rotation=25);ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    fig.suptitle('Pooling random drug scores: 500 macro replicates',weight='bold');save(fig,'02_pooling_null_distributions')
    fig,ax=plt.subplots(figsize=(7.6,4.3),layout='constrained'); z=fold.sort_values('positive_retained');yy=np.arange(len(z));ax.scatter(z.negative_retained*100,yy,label='Negative labels',color=blue);ax.scatter(z.positive_retained*100,yy,label='Positive labels',color=orange,marker='D');ax.hlines(yy,z.positive_retained*100,z.negative_retained*100,color=gray,alpha=.65);ax.set_yticks(yy,z.name);ax.set_xlim(77,101);ax.set_xlabel('Retained after requiring ≥1 drug target (%)');ax.set_title('Mapping coverage differs by label',loc='left',weight='bold');ax.legend(loc='lower left',frameon=False,fontsize=9);save(fig,'03_coverage_by_label')
    h=s[(s.population=='covered')&(s.baseline=='random_shared_drug')].pivot(index='disease',columns='pooling',values='mean_auroc').loc[fold.sort_values('degree_auroc',ascending=False).disease,METHODS];fig,ax=plt.subplots(figsize=(6.5,6.2),layout='constrained');im=ax.imshow(h.values,vmin=.2,vmax=.8,cmap='RdBu',aspect='auto');ax.set_yticks(range(len(h)),[NAMES[d] for d in h.index]);ax.set_xticks(range(4),LABELS,rotation=25,ha='right');
    for i in range(len(h)):
        for j in range(4):
            v=h.iloc[i,j];ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=9,color='white' if abs(v-.5)>.19 else '#1b2530')
    fig.colorbar(im,ax=ax,label='Mean null AUROC');ax.set_title('Disease-specific pooling effects',loc='left',weight='bold');save(fig,'04_disease_null_heatmap')
    # Check same disease set for comparison and archive integrity, not raw source NPZ/graph hashes.
    (t/'validation.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),input_hash_matches=hashes,replicate_rows=len(r),duplicate_experiment_keys=0,degree_metric_rows_recomputed=len(c),summary_rows_recomputed=len(s),macro_rows_recomputed=len(m),fold0_diseases=15,limitations='Raw PrimeKG and official NPZ not in this ZIP; verification is from exported tables and recorded checksums.'),indent=2))
    print('PASS:',len(r),'replicate rows;',len(c),'degree rows;',len(s),'summary rows;',len(m),'macro rows')
if __name__=='__main__':main()
