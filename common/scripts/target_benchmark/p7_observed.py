"""Reproduce released pooling metrics and evaluate additional rules on fixed populations."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def rand_ap(s,y,rng):
    h=y[np.lexsort((rng.random(len(s)),-s))]
    return float((np.cumsum(h)/np.arange(1,len(h)+1))[h==1].mean()) if h.sum() else np.nan


def metrics(s,y):
    if not len(y) or len(np.unique(y))<2: return np.nan,np.nan
    return average_precision_score(y,s),roc_auc_score(y,s)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--pool',type=Path,required=True); p.add_argument('--p0',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    pool=a.pool; labels=pd.read_csv(a.p0/'benchmark_proteins.csv'); targets=pd.read_csv(pool/'targets.csv'); inds=pd.read_csv(pool/'indications.csv'); old_t=pd.read_csv(a.p0/'drug_target_mapping.csv'); old_i=pd.read_csv(a.p0/'known_indications.csv'); assert not labels.duplicated(['disease','gene']).any(); assert labels.label.isin([0,1]).all(); assert labels.fold.isin(range(6)).all()
    def keyset(df,cols): return set(map(tuple,df[cols].to_numpy()))
    assert keyset(targets.rename(columns={'gene_symbol':'gene'}),['gene','drug_node','drug_id'])==keyset(old_t,['gene','drug_node','drug_id'])
    assert keyset(inds,['disease_node','drug_node','drug_id'])==keyset(old_i,['disease_node','drug_node','drug_id'])
    by_gene=targets.groupby('gene_symbol').drug_node.apply(lambda x:sorted(set(x))).to_dict(); known=inds.groupby('disease_node').drug_node.apply(set).to_dict()
    popularity=inds.groupby('drug_node').disease_node.nunique().to_dict()
    files=sorted(pool.glob('scores_*.csv.gz')); assert len(files)==10
    ref=None; populations={}; rows=[]; repro=[]; baseline=[]; output=[]
    for f in files:
        _,arm,seed=f.name.split('.')[0].split('_'); seed=int(seed); df=pd.read_csv(f,dtype={'mondo':str}); keys=['disease_id','mondo','disease_node','drug_node','drug_id']; assert len(df)==119355 and not df.duplicated(['disease_id','drug_node']).any() and np.isfinite(df.score).all()
        assert df.groupby('disease_id').size().eq(7957).all()
        if ref is None: ref=df[keys].copy()
        else: assert ref.equals(df[keys]), f
        dg=df[['drug_node','drug_id']].drop_duplicates(); assert len(dg)==7957 and dg.drug_node.is_unique and dg.drug_id.is_unique
        assert keyset(targets[['drug_node','drug_id']].drop_duplicates(),['drug_node','drug_id'])<=keyset(dg,['drug_node','drug_id'])
        rngs={m:np.random.default_rng(0) for m in ('max','mean')}
        refs={m:pd.read_csv(pool/f'pooled_scores_{arm}_{seed}_{m}.csv').set_index('disease') for m in rngs}
        for did, lab in labels.groupby('disease',sort=False):
            dd=df[df.disease_id==did]; assert len(dd)==7957 and dd.disease_node.nunique()==1; dn=int(dd.disease_node.iloc[0]); drugs=dd.drug_node.to_numpy(); scores=dd.score.to_numpy(); dindex={v:i for i,v in enumerate(drugs)}
            lab=lab.copy(); lab['ix']=[np.array([dindex[d] for d in by_gene.get(g,[]) if d in dindex],dtype=int) for g in lab.gene]; cover=lab.ix.map(len)>0; assert np.array_equal(lab.ix.map(len).to_numpy(),lab.degree.to_numpy()); n_total=len(lab); lab=lab[cover].copy(); ix=lab.ix.tolist(); y=lab.label.to_numpy(); degree=lab.degree.to_numpy(); cl=np.array([not(set(drugs[ii])&known.get(dn,set())) for ii in ix]); fold=lab.fold.to_numpy()==0
            pop={'all':np.ones(len(lab),bool),'clean':cl,'fold0':fold,'fold0_clean':fold&cl}
            ranks=rankdata(scores,method='max')/len(scores)
            pooled={'max':np.array([scores[ii].max() for ii in ix]),'mean':np.array([scores[ii].mean() for ii in ix]),'top3':np.array([np.sort(scores[ii])[-3:].mean() for ii in ix]),'adjusted_max':np.array([ranks[ii].max() for ii in ix])**degree}
            for m,rng in rngs.items():
                rr=refs[m].loc[did]; assert int(rr.node)==dn and int(rr.n_prot)==n_total and int(rr.n_scored)==len(lab) and int(rr.n_pos)==y.sum() and int(rr.n_clean)==cl.sum() and int(rr.n_pos_clean)==y[cl].sum(),(f,did,m)
                for scope,mask in [('all',pop['all']),('clean',cl)]:
                    s=pooled[m][mask]; yy=y[mask]; ap=rand_ap(s,yy,rng); tap,auc=metrics(s,yy); repro.append(dict(arm=arm,seed=seed,disease=did,pooling=m,scope=scope,reference_ap=rr[f'auprc_{scope}'],reproduced_ap=ap,threshold_ap=tap,reference_auc=rr[f'auroc_{scope}'],reproduced_auc=auc,ap_diff=ap-rr[f'auprc_{scope}'],auc_diff=auc-rr[f'auroc_{scope}']))
            for scope,mask in pop.items():
                yy=y[mask]; n=len(yy); pos=int(yy.sum());
                if f==files[0]:
                    populations[(did,scope)]=(n,pos)
                    for m,s in {'degree':degree,'constant':np.ones(len(lab)),**{f'popularity_{r}':np.array([fn(np.array([popularity.get(drugs[j],0) for j in ii])) for ii in ix]) for r,fn in [('max',np.max),('mean',np.mean),('top3',lambda v:np.sort(v)[-3:].mean())]}}.items():
                        ap,auc=metrics(s[mask],yy); baseline.append(dict(disease=did,scope=scope,method=m,n=n,n_pos=pos,prevalence=yy.mean(),ap=ap,auc=auc))
                else: assert populations[(did,scope)]==(n,pos)
                for m,s in pooled.items():
                    ap,auc=metrics(s[mask],yy); rows.append(dict(arm=arm,seed=seed,disease=did,scope=scope,pooling=m,n=n,n_pos=pos,prevalence=yy.mean(),ap=ap,auc=auc,degree_spearman=spearmanr(s[mask],degree[mask]).statistic))
            output.append(pd.DataFrame({'arm':arm,'seed':seed,'disease':did,'gene':lab.gene.to_numpy(),'fold':lab.fold.to_numpy(),'label':y,'degree':degree,'clean':cl,**pooled}))
        print('validated',f.name,flush=True)
    r=pd.DataFrame(repro); r.to_csv(a.out/'reproduction_per_disease.csv',index=False); print('max abs errors',r[['ap_diff','auc_diff']].abs().max().to_dict()); print('nonexact ap',int((r.ap_diff.abs()>1e-10).sum()),'of',len(r))
    rm=r.groupby(['arm','seed','pooling','scope'])[['reference_ap','reproduced_ap','threshold_ap','reference_auc','reproduced_auc']].mean().reset_index(); rm.to_csv(a.out/'reproduction_macro.csv',index=False)
    t=pd.DataFrame(rows); t.to_csv(a.out/'observed_per_disease.csv',index=False); macro=t.groupby(['arm','seed','scope','pooling'])[['ap','auc','prevalence','degree_spearman']].mean().reset_index(); macro.to_csv(a.out/'observed_macro.csv',index=False)
    summary=macro.groupby(['scope','pooling','arm'])[['ap','auc','degree_spearman']].agg(['mean','std']); summary.to_csv(a.out/'observed_summary.csv'); print(summary.to_string())
    b=pd.DataFrame(baseline); b.to_csv(a.out/'baselines_per_disease.csv',index=False); b.groupby(['scope','method'])[['ap','auc','prevalence']].mean().to_csv(a.out/'baselines_macro.csv'); print('baselines\n',b.groupby(['scope','method'])[['ap','auc']].mean().to_string())
    pd.concat(output,ignore_index=True).to_csv(a.out/'protein_scores.csv.gz',index=False,compression='gzip')
    provenance={'label_rows':len(labels),'targets':len(targets),'indications':len(inds),'score_files':len(files),'score_rows':len(files)*len(ref),'population_counts':{scope:{'n':sum(v[0] for k,v in populations.items() if k[1]==scope),'positive':sum(v[1] for k,v in populations.items() if k[1]==scope)} for scope in ['all','clean','fold0','fold0_clean']},'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files+[pool/'targets.csv',pool/'indications.csv',a.p0/'benchmark_proteins.csv']},'ap_max_absolute_difference':float(r.ap_diff.abs().max()),'auc_max_absolute_difference':float(r.auc_diff.abs().max())}; (a.out/'audit.json').write_text(json.dumps(provenance,indent=2)); print(provenance['population_counts'])
if __name__=='__main__': main()
