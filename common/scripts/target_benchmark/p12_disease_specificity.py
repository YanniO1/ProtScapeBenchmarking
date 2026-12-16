#!/usr/bin/env python3
"""P12: exploratory disease-identity controls for logistic drug-to-protein pooling.
Reuses P10/P11 shared protein folds, scores and summary features. Aggregate outputs only.
"""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(repo, labels_path, extra=False):
    pool=repo/'common/results/pool'
    folds=repo/'KG-Bench/results/disease_aware/shared_folds.json'
    prior=repo/'common/results/target_benchmark/learnable_pooling/results'
    old=json.loads((prior/'audit.json').read_text())
    files=[pool/f'scores_{a}_{s}.csv.gz' for a in ('A','C') for s in range(1,6)]
    hashes={p.name:sha(p) for p in files+[pool/'targets.csv',pool/'indications.csv',labels_path,folds]}
    for n,h in hashes.items():
        if n!='shared_folds.json' and h!=old['sha256'][n]:
            raise ValueError(f'Historical input mismatch: {n}')
    l=pd.read_csv(labels_path)
    plan=json.loads(folds.read_text())
    assignments=plan['folds']
    semantic=hashlib.sha256(json.dumps(assignments,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    # All counts checked before coverage filtering, plus a hash of canonical assignments.
    l['shared']=l.gene.map(assignments)
    assert l.shared.notna().all() and set(l.gene)==set(assignments)
    assert not l.duplicated(['gene','disease']).any() and l.label.isin([0,1]).all()
    for d,g in l.groupby('disease'):
        q=plan['per_disease'][d]
        assert q['n']==len(g) and q['n_pos']==g.label.sum()
        assert q['fold_sizes']==g.shared.value_counts().reindex(range(6),fill_value=0).tolist()
        assert q['fold_positives']==g[g.label==1].shared.value_counts().reindex(range(6),fill_value=0).tolist()
    l=l[l.degree>0].reset_index(drop=True)
    ds=sorted(l.disease.unique()); D=len(ds)
    l['didx']=l.disease.map({d:j for j,d in enumerate(ds)})
    t=pd.read_csv(pool/'targets.csv'); i=pd.read_csv(pool/'indications.csv')
    genes=t.groupby('gene_symbol').drug_node.apply(lambda x:sorted(set(x))).to_dict()
    deg=t.groupby('drug_node').gene_symbol.nunique().to_dict()
    pop=i.groupby('drug_node').disease_node.nunique().to_dict()
    known=i.groupby('disease_node').drug_node.apply(set).to_dict()
    keys=['disease_id','mondo','disease_node','drug_node','drug_id']
    ref=None; ranked=[]
    for f in files:
        df=pd.read_csv(f,dtype={'mondo':str})
        assert len(df)==119355 and df.groupby('disease_id').size().eq(7957).all()
        assert np.isfinite(df.score).all() and not df.duplicated(['disease_id','drug_node']).any()
        if ref is None: ref=df[keys].copy()
        else: assert ref.equals(df[keys])
        ranked.append(df.groupby('disease_id').score.transform(lambda x:rankdata(x,method='average')/len(x)).to_numpy())
    ref['A']=np.mean(ranked[:5],axis=0); ref['C']=np.mean(ranked[5:],axis=0)
    assert set(ref.disease_id)==set(ds)
    drug_universe=np.sort(ref.drug_node.unique()); assert len(drug_universe)==7957
    ix={v:j for j,v in enumerate(drug_universe)}
    # Align every donor by drug identifier, never by independent file row position.
    R=[]; dns=[]
    for d in ds:
        dd=ref[ref.disease_id==d].sort_values('drug_node')
        assert np.array_equal(dd.drug_node.to_numpy(),drug_universe) and dd.disease_node.nunique()==1
        R.append(dd[['A','C']].to_numpy()); dns.append(int(dd.disease_node.iloc[0]))
    R=np.array(R)
    names=sorted(l.gene.unique()); g_ix={g:j for j,g in enumerate(names)}
    gidx=l.gene.map(g_ix).to_numpy()
    members=[np.array([ix[d] for d in genes[g]]) for g in names]
    lengths=np.array([len(x) for x in members])
    assert np.array_equal(lengths[gidx],l.degree.to_numpy())
    # Exactly match P10 float32 graph features and train-only standardization.
    topology=np.zeros((len(l),5))
    clean=np.zeros(len(l),bool)
    degvec=np.log1p([deg.get(a,0) for a in drug_universe])
    for q in range(D):
        k=known.get(dns[q],set())
        mat=np.stack([degvec,np.log1p([pop.get(a,0)-int(a in k) for a in drug_universe])],axis=1).astype(np.float32)
        ids=np.flatnonzero(l.didx.to_numpy()==q)
        for n in ids:
            m=members[gidx[n]]
            topology[n]=np.r_[np.log1p(len(m)),mat[m].mean(0),mat[m].max(0)]
            clean[n]=not bool(set(genes[l.gene.iloc[n]])&k)
    l['clean']=clean
    def aggregate(mat):
        out=np.zeros((len(names),8))
        for arm in range(2):
            v=mat[:,arm]; cdf=rankdata(v,method='max')/len(v)
            for j,m in enumerate(members):
                x=v[m];out[j,4*arm:4*arm+4]=[x.max(),x.mean(),np.sort(x)[-3:].mean(),cdf[m].max()**len(m)]
        return out
    # Precompute score summaries for each original donor, and for averages excluding query.
    donor=np.stack([aggregate(r) for r in R])
    generic=np.stack([aggregate(np.mean(np.delete(R,q,axis=0),axis=0)) for q in range(D)])
    audit={'hashes':hashes,'historical_fold_bytes_match':hashes['shared_folds.json']==old['sha256']['shared_folds.json'],
           'semantic_fold_sha256':semantic,'n_rows':len(l),'n_positive':int(l.label.sum()),'n_diseases':D,
           'n_genes':len(names),'fold_counts':l.groupby('shared').agg(n=('label','size'),positive=('label','sum'),clean=('clean','sum')).to_dict('index'),
           'software':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}}
    assert audit['fold_counts']=={int(k):v for k,v in old['fold_counts'].items()}
    return (l,topology,donor,generic,gidx,ds,audit,R,aggregate) if extra else (l,topology,donor,generic,gidx,ds,audit)

def run(repo, labels, out):
    start=time.time(); out.mkdir(parents=True,exist_ok=True)
    l,topo,donor,generic,gidx,ds,audit=load(repo,labels)
    y=l.label.to_numpy(); d=l.didx.to_numpy(); f=l.shared.to_numpy(); clean=l.clean.to_numpy(); degree=l.degree.to_numpy()
    D=len(ds)
    folds={}
    for v in range(1,6):
        tr=np.flatnonzero((f!=v)&(f!=0));va=np.flatnonzero(f==v);te=np.flatnonzero(f==0)
        assert not (set(l.gene.iloc[tr])&set(l.gene.iloc[va]) or set(l.gene.iloc[tr])&set(l.gene.iloc[te]) or set(l.gene.iloc[va])&set(l.gene.iloc[te]))
        folds[v]=(tr,va,te)
    # Cache group indices, not labels or predictions in outputs.
    def masks(idx, subset):
        ix=idx[subset]
        return [(q,ix[d[ix]==q]) for q in range(D) if np.unique(y[ix[d[ix]==q]]).size==2]
    vg={v:masks(va,np.ones(len(va),bool)) for v,(tr,va,te) in folds.items()}
    rows=[]; configs=[]; strata=[]
    def eval_pred(pred,name,control,v):
        tr,va,te=folds[v]
        # pred is full-length for indexing; all test strata descriptive.
        for scope,subset in [('covered',np.ones(len(te),bool)),('restricted',clean[te])]:
            for q,ix in masks(te,subset):
                rows.append(dict(model=name,control=control,validation_fold=v,scope=scope,disease=ds[q],n=len(ix),n_pos=int(y[ix].sum()),ap=average_precision_score(y[ix],pred[ix]),auc=roc_auc_score(y[ix],pred[ix])))
        if control in ('correct','other_mean','topology_only','degree_only'):
            for group,sub in [('degree_1',degree[te]==1),('degree_2_5',(degree[te]>=2)&(degree[te]<=5)),('degree_6_plus',degree[te]>=6)]:
                for q,ix in masks(te,sub):
                    strata.append(dict(model=name,control=control,validation_fold=v,stratum=group,disease=ds[q],n=len(ix),n_pos=int(y[ix].sum()),prevalence=y[ix].mean(),ap=average_precision_score(y[ix],pred[ix]),auc=roc_auc_score(y[ix],pred[ix])))
    def fit(X,name,control,v):
        tr,va,te=folds[v]; sc=StandardScaler().fit(X[tr]); X=sc.transform(X)
        best=None
        for c in [.01,.1,1.]:
            clf=LogisticRegression(C=c,max_iter=400,solver='lbfgs').fit(X[tr],y[tr])
            val=np.mean([average_precision_score(y[ix],clf.decision_function(X[ix])) for q,ix in vg[v]])
            if best is None or val>best[0]: best=(val,c,clf)
        configs.append(dict(model=name,control=control,validation_fold=v,val_ap=best[0],C=best[1]))
        return best[2].decision_function(X)
    for v in folds:
        eval_pred(degree,'degree','degree_only',v)
        eval_pred(fit(topo,'log_topology','topology_only',v),'log_topology','topology_only',v)
    # All 14 cyclic derangements, sorted disease IDs. Every other disease is a donor exactly once.
    ctrl=['correct','other_mean']+[f'shift_{j:02d}' for j in range(1,D)]
    for control in ctrl:
        if control=='other_mean': scores=generic[d,gidx]
        else:
            shift=0 if control=='correct' else int(control.split('_')[1])
            scores=donor[(d+shift)%D,gidx]
        for v in folds:
            for arm,col in [('A',slice(0,4)),('C',slice(4,8)),('AC',slice(0,8))]:
                name='log_topo_'+arm
                X=np.c_[topo,scores[:,col]]
                pred=fit(X,name,control,v)
                eval_pred(pred,name,control,v)
        print(control,round(time.time()-start,1),'s',flush=True)
    # Exploratory follow-up prompted by other_mean's strong performance:
    # Does the correct score add information conditional on the generic prior?
    # Compare models with identical input dimensions under wrong donors.
    for shift in range(D):
        control='generic_plus_correct' if shift==0 else f'generic_plus_shift_{shift:02d}'
        X=np.c_[topo,generic[d,gidx],donor[(d+shift)%D,gidx]]
        for v in folds:
            name='log_topo_AC_conditional'
            eval_pred(fit(X,name,control,v),name,control,v)
        print(control,round(time.time()-start,1),'s',flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'per_disease.csv',index=False)
    cfg=pd.DataFrame(configs); cfg.to_csv(out/'configs.csv',index=False)
    st=pd.DataFrame(strata); st.to_csv(out/'degree_strata_per_disease.csv',index=False)
    macro=df.groupby(['model','control','scope','validation_fold'])[['ap','auc']].mean().reset_index()
    macro.to_csv(out/'macro.csv',index=False)
    summary=macro.groupby(['model','control','scope'])[['ap','auc']].mean().reset_index()
    summary.to_csv(out/'summary.csv',index=False)
    # Reproduce P10 to tolerance across both test populations and five validation rotations.
    old=pd.read_csv(repo/'common/results/target_benchmark/learnable_pooling/results/seen_macro.csv')
    old['control']=np.where(old.model=='log_topology','topology_only',np.where(old.model=='degree','degree_only','correct'))
    test=macro[macro.control.isin(['correct','topology_only','degree_only'])]
    match=test.merge(old,on=['model','control','scope','validation_fold'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(match)==len(test)==50
    audit['p10_match_rows']=len(match)
    audit['p10_max_ap_error']=float((match.ap_new-match.ap_old).abs().max())
    audit['p10_max_auc_error']=float((match.auc_new-match.auc_old).abs().max())
    assert audit['p10_max_ap_error']<1e-5 and audit['p10_max_auc_error']<1e-5, audit
    # Descriptive contrasts, averaged first across rotations then disease. No inference across donors.
    dm=df.groupby(['model','control','scope','disease'])[['ap','auc']].mean().reset_index()
    contrast=[]
    for arm in ('A','C','AC'):
        name='log_topo_'+arm
        for scope in ('covered','restricted'):
            x=dm[(dm.model==name)&(dm.scope==scope)]
            correct=x[x.control=='correct'].set_index('disease')
            others=x[x.control=='other_mean'].set_index('disease')
            wrong=x[x.control.str.startswith('shift_')].groupby('disease')[['ap','auc']].mean()
            bas=dm[(dm.model=='log_topology')&(dm.scope==scope)].set_index('disease')
            for label,z in [('other_mean',others),('mean_wrong_donor',wrong),('topology_only',bas)]:
                delta=correct.ap-z.ap
                contrast.append(dict(model=name,scope=scope,reference=label,n_diseases=len(delta),correct_ap=correct.ap.mean(),reference_ap=z.ap.mean(),delta_ap=delta.mean(),delta_auc=(correct.auc-z.auc).mean(),diseases_up=int((delta>0).sum())))
    for scope in ('covered','restricted'):
        x=dm[(dm.model=='log_topo_AC_conditional')&(dm.scope==scope)]
        correct=x[x.control=='generic_plus_correct'].set_index('disease')
        wrong=x[x.control.str.startswith('generic_plus_shift_')].groupby('disease')[['ap','auc']].mean()
        generic_only=dm[(dm.model=='log_topo_AC')&(dm.control=='other_mean')&(dm.scope==scope)].set_index('disease')
        for label,z in [('other_mean',generic_only),('generic_plus_mean_wrong_donor',wrong)]:
            delta=correct.ap-z.ap
            contrast.append(dict(model='log_topo_AC_conditional',scope=scope,reference=label,n_diseases=len(delta),correct_ap=correct.ap.mean(),reference_ap=z.ap.mean(),delta_ap=delta.mean(),delta_auc=(correct.auc-z.auc).mean(),diseases_up=int((delta>0).sum())))
    pd.DataFrame(contrast).to_csv(out/'contrasts.csv',index=False)
    st.groupby(['model','control','stratum']).agg(ap=('ap','mean'),auc=('auc','mean'),prevalence=('prevalence','mean'),diseases=('disease','nunique')).reset_index().to_csv(out/'degree_strata_summary.csv',index=False)
    # Degree-strata availability including diseases with no positive/negative; no rankings released.
    counts=[]
    for group,sub in [('degree_1',degree==1),('degree_2_5',(degree>=2)&(degree<=5)),('degree_6_plus',degree>=6)]:
        for q in range(D):
            ix=(f==0)&sub&(d==q)
            counts.append(dict(stratum=group,disease=ds[q],n=int(ix.sum()),n_pos=int(y[ix].sum()),evaluable=bool(0<y[ix].sum()<ix.sum())))
    pd.DataFrame(counts).to_csv(out/'degree_strata_counts.csv',index=False)
    audit.update({'n_configs':len(cfg),'n_metric_rows':len(df),'n_controls':len(ctrl)+D,'conditional_followup':'Exploratory AC-only follow-up after inspecting the other_mean control','all_shift_offsets':list(range(1,D)),'wall_seconds':time.time()-start})
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(pd.DataFrame(contrast).round(4).to_string(index=False),flush=True)
    print('PASS original P10 macro AP/AUC parity',audit['p10_max_ap_error'],audit['p10_max_auc_error'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--labels',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        run(a.repo,a.labels,a.out)
