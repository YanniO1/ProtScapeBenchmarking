#!/usr/bin/env python3
"""P12 follow-up: compare correct vs wrong score on the identical 13-disease background.
Both held-back diseases are excluded from each background. Fits are independent;
all hyperparameter selection stays on the shared validation fold. Aggregate output only.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from p12_disease_specificity import load

def run(repo,labels,out):
    start=time.time();out.mkdir(parents=True,exist_ok=True)
    l,topo,donor,_,gidx,ds,audit,R,aggregate=load(repo,labels,extra=True)
    d=l.didx.to_numpy();f=l.shared.to_numpy();y=l.label.to_numpy();clean=l.clean.to_numpy();D=len(ds)
    # Each unordered query/donor pair uses the other 13 scores for both comparisons.
    background={}
    for q in range(D):
        for b in range(q+1,D):
            background[q,b]=aggregate(np.mean(np.delete(R,[q,b],axis=0),axis=0))
    rows=[];configs=[]
    def group(idx):
        groups=[]
        for q in range(D):
            ix=idx[d[idx]==q]
            if np.unique(y[ix]).size==2:groups.append((q,ix))
        return groups
    for shift in range(1,D):
        bkg=np.empty((len(l),8))
        for q in range(D):
            b=(q+shift)%D; m=d==q
            bkg[m]=background[min(q,b),max(q,b)][gidx[m]]
        for control in ('background_only','background_plus_correct','background_plus_wrong'):
            X=np.c_[topo,bkg] if control=='background_only' else np.c_[topo,bkg,donor[d if control=='background_plus_correct' else (d+shift)%D,gidx]]
            for v in range(1,6):
                tr=np.flatnonzero((f!=0)&(f!=v));va=np.flatnonzero(f==v);te=np.flatnonzero(f==0)
                assert not (set(l.gene.iloc[tr])&set(l.gene.iloc[va]) or set(l.gene.iloc[tr])&set(l.gene.iloc[te]) or set(l.gene.iloc[va])&set(l.gene.iloc[te]))
                xx=StandardScaler().fit(X[tr]).transform(X)
                best=None
                for c in [.01,.1,1.]:
                    clf=LogisticRegression(C=c,max_iter=400,solver='lbfgs').fit(xx[tr],y[tr])
                    val=np.mean([average_precision_score(y[ix],clf.decision_function(xx[ix])) for q,ix in group(va)])
                    if best is None or val>best[0]:best=(val,c,clf)
                configs.append(dict(shift=shift,control=control,validation_fold=v,val_ap=best[0],C=best[1]))
                for scope,idx in [('covered',te),('restricted',te[clean[te]])]:
                    for q,ix in group(idx):
                        s=best[2].decision_function(xx[ix])
                        rows.append(dict(shift=shift,control=control,validation_fold=v,scope=scope,disease=ds[q],donor=ds[(q+shift)%D],n=len(ix),n_pos=int(y[ix].sum()),ap=average_precision_score(y[ix],s),auc=roc_auc_score(y[ix],s)))
        print('matched shift',shift,round(time.time()-start,1),'s',flush=True)
    df=pd.DataFrame(rows);cfg=pd.DataFrame(configs)
    assert len(cfg)==14*3*5 and len(df)==14*3*5*2*15
    df.to_csv(out/'matched_background_per_disease.csv',index=False)
    cfg.to_csv(out/'matched_background_configs.csv',index=False)
    s=df.groupby(['control','scope'])[['ap','auc']].mean().reset_index()
    s.to_csv(out/'matched_background_summary.csv',index=False)
    dm=df.groupby(['control','scope','disease'])[['ap','auc']].mean().reset_index()
    rng=np.random.default_rng(433);contr=[]
    for scope in ['covered','restricted']:
        a=dm[(dm.scope==scope)&(dm.control=='background_plus_correct')].set_index('disease')
        for c in ['background_only','background_plus_wrong']:
            b=dm[(dm.scope==scope)&(dm.control==c)].set_index('disease')
            delta=a.ap-b.ap;boot=delta.to_numpy()[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
            contr.append(dict(scope=scope,reference=c,correct_ap=a.ap.mean(),reference_ap=b.ap.mean(),delta_ap=delta.mean(),delta_auc=(a.auc-b.auc).mean(),diseases_up=int((delta>0).sum()),n_diseases=len(delta),descriptive_bootstrap_025=np.quantile(boot,.025),descriptive_bootstrap_975=np.quantile(boot,.975)))
    pd.DataFrame(contr).to_csv(out/'matched_background_contrasts.csv',index=False)
    audit.update({'n_configs':len(cfg),'n_metric_rows':len(df),'background_diseases':D-2,'n_unordered_backgrounds':len(background),'wall_seconds':time.time()-start,'bootstrap':'Descriptive paired diseases after mean across folds and 14 donor shifts; diseases may share proteins.'})
    (out/'matched_background_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(pd.DataFrame(contr).round(4).to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.repo,a.labels,a.out)
