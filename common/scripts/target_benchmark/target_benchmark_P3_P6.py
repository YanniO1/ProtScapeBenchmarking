#!/usr/bin/env python3
"""CPU-only null experiments on official fold 0. No fitted models or real scores.
Uniform score per drug–disease vs independent score per target edge; fixed graph.
Optional retrospective sensitivity excludes proteins linked to known indications
only when P0–P2 supplies exactly one candidate disease node. Not a leakage-free test.
"""
import argparse, csv, json, hashlib
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np


def rows(p):
    with p.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))

def write(p, data):
    if not data: raise ValueError('Empty output: '+str(p))
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def metrics(s,y):
    """Grouped-tie AP and average-rank AUROC, vectorized across replicates."""
    s=np.atleast_2d(s); y=np.asarray(y,dtype=int); P=int(y.sum()); N=len(y)-P
    if not P or not N: return np.full(len(s),np.nan),np.full(len(s),np.nan)
    if not np.isfinite(s).all(): raise ValueError('Nonfinite scores')
    order=np.argsort(-s,axis=1,kind='stable'); ss=np.take_along_axis(s,order,axis=1); yy=y[order]
    tp=np.cumsum(yy,axis=1); fp=np.cumsum(1-yy,axis=1)
    end=np.concatenate((ss[:,1:]!=ss[:,:-1],np.ones((len(s),1),bool)),axis=1)
    # For each row, take cumulative counts at the end of each equal-score group.
    ap=[]; auc=[]
    for i in range(len(s)):
        t=tp[i,end[i]]; f=fp[i,end[i]]
        dp=np.diff(t,prepend=0); dn=np.diff(f,prepend=0)
        ap.append(np.sum(dp/P*t/(t+f)))
        auc.append(np.sum(dp*(N-f+0.5*dn))/(P*N))
    return np.array(ap),np.array(auc)

def pool(s,mask,degree):
    masked=np.where(mask,s,-np.inf)
    mx=masked.max(axis=-1)
    mn=np.where(mask,s,0).sum(axis=-1)/degree
    k=min(3,s.shape[-1]); top=np.sort(masked,axis=-1)[...,-k:]
    t3=np.where(np.isfinite(top),top,0).sum(axis=-1)/np.minimum(3,degree)
    return {'max':mx,'mean':mn,'top3':t3,'adjusted_max_uniform':mx**degree}

def main():
    a=argparse.ArgumentParser();a.add_argument('--input',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--replicates',type=int,default=500);a.add_argument('--seed',type=int,default=42);a=a.parse_args()
    if a.replicates<2: raise ValueError('Need at least two replicates')
    a.out.mkdir(parents=True,exist_ok=True)
    files=['benchmark_proteins.csv','drug_target_mapping.csv','known_indications.csv','disease_mapping_candidates.csv','split_provenance.csv','graph_summary.json']
    provenance={n:sha(a.input/n) for n in files}
    cohorts=defaultdict(list); target=defaultdict(set); known=defaultdict(set); cand=defaultdict(set); pop=Counter()
    for r in rows(a.input/files[0]):
        if int(r['fold'])==0: cohorts[r['disease']].append(r)
    for r in rows(a.input/files[1]): target[r['gene']].add(int(r['drug_node']))
    for r in rows(a.input/files[2]): known[int(r['disease_node'])].add(int(r['drug_node']))
    for n,ds in known.items(): pop.update(ds)
    for r in rows(a.input/files[3]): cand[r['disease']].add(int(r['disease_node']))
    drugs=sorted(set().union(*target.values())); idx={d:i for i,d in enumerate(drugs)}
    all_drugs=np.array(drugs); popularity=np.array([pop[d] for d in drugs],dtype=float)
    # Normalize by max only for reuse of pool; rankings unchanged for max/mean/top3.
    popularity/=max(1,popularity.max())
    rng=np.random.default_rng(a.seed); results=[]; summary=[]; audit=[]
    for disease, rr in sorted(cohorts.items()):
        if len({r['gene'] for r in rr})!=len(rr): raise ValueError('Duplicate gene '+disease)
        for r in rr:
            if len(target.get(r['gene'],()))!=int(r['degree']): raise ValueError('Degree mismatch '+r['gene'])
        covered=[r for r in rr if int(r['degree'])>0 and not int(r['ambiguous_symbol'])]
        candidates=cand[disease]; variants={'covered':covered}
        # A single candidate is not proof of ontology equivalence. Keep sensitivity exploratory.
        if len(candidates)==1:
            dn=next(iter(candidates)); variants['exclude_known_target_proteins_exploratory']=[r for r in covered if not(target[r['gene']] & known[dn])]
        audit.append({'disease':disease,'candidate_count':len(candidates),'candidate_nodes':'|'.join(map(str,sorted(candidates))),'covered':len(covered),'covered_positive':sum(int(r['label']) for r in covered),'restricted_n':len(variants.get('exclude_known_target_proteins_exploratory',[])) if len(candidates)==1 else '', 'status':'exploratory_unique_candidate' if len(candidates)==1 else 'skip_restriction_mapping_unresolved'})
        for population, rr2 in variants.items():
            y=np.array([int(r['label']) for r in rr2]); deg=np.array([int(r['degree']) for r in rr2]); n=len(y); p=int(y.sum())
            if not n or not p or p==n:
                print('SKIP single class/empty:',disease,population,n,p,flush=True);continue
            arr=np.zeros((n,int(deg.max())),dtype=int); mask=np.arange(arr.shape[1])[None,:]<deg[:,None]
            for i,r in enumerate(rr2): arr[i,:deg[i]]=[idx[d] for d in sorted(target[r['gene']])]
            def add(name, method, scores, start=0):
                ap,auc=metrics(scores,y)
                for j,(v,w) in enumerate(zip(ap,auc)):
                    results.append(dict(disease=disease,population=population,baseline=name,pooling=method,replicate=start+j,n=n,positive=p,prevalence=p/n,ap=float(v),auroc=float(w)))
            add('degree_only','none',deg)
            add('constant','none',np.ones(n))
            for method,v in pool(popularity[arr],mask,deg).items():
                if method!='adjusted_max_uniform': add('drug_popularity_full_graph',method,v)
            # Fixed drug vector per replicate, shared by every target of that drug.
            # Independent edge random is diagnostic only; not the preferred null.
            # Batch replicates to bound memory. No training/tuning on fold0.
            for start in range(0,a.replicates,32):
                b=min(32,a.replicates-start)
                shared=rng.random((b,len(drugs)))[:,arr]
                edge=rng.random((b,*arr.shape))
                for name,s in [('random_shared_drug',shared),('random_independent_edge',edge)]:
                    for method,v in pool(s,mask,deg).items(): add(name,method,v,start)
            print(disease,population,'n=',n,'positive=',p,flush=True)
    groups=defaultdict(list)
    for r in results: groups[(r['disease'],r['population'],r['baseline'],r['pooling'])].append(r)
    for key,rs in groups.items():
        ap=np.array([r['ap'] for r in rs]); auc=np.array([r['auroc'] for r in rs]); r=rs[0]
        summary.append(dict(disease=key[0],population=key[1],baseline=key[2],pooling=key[3],n=r['n'],positive=r['positive'],prevalence=r['prevalence'],replicates=len(rs),mean_ap=ap.mean(),sd_ap=ap.std(ddof=1) if len(ap)>1 else 0,ap_q025=np.quantile(ap,.025),ap_q975=np.quantile(ap,.975),mean_auroc=auc.mean(),auroc_q025=np.quantile(auc,.025),auroc_q975=np.quantile(auc,.975)))
    write(a.out/'null_replicates.csv',results);write(a.out/'null_summary.csv',summary);write(a.out/'mapping_sensitivity_audit.csv',audit)
    macro=[]; mg=defaultdict(list)
    for r in summary: mg[(r['population'],r['baseline'],r['pooling'])].append(r)
    for key,rs in sorted(mg.items()):
        macro.append(dict(population=key[0],baseline=key[1],pooling=key[2],diseases=len(rs),macro_prevalence=np.mean([r['prevalence'] for r in rs]),macro_ap=np.mean([r['mean_ap'] for r in rs]),macro_auroc=np.mean([r['mean_auroc'] for r in rs])))
    write(a.out/'macro_summary.csv',macro)
    (a.out/'provenance.json').write_text(json.dumps(dict(input=str(a.input),hashes=provenance,seed=a.seed,replicates=a.replicates,scope='official fold0 covered unambiguous',note='Uniform null only, not real score permutation. Adjusted max U^degree assumes independent uniform scores within a protein. Restricted cohort uses unverified unique indication-bearing candidate; not a leakage-free result. Quantiles are null Monte Carlo intervals, not confidence intervals on real model performance. No model selection.'),indent=2))
    for r in macro: print(r,flush=True)

if __name__=='__main__': main()
